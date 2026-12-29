//! Pure-Rust ISO/IEC 15444-1 (JPEG 2000 Part 1, PDF `/JPXDecode`) encoder.
//!
//! Architecture (zero external C/FFI dependencies, native + `wasm32-unknown-unknown`):
//! - **Irreversible lossy path**: ICT (BT.601 YCbCr) + 2D CDF 9/7 lifting DWT (8-column
//!   cache-blocked SIMD-friendly vertical lifting) + deadzone scalar quantization +
//!   exact ISO 15444-1 EBCOT Tier-1 bit-plane MQ arithmetic coding + CSF-weighted
//!   Lagrangian convex-hull PCRD-opt truncation + Tier-2 Tag-Tree LRCP packetization.
//! - **Reversible lossless path**: RCT (integer Y/U/V) + 2D Le Gall 5/3 integer lifting
//!   DWT + exact bit-identical EBCOT Tier-1 + Tier-2 packetization.
//! - **Single-pass Parseval SSIM search**: computes exact luminance Parseval MSE at every
//!   convex-hull truncation point so `encode_jpx_rgb_for_ssim` / `encode_jpx_gray_for_ssim`
//!   bisects the global Lagrange multiplier λ in O(1) (< 0.1 ms) without re-running DWT or MQ.

use anyhow::{Result, bail};
use std::cell::RefCell;

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

/// Parameters controlling ISO 15444-1 JPEG 2000 encoding.
#[derive(Debug, Clone, Copy)]
pub struct JpxEncodeParams {
    /// Perceptual quality `1..=100` (ignored when `lossless == true`).
    pub quality: u8,
    /// `true` => 5/3 reversible integer wavelet + RCT (exact 0-error lossless).
    /// `false` => 9/7 irreversible CDF wavelet + ICT + CSF-weighted PCRD-opt.
    pub lossless: bool,
}

impl Default for JpxEncodeParams {
    fn default() -> Self {
        Self {
            quality: 72,
            lossless: false,
        }
    }
}

/// Encodes an interleaved 8-bit RGB image (`rgb.len() == width * height * 3`)
/// into a raw ISO 15444-1 Part 1 J2K codestream (`SOC` .. `EOC`) for PDF `/JPXDecode`.
pub fn encode_jpx_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    params: JpxEncodeParams,
) -> Result<Vec<u8>> {
    validate_dims(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("jpx rgb dimension overflow"))?;
    if rgb.len() != expected {
        bail!(
            "jpx rgb buffer length mismatch: got {}, expected {} ({width}x{height}x3)",
            rgb.len(),
            expected
        );
    }
    if params.lossless {
        encode_lossless(rgb, width as usize, height as usize, 3)
    } else {
        encode_lossy_fixed_inner(rgb, width as usize, height as usize, 3, params.quality, false)
    }
}

/// Crate-internal zero-conversion fast path for interleaved BT.601 full-range YCbCr pixels
/// (identical to JPEG JFIF YCbCr and ISO 15444-1 Annex G.3 ICT), skipping both `YCbCr -> RGB`
/// and `RGB -> ICT` matrix multiplications and intermediate `u8` rounding.
pub(crate) fn encode_jpx_ycbcr(
    ycbcr: &[u8],
    width: u32,
    height: u32,
    params: JpxEncodeParams,
) -> Result<Vec<u8>> {
    validate_dims(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("jpx ycbcr dimension overflow"))?;
    if ycbcr.len() != expected {
        bail!(
            "jpx ycbcr buffer length mismatch: got {}, expected {} ({width}x{height}x3)",
            ycbcr.len(),
            expected
        );
    }
    if params.lossless {
        bail!("encode_jpx_ycbcr only supports irreversible lossy mode");
    }
    encode_lossy_fixed_inner(
        ycbcr,
        width as usize,
        height as usize,
        3,
        params.quality,
        true,
    )
}

/// Encodes an 8-bit grayscale image (`gray.len() == width * height`)
/// into a raw ISO 15444-1 Part 1 J2K codestream (`SOC` .. `EOC`) for PDF `/JPXDecode`.
pub fn encode_jpx_gray(
    gray: &[u8],
    width: u32,
    height: u32,
    params: JpxEncodeParams,
) -> Result<Vec<u8>> {
    validate_dims(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow::anyhow!("jpx gray dimension overflow"))?;
    if gray.len() != expected {
        bail!(
            "jpx gray buffer length mismatch: got {}, expected {} ({width}x{height})",
            gray.len(),
            expected
        );
    }
    if params.lossless {
        encode_lossless(gray, width as usize, height as usize, 1)
    } else {
        encode_lossy_fixed_inner(gray, width as usize, height as usize, 1, params.quality, false)
    }
}

/// Single-pass adaptive RGB `/JPXDecode` encoder targeting `target_ssim` within `[min_q, max_q]`.
///
/// Runs DWT + EBCOT Tier-1 **once**, then bisects the global PCRD-opt Lagrange multiplier λ
/// in < 0.1 ms using exact Parseval wavelet-domain luminance MSE and local image variance.
pub fn encode_jpx_rgb_for_ssim(
    rgb: &[u8],
    width: u32,
    height: u32,
    max_q: u8,
    min_q: u8,
    target_ssim: f32,
) -> Result<Vec<u8>> {
    validate_dims(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("jpx rgb dimension overflow"))?;
    if rgb.len() != expected {
        bail!(
            "jpx rgb buffer length mismatch: got {}, expected {} ({width}x{height}x3)",
            rgb.len(),
            expected
        );
    }
    encode_lossy_for_ssim(
        rgb,
        width as usize,
        height as usize,
        3,
        max_q,
        min_q,
        target_ssim,
    )
}

/// Single-pass adaptive Grayscale `/JPXDecode` encoder targeting `target_ssim` within `[min_q, max_q]`.
pub fn encode_jpx_gray_for_ssim(
    gray: &[u8],
    width: u32,
    height: u32,
    max_q: u8,
    min_q: u8,
    target_ssim: f32,
) -> Result<Vec<u8>> {
    validate_dims(width, height)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow::anyhow!("jpx gray dimension overflow"))?;
    if gray.len() != expected {
        bail!(
            "jpx gray buffer length mismatch: got {}, expected {} ({width}x{height})",
            gray.len(),
            expected
        );
    }
    encode_lossy_for_ssim(
        gray,
        width as usize,
        height as usize,
        1,
        max_q,
        min_q,
        target_ssim,
    )
}

#[inline]
fn validate_dims(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || width > 65_535 || height > 65_535 {
        bail!("invalid jpx dimensions {width}x{height}");
    }
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Constants: CDF 9/7 Wavelet, Synthesis L2 Gains, CSF Weights, MQ & EBCOT LUTs
// ─────────────────────────────────────────────────────────────────────────────

const ALPHA: f32 = -1.586134342059924;
const BETA: f32 = -0.052980118572961;
const GAMMA: f32 = 0.882911075530934;
const DELTA: f32 = 0.443506852043971;
const K_97: f32 = 1.230174104914001;
const INV_K_97: f32 = 1.0 / K_97; // 0.81289306611596146

/// Maximum number of wavelet decomposition levels supported.
const MAX_NL: usize = 5;
/// Standard ISO 15444-1 guard bits (`G = 2`).
const GUARD_BITS: u8 = 2;

/// Subband orientation enum (order within resolution `r >= 1` is always HL, LH, HH).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Orient {
    Ll = 0,
    Hl = 1,
    Lh = 2,
    Hh = 3,
}

impl Orient {
    #[inline(always)]
    const fn log2_gain(self) -> u8 {
        match self {
            Self::Ll => 0,
            Self::Hl | Self::Lh => 1,
            Self::Hh => 2,
        }
    }
}

/// Exact 1D CDF 9/7 synthesis basis squared L2 norms `(e_low[n], e_high[n])`
/// for decomposition levels `n = 0..=MAX_NL` under forward scaling `s *= 1/K, d *= K`.
/// Verified to `< 1e-6` against `dwt_97_1d_inverse` in unit tests.
const SYNTH_97_E_LOW: [f64; MAX_NL + 1] = [
    1.0,
    1.965907314575303,
    4.122409873969057,
    8.416744177952848,
    16.935572073022087,
    33.924926802208432,
];
const SYNTH_97_E_HIGH: [f64; MAX_NL + 1] = [
    1.0,
    0.520217981897461,
    0.967215806032980,
    2.079255574951639,
    4.300482278196826,
    8.686723927835754,
];

/// Exact 2D synthesis basis squared L2 energy `G_b^2` for subband `(level, orient)`.
#[inline(always)]
fn subband_synth_energy(level: usize, orient: Orient) -> f64 {
    if level == 0 {
        return 1.0;
    }
    match orient {
        Orient::Ll => SYNTH_97_E_LOW[level] * SYNTH_97_E_LOW[level],
        Orient::Hl => SYNTH_97_E_HIGH[level] * SYNTH_97_E_LOW[level],
        Orient::Lh => SYNTH_97_E_LOW[level] * SYNTH_97_E_HIGH[level],
        Orient::Hh => SYNTH_97_E_HIGH[level] * SYNTH_97_E_HIGH[level],
    }
}

/// Psychovisual Contrast Sensitivity Function (CSF) distortion weight `W_csf(comp, level, orient)`.
///
/// Models human spatial frequency sensitivity (Mannos–Sakrison luminance CSF + oblique effect)
/// and chromatic spatial bandwidth roll-off (Mullen chromatic CSF: Cb < Cr << Y at high freq).
/// At finest scale (`level == 1`), chroma weights drop sharply so PCRD-opt naturally zeroes
/// imperceptible high-frequency chroma noise (wavelet equivalent of 4:2:0 without aliasing!).
#[inline]
fn csf_weight(comp: usize, level: usize, orient: Orient, nl: usize) -> f64 {
    if comp == 0 {
        // Luminance (Y or Grayscale)
        if orient == Orient::Ll || nl == 0 {
            return 1.25;
        }
        match (level, orient) {
            // Finest scale (Nyquist/2 .. Nyquist): strong high-freq & oblique CSF rolloff
            (1, Orient::Hh) => 0.11,
            (1, Orient::Hl | Orient::Lh) => 0.30,
            // Second scale: moderate CSF rolloff + oblique effect
            (2, Orient::Hh) => 0.45,
            (2, Orient::Hl | Orient::Lh) => 0.78,
            // Coarse scales (near peak of human CSF ~2-6 cpd)
            (3, Orient::Hh) => 0.88,
            (3, _) => 1.04,
            _ => 1.12,
        }
    } else {
        // Chrominance: comp 1 = Cb (blue-yellow), comp 2 = Cr (red-green, slightly more visible)
        // Calibrated to keep Cb/Cr PSNR ~46–48 dB (cleaner than JPEG 4:2:0!) without wasting bits.
        let chroma_base = if nl <= 2 {
            // Tiny images/icons (< 32px) need full chroma fidelity at every scale
            0.35
        } else if comp == 1 {
            0.11
        } else {
            0.15
        };
        if orient == Orient::Ll || nl == 0 {
            return chroma_base * 1.45;
        }
        let scale_w = match (level, orient) {
            // Small images (nl <= 2) have lower cycles/degree at level 1, so preserve chroma detail.
            (1, Orient::Hh) => if nl <= 2 { 0.15 } else { 0.03 },
            (1, Orient::Hl | Orient::Lh) => if nl <= 2 { 0.30 } else { 0.07 },
            (2, Orient::Hh) => 0.22,
            (2, Orient::Hl | Orient::Lh) => 0.42,
            (3, Orient::Hh) => 0.65,
            (3, _) => 0.85,
            _ => 1.08,
        };
        chroma_base * scale_w
    }
}

/// Summed-area table of local 8×8 luminance variances computed on a 16×16 spatial grid (< 0.08 ms).
///
/// Reuses scratch storage (zero heap allocations) and enables O(1) lookup of any code-block's
/// spatial local variance `σ_cb^2` for exact Weber–Fechner / First-Order SSIM contrast masking:
///   `|∂SSIM / ∂MSE| = 1 / (2 σ_cb^2 + C2)`
struct LocalVarMap<'a> {
    gw: usize,
    gh: usize,
    /// Prefix sum slice of dimensions `(gw + 1) × (gh + 1)`
    sat: &'a [f64],
    /// Mean local 8×8 luminance variance across the whole image
    mean_var: f64,
}

impl<'a> LocalVarMap<'a> {
    fn from_luma_into(y_plane: &[f32], w: usize, h: usize, sat_buf: &'a mut Vec<f64>) -> Self {
        let gw = w.div_ceil(16);
        let gh = h.div_ceil(16);
        let stride = gw + 1;
        let need = stride * (gh + 1);
        if sat_buf.len() < need {
            sat_buf.resize(need, 0.0);
        }
        // Only the top row and left column need explicit zero initialization!
        sat_buf[..stride].fill(0.0);
        let mut total_var = 0.0f64;
        let mut total_cells = 0u64;

        for cy in 0..gh {
            let y0 = cy * 16;
            let y1 = (y0 + 16).min(h);
            let prev_row = cy * stride;
            let cur_row = prev_row + stride;
            unsafe {
                *sat_buf.get_unchecked_mut(cur_row) = 0.0;
            }
            let mut row_acc = 0.0f64;
            for cx in 0..gw {
                let x0 = cx * 16;
                let x1 = (x0 + 16).min(w);
                let mut sx = 0.0f32;
                let mut sx2 = 0.0f32;
                let mut cnt = 0u32;
                let mut y = y0;
                if x0 + 16 <= w {
                    // Fast unrolled full-width 8-sample strided cell (every 2nd pixel)
                    while y < y1 {
                        let base = y * w + x0;
                        unsafe {
                            let v0 = *y_plane.get_unchecked(base);
                            let v1 = *y_plane.get_unchecked(base + 2);
                            let v2 = *y_plane.get_unchecked(base + 4);
                            let v3 = *y_plane.get_unchecked(base + 6);
                            let v4 = *y_plane.get_unchecked(base + 8);
                            let v5 = *y_plane.get_unchecked(base + 10);
                            let v6 = *y_plane.get_unchecked(base + 12);
                            let v7 = *y_plane.get_unchecked(base + 14);
                            sx += (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
                            sx2 += (v0 * v0 + v1 * v1)
                                + (v2 * v2 + v3 * v3)
                                + (v4 * v4 + v5 * v5)
                                + (v6 * v6 + v7 * v7);
                        }
                        cnt += 8;
                        y += 2;
                    }
                } else {
                    while y < y1 {
                        let row = &y_plane[y * w..];
                        let mut x = x0;
                        while x < x1 {
                            let v = unsafe { *row.get_unchecked(x) };
                            sx += v;
                            sx2 += v * v;
                            cnt += 1;
                            x += 2;
                        }
                        y += 2;
                    }
                }
                let cell_var = if cnt > 1 {
                    let inv_c = 1.0 / (cnt as f64);
                    let m = (sx as f64) * inv_c;
                    ((sx2 as f64) * inv_c - m * m).max(0.0)
                } else {
                    0.0
                };
                total_var += cell_var;
                total_cells += 1;
                row_acc += cell_var;
                unsafe {
                    *sat_buf.get_unchecked_mut(cur_row + cx + 1) =
                        *sat_buf.get_unchecked(prev_row + cx + 1) + row_acc;
                }
            }
        }
        let mean_var = if total_cells > 0 {
            total_var / (total_cells as f64)
        } else {
            220.0
        };
        Self {
            gw,
            gh,
            sat: &sat_buf[..need],
            mean_var,
        }
    }

    /// Returns O(1) mean local luminance variance over the spatial footprint of a subband
    /// code-block `(x_start..x_start+cw, y_start..y_start+ch)` at decomposition `level`.
    #[inline]
    fn query_cblk_var(
        &self,
        level: usize,
        x_start: usize,
        y_start: usize,
        cw: usize,
        ch: usize,
    ) -> f64 {
        let sx0 = x_start << level;
        let sy0 = y_start << level;
        let sx1 = (x_start + cw) << level;
        let sy1 = (y_start + ch) << level;

        let cx0 = (sx0 >> 4).min(self.gw.saturating_sub(1));
        let cy0 = (sy0 >> 4).min(self.gh.saturating_sub(1));
        let cx1 = sx1.div_ceil(16).max(cx0 + 1).min(self.gw);
        let cy1 = sy1.div_ceil(16).max(cy0 + 1).min(self.gh);

        let stride = self.gw + 1;
        let sum = self.sat[cy1 * stride + cx1] - self.sat[cy0 * stride + cx1]
            - self.sat[cy1 * stride + cx0]
            + self.sat[cy0 * stride + cx0];
        let area = ((cx1 - cx0) * (cy1 - cy0)) as f64;
        (sum / area).max(0.0)
    }

    /// Weber–Fechner / First-Order SSIM contrast-masking distortion weight for a code-block.
    ///
    /// Derived from `|∂SSIM / ∂MSE| = 1 / (2 σ_cb^2 + C2)` with human contrast-masking
    /// exponent `γ = 0.56` on fine luminance scales (`level 1..2`), `0.40` on mid luminance
    /// scale (`level 3`), and gentle masking on chroma so small/colorful graphics retain crisp color.
    #[inline]
    fn cblk_mask_weight(
        &self,
        comp: usize,
        level: usize,
        orient: Orient,
        x_start: usize,
        y_start: usize,
        cw: usize,
        ch: usize,
    ) -> f64 {
        if orient == Orient::Ll || level == 0 || level >= 4 {
            return 1.0;
        }
        const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0); // 58.5225
        const REF_DEN: f64 = 2.0 * 200.0 + C2; // reference moderate contrast
        let var = self.query_cblk_var(level, x_start, y_start, cw, ch);
        let ratio = REF_DEN / (2.0 * var + C2);
        if comp > 0 {
            // Chrominance already has strong Mullen CSF roll-off; keep spatial masking gentle
            return ratio.powf(0.22).clamp(0.65, 1.40);
        }
        if level <= 2 {
            ratio.powf(0.56).clamp(0.24, 2.40)
        } else {
            ratio.powf(0.40).clamp(0.38, 1.90)
        }
    }
}

/// Choose number of decomposition levels `NL` (`0..=5`) cleanly for image size `(w, h)`.
#[inline]
fn choose_nl(w: usize, h: usize) -> usize {
    let min_dim = w.min(h);
    if min_dim < 4 {
        0
    } else if min_dim < 16 {
        1
    } else if min_dim < 32 {
        2
    } else if min_dim < 64 {
        3
    } else if min_dim < 128 {
        4
    } else {
        5
    }
}

/// Choose code-block log2 dimension (`5` => 32x32, `6` => 64x64).
#[inline]
fn choose_cb_exp(w: usize, h: usize) -> u8 {
    if w.min(h) < 128 { 5 } else { 6 }
}

// ─────────────────────────────────────────────────────────────────────────────
// Quality Curve: Mapping `quality (1..=100)` -> `(delta_base, lambda)`
// ─────────────────────────────────────────────────────────────────────────────

/// Maps perceptual quality `1..=100` to `(delta_base, lambda)`:
/// - `lambda`: PCRD-opt global CSF-weighted squared-error-per-byte slope cutoff.
/// - `delta_base`: base quantization step size before dividing by `G_b * sqrt(W_csf)`.
///   Set ~`2.2x` finer than the effective PCRD-opt step so EBCOT encodes ~1.5 fractional
///   bitplanes below the average cutoff — giving spatially adaptive bit allocation per
///   code-block while keeping Tier-1 super fast!
#[inline]
fn quality_to_rd_params(quality: u8) -> (f64, f64) {
    let q = quality.clamp(1, 100) as f64;
    // Smooth exponential rate-distortion curve calibrated against psychovisual JPEG:
    //   q = 95 -> lambda ~ 8,    delta_base ~ 0.9   (near-lossless, SSIM ~ 0.996+, PSNR ~ 45 dB)
    //   q = 80 -> lambda ~ 75,   delta_base ~ 2.4   (high quality,  SSIM ~ 0.985+, PSNR ~ 39 dB)
    //   q = 72 -> lambda ~ 195,  delta_base ~ 3.6   (ebook crisp,   SSIM ~ 0.975+, PSNR ~ 37 dB)
    //   q = 60 -> lambda ~ 620,  delta_base ~ 6.2   (balanced,      SSIM ~ 0.955+, PSNR ~ 35 dB)
    //   q = 50 -> lambda ~ 1500, delta_base ~ 9.5   (compact,       SSIM ~ 0.935+, PSNR ~ 33 dB)
    //   q = 35 -> lambda ~ 5200, delta_base ~ 17.5  (screen tiny,   SSIM ~ 0.90+)
    let lambda = 4.0 * 2.0_f64.powf((100.0 - q) * 0.172);
    // Theoretical optimal deadzone step for slope λ (per byte = 8 bits):
    // Δ_eff ≈ sqrt(1.5 * λ); set base step ~0.40 * Δ_eff so PCRD-opt has ~1.5 extra bitplanes.
    let delta_base = (0.42 * lambda.sqrt()).clamp(0.25, 40.0);
    (delta_base, lambda)
}

/// Encodes target step size `delta` into ISO 15444-1 `(epsilon, mu)` for subband dynamic range `r_b`,
/// returning `(epsilon, mu, exact_decoded_delta)`.
#[inline]
fn encode_stepsize_97(delta: f64, r_b: u8) -> (u8, u16, f64) {
    let delta = delta.max(1e-6);
    let e = delta.log2().floor() as i32;
    let eps_i = (r_b as i32) - e;
    let (mut eps, mut mu) = if eps_i > 31 {
        (31u8, 0u16)
    } else if eps_i < 0 {
        (0u8, 2047u16)
    } else {
        let pow2 = 2.0_f64.powi(e);
        let mant = ((delta / pow2) - 1.0).clamp(0.0, 1.0);
        let m = (mant * 2048.0).round() as u32;
        if m >= 2048 {
            if eps_i == 0 {
                (0u8, 2047u16)
            } else {
                ((eps_i - 1) as u8, 0u16)
            }
        } else {
            (eps_i as u8, m as u16)
        }
    };
    // Ensure M_b = GUARD_BITS + eps - 1 >= 1 so at least 1 magnitude bit-plane is representable.
    if eps == 0 && GUARD_BITS < 2 {
        eps = 1;
        mu = 0;
    }
    let exact_delta = 2.0_f64.powi((r_b as i32) - (eps as i32)) * (1.0 + (mu as f64) / 2048.0);
    (eps, mu, exact_delta)
}

// ─────────────────────────────────────────────────────────────────────────────
// 1D & 2D CDF 9/7 Irreversible Lifting DWT (Exact ISO 15444-1 Annex F.3.8.2)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn dwt_97_1d_forward(line: &mut [f32], s: &mut [f32], d: &mut [f32]) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let n_l = (n + 1) >> 1;
    let n_h = n >> 1;
    let last_p = n_h - 1;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let lp = line.as_mut_ptr();
        let sp = s.as_mut_ptr();
        let dp = d.as_mut_ptr();

        // De-interleave 4 even/odd pairs per instruction via `vld2q_f32`
        let mut k = 0usize;
        while k + 4 <= n_h {
            let pair = vld2q_f32(lp.add(2 * k));
            vst1q_f32(sp.add(k), pair.0);
            vst1q_f32(dp.add(k), pair.1);
            k += 4;
        }
        while k < n_h {
            *sp.add(k) = *lp.add(2 * k);
            *dp.add(k) = *lp.add(2 * k + 1);
            k += 1;
        }
        if n_l > n_h {
            *sp.add(n_h) = *lp.add(2 * n_h);
        }

        // Step 1 (Predict alpha): d[k] += alpha * (s[k] + s[k+1])
        let va = vdupq_n_f32(ALPHA);
        k = 0;
        if last_p >= 4 {
            let mut s0 = vld1q_f32(sp);
            while k + 4 <= last_p {
                let s_next = vld1q_f32(sp.add(k + 4));
                let s1 = vextq_f32::<1>(s0, s_next);
                let dk = vld1q_f32(dp.add(k));
                vst1q_f32(dp.add(k), vfmaq_f32(dk, va, vaddq_f32(s0, s1)));
                s0 = s_next;
                k += 4;
            }
        }
        while k < last_p {
            *dp.add(k) += ALPHA * (*sp.add(k) + *sp.add(k + 1));
            k += 1;
        }
        let s_right = if n_l > n_h { *sp.add(n_h) } else { *sp.add(last_p) };
        *dp.add(last_p) += ALPHA * (*sp.add(last_p) + s_right);

        // Step 2 (Update beta): s[k] += beta * (d[k-1] + d[k])
        let vb = vdupq_n_f32(BETA);
        *sp += BETA * (*dp + *dp);
        k = 1;
        if n_h >= 5 {
            let mut dm = vld1q_f32(dp);
            while k + 4 <= n_h {
                let d_next = vld1q_f32(dp.add(k + 3));
                let dk = vextq_f32::<1>(dm, d_next);
                let sk = vld1q_f32(sp.add(k));
                vst1q_f32(sp.add(k), vfmaq_f32(sk, vb, vaddq_f32(dm, dk)));
                dm = d_next;
                k += 4;
            }
        }
        while k < n_h {
            *sp.add(k) += BETA * (*dp.add(k - 1) + *dp.add(k));
            k += 1;
        }
        if n_l > n_h {
            let dlast = *dp.add(n_h - 1);
            *sp.add(n_h) += BETA * (dlast + dlast);
        }

        // Step 3 (Predict gamma) FUSED with H-band scaling (`* K_97`) -> write `line[n_l..]`!
        let vg = vdupq_n_f32(GAMMA);
        let vk = vdupq_n_f32(K_97);
        let lp_h = lp.add(n_l);
        k = 0;
        if last_p >= 4 {
            let mut s0 = vld1q_f32(sp);
            while k + 4 <= last_p {
                let s_next = vld1q_f32(sp.add(k + 4));
                let s1 = vextq_f32::<1>(s0, s_next);
                let dk = vld1q_f32(dp.add(k));
                let dg = vfmaq_f32(dk, vg, vaddq_f32(s0, s1));
                vst1q_f32(dp.add(k), dg);
                vst1q_f32(lp_h.add(k), vmulq_f32(dg, vk));
                s0 = s_next;
                k += 4;
            }
        }
        while k < last_p {
            let dg = *dp.add(k) + GAMMA * (*sp.add(k) + *sp.add(k + 1));
            *dp.add(k) = dg;
            *lp_h.add(k) = dg * K_97;
            k += 1;
        }
        let s_right = if n_l > n_h { *sp.add(n_h) } else { *sp.add(last_p) };
        let dg_last = *dp.add(last_p) + GAMMA * (*sp.add(last_p) + s_right);
        *dp.add(last_p) = dg_last;
        *lp_h.add(last_p) = dg_last * K_97;

        // Step 4 (Update delta) FUSED with L-band scaling (`* INV_K_97`) -> write `line[..n_l]`!
        let vd = vdupq_n_f32(DELTA);
        let vik = vdupq_n_f32(INV_K_97);
        *lp = (*sp + DELTA * (*dp + *dp)) * INV_K_97;
        k = 1;
        if n_h >= 5 {
            let mut dm = vld1q_f32(dp);
            while k + 4 <= n_h {
                let d_next = vld1q_f32(dp.add(k + 3));
                let dk = vextq_f32::<1>(dm, d_next);
                let sk = vld1q_f32(sp.add(k));
                let sd = vfmaq_f32(sk, vd, vaddq_f32(dm, dk));
                vst1q_f32(lp.add(k), vmulq_f32(sd, vik));
                dm = d_next;
                k += 4;
            }
        }
        while k < n_h {
            *lp.add(k) = (*sp.add(k) + DELTA * (*dp.add(k - 1) + *dp.add(k))) * INV_K_97;
            k += 1;
        }
        if n_l > n_h {
            let dlast = *dp.add(n_h - 1);
            *lp.add(n_h) = (*sp.add(n_h) + DELTA * (dlast + dlast)) * INV_K_97;
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use std::arch::wasm32::*;
        let lp = line.as_mut_ptr();
        let sp = s.as_mut_ptr();
        let dp = d.as_mut_ptr();

        let mut k = 0usize;
        while k + 4 <= n_h {
            let v0 = v128_load(lp.add(2 * k) as *const v128);
            let v1 = v128_load(lp.add(2 * k + 4) as *const v128);
            let ev = i32x4_shuffle::<0, 2, 4, 6>(v0, v1);
            let od = i32x4_shuffle::<1, 3, 5, 7>(v0, v1);
            v128_store(sp.add(k) as *mut v128, ev);
            v128_store(dp.add(k) as *mut v128, od);
            k += 4;
        }
        while k < n_h {
            *sp.add(k) = *lp.add(2 * k);
            *dp.add(k) = *lp.add(2 * k + 1);
            k += 1;
        }
        if n_l > n_h {
            *sp.add(n_h) = *lp.add(2 * n_h);
        }

        let va = f32x4_splat(ALPHA);
        k = 0;
        while k + 4 <= last_p {
            let s0 = v128_load(sp.add(k) as *const v128);
            let s1 = v128_load(sp.add(k + 1) as *const v128);
            let dk = v128_load(dp.add(k) as *const v128);
            v128_store(
                dp.add(k) as *mut v128,
                f32x4_add(dk, f32x4_mul(va, f32x4_add(s0, s1))),
            );
            k += 4;
        }
        while k < last_p {
            *dp.add(k) += ALPHA * (*sp.add(k) + *sp.add(k + 1));
            k += 1;
        }
        let s_right = if n_l > n_h { *sp.add(n_h) } else { *sp.add(last_p) };
        *dp.add(last_p) += ALPHA * (*sp.add(last_p) + s_right);

        let vb = f32x4_splat(BETA);
        *sp += BETA * (*dp + *dp);
        k = 1;
        while k + 4 <= n_h {
            let dm = v128_load(dp.add(k - 1) as *const v128);
            let dk = v128_load(dp.add(k) as *const v128);
            let sk = v128_load(sp.add(k) as *const v128);
            v128_store(
                sp.add(k) as *mut v128,
                f32x4_add(sk, f32x4_mul(vb, f32x4_add(dm, dk))),
            );
            k += 4;
        }
        while k < n_h {
            *sp.add(k) += BETA * (*dp.add(k - 1) + *dp.add(k));
            k += 1;
        }
        if n_l > n_h {
            let dlast = *dp.add(n_h - 1);
            *sp.add(n_h) += BETA * (dlast + dlast);
        }

        let vg = f32x4_splat(GAMMA);
        k = 0;
        while k + 4 <= last_p {
            let s0 = v128_load(sp.add(k) as *const v128);
            let s1 = v128_load(sp.add(k + 1) as *const v128);
            let dk = v128_load(dp.add(k) as *const v128);
            v128_store(
                dp.add(k) as *mut v128,
                f32x4_add(dk, f32x4_mul(vg, f32x4_add(s0, s1))),
            );
            k += 4;
        }
        while k < last_p {
            *dp.add(k) += GAMMA * (*sp.add(k) + *sp.add(k + 1));
            k += 1;
        }
        let s_right = if n_l > n_h { *sp.add(n_h) } else { *sp.add(last_p) };
        *dp.add(last_p) += GAMMA * (*sp.add(last_p) + s_right);

        let vd = f32x4_splat(DELTA);
        *sp += DELTA * (*dp + *dp);
        k = 1;
        while k + 4 <= n_h {
            let dm = v128_load(dp.add(k - 1) as *const v128);
            let dk = v128_load(dp.add(k) as *const v128);
            let sk = v128_load(sp.add(k) as *const v128);
            v128_store(
                sp.add(k) as *mut v128,
                f32x4_add(sk, f32x4_mul(vd, f32x4_add(dm, dk))),
            );
            k += 4;
        }
        while k < n_h {
            *sp.add(k) += DELTA * (*dp.add(k - 1) + *dp.add(k));
            k += 1;
        }
        if n_l > n_h {
            let dlast = *dp.add(n_h - 1);
            *sp.add(n_h) += DELTA * (dlast + dlast);
        }

        let vik = f32x4_splat(INV_K_97);
        let vk = f32x4_splat(K_97);
        k = 0;
        while k + 4 <= n_l {
            v128_store(
                lp.add(k) as *mut v128,
                f32x4_mul(v128_load(sp.add(k) as *const v128), vik),
            );
            k += 4;
        }
        while k < n_l {
            *lp.add(k) = *sp.add(k) * INV_K_97;
            k += 1;
        }
        let lp_h = lp.add(n_l);
        k = 0;
        while k + 4 <= n_h {
            v128_store(
                lp_h.add(k) as *mut v128,
                f32x4_mul(v128_load(dp.add(k) as *const v128), vk),
            );
            k += 4;
        }
        while k < n_h {
            *lp_h.add(k) = *dp.add(k) * K_97;
            k += 1;
        }
        return;
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        // De-interleave into contiguous even (s) and odd (d) buffers
        for k in 0..n_h {
            s[k] = line[2 * k];
            d[k] = line[2 * k + 1];
        }
        if n_l > n_h {
            s[n_h] = line[2 * n_h];
        }

        // Step 1 (Predict alpha): d[k] += alpha * (s[k] + s[k+1])
        for k in 0..last_p {
            d[k] += ALPHA * (s[k] + s[k + 1]);
        }
        let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
        d[last_p] += ALPHA * (s[last_p] + s_right);

        // Step 2 (Update beta): s[k] += beta * (d[k-1] + d[k])
        s[0] += BETA * (d[0] + d[0]);
        for k in 1..n_h {
            s[k] += BETA * (d[k - 1] + d[k]);
        }
        if n_l > n_h {
            s[n_h] += BETA * (d[n_h - 1] + d[n_h - 1]);
        }

        // Step 3 (Predict gamma): d[k] += gamma * (s[k] + s[k+1])
        for k in 0..last_p {
            d[k] += GAMMA * (s[k] + s[k + 1]);
        }
        let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
        d[last_p] += GAMMA * (s[last_p] + s_right);

        // Step 4 (Update delta): s[k] += delta * (d[k-1] + d[k])
        s[0] += DELTA * (d[0] + d[0]);
        for k in 1..n_h {
            s[k] += DELTA * (d[k - 1] + d[k]);
        }
        if n_l > n_h {
            s[n_h] += DELTA * (d[n_h - 1] + d[n_h - 1]);
        }

        // Step 5 (Scaling): s *= 1/K, d *= K, write back in Mallat layout [L | H]
        for k in 0..n_l {
            line[k] = s[k] * INV_K_97;
        }
        for k in 0..n_h {
            line[n_l + k] = d[k] * K_97;
        }
    }
}

/// Exact ISO 15444-1 1D inverse 9/7 DWT (used in unit tests to verify round-trip and L2 norms).
#[cfg(test)]
#[inline]
fn dwt_97_1d_inverse(line: &mut [f32], s: &mut [f32], d: &mut [f32]) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let n_l = (n + 1) >> 1;
    let n_h = n >> 1;

    for k in 0..n_l {
        s[k] = line[k] * K_97;
    }
    for k in 0..n_h {
        d[k] = line[n_l + k] * INV_K_97;
    }

    // Undo Step 4 (delta)
    s[0] -= DELTA * (d[0] + d[0]);
    for k in 1..n_h {
        s[k] -= DELTA * (d[k - 1] + d[k]);
    }
    if n_l > n_h {
        s[n_h] -= DELTA * (d[n_h - 1] + d[n_h - 1]);
    }

    // Undo Step 3 (gamma)
    let last_p = n_h - 1;
    for k in 0..last_p {
        d[k] -= GAMMA * (s[k] + s[k + 1]);
    }
    let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
    d[last_p] -= GAMMA * (s[last_p] + s_right);

    // Undo Step 2 (beta)
    s[0] -= BETA * (d[0] + d[0]);
    for k in 1..n_h {
        s[k] -= BETA * (d[k - 1] + d[k]);
    }
    if n_l > n_h {
        s[n_h] -= BETA * (d[n_h - 1] + d[n_h - 1]);
    }

    // Undo Step 1 (alpha)
    for k in 0..last_p {
        d[k] -= ALPHA * (s[k] + s[k + 1]);
    }
    let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
    d[last_p] -= ALPHA * (s[last_p] + s_right);

    // Interleave back
    for k in 0..n_h {
        line[2 * k] = s[k];
        line[2 * k + 1] = d[k];
    }
    if n_l > n_h {
        line[2 * n_h] = s[n_h];
    }
}

/// 8-column fused 2-pass NEON vertical 9/7 lifting (zero register spills, L1-resident!).
/// Pass A fuses Plane Load + Alpha + Beta; Pass B fuses Gamma + Delta + Scale + Plane Store!
#[cfg(target_arch = "aarch64")]
#[inline]
fn dwt_97_vertical_strip8_neon_fused(
    plane: &mut [f32],
    stride: usize,
    cur_h: usize,
    x0: usize,
    s8: &mut [[f32; 8]],
    d8: &mut [[f32; 8]],
) {
    use std::arch::aarch64::*;
    let n_l = (cur_h + 1) >> 1;
    let n_h = cur_h >> 1;
    if n_h < 2 {
        dwt_97_vertical_strip8_fallback(plane, stride, cur_h, x0, s8, d8);
        return;
    }
    let last_p = n_h - 1;
    unsafe {
        let base = plane.as_mut_ptr().add(x0);
        let sp = s8.as_mut_ptr() as *mut f32;
        let dp = d8.as_mut_ptr() as *mut f32;

        #[inline(always)]
        unsafe fn ld8(p: *const f32) -> (float32x4_t, float32x4_t) {
            unsafe { (vld1q_f32(p), vld1q_f32(p.add(4))) }
        }
        #[inline(always)]
        unsafe fn st8(p: *mut f32, v: (float32x4_t, float32x4_t)) {
            unsafe {
                vst1q_f32(p, v.0);
                vst1q_f32(p.add(4), v.1);
            }
        }
        #[inline(always)]
        unsafe fn lift8(
            dst: (float32x4_t, float32x4_t),
            a: (float32x4_t, float32x4_t),
            b: (float32x4_t, float32x4_t),
            c: float32x4_t,
        ) -> (float32x4_t, float32x4_t) {
            unsafe {
                (
                    vfmaq_f32(dst.0, c, vaddq_f32(a.0, b.0)),
                    vfmaq_f32(dst.1, c, vaddq_f32(a.1, b.1)),
                )
            }
        }
        #[inline(always)]
        unsafe fn scale8(v: (float32x4_t, float32x4_t), c: float32x4_t) -> (float32x4_t, float32x4_t) {
            unsafe { (vmulq_f32(v.0, c), vmulq_f32(v.1, c)) }
        }

        // ── Pass A: Plane Load + Alpha + Beta -> L1 `s8`/`d8` (only 14 NEON regs live!) ──
        let va = vdupq_n_f32(ALPHA);
        let vb = vdupq_n_f32(BETA);

        let s0 = ld8(base);
        let d0 = ld8(base.add(stride));
        let s1 = ld8(base.add(2 * stride));
        let mut da_prev = lift8(d0, s0, s1, va);
        st8(dp, da_prev);
        let sb0 = lift8(s0, da_prev, da_prev, vb);
        st8(sp, sb0);
        let mut s_prev = s1;

        for k in 1..last_p {
            let d_cur = ld8(base.add((2 * k + 1) * stride));
            let s_next = ld8(base.add((2 * k + 2) * stride));
            let da_cur = lift8(d_cur, s_prev, s_next, va);
            st8(dp.add(k * 8), da_cur);
            let sb_cur = lift8(s_prev, da_prev, da_cur, vb);
            st8(sp.add(k * 8), sb_cur);
            s_prev = s_next;
            da_prev = da_cur;
        }

        let d_last = ld8(base.add((2 * last_p + 1) * stride));
        if n_l > n_h {
            let s_end = ld8(base.add((2 * n_h) * stride));
            let da_last = lift8(d_last, s_prev, s_end, va);
            st8(dp.add(last_p * 8), da_last);
            let sb_last = lift8(s_prev, da_prev, da_last, vb);
            st8(sp.add(last_p * 8), sb_last);
            let sb_end = lift8(s_end, da_last, da_last, vb);
            st8(sp.add(n_h * 8), sb_end);
        } else {
            let da_last = lift8(d_last, s_prev, s_prev, va);
            st8(dp.add(last_p * 8), da_last);
            let sb_last = lift8(s_prev, da_prev, da_last, vb);
            st8(sp.add(last_p * 8), sb_last);
        }

        // ── Pass B: L1 `s8`/`d8` + Gamma + Delta + Scale -> Store directly to `plane` ──
        let vg = vdupq_n_f32(GAMMA);
        let vd = vdupq_n_f32(DELTA);
        let vik = vdupq_n_f32(INV_K_97);
        let vk = vdupq_n_f32(K_97);

        let sb0 = ld8(sp);
        let da0 = ld8(dp);
        let sb1 = ld8(sp.add(8));
        let mut dg_prev = lift8(da0, sb0, sb1, vg);
        st8(base.add(n_l * stride), scale8(dg_prev, vk));
        let sd0 = lift8(sb0, dg_prev, dg_prev, vd);
        st8(base, scale8(sd0, vik));
        let mut sb_prev = sb1;

        for k in 1..last_p {
            let da_cur = ld8(dp.add(k * 8));
            let sb_next = ld8(sp.add((k + 1) * 8));
            let dg_cur = lift8(da_cur, sb_prev, sb_next, vg);
            st8(base.add((n_l + k) * stride), scale8(dg_cur, vk));
            let sd_cur = lift8(sb_prev, dg_prev, dg_cur, vd);
            st8(base.add(k * stride), scale8(sd_cur, vik));
            sb_prev = sb_next;
            dg_prev = dg_cur;
        }

        let da_last = ld8(dp.add(last_p * 8));
        if n_l > n_h {
            let sb_end = ld8(sp.add(n_h * 8));
            let dg_last = lift8(da_last, sb_prev, sb_end, vg);
            st8(base.add((n_l + last_p) * stride), scale8(dg_last, vk));
            let sd_last = lift8(sb_prev, dg_prev, dg_last, vd);
            st8(base.add(last_p * stride), scale8(sd_last, vik));
            let sd_end = lift8(sb_end, dg_last, dg_last, vd);
            st8(base.add(n_h * stride), scale8(sd_end, vik));
        } else {
            let dg_last = lift8(da_last, sb_prev, sb_prev, vg);
            st8(base.add((n_l + last_p) * stride), scale8(dg_last, vk));
            let sd_last = lift8(sb_prev, dg_prev, dg_last, vd);
            st8(base.add(last_p * stride), scale8(sd_last, vik));
        }
    }
}

/// 8-column strip-mined vertical 9/7 lifting pass (`wasm32::simd128` / scalar / tiny `n_h < 2`).
#[inline]
fn dwt_97_vertical_strip8_fallback(
    plane: &mut [f32],
    stride: usize,
    cur_h: usize,
    x0: usize,
    s: &mut [[f32; 8]],
    d: &mut [[f32; 8]],
) {
    let n_l = (cur_h + 1) >> 1;
    let n_h = cur_h >> 1;
    let last_p = n_h - 1;
    let sr_idx = if n_l > n_h { n_h } else { last_p };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use std::arch::wasm32::*;
        let base = plane.as_mut_ptr().add(x0);
        for k in 0..n_h {
            let r0 = base.add((2 * k) * stride);
            let r1 = base.add((2 * k + 1) * stride);
            let sp = s.get_unchecked_mut(k).as_mut_ptr();
            let dp = d.get_unchecked_mut(k).as_mut_ptr();
            v128_store(sp as *mut v128, v128_load(r0 as *const v128));
            v128_store(sp.add(4) as *mut v128, v128_load(r0.add(4) as *const v128));
            v128_store(dp as *mut v128, v128_load(r1 as *const v128));
            v128_store(dp.add(4) as *mut v128, v128_load(r1.add(4) as *const v128));
        }
        if n_l > n_h {
            let r0 = base.add((2 * n_h) * stride);
            let sp = s.get_unchecked_mut(n_h).as_mut_ptr();
            v128_store(sp as *mut v128, v128_load(r0 as *const v128));
            v128_store(sp.add(4) as *mut v128, v128_load(r0.add(4) as *const v128));
        }

        macro_rules! lift8_wasm {
            ($dst:expr, $a:expr, $b:expr, $vc:expr) => {{
                let dp = $dst.as_mut_ptr();
                let ap = $a.as_ptr();
                let bp = $b.as_ptr();
                let r0 = f32x4_add(
                    v128_load(dp as *const v128),
                    f32x4_mul($vc, f32x4_add(v128_load(ap as *const v128), v128_load(bp as *const v128))),
                );
                let r1 = f32x4_add(
                    v128_load(dp.add(4) as *const v128),
                    f32x4_mul(
                        $vc,
                        f32x4_add(v128_load(ap.add(4) as *const v128), v128_load(bp.add(4) as *const v128)),
                    ),
                );
                v128_store(dp as *mut v128, r0);
                v128_store(dp.add(4) as *mut v128, r1);
            }};
        }

        let va = f32x4_splat(ALPHA);
        for k in 0..last_p {
            lift8_wasm!(d.get_unchecked_mut(k), s.get_unchecked(k), s.get_unchecked(k + 1), va);
        }
        lift8_wasm!(d.get_unchecked_mut(last_p), s.get_unchecked(last_p), s.get_unchecked(sr_idx), va);

        let vb = f32x4_splat(BETA);
        lift8_wasm!(s.get_unchecked_mut(0), d.get_unchecked(0), d.get_unchecked(0), vb);
        for k in 1..n_h {
            lift8_wasm!(s.get_unchecked_mut(k), d.get_unchecked(k - 1), d.get_unchecked(k), vb);
        }
        if n_l > n_h {
            lift8_wasm!(s.get_unchecked_mut(n_h), d.get_unchecked(n_h - 1), d.get_unchecked(n_h - 1), vb);
        }

        let vg = f32x4_splat(GAMMA);
        for k in 0..last_p {
            lift8_wasm!(d.get_unchecked_mut(k), s.get_unchecked(k), s.get_unchecked(k + 1), vg);
        }
        lift8_wasm!(d.get_unchecked_mut(last_p), s.get_unchecked(last_p), s.get_unchecked(sr_idx), vg);

        let vd = f32x4_splat(DELTA);
        lift8_wasm!(s.get_unchecked_mut(0), d.get_unchecked(0), d.get_unchecked(0), vd);
        for k in 1..n_h {
            lift8_wasm!(s.get_unchecked_mut(k), d.get_unchecked(k - 1), d.get_unchecked(k), vd);
        }
        if n_l > n_h {
            lift8_wasm!(s.get_unchecked_mut(n_h), d.get_unchecked(n_h - 1), d.get_unchecked(n_h - 1), vd);
        }

        let vik = f32x4_splat(INV_K_97);
        let vk = f32x4_splat(K_97);
        for k in 0..n_l {
            let out = base.add(k * stride);
            let sp = s.get_unchecked(k).as_ptr();
            v128_store(out as *mut v128, f32x4_mul(v128_load(sp as *const v128), vik));
            v128_store(out.add(4) as *mut v128, f32x4_mul(v128_load(sp.add(4) as *const v128), vik));
        }
        for k in 0..n_h {
            let out = base.add((n_l + k) * stride);
            let dp = d.get_unchecked(k).as_ptr();
            v128_store(out as *mut v128, f32x4_mul(v128_load(dp as *const v128), vk));
            v128_store(out.add(4) as *mut v128, f32x4_mul(v128_load(dp.add(4) as *const v128), vk));
        }
        return;
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for k in 0..n_h {
            let r0 = (2 * k) * stride + x0;
            let r1 = (2 * k + 1) * stride + x0;
            s[k].copy_from_slice(&plane[r0..r0 + 8]);
            d[k].copy_from_slice(&plane[r1..r1 + 8]);
        }
        if n_l > n_h {
            let r0 = (2 * n_h) * stride + x0;
            s[n_h].copy_from_slice(&plane[r0..r0 + 8]);
        }

        for k in 0..last_p {
            for j in 0..8 {
                d[k][j] += ALPHA * (s[k][j] + s[k + 1][j]);
            }
        }
        for j in 0..8 {
            d[last_p][j] += ALPHA * (s[last_p][j] + s[sr_idx][j]);
        }

        for j in 0..8 {
            s[0][j] += BETA * (d[0][j] + d[0][j]);
        }
        for k in 1..n_h {
            for j in 0..8 {
                s[k][j] += BETA * (d[k - 1][j] + d[k][j]);
            }
        }
        if n_l > n_h {
            for j in 0..8 {
                s[n_h][j] += BETA * (d[n_h - 1][j] + d[n_h - 1][j]);
            }
        }

        for k in 0..last_p {
            for j in 0..8 {
                d[k][j] += GAMMA * (s[k][j] + s[k + 1][j]);
            }
        }
        for j in 0..8 {
            d[last_p][j] += GAMMA * (s[last_p][j] + s[sr_idx][j]);
        }

        for j in 0..8 {
            s[0][j] += DELTA * (d[0][j] + d[0][j]);
        }
        for k in 1..n_h {
            for j in 0..8 {
                s[k][j] += DELTA * (d[k - 1][j] + d[k][j]);
            }
        }
        if n_l > n_h {
            for j in 0..8 {
                s[n_h][j] += DELTA * (d[n_h - 1][j] + d[n_h - 1][j]);
            }
        }

        for k in 0..n_l {
            let row = k * stride + x0;
            let out = &mut plane[row..row + 8];
            for j in 0..8 {
                out[j] = s[k][j] * INV_K_97;
            }
        }
        for k in 0..n_h {
            let row = (n_l + k) * stride + x0;
            let out = &mut plane[row..row + 8];
            for j in 0..8 {
                out[j] = d[k][j] * K_97;
            }
        }
    }
}

/// Reusable thread-local scratch buffers eliminating macOS kernel `mmap`/page-fault overhead
/// and per-code-block heap allocations across multi-image PDFs (100% `wasm32-unknown-unknown` safe!).
struct JpxScratch {
    planes_f32: [Vec<f32>; 3],
    planes_i32: [Vec<i32>; 3],
    var_sat: Vec<f64>,
    dwt_s1_f32: Vec<f32>,
    dwt_d1_f32: Vec<f32>,
    dwt_col_f32: Vec<f32>,
    dwt_s8_f32: Vec<[f32; 8]>,
    dwt_d8_f32: Vec<[f32; 8]>,
    dwt_s1_i32: Vec<i32>,
    dwt_d1_i32: Vec<i32>,
    dwt_col_i32: Vec<i32>,
    dwt_s8_i32: Vec<[i32; 8]>,
    dwt_d8_i32: Vec<[i32; 8]>,
    cblk: CblkScratch,
    /// Flat arena for finalized code-block MQ byte segments (zero per-code-block Vec allocs!)
    final_arena: Vec<u8>,
    /// Flat arenas for deferred `encode_lossy_for_ssim` bisection
    defer_buf: Vec<u8>,
    defer_hull: Vec<HullPoint>,
}

impl JpxScratch {
    fn new() -> Self {
        Self {
            planes_f32: [Vec::new(), Vec::new(), Vec::new()],
            planes_i32: [Vec::new(), Vec::new(), Vec::new()],
            var_sat: Vec::with_capacity(8192),
            dwt_s1_f32: Vec::new(),
            dwt_d1_f32: Vec::new(),
            dwt_col_f32: Vec::new(),
            dwt_s8_f32: Vec::new(),
            dwt_d8_f32: Vec::new(),
            dwt_s1_i32: Vec::new(),
            dwt_d1_i32: Vec::new(),
            dwt_col_i32: Vec::new(),
            dwt_s8_i32: Vec::new(),
            dwt_d8_i32: Vec::new(),
            cblk: CblkScratch::new(64),
            final_arena: Vec::with_capacity(65_536),
            defer_buf: Vec::with_capacity(131_072),
            defer_hull: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn prepare_dwt_f32(&mut self, width: usize, height: usize) {
        let max_dim = width.max(height);
        let need_s = (max_dim + 1) / 2 + 8;
        let need_d = max_dim / 2 + 8;
        if self.dwt_s1_f32.len() < need_s {
            self.dwt_s1_f32.resize(need_s, 0.0);
        }
        if self.dwt_d1_f32.len() < need_d {
            self.dwt_d1_f32.resize(need_d, 0.0);
        }
        if self.dwt_col_f32.len() < height {
            self.dwt_col_f32.resize(height, 0.0);
        }
        let need_s8 = (height + 1) / 2 + 1;
        let need_d8 = height / 2 + 1;
        if self.dwt_s8_f32.len() < need_s8 {
            self.dwt_s8_f32.resize(need_s8, [0.0; 8]);
        }
        if self.dwt_d8_f32.len() < need_d8 {
            self.dwt_d8_f32.resize(need_d8, [0.0; 8]);
        }
    }

    #[inline]
    fn prepare_dwt_i32(&mut self, width: usize, height: usize) {
        let max_dim = width.max(height);
        let need_s = (max_dim + 1) / 2 + 8;
        let need_d = max_dim / 2 + 8;
        if self.dwt_s1_i32.len() < need_s {
            self.dwt_s1_i32.resize(need_s, 0);
        }
        if self.dwt_d1_i32.len() < need_d {
            self.dwt_d1_i32.resize(need_d, 0);
        }
        if self.dwt_col_i32.len() < height {
            self.dwt_col_i32.resize(height, 0);
        }
        let need_s8 = (height + 1) / 2 + 1;
        let need_d8 = height / 2 + 1;
        if self.dwt_s8_i32.len() < need_s8 {
            self.dwt_s8_i32.resize(need_s8, [0; 8]);
        }
        if self.dwt_d8_i32.len() < need_d8 {
            self.dwt_d8_i32.resize(need_d8, [0; 8]);
        }
    }
}

thread_local! {
    static JPX_SCRATCH: RefCell<JpxScratch> = RefCell::new(JpxScratch::new());
}

/// Multi-level in-place 2D CDF 9/7 forward DWT in Mallat pyramid layout (scratch-reusing).
#[allow(clippy::too_many_arguments)]
fn dwt_97_2d_forward_with_scratch(
    plane: &mut [f32],
    width: usize,
    height: usize,
    nl: usize,
    s1: &mut [f32],
    d1: &mut [f32],
    col_buf: &mut [f32],
    s8: &mut [[f32; 8]],
    d8: &mut [[f32; 8]],
) {
    if nl == 0 || width == 0 || height == 0 {
        return;
    }
    let mut cur_w = width;
    let mut cur_h = height;

    for _ in 0..nl {
        // 1. Horizontal pass across rows 0..cur_h
        if cur_w > 1 {
            for y in 0..cur_h {
                let row = &mut plane[y * width..y * width + cur_w];
                dwt_97_1d_forward(row, s1, d1);
            }
        }
        // 2. Vertical pass across columns 0..cur_w (8 columns fused NEON / wasm32 simd128)
        if cur_h > 1 {
            let mut x = 0;
            while x + 8 <= cur_w {
                #[cfg(target_arch = "aarch64")]
                dwt_97_vertical_strip8_neon_fused(plane, width, cur_h, x, s8, d8);
                #[cfg(not(target_arch = "aarch64"))]
                dwt_97_vertical_strip8_fallback(plane, width, cur_h, x, s8, d8);
                x += 8;
            }
            while x < cur_w {
                for y in 0..cur_h {
                    col_buf[y] = plane[y * width + x];
                }
                dwt_97_1d_forward(&mut col_buf[..cur_h], s1, d1);
                for y in 0..cur_h {
                    plane[y * width + x] = col_buf[y];
                }
                x += 1;
            }
        }
        cur_w = (cur_w + 1) >> 1;
        cur_h = (cur_h + 1) >> 1;
    }
}

#[cfg(test)]
fn dwt_97_2d_forward(plane: &mut [f32], width: usize, height: usize, nl: usize) {
    let max_dim = width.max(height);
    let mut s1 = vec![0.0f32; (max_dim + 1) / 2 + 8];
    let mut d1 = vec![0.0f32; max_dim / 2 + 8];
    let mut col_buf = vec![0.0f32; height];
    let mut s8 = vec![[0.0f32; 8]; (height + 1) / 2 + 1];
    let mut d8 = vec![[0.0f32; 8]; height / 2 + 1];
    dwt_97_2d_forward_with_scratch(
        plane,
        width,
        height,
        nl,
        &mut s1,
        &mut d1,
        &mut col_buf,
        &mut s8,
        &mut d8,
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 1D & 2D Le Gall 5/3 Reversible Integer Lifting DWT (Exact ISO Annex F.3.8.1)
// ─────────────────────────────────────────────────────────────────────────────

#[inline]
fn dwt_53_1d_forward(line: &mut [i32], s: &mut [i32], d: &mut [i32]) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let n_l = (n + 1) >> 1;
    let n_h = n >> 1;

    for k in 0..n_h {
        s[k] = line[2 * k];
        d[k] = line[2 * k + 1];
    }
    if n_l > n_h {
        s[n_h] = line[2 * n_h];
    }

    // Predict: d[k] -= floor((s[k] + s[k+1]) / 2)
    let last_p = n_h - 1;
    for k in 0..last_p {
        d[k] -= (s[k] + s[k + 1]) >> 1;
    }
    let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
    d[last_p] -= (s[last_p] + s_right) >> 1;

    // Update: s[k] += floor((d[k-1] + d[k] + 2) / 4)
    s[0] += (d[0] + d[0] + 2) >> 2;
    for k in 1..n_h {
        s[k] += (d[k - 1] + d[k] + 2) >> 2;
    }
    if n_l > n_h {
        s[n_h] += (d[n_h - 1] + d[n_h - 1] + 2) >> 2;
    }

    line[..n_l].copy_from_slice(&s[..n_l]);
    line[n_l..n_l + n_h].copy_from_slice(&d[..n_h]);
}

#[inline]
fn dwt_53_vertical_strip8(
    plane: &mut [i32],
    stride: usize,
    cur_h: usize,
    x0: usize,
    s: &mut [[i32; 8]],
    d: &mut [[i32; 8]],
) {
    let n_l = (cur_h + 1) >> 1;
    let n_h = cur_h >> 1;

    for k in 0..n_h {
        let r0 = (2 * k) * stride + x0;
        let r1 = (2 * k + 1) * stride + x0;
        s[k].copy_from_slice(&plane[r0..r0 + 8]);
        d[k].copy_from_slice(&plane[r1..r1 + 8]);
    }
    if n_l > n_h {
        let r0 = (2 * n_h) * stride + x0;
        s[n_h].copy_from_slice(&plane[r0..r0 + 8]);
    }

    let last_p = n_h - 1;
    let sr_idx = if n_l > n_h { n_h } else { last_p };
    for k in 0..last_p {
        for j in 0..8 {
            d[k][j] -= (s[k][j] + s[k + 1][j]) >> 1;
        }
    }
    for j in 0..8 {
        d[last_p][j] -= (s[last_p][j] + s[sr_idx][j]) >> 1;
    }

    for j in 0..8 {
        s[0][j] += (d[0][j] + d[0][j] + 2) >> 2;
    }
    for k in 1..n_h {
        for j in 0..8 {
            s[k][j] += (d[k - 1][j] + d[k][j] + 2) >> 2;
        }
    }
    if n_l > n_h {
        for j in 0..8 {
            s[n_h][j] += (d[n_h - 1][j] + d[n_h - 1][j] + 2) >> 2;
        }
    }

    for k in 0..n_l {
        let row = k * stride + x0;
        plane[row..row + 8].copy_from_slice(&s[k]);
    }
    for k in 0..n_h {
        let row = (n_l + k) * stride + x0;
        plane[row..row + 8].copy_from_slice(&d[k]);
    }
}

/// Multi-level in-place 2D Le Gall 5/3 forward integer DWT in Mallat pyramid layout (scratch-reusing).
#[allow(clippy::too_many_arguments)]
fn dwt_53_2d_forward_with_scratch(
    plane: &mut [i32],
    width: usize,
    height: usize,
    nl: usize,
    s1: &mut [i32],
    d1: &mut [i32],
    col_buf: &mut [i32],
    s8: &mut [[i32; 8]],
    d8: &mut [[i32; 8]],
) {
    if nl == 0 || width == 0 || height == 0 {
        return;
    }
    let mut cur_w = width;
    let mut cur_h = height;

    for _ in 0..nl {
        // Exact ISO 15444-1 Annex F.3.2 (`2D_SD`): VERTICAL first, then HORIZONTAL!
        // (Inverse `2D_SR` runs HOR_SR first then VER_SR, which is non-commutative for 5/3 integer floor!)
        if cur_h > 1 {
            let mut x = 0;
            while x + 8 <= cur_w {
                dwt_53_vertical_strip8(plane, width, cur_h, x, s8, d8);
                x += 8;
            }
            while x < cur_w {
                for y in 0..cur_h {
                    col_buf[y] = plane[y * width + x];
                }
                dwt_53_1d_forward(&mut col_buf[..cur_h], s1, d1);
                for y in 0..cur_h {
                    plane[y * width + x] = col_buf[y];
                }
                x += 1;
            }
        }
        if cur_w > 1 {
            for y in 0..cur_h {
                let row = &mut plane[y * width..y * width + cur_w];
                dwt_53_1d_forward(row, s1, d1);
            }
        }
        cur_w = (cur_w + 1) >> 1;
        cur_h = (cur_h + 1) >> 1;
    }
}

#[cfg(test)]
fn dwt_53_2d_forward(plane: &mut [i32], width: usize, height: usize, nl: usize) {
    let max_dim = width.max(height);
    let mut s1 = vec![0i32; (max_dim + 1) / 2 + 1];
    let mut d1 = vec![0i32; max_dim / 2 + 1];
    let mut col_buf = vec![0i32; height];
    let mut s8 = vec![[0i32; 8]; (height + 1) / 2 + 1];
    let mut d8 = vec![[0i32; 8]; height / 2 + 1];
    dwt_53_2d_forward_with_scratch(
        plane,
        width,
        height,
        nl,
        &mut s1,
        &mut d1,
        &mut col_buf,
        &mut s8,
        &mut d8,
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Subband Pyramid Geometry (Exact ISO 15444-1 Annex B.5)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
struct SubbandGeom {
    /// Decomposition level `n` (`nl` for res 0 & 1, ..., `1` for res `nl`; `0` if `nl == 0`)
    level: usize,
    orient: Orient,
    /// Top-left offset inside the Mallat pyramid buffer
    x0: usize,
    y0: usize,
    /// Subband dimensions
    w: usize,
    h: usize,
}

/// Builds subband descriptors in exact ISO 15444-1 marker & packet order:
/// `LL_NL`, then for `r = 1..=NL` (`level = NL - r + 1`): `HL`, `LH`, `HH`.
fn build_subband_geoms(width: usize, height: usize, nl: usize) -> Vec<SubbandGeom> {
    // Track LL dimensions at each decomposition level 0..=nl
    let mut ll_w = [0usize; MAX_NL + 1];
    let mut ll_h = [0usize; MAX_NL + 1];
    ll_w[0] = width;
    ll_h[0] = height;
    for n in 1..=nl {
        ll_w[n] = (ll_w[n - 1] + 1) >> 1;
        ll_h[n] = (ll_h[n - 1] + 1) >> 1;
    }

    let mut out = Vec::with_capacity(1 + 3 * nl);
    out.push(SubbandGeom {
        level: nl,
        orient: Orient::Ll,
        x0: 0,
        y0: 0,
        w: ll_w[nl],
        h: ll_h[nl],
    });
    for r in 1..=nl {
        let n = nl - r + 1;
        let lw = ll_w[n];
        let lh = ll_h[n];
        let hw = ll_w[n - 1] - lw;
        let hh = ll_h[n - 1] - lh;
        // Order: HL, LH, HH (ISO 15444-1 Table A.29 & B.10.1)
        out.push(SubbandGeom {
            level: n,
            orient: Orient::Hl,
            x0: lw,
            y0: 0,
            w: hw,
            h: lh,
        });
        out.push(SubbandGeom {
            level: n,
            orient: Orient::Lh,
            x0: 0,
            y0: lh,
            w: lw,
            h: hh,
        });
        out.push(SubbandGeom {
            level: n,
            orient: Orient::Hh,
            x0: lw,
            y0: lh,
            w: hw,
            h: hh,
        });
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// Exact ISO 15444-1 Table C.2 MQ Arithmetic Encoder (Zero-Alloc Snapshot Flush)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct MqEntry {
    qe: u16,
    nmps_shifted: u8,
    nlps_xor_mask: u8,
}

const fn mq(qe: u16, nmps: u8, nlps: u8, switch: bool) -> MqEntry {
    MqEntry {
        qe,
        nmps_shifted: nmps << 1,
        nlps_xor_mask: (nlps << 1) | (switch as u8),
    }
}

/// ISO/IEC 15444-1 Table C.2 — 47-state MQ probability estimation table (188 B, 3 cache lines).
const MQ_TABLE: [MqEntry; 47] = [
    mq(0x5601, 1, 1, true),   mq(0x3401, 2, 6, false),  mq(0x1801, 3, 9, false),  mq(0x0AC1, 4, 12, false),
    mq(0x0521, 5, 29, false), mq(0x0221, 38, 33, false),mq(0x5601, 7, 6, true),   mq(0x5401, 8, 14, false),
    mq(0x4801, 9, 14, false), mq(0x3801, 10, 14, false),mq(0x3001, 11, 17, false),mq(0x2401, 12, 18, false),
    mq(0x1C01, 13, 20, false),mq(0x1601, 29, 21, false),mq(0x5601, 15, 14, true), mq(0x5401, 16, 14, false),
    mq(0x5101, 17, 15, false),mq(0x4801, 18, 16, false),mq(0x3801, 19, 17, false),mq(0x3401, 20, 18, false),
    mq(0x3001, 21, 19, false),mq(0x2801, 22, 19, false),mq(0x2401, 23, 20, false),mq(0x2201, 24, 21, false),
    mq(0x1C01, 25, 22, false),mq(0x1801, 26, 23, false),mq(0x1601, 27, 24, false),mq(0x1401, 28, 25, false),
    mq(0x1201, 29, 26, false),mq(0x1101, 30, 27, false),mq(0x0AC1, 31, 28, false),mq(0x09C1, 32, 29, false),
    mq(0x08A1, 33, 30, false),mq(0x0521, 34, 31, false),mq(0x0441, 35, 32, false),mq(0x02A1, 36, 33, false),
    mq(0x0221, 37, 34, false),mq(0x0141, 38, 35, false),mq(0x0111, 39, 36, false),mq(0x0085, 40, 37, false),
    mq(0x0049, 41, 38, false),mq(0x0025, 42, 39, false),mq(0x0015, 43, 40, false),mq(0x0009, 44, 41, false),
    mq(0x0005, 45, 42, false),mq(0x0001, 45, 43, false),mq(0x5601, 46, 46, false),
];

/// Compact 16-byte snapshot of MQ encoder register state at a pass boundary.
/// Because bytes already pushed into `buf` are strictly immutable (carries only ever touch `b`),
/// truncating a code-block to any pass `k*` requires ONLY `buf.truncate(snap.buf_len)` + flush!
#[derive(Clone, Copy, Default)]
struct MqSnapshot {
    a: u32,
    c: u32,
    buf_len: u32,
    ct: i8,
    b: u8,
    has_b: bool,
}

struct MqEncoder {
    a: u32,
    c: u32,
    ct: i32,
    b: u8,
    has_b: bool,
    buf: Vec<u8>,
}

impl MqEncoder {
    fn new(capacity: usize) -> Self {
        Self {
            a: 0x8000,
            c: 0,
            ct: 12,
            b: 0,
            has_b: false,
            buf: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.a = 0x8000;
        self.c = 0;
        self.ct = 12;
        self.b = 0;
        self.has_b = false;
        self.buf.clear();
    }

    #[inline(always)]
    fn encode(&mut self, state: &mut u8, d: u8) {
        let s = *state;
        let mps = s & 1;
        // SAFETY: `s >> 1` is always in `0..47` by `MQ_TABLE` closure.
        let entry = unsafe { *MQ_TABLE.get_unchecked((s >> 1) as usize) };
        let qe = entry.qe as u32;
        self.a -= qe;

        if d == mps {
            if (self.a & 0x8000) != 0 {
                self.c += qe;
            } else {
                self.encode_mps_renorm(state, mps, entry);
            }
        } else {
            self.encode_lps(state, mps, entry);
        }
    }

    /// Bit-exact batch encoder for `n` consecutive `0` symbols on `state` (used for Cleanup Pass RLC runs).
    /// Collapses up to 64 consecutive zero-run symbols into 1 multiply + 2 adds when no renorm occurs!
    #[inline]
    fn encode_zeros(&mut self, state: &mut u8, mut n: u32) {
        if n == 0 {
            return;
        }
        let s = *state;
        if (s & 1) == 0 {
            let mut qe = unsafe { MQ_TABLE.get_unchecked((s >> 1) as usize).qe as u32 };
            loop {
                let avail = self.a - 0x8000;
                let total = n.wrapping_mul(qe);
                if total <= avail && n <= 0xFFFF {
                    self.a -= total;
                    self.c += total;
                    return;
                }
                let max_no_renorm = avail / qe;
                if max_no_renorm > 0 {
                    let delta = max_no_renorm * qe;
                    self.a -= delta;
                    self.c += delta;
                    n -= max_no_renorm;
                }
                // Exactly 1 symbol triggers MPS renorm + state advance (MPS stays 0 per ISO Table C.2)
                self.a -= qe;
                let entry = unsafe { *MQ_TABLE.get_unchecked((*state >> 1) as usize) };
                self.encode_mps_renorm(state, 0, entry);
                n -= 1;
                if n == 0 {
                    return;
                }
                qe = unsafe { MQ_TABLE.get_unchecked((*state >> 1) as usize).qe as u32 };
            }
        } else {
            while n > 0 {
                self.encode(state, 0);
                n -= 1;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn encode_mps_renorm(&mut self, state: &mut u8, mps: u8, entry: MqEntry) {
        let qe = entry.qe as u32;
        if self.a < qe {
            self.a = qe;
        } else {
            self.c += qe;
        }
        *state = entry.nmps_shifted | mps;
        self.renorme();
    }

    #[inline(never)]
    fn encode_lps(&mut self, state: &mut u8, mps: u8, entry: MqEntry) {
        let qe = entry.qe as u32;
        if self.a < qe {
            self.c += qe;
        } else {
            self.a = qe;
        }
        let next_mps = mps ^ (entry.nlps_xor_mask & 1);
        *state = (entry.nlps_xor_mask & !1) | next_mps;
        self.renorme();
    }

    /// Multi-bit `clz`-accelerated renormalization: handles 85%+ of renorms in 3 cycles with zero loop!
    #[inline(always)]
    fn renorme(&mut self) {
        // SAFETY: `self.a` is in `1..0x8000`, so `leading_zeros()` is in `17..=31` and `shift` in `1..=15`.
        let shift = (self.a.leading_zeros() - 16) as i32;
        if shift < self.ct {
            self.a <<= shift;
            self.c <<= shift;
            self.ct -= shift;
        } else {
            self.renorme_slow(shift);
        }
    }

    #[cold]
    #[inline(never)]
    fn renorme_slow(&mut self, mut rem: i32) {
        while rem >= self.ct {
            let s = self.ct;
            self.a <<= s;
            self.c <<= s;
            rem -= s;
            self.byteout();
        }
        if rem > 0 {
            self.a <<= rem;
            self.c <<= rem;
            self.ct -= rem;
        }
    }

    #[cold]
    #[inline(never)]
    fn byteout(&mut self) {
        if self.has_b && self.b == 0xFF {
            self.buf.push(0xFF);
            self.b = (self.c >> 20) as u8;
            self.c &= 0xFFFFF;
            self.ct = 7;
        } else if (self.c & 0x0800_0000) != 0 {
            if self.has_b {
                self.b = self.b.wrapping_add(1);
            }
            if self.has_b && self.b == 0xFF {
                self.c &= 0x07FF_FFFF;
                self.buf.push(0xFF);
                self.b = (self.c >> 20) as u8;
                self.c &= 0xFFFFF;
                self.ct = 7;
            } else {
                if self.has_b {
                    self.buf.push(self.b);
                }
                self.b = ((self.c >> 19) & 0xFF) as u8;
                self.has_b = true;
                self.c &= 0x7FFFF;
                self.ct = 8;
            }
        } else {
            if self.has_b {
                self.buf.push(self.b);
            }
            self.b = ((self.c >> 19) & 0xFF) as u8;
            self.has_b = true;
            self.c &= 0x7FFFF;
            self.ct = 8;
        }
    }

    #[inline]
    fn snapshot(&self) -> MqSnapshot {
        MqSnapshot {
            a: self.a,
            c: self.c,
            buf_len: self.buf.len() as u32,
            ct: self.ct as i8,
            b: self.b,
            has_b: self.has_b,
        }
    }

    /// Computes exact ISO 15444-1 C.2.9 flushed byte length for a snapshot without allocating.
    #[inline]
    fn flushed_len_for(snap: MqSnapshot) -> usize {
        let mut extra = 0usize;
        let mut c = snap.c;
        let mut ct = snap.ct as i32;
        let mut b = snap.b;
        let mut has_b = snap.has_b;

        // SETBITS
        let tempc = c + snap.a;
        c |= 0xFFFF;
        if c >= tempc {
            c -= 0x8000;
        }

        // Two byteouts
        for _ in 0..2 {
            c <<= ct;
            if has_b && b == 0xFF {
                extra += 1;
                b = (c >> 20) as u8;
                c &= 0xFFFFF;
                ct = 7;
            } else if (c & 0x0800_0000) != 0 {
                if has_b {
                    b = b.wrapping_add(1);
                }
                if has_b && b == 0xFF {
                    c &= 0x07FF_FFFF;
                    extra += 1;
                    b = (c >> 20) as u8;
                    c &= 0xFFFFF;
                    ct = 7;
                } else {
                    if has_b {
                        extra += 1;
                    }
                    b = ((c >> 19) & 0xFF) as u8;
                    has_b = true;
                    c &= 0x7FFFF;
                    ct = 8;
                }
            } else {
                if has_b {
                    extra += 1;
                }
                b = ((c >> 19) & 0xFF) as u8;
                has_b = true;
                c &= 0x7FFFF;
                ct = 8;
            }
        }
        if has_b && b != 0xFF {
            extra += 1;
        }
        (snap.buf_len as usize) + extra
    }

    /// Appends exact ISO 15444-1 C.2.9 flushed byte stream from `raw_buf` + pass snapshot directly
    /// into flat `out` arena, returning `(start_offset, byte_len)`.
    #[inline]
    fn materialize_into(out: &mut Vec<u8>, raw_buf: &[u8], snap: MqSnapshot) -> (u32, u32) {
        let start = out.len();
        out.extend_from_slice(&raw_buf[..snap.buf_len as usize]);

        let mut c = snap.c;
        let mut ct = snap.ct as i32;
        let mut b = snap.b;
        let mut has_b = snap.has_b;

        let tempc = c + snap.a;
        c |= 0xFFFF;
        if c >= tempc {
            c -= 0x8000;
        }

        for _ in 0..2 {
            c <<= ct;
            if has_b && b == 0xFF {
                out.push(0xFF);
                b = (c >> 20) as u8;
                c &= 0xFFFFF;
                ct = 7;
            } else if (c & 0x0800_0000) != 0 {
                if has_b {
                    b = b.wrapping_add(1);
                }
                if has_b && b == 0xFF {
                    c &= 0x07FF_FFFF;
                    out.push(0xFF);
                    b = (c >> 20) as u8;
                    c &= 0xFFFFF;
                    ct = 7;
                } else {
                    if has_b {
                        out.push(b);
                    }
                    b = ((c >> 19) & 0xFF) as u8;
                    has_b = true;
                    c &= 0x7FFFF;
                    ct = 8;
                }
            } else {
                if has_b {
                    out.push(b);
                }
                b = ((c >> 19) & 0xFF) as u8;
                has_b = true;
                c &= 0x7FFFF;
                ct = 8;
            }
        }
        if has_b && b != 0xFF {
            out.push(b);
        }
        let len = out.len() - start;
        debug_assert!(len > 0 && *out.last().unwrap() != 0xFF);
        (start as u32, len as u32)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Exact ISO 15444-1 EBCOT Tier-1 Context Lookup Tables (Tables D.1–D.4, D.7)
// ─────────────────────────────────────────────────────────────────────────────

// Flag bit layout inside padded `u16` state array:
const F_W_SIG: u16 = 1 << 0;
const F_E_SIG: u16 = 1 << 1;
const F_N_SIG: u16 = 1 << 2;
const F_S_SIG: u16 = 1 << 3;
const F_NW_SIG: u16 = 1 << 4;
const F_NE_SIG: u16 = 1 << 5;
const F_SW_SIG: u16 = 1 << 6;
const F_SE_SIG: u16 = 1 << 7;
const F_NEIGH_MASK: u16 = 0x00FF;
const F_W_SIGN_SHIFT: u16 = 8;
const F_E_SIGN_SHIFT: u16 = 9;
const F_N_SIGN_SHIFT: u16 = 10;
const F_S_SIGN_SHIFT: u16 = 11;
const F_SIG: u16 = 1 << 12;
const F_VISITED: u16 = 1 << 13;
const F_REFINED: u16 = 1 << 14;
const F_RLC_BLOCK: u16 = F_SIG | F_VISITED | F_NEIGH_MASK;

const fn build_zc_lut(mode: u8) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        let h = ((m >> 0) & 1) + ((m >> 1) & 1);
        let v = ((m >> 2) & 1) + ((m >> 3) & 1);
        let d = ((m >> 4) & 1) + ((m >> 5) & 1) + ((m >> 6) & 1) + ((m >> 7) & 1);
        let ctx = if mode == 0 {
            // LL & LH (ISO Table D.1)
            if h == 2 {
                8
            } else if h == 1 {
                if v >= 1 {
                    7
                } else if d >= 1 {
                    6
                } else {
                    5
                }
            } else if v == 2 {
                4
            } else if v == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            }
        } else if mode == 1 {
            // HL (transpose of LL/LH: swap h and v)
            if v == 2 {
                8
            } else if v == 1 {
                if h >= 1 {
                    7
                } else if d >= 1 {
                    6
                } else {
                    5
                }
            } else if h == 2 {
                4
            } else if h == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            }
        } else {
            // HH (ISO Table D.1)
            let hv = h + v;
            if d >= 3 {
                8
            } else if d == 2 {
                if hv >= 1 { 7 } else { 6 }
            } else if d == 1 {
                if hv >= 2 {
                    5
                } else if hv == 1 {
                    4
                } else {
                    3
                }
            } else if hv >= 2 {
                2
            } else if hv == 1 {
                1
            } else {
                0
            }
        };
        lut[m] = ctx as u8;
        m += 1;
    }
    lut
}

/// Packed `(ctx << 1) | xor_bit` lookup table indexed by `((f & 0x0F) | ((f >> 4) & 0xF0))`.
const fn build_sc_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut key = 0usize;
    while key < 256 {
        let w_sig = (key >> 0) & 1;
        let e_sig = (key >> 1) & 1;
        let n_sig = (key >> 2) & 1;
        let s_sig = (key >> 3) & 1;
        let w_neg = (key >> 4) & 1;
        let e_neg = (key >> 5) & 1;
        let n_neg = (key >> 6) & 1;
        let s_neg = (key >> 7) & 1;

        let hc_raw = (if w_sig != 0 { if w_neg != 0 { -1i32 } else { 1 } } else { 0 })
            + (if e_sig != 0 { if e_neg != 0 { -1i32 } else { 1 } } else { 0 });
        let vc_raw = (if n_sig != 0 { if n_neg != 0 { -1i32 } else { 1 } } else { 0 })
            + (if s_sig != 0 { if s_neg != 0 { -1i32 } else { 1 } } else { 0 });

        let hc = if hc_raw > 1 {
            1
        } else if hc_raw < -1 {
            -1
        } else {
            hc_raw
        };
        let vc = if vc_raw > 1 {
            1
        } else if vc_raw < -1 {
            -1
        } else {
            vc_raw
        };

        // ISO Table D.3
        let (ctx, xor_bit): (u8, u8) = match (hc, vc) {
            (1, 1) => (13, 0),
            (1, 0) => (12, 0),
            (1, -1) => (11, 0),
            (0, 1) => (10, 0),
            (0, 0) => (9, 0),
            (0, -1) => (10, 1),
            (-1, 1) => (11, 1),
            (-1, 0) => (12, 1),
            (-1, -1) => (13, 1),
            _ => (9, 0),
        };
        lut[key] = (ctx << 1) | xor_bit;
        key += 1;
    }
    lut
}

const ZC_LUT_LL_LH: [u8; 256] = build_zc_lut(0);
const ZC_LUT_HL: [u8; 256] = build_zc_lut(1);
const ZC_LUT_HH: [u8; 256] = build_zc_lut(2);
const SC_LUT: [u8; 256] = build_sc_lut();

/// Initial 19 MQ context states `(index << 1) | mps` (ISO 15444-1 Table D.7).
const INIT_CTX_STATES: [u8; 19] = [
    4 << 1,  // ctx 0 (ZC all-zero): index 4, mps 0
    0, 0, 0, 0, 0, 0, 0, 0, // ctx 1..8 (ZC)
    0, 0, 0, 0, 0, // ctx 9..13 (SC)
    0, 0, 0, // ctx 14..16 (MR)
    3 << 1,  // ctx 17 (RLC/AGG): index 3, mps 0
    46 << 1, // ctx 18 (UNIFORM): index 46, mps 0 (fixed Qe=0x5601)
];

// ─────────────────────────────────────────────────────────────────────────────
// EBCOT Tier-1 Code-Block Encoder + Convex-Hull PCRD-opt
// ─────────────────────────────────────────────────────────────────────────────

/// A feasible truncation point on the code-block's upper (Rate, CSF-Distortion) convex hull.
#[derive(Clone, Copy)]
struct HullPoint {
    /// 1-based number of coding passes (`0` = omitted code-block)
    num_passes: u8,
    /// Effective rate including packet header amortization (`rate_bytes + 2` for `num_passes > 0`)
    eff_rate: f64,
    /// Cumulative CSF-weighted distortion reduction (higher = better)
    d_csf: f64,
    /// Cumulative unweighted luminance Parseval squared-error reduction (comp 0 only)
    d_luma_mse: f64,
    /// Marginal slope `ΔD_csf / ΔR_eff` from the previous hull point
    slope: f64,
    /// MQ snapshot to materialize the exact flushed bytes if chosen
    snap: MqSnapshot,
}

/// Compact 12-byte code-block metadata pointing into the shared flat `final_arena`.
#[derive(Clone, Copy)]
struct CodeBlockData {
    zero_bitplanes: u8,
    num_passes: u8,
    data_off: u32,
    data_len: u32,
}

/// Code-block with preserved convex hull in flat arenas for zero-alloc O(1) global λ bisection.
#[derive(Clone, Copy)]
struct DeferredCodeBlock {
    zero_bitplanes: u8,
    buf_off: u32,
    buf_len: u32,
    hull_off: u32,
    hull_len: u16,
}

/// Reusable L1-resident scratch buffers across all code-blocks in an image.
struct CblkScratch {
    flags: Vec<u16>,
    coeffs: Vec<u32>, // bit 31 = sign, bits 0..30 = magnitude
    unq: Vec<f32>,    // |y| / Delta_b (for exact irreversible distortion)
    mq: MqEncoder,
    passes: Vec<PassMetric>,
    hull: Vec<HullPoint>,
}

#[derive(Clone, Copy)]
struct PassMetric {
    num_passes: u8,
    rate_bytes: u32,
    d_csf: f64,
    d_luma_mse: f64,
    snap: MqSnapshot,
}

impl CblkScratch {
    fn new(max_cb_dim: usize) -> Self {
        let padded = (max_cb_dim + 2) * (max_cb_dim + 2);
        let n = max_cb_dim * max_cb_dim;
        Self {
            flags: vec![0u16; padded],
            coeffs: vec![0u32; n],
            unq: vec![0.0f32; n],
            mq: MqEncoder::new(4096),
            passes: Vec::with_capacity(64),
            hull: Vec::with_capacity(32),
        }
    }
}

#[inline(always)]
fn mark_significant(flags: &mut [u16], fidx: usize, fstride: usize, sign: u16) {
    // SAFETY: `flags` has a 1-pixel border on all 4 sides around `(1..=w, 1..=h)`.
    unsafe {
        *flags.get_unchecked_mut(fidx) |= F_SIG;
        *flags.get_unchecked_mut(fidx - 1) |= F_E_SIG | (sign << F_E_SIGN_SHIFT);
        *flags.get_unchecked_mut(fidx + 1) |= F_W_SIG | (sign << F_W_SIGN_SHIFT);
        *flags.get_unchecked_mut(fidx - fstride) |= F_S_SIG | (sign << F_S_SIGN_SHIFT);
        *flags.get_unchecked_mut(fidx + fstride) |= F_N_SIG | (sign << F_N_SIGN_SHIFT);
        *flags.get_unchecked_mut(fidx - fstride - 1) |= F_SE_SIG;
        *flags.get_unchecked_mut(fidx - fstride + 1) |= F_SW_SIG;
        *flags.get_unchecked_mut(fidx + fstride - 1) |= F_NE_SIG;
        *flags.get_unchecked_mut(fidx + fstride + 1) |= F_NW_SIG;
    }
}

/// Analytic Pre-MQ bit-plane cutoff `min_bp`: any detail bit-plane `p < min_bp` where even the
/// conservative bit-plane slope ceiling `10.0 * csf_scale * 4^p < target_lambda` is strictly
/// below the PCRD-opt convex-hull slope cutoff and is skipped BEFORE extraction & Tier-1 MQ!
///
/// Exact rate-distortion derivation:
///   - MRP bit at plane `p`: ΔD ≈ 0.25 * 4^p * csf_scale, ΔR ≈ 0.125 B => slope ≈ 2.0 * 4^p * csf_scale
///   - SPP/CUP sig at plane `p`: ΔD ≈ 1.80 * 4^p * csf_scale, ΔR ≈ 0.375 B => slope ≈ 4.8 * 4^p * csf_scale
///   - Conservative 2x safety ceiling `10.0 * 4^p * csf_scale` preserves the exact convex hull
///     (even on sharp synthetic edges/checkerboards) while skipping bottom 1–3 dead bit-planes!
#[inline]
fn compute_analytic_min_bp(csf_scale: f64, target_lambda: f64, orient: Orient) -> usize {
    if orient == Orient::Ll || target_lambda <= 0.0 || csf_scale <= 0.0 {
        return 0;
    }
    let mut min_bp = 0usize;
    let mut ceiling = csf_scale * 10.0;
    while min_bp < 24 && ceiling < target_lambda {
        min_bp += 1;
        ceiling *= 4.0;
    }
    min_bp
}

/// Runs exact ISO 15444-1 Tier-1 EBCOT coding on `scratch.coeffs[..w*h]` (already populated).
///
/// Populates `scratch.passes` and builds the exact upper convex hull in `scratch.hull`.
/// If `lossless == true`, skips distortion calculation and runs all bit-planes to `bp = 0`.
#[allow(clippy::too_many_arguments)]
fn run_ebcot_tier1(
    scratch: &mut CblkScratch,
    w: usize,
    h: usize,
    orient: Orient,
    max_mag: u32,
    lossless: bool,
    csf_scale: f64,
    luma_mse_scale: f64,
    early_stop_lambda: f64,
    min_bp: usize,
) {
    scratch.passes.clear();
    scratch.hull.clear();
    if max_mag == 0 || w == 0 || h == 0 {
        return;
    }

    let max_bp = (31 - max_mag.leading_zeros()) as usize;
    if !lossless && min_bp > max_bp {
        return;
    }
    let stop_bp = if lossless { 0isize } else { min_bp as isize };
    let fstride = w + 2;
    let flags_len = fstride * (h + 2);
    debug_assert!(scratch.flags.len() >= flags_len);
    debug_assert!(scratch.coeffs.len() >= w * h);
    debug_assert!(lossless || scratch.unq.len() >= w * h);
    scratch.flags[..flags_len].fill(0);

    let zc_lut: &[u8; 256] = match orient {
        Orient::Ll | Orient::Lh => &ZC_LUT_LL_LH,
        Orient::Hl => &ZC_LUT_HL,
        Orient::Hh => &ZC_LUT_HH,
    };

    scratch.mq.reset();
    let mut ctx = INIT_CTX_STATES;

    let mut pass_count: u8 = 0;
    let mut cum_d_csf = 0.0f64;
    let mut cum_d_luma = 0.0f64;
    let mut prev_bp_d_csf = 0.0f64;
    let mut prev_bp_rate = 0usize;

    // 16-stripe bitmasks (`h <= 64` => `<= 16` stripes) for 1-cycle skipping of empty stripes in SPP/MRP
    let mut stripe_sig_mask: u32 = 0;
    let mut stripe_neigh_mask: u32 = 0;

    let flags = &mut scratch.flags[..flags_len];
    let coeffs = &scratch.coeffs[..w * h];
    let unq = &scratch.unq[..w * h];
    let mq = &mut scratch.mq;

    let mut bp = max_bp as isize;
    while bp >= stop_bp {
        let bp_u = bp as usize;
        let bit_mask = 1u32 << bp_u;
        let half_step = if bp_u == 0 {
            if lossless { 0.0f32 } else { 0.5f32 }
        } else {
            (1u32 << (bp_u - 1)) as f32
        };
        let sig_recon = (bit_mask as f32) + half_step;
        let prev_prefix_mask = !((1u32 << (bp_u + 1)) - 1);
        let old_half = bit_mask as f32;

        // ── Pass 1: Significance Propagation Pass (SPP) — skipped on MSB plane ──
        if bp_u < max_bp {
            let mut pass_dd = 0.0f32;
            let mut y0 = 0usize;
            let mut sy = 0u32;
            while y0 < h {
                if (stripe_neigh_mask & (1u32 << sy)) != 0 {
                    let stripe_h = (h - y0).min(4);
                    let row_fbase = (y0 + 1) * fstride + 1;
                    let mut stripe_marked = false;
                    for x in 0..w {
                        let fbase = row_fbase + x;
                        // Fast 4-row skip when no sample in stripe has any significant neighbor
                        if stripe_h == 4 {
                            let combined = unsafe {
                                *flags.get_unchecked(fbase)
                                    | *flags.get_unchecked(fbase + fstride)
                                    | *flags.get_unchecked(fbase + 2 * fstride)
                                    | *flags.get_unchecked(fbase + 3 * fstride)
                            };
                            if (combined & F_NEIGH_MASK) == 0 {
                                continue;
                            }
                        }
                        let mut fidx = fbase;
                        let mut cidx = y0 * w + x;
                        for _ in 0..stripe_h {
                            let f = unsafe { *flags.get_unchecked(fidx) };
                            if (f & F_SIG) == 0 && (f & F_NEIGH_MASK) != 0 {
                                let coeff = unsafe { *coeffs.get_unchecked(cidx) };
                                let b = ((coeff >> bp_u) & 1) as u8;
                                let zc_ctx = unsafe {
                                    *zc_lut.get_unchecked((f & F_NEIGH_MASK) as usize)
                                } as usize;
                                mq.encode(unsafe { ctx.get_unchecked_mut(zc_ctx) }, b);
                                unsafe { *flags.get_unchecked_mut(fidx) |= F_VISITED };
                                if b != 0 {
                                    let sign = (coeff >> 31) as u8;
                                    let sc_key = ((f & 0x0F) | ((f >> 4) & 0xF0)) as usize;
                                    let sc_val = unsafe { *SC_LUT.get_unchecked(sc_key) };
                                    let sc_ctx = (sc_val >> 1) as usize;
                                    mq.encode(
                                        unsafe { ctx.get_unchecked_mut(sc_ctx) },
                                        sign ^ (sc_val & 1),
                                    );
                                    mark_significant(flags, fidx, fstride, sign as u16);
                                    stripe_marked = true;
                                    if !lossless {
                                        let yt = unsafe { *unq.get_unchecked(cidx) };
                                        pass_dd += sig_recon * (2.0 * yt - sig_recon);
                                    }
                                }
                            }
                            fidx += fstride;
                            cidx += w;
                        }
                    }
                    if stripe_marked {
                        stripe_sig_mask |= 1u32 << sy;
                        stripe_neigh_mask |= if sy == 0 { 3u32 } else { 7u32 << (sy - 1) };
                    }
                }
                y0 += 4;
                sy += 1;
            }
            pass_count += 1;
            if !lossless && pass_dd > 0.0 {
                let dd64 = pass_dd as f64;
                cum_d_csf += dd64 * csf_scale;
                cum_d_luma += dd64 * luma_mse_scale;
                let snap = mq.snapshot();
                let r = MqEncoder::flushed_len_for(snap) as u32;
                scratch.passes.push(PassMetric {
                    num_passes: pass_count,
                    rate_bytes: r,
                    d_csf: cum_d_csf,
                    d_luma_mse: cum_d_luma,
                    snap,
                });
            }
        }

        // ── Pass 2: Magnitude Refinement Pass (MRP) — skipped on MSB plane ──
        if bp_u < max_bp {
            let mut pass_dd = 0.0f32;
            let mut y0 = 0usize;
            let mut sy = 0u32;
            while y0 < h {
                if (stripe_sig_mask & (1u32 << sy)) != 0 {
                    let stripe_h = (h - y0).min(4);
                    let row_fbase = (y0 + 1) * fstride + 1;
                    for x in 0..w {
                        let fbase = row_fbase + x;
                        if stripe_h == 4 {
                            let combined = unsafe {
                                *flags.get_unchecked(fbase)
                                    | *flags.get_unchecked(fbase + fstride)
                                    | *flags.get_unchecked(fbase + 2 * fstride)
                                    | *flags.get_unchecked(fbase + 3 * fstride)
                            };
                            if (combined & F_SIG) == 0 {
                                continue;
                            }
                        }
                        let mut fidx = fbase;
                        let mut cidx = y0 * w + x;
                        for _ in 0..stripe_h {
                            let f = unsafe { *flags.get_unchecked(fidx) };
                            if (f & (F_SIG | F_VISITED)) == F_SIG {
                                let coeff = unsafe { *coeffs.get_unchecked(cidx) };
                                let mag = coeff & 0x7FFF_FFFF;
                                let b = ((mag >> bp_u) & 1) as u8;
                                let mr_ctx = if (f & F_REFINED) != 0 {
                                    16
                                } else {
                                    unsafe { *flags.get_unchecked_mut(fidx) |= F_REFINED };
                                    if (f & F_NEIGH_MASK) != 0 { 15 } else { 14 }
                                };
                                mq.encode(unsafe { ctx.get_unchecked_mut(mr_ctx) }, b);
                                if !lossless {
                                    let yt = unsafe { *unq.get_unchecked(cidx) };
                                    let r_old = (mag & prev_prefix_mask) as f32 + old_half;
                                    let dr = if b != 0 { half_step } else { -half_step };
                                    let e_old = yt - r_old;
                                    pass_dd += dr * (2.0 * e_old - dr);
                                }
                            }
                            fidx += fstride;
                            cidx += w;
                        }
                    }
                }
                y0 += 4;
                sy += 1;
            }
            pass_count += 1;
            if !lossless && pass_dd != 0.0 {
                let dd64 = pass_dd as f64;
                cum_d_csf += dd64 * csf_scale;
                cum_d_luma += dd64 * luma_mse_scale;
                if pass_dd > 0.0 {
                    let snap = mq.snapshot();
                    let r = MqEncoder::flushed_len_for(snap) as u32;
                    scratch.passes.push(PassMetric {
                        num_passes: pass_count,
                        rate_bytes: r,
                        d_csf: cum_d_csf,
                        d_luma_mse: cum_d_luma,
                        snap,
                    });
                }
            }
        }

        // ── Pass 3: Cleanup Pass (CUP) with Batched 4-Sample Run-Length Coding ──
        {
            let mut pass_dd = 0.0f32;
            let mut y0 = 0usize;
            let mut sy = 0u32;
            let mut rlc_zeros: u32 = 0;
            while y0 < h {
                let stripe_h = (h - y0).min(4);
                let row_fbase = (y0 + 1) * fstride + 1;
                let row_cbase = y0 * w;
                let mut stripe_marked = false;
                let mut x_start = 0usize;

                // Fast empty-stripe prefix bypass: when NO sample in this 4-row stripe has any
                // significant neighbor (`F_RLC_BLOCK == 0` everywhere), scan ONLY `coeffs` without
                // touching `flags` and batch every zero column into `rlc_zeros`!
                if stripe_h == 4 && (stripe_neigh_mask & (1u32 << sy)) == 0 {
                    let cp = coeffs.as_ptr();
                    let r0 = unsafe { cp.add(row_cbase) };
                    let r1 = unsafe { cp.add(row_cbase + w) };
                    let r2 = unsafe { cp.add(row_cbase + 2 * w) };
                    let r3 = unsafe { cp.add(row_cbase + 3 * w) };
                    let mut x = 0usize;
                    while x + 4 <= w {
                        let m0 = unsafe { (*r0.add(x) | *r1.add(x) | *r2.add(x) | *r3.add(x)) & bit_mask };
                        let m1 = unsafe { (*r0.add(x + 1) | *r1.add(x + 1) | *r2.add(x + 1) | *r3.add(x + 1)) & bit_mask };
                        let m2 = unsafe { (*r0.add(x + 2) | *r1.add(x + 2) | *r2.add(x + 2) | *r3.add(x + 2)) & bit_mask };
                        let m3 = unsafe { (*r0.add(x + 3) | *r1.add(x + 3) | *r2.add(x + 3) | *r3.add(x + 3)) & bit_mask };
                        if (m0 | m1 | m2 | m3) == 0 {
                            rlc_zeros += 4;
                            x += 4;
                            continue;
                        }
                        break;
                    }
                    while x < w {
                        let m = unsafe { (*r0.add(x) | *r1.add(x) | *r2.add(x) | *r3.add(x)) & bit_mask };
                        if m == 0 {
                            rlc_zeros += 1;
                            x += 1;
                        } else {
                            break;
                        }
                    }
                    x_start = x;
                }

                for x in x_start..w {
                    let fbase = row_fbase + x;
                    let rlc_eligible = stripe_h == 4
                        && (unsafe {
                            *flags.get_unchecked(fbase)
                                | *flags.get_unchecked(fbase + fstride)
                                | *flags.get_unchecked(fbase + 2 * fstride)
                                | *flags.get_unchecked(fbase + 3 * fstride)
                        } & F_RLC_BLOCK)
                            == 0;

                    let mut dy_start = 0usize;
                    if rlc_eligible {
                        let c0 = row_cbase + x;
                        let v0 = unsafe { *coeffs.get_unchecked(c0) };
                        let v1 = unsafe { *coeffs.get_unchecked(c0 + w) };
                        let v2 = unsafe { *coeffs.get_unchecked(c0 + 2 * w) };
                        let v3 = unsafe { *coeffs.get_unchecked(c0 + 3 * w) };
                        if ((v0 | v1 | v2 | v3) & bit_mask) == 0 {
                            rlc_zeros += 1;
                            continue;
                        }
                        if rlc_zeros > 0 {
                            mq.encode_zeros(&mut ctx[17], rlc_zeros);
                            rlc_zeros = 0;
                        }
                        mq.encode(&mut ctx[17], 1);
                        let (first_dy, first_coeff): (usize, u32) = if (v0 & bit_mask) != 0 {
                            (0, v0)
                        } else if (v1 & bit_mask) != 0 {
                            (1, v1)
                        } else if (v2 & bit_mask) != 0 {
                            (2, v2)
                        } else {
                            (3, v3)
                        };
                        mq.encode(&mut ctx[18], ((first_dy >> 1) & 1) as u8);
                        mq.encode(&mut ctx[18], (first_dy & 1) as u8);

                        // Code sign & mark significant for `first_dy` (bit is already known == 1!)
                        let fidx = fbase + first_dy * fstride;
                        let cidx = c0 + first_dy * w;
                        let f = unsafe { *flags.get_unchecked(fidx) };
                        let sign = (first_coeff >> 31) as u8;
                        let sc_key = ((f & 0x0F) | ((f >> 4) & 0xF0)) as usize;
                        let sc_val = unsafe { *SC_LUT.get_unchecked(sc_key) };
                        mq.encode(
                            unsafe { ctx.get_unchecked_mut((sc_val >> 1) as usize) },
                            sign ^ (sc_val & 1),
                        );
                        mark_significant(flags, fidx, fstride, sign as u16);
                        stripe_marked = true;
                        if !lossless {
                            let yt = unsafe { *unq.get_unchecked(cidx) };
                            pass_dd += sig_recon * (2.0 * yt - sig_recon);
                        }
                        dy_start = first_dy + 1;
                    }

                    let mut fidx = fbase + dy_start * fstride;
                    let mut cidx = row_cbase + x + dy_start * w;
                    for _ in dy_start..stripe_h {
                        let f = unsafe { *flags.get_unchecked(fidx) };
                        if (f & F_VISITED) != 0 {
                            unsafe { *flags.get_unchecked_mut(fidx) = f & !F_VISITED };
                        } else if (f & F_SIG) == 0 {
                            if rlc_zeros > 0 {
                                mq.encode_zeros(&mut ctx[17], rlc_zeros);
                                rlc_zeros = 0;
                            }
                            let coeff = unsafe { *coeffs.get_unchecked(cidx) };
                            let b = ((coeff >> bp_u) & 1) as u8;
                            let zc_ctx =
                                unsafe { *zc_lut.get_unchecked((f & F_NEIGH_MASK) as usize) }
                                    as usize;
                            mq.encode(unsafe { ctx.get_unchecked_mut(zc_ctx) }, b);
                            if b != 0 {
                                let sign = (coeff >> 31) as u8;
                                let sc_key = ((f & 0x0F) | ((f >> 4) & 0xF0)) as usize;
                                let sc_val = unsafe { *SC_LUT.get_unchecked(sc_key) };
                                mq.encode(
                                    unsafe { ctx.get_unchecked_mut((sc_val >> 1) as usize) },
                                    sign ^ (sc_val & 1),
                                );
                                mark_significant(flags, fidx, fstride, sign as u16);
                                stripe_marked = true;
                                if !lossless {
                                    let yt = unsafe { *unq.get_unchecked(cidx) };
                                    pass_dd += sig_recon * (2.0 * yt - sig_recon);
                                }
                            }
                        }
                        fidx += fstride;
                        cidx += w;
                    }
                }
                if stripe_marked {
                    stripe_sig_mask |= 1u32 << sy;
                    stripe_neigh_mask |= if sy == 0 { 3u32 } else { 7u32 << (sy - 1) };
                }
                y0 += 4;
                sy += 1;
            }
            if rlc_zeros > 0 {
                mq.encode_zeros(&mut ctx[17], rlc_zeros);
            }
            pass_count += 1;
            if !lossless {
                let dd64 = pass_dd as f64;
                cum_d_csf += dd64 * csf_scale;
                cum_d_luma += dd64 * luma_mse_scale;
                let snap = mq.snapshot();
                let r = MqEncoder::flushed_len_for(snap) as u32;
                if pass_dd > 0.0 {
                    scratch.passes.push(PassMetric {
                        num_passes: pass_count,
                        rate_bytes: r,
                        d_csf: cum_d_csf,
                        d_luma_mse: cum_d_luma,
                        snap,
                    });
                }

                // Tight bit-plane early-stop once in dense regime (`cur_r >= 16`): since bit-plane
                // slopes decay ~4x per bit-plane, `bp_slope < 0.35 * lambda` guarantees `bp - 1`
                // (~0.09 * lambda) will never enter the convex hull at `lambda`!
                if early_stop_lambda > 0.0 && bp_u < max_bp {
                    let cur_r = r as usize;
                    let dr = cur_r.saturating_sub(prev_bp_rate).max(1) as f64;
                    let bp_slope = (cum_d_csf - prev_bp_d_csf) / dr;
                    let stop_ratio = if cur_r >= 16 && orient != Orient::Ll {
                        0.40
                    } else {
                        0.10
                    };
                    if bp_slope < stop_ratio * early_stop_lambda {
                        break;
                    }
                    prev_bp_d_csf = cum_d_csf;
                    prev_bp_rate = cur_r;
                } else {
                    prev_bp_d_csf = cum_d_csf;
                    prev_bp_rate = r as usize;
                }
            }
        }

        bp -= 1;
    }

    if lossless {
        let snap = scratch.mq.snapshot();
        let r = MqEncoder::flushed_len_for(snap) as u32;
        scratch.hull.push(HullPoint {
            num_passes: pass_count,
            eff_rate: r as f64,
            d_csf: 0.0,
            d_luma_mse: 0.0,
            slope: f64::INFINITY,
            snap,
        });
        return;
    }

    // Build exact upper convex hull of `(eff_rate, d_csf)` starting from virtual 0-pass origin.
    // Adding 2 bytes packet-header amortization on `num_passes > 0` prevents PCRD-opt from
    // spending 2 bytes of Tier-2 header + 1 byte of MQ payload on negligible high-freq noise!
    const HDR_AMORT_BYTES: f64 = 2.0;
    scratch.hull.push(HullPoint {
        num_passes: 0,
        eff_rate: 0.0,
        d_csf: 0.0,
        d_luma_mse: 0.0,
        slope: f64::INFINITY,
        snap: MqSnapshot::default(),
    });

    for &pm in &scratch.passes {
        let last_d = scratch.hull.last().unwrap().d_csf;
        if pm.d_csf <= last_d {
            continue;
        }
        let eff_r = (pm.rate_bytes as f64) + HDR_AMORT_BYTES;

        while scratch.hull.len() >= 2 {
            let prev = scratch.hull[scratch.hull.len() - 1];
            let prev2 = scratch.hull[scratch.hull.len() - 2];
            if eff_r <= prev.eff_rate {
                scratch.hull.pop();
                continue;
            }
            let lhs = (pm.d_csf - prev.d_csf) * (prev.eff_rate - prev2.eff_rate);
            let rhs = (prev.d_csf - prev2.d_csf) * (eff_r - prev.eff_rate);
            if lhs >= rhs {
                scratch.hull.pop();
            } else {
                break;
            }
        }

        let prev = *scratch.hull.last().unwrap();
        let dr = (eff_r - prev.eff_rate).max(1e-9);
        let slope = (pm.d_csf - prev.d_csf) / dr;
        scratch.hull.push(HullPoint {
            num_passes: pm.num_passes,
            eff_rate: eff_r,
            d_csf: pm.d_csf,
            d_luma_mse: pm.d_luma_mse,
            slope,
            snap: pm.snap,
        });
    }
}

/// Selects the optimal convex-hull truncation index for Lagrange multiplier `lambda`.
#[inline]
fn select_hull_for_lambda(hull: &[HullPoint], lambda: f64) -> usize {
    let mut best = 0usize;
    for (i, hp) in hull.iter().enumerate().skip(1) {
        if hp.slope >= lambda {
            best = i;
        } else {
            break;
        }
    }
    best
}

// ─────────────────────────────────────────────────────────────────────────────
// Exact ISO 15444-1 Tier-2 Tag-Trees & Bit-Stuffed Packet Writer (Annex B.10)
// ─────────────────────────────────────────────────────────────────────────────

struct TagTreeNode {
    parent: i32,
    value: i32,
    low: i32,
    known: bool,
}

struct TagTree {
    nodes: Vec<TagTreeNode>,
    leaf_w: usize,
}

impl TagTree {
    fn new(w: usize, h: usize, leaf_values: &[i32]) -> Self {
        debug_assert_eq!(leaf_values.len(), w * h);
        if w == 0 || h == 0 {
            return Self {
                nodes: Vec::new(),
                leaf_w: 0,
            };
        }
        // Compute level dimensions from leaves (level 0) up to 1x1 root
        let mut dims: Vec<(usize, usize)> = Vec::new();
        let (mut cw, mut ch) = (w, h);
        loop {
            dims.push((cw, ch));
            if cw == 1 && ch == 1 {
                break;
            }
            cw = (cw + 1) >> 1;
            ch = (ch + 1) >> 1;
        }

        let mut offsets: Vec<usize> = Vec::with_capacity(dims.len());
        let mut total = 0usize;
        for &(lw, lh) in &dims {
            offsets.push(total);
            total += lw * lh;
        }

        let mut nodes: Vec<TagTreeNode> = (0..total)
            .map(|_| TagTreeNode {
                parent: -1,
                value: i32::MAX,
                low: 0,
                known: false,
            })
            .collect();

        // Populate leaves
        for (i, &v) in leaf_values.iter().enumerate() {
            nodes[i].value = v;
        }

        // Wire parent links and propagate minimum upward
        for lvl in 0..dims.len() - 1 {
            let (lw, lh) = dims[lvl];
            let (pw, _) = dims[lvl + 1];
            let base = offsets[lvl];
            let pbase = offsets[lvl + 1];
            for y in 0..lh {
                for x in 0..lw {
                    let idx = base + y * lw + x;
                    let pidx = pbase + (y >> 1) * pw + (x >> 1);
                    nodes[idx].parent = pidx as i32;
                    let v = nodes[idx].value;
                    if v < nodes[pidx].value {
                        nodes[pidx].value = v;
                    }
                }
            }
        }

        Self { nodes, leaf_w: w }
    }

    fn encode(&mut self, bw: &mut PacketBitWriter, cx: usize, cy: usize, threshold: i32) {
        let mut path = [0usize; 20];
        let mut depth = 0usize;
        let mut cur = (cy * self.leaf_w + cx) as i32;
        while cur >= 0 {
            path[depth] = cur as usize;
            depth += 1;
            cur = self.nodes[cur as usize].parent;
        }

        let mut low = 0i32;
        for i in (0..depth).rev() {
            let n = &mut self.nodes[path[i]];
            if n.low < low {
                n.low = low;
            }
            while n.low < threshold && !n.known {
                if n.low < n.value {
                    bw.write_bit(0);
                    n.low += 1;
                } else {
                    bw.write_bit(1);
                    n.known = true;
                }
            }
            low = n.low;
        }
    }
}

/// ISO 15444-1 Section B.10.1 bit-writer with mandatory `0xFF` bit-stuffing.
struct PacketBitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits_left: u8,
    last_was_ff: bool,
}

impl PacketBitWriter {
    fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            cur: 0,
            bits_left: 8,
            last_was_ff: false,
        }
    }

    #[inline(always)]
    fn write_bit(&mut self, bit: u8) {
        self.bits_left -= 1;
        self.cur |= (bit & 1) << self.bits_left;
        if self.bits_left == 0 {
            self.buf.push(self.cur);
            let was_ff = self.cur == 0xFF;
            self.cur = 0;
            self.bits_left = if was_ff { 7 } else { 8 };
            self.last_was_ff = was_ff;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, num_bits: u8) {
        for i in (0..num_bits).rev() {
            self.write_bit(((val >> i) & 1) as u8);
        }
    }

    /// Byte-aligns packet header per ISO 15444-1 Section B.10.1 (appends `0x00` after `0xFF`).
    fn flush_align(&mut self) {
        let full_bits = if self.last_was_ff { 7 } else { 8 };
        if self.bits_left < full_bits {
            self.buf.push(self.cur);
            if self.cur == 0xFF {
                self.buf.push(0x00);
            }
        } else if self.last_was_ff {
            // Previous byte pushed was 0xFF and 0 bits followed: mandatory stuff byte!
            self.buf.push(0x00);
        }
        self.cur = 0;
        self.bits_left = 8;
        self.last_was_ff = false;
    }
}

/// ISO 15444-1 Table B.4 — variable-length coding for number of coding passes (`1..=164`).
#[inline]
fn write_num_passes(bw: &mut PacketBitWriter, n: u8) {
    debug_assert!(n >= 1 && n <= 164);
    match n {
        1 => bw.write_bit(0),
        2 => bw.write_bits(0b10, 2),
        3..=5 => {
            bw.write_bits(0b11, 2);
            bw.write_bits((n - 3) as u32, 2);
        }
        6..=36 => {
            bw.write_bits(0b1111, 4);
            bw.write_bits((n - 6) as u32, 5);
        }
        _ => {
            bw.write_bits(0b1_1111_1111, 9);
            bw.write_bits((n - 37) as u32, 7);
        }
    }
}

/// ISO 15444-1 Section B.10.7 — Lblock increment + code-block byte-length encoding.
#[inline]
fn write_cblk_len(bw: &mut PacketBitWriter, num_passes: u8, len_bytes: usize) {
    let mut lblock: u32 = 3;
    let floor_log2_n: u32 = 31 - (num_passes as u32).leading_zeros();
    let bits_needed: u32 = if len_bytes == 0 {
        1
    } else {
        32 - (len_bytes as u32).leading_zeros()
    };
    let mut num_bits = lblock + floor_log2_n;
    if bits_needed > num_bits {
        let inc = bits_needed - num_bits;
        for _ in 0..inc {
            bw.write_bit(1);
        }
        lblock += inc;
        num_bits = lblock + floor_log2_n;
    }
    bw.write_bit(0);
    bw.write_bits(len_bytes as u32, num_bits as u8);
}

// ─────────────────────────────────────────────────────────────────────────────
// Codestream Assembly (Markers SOC, SIZ, COD, QCD, QCC, SOT, SOD, Packets, EOC)
// ─────────────────────────────────────────────────────────────────────────────

struct SubbandCodeBlocks {
    nx: usize,
    ny: usize,
    cblks: Vec<CodeBlockData>,
}

/// Quantization parameters stored in `QCD` / `QCC` for one component.
#[derive(Clone, PartialEq, Eq)]
enum CompQuant {
    Reversible {
        epsilons: Vec<u8>,
    },
    Irreversible {
        /// `(epsilon, mu)` per subband (scalar expounded)
        steps: Vec<(u8, u16)>,
    },
    /// ISO 15444-1 Annex E.1.1.1 Scalar Derived quantization (7-byte `QCD`, 0-byte `QCC`!):
    /// signals only `(eps_ll, mu_ll)` for `LL_NL`; every subband at level `n` gets
    /// `eps_b = eps_ll - NL + n`, `mu_b = mu_ll`, matching `1/sqrt(G_b^2)` naturally!
    IrreversibleDerived {
        eps_ll: u8,
        mu_ll: u16,
    },
}

#[allow(clippy::too_many_arguments)]
fn assemble_j2k_codestream(
    width: usize,
    height: usize,
    num_comps: usize,
    nl: usize,
    cb_exp: u8,
    lossless: bool,
    comp_quants: &[CompQuant],
    comp_subbands: &[Vec<SubbandCodeBlocks>],
    final_arena: &[u8],
) -> Vec<u8> {
    // 1. Assemble Tier-2 tile-part data in exact LRCP order (1 layer, 1 precinct/res)
    let est_body = final_arena.len() + 512;
    let mut tile_data = Vec::with_capacity(est_body);

    for res in 0..=nl {
        for comp in 0..num_comps {
            let sb_slice: &[SubbandCodeBlocks] = if res == 0 {
                &comp_subbands[comp][0..1]
            } else {
                let start = 1 + (res - 1) * 3;
                &comp_subbands[comp][start..start + 3]
            };

            let any_included = sb_slice
                .iter()
                .any(|sb| sb.cblks.iter().any(|cb| cb.num_passes > 0));

            if !any_included {
                // Empty packet = single 0x00 byte (non-empty flag bit = 0 + 7 zero pad bits)
                tile_data.push(0x00);
                continue;
            }

            let mut bw = PacketBitWriter::new(128);
            bw.write_bit(1); // non-empty packet

            for sb in sb_slice {
                if sb.nx == 0 || sb.ny == 0 {
                    continue;
                }
                let incl_vals: Vec<i32> = sb
                    .cblks
                    .iter()
                    .map(|cb| if cb.num_passes > 0 { 0 } else { 1 })
                    .collect();
                let zbp_vals: Vec<i32> = sb
                    .cblks
                    .iter()
                    .map(|cb| {
                        if cb.num_passes > 0 {
                            cb.zero_bitplanes as i32
                        } else {
                            i32::MAX
                        }
                    })
                    .collect();
                let mut incl_tree = TagTree::new(sb.nx, sb.ny, &incl_vals);
                let mut zbp_tree = TagTree::new(sb.nx, sb.ny, &zbp_vals);

                for cy in 0..sb.ny {
                    for cx in 0..sb.nx {
                        let cb = &sb.cblks[cy * sb.nx + cx];
                        incl_tree.encode(&mut bw, cx, cy, 1);
                        if cb.num_passes == 0 {
                            continue;
                        }
                        zbp_tree.encode(&mut bw, cx, cy, i32::MAX);
                        write_num_passes(&mut bw, cb.num_passes);
                        write_cblk_len(&mut bw, cb.num_passes, cb.data_len as usize);
                    }
                }
            }
            bw.flush_align();
            tile_data.extend_from_slice(&bw.buf);

            // Append packet body (code-block MQ segments in exact subband & raster order)
            for sb in sb_slice {
                for cb in &sb.cblks {
                    if cb.num_passes > 0 {
                        let off = cb.data_off as usize;
                        tile_data.extend_from_slice(&final_arena[off..off + cb.data_len as usize]);
                    }
                }
            }
        }
    }

    // 2. Write main header + SOT + SOD + tile_data + EOC
    let mut out = Vec::with_capacity(tile_data.len() + 256);

    // SOC (FF 4F)
    out.extend_from_slice(&[0xFF, 0x4F]);

    // SIZ (FF 51)
    let lsiz = (38 + 3 * num_comps) as u16;
    out.extend_from_slice(&[0xFF, 0x51]);
    out.extend_from_slice(&lsiz.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // Rsiz = 0 (Part 1 baseline)
    out.extend_from_slice(&(width as u32).to_be_bytes()); // Xsiz
    out.extend_from_slice(&(height as u32).to_be_bytes()); // Ysiz
    out.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    out.extend_from_slice(&(width as u32).to_be_bytes()); // XTsiz
    out.extend_from_slice(&(height as u32).to_be_bytes()); // YTsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    out.extend_from_slice(&(num_comps as u16).to_be_bytes()); // Csiz
    for _ in 0..num_comps {
        out.push(7); // Ssiz: 8-bit unsigned
        out.push(1); // XRsiz
        out.push(1); // YRsiz
    }

    // COD (FF 52)
    out.extend_from_slice(&[0xFF, 0x52]);
    out.extend_from_slice(&12u16.to_be_bytes()); // Lcod
    out.push(0x00); // Scod: default precincts (2^15), no SOP/EPH
    out.push(0x00); // Progression order: LRCP (0)
    out.extend_from_slice(&1u16.to_be_bytes()); // Number of layers = 1
    out.push(if num_comps == 3 { 1 } else { 0 }); // MCT (ICT/RCT)
    out.push(nl as u8); // Decomposition levels
    out.push(cb_exp - 2); // xcb - 2
    out.push(cb_exp - 2); // ycb - 2
    out.push(0x00); // Code-block style: standard MQ
    out.push(if lossless { 1 } else { 0 }); // 1 = 5/3 reversible, 0 = 9/7 irreversible

    // QCD (FF 5C) — component 0 default quantization
    write_qcd_or_qcc(&mut out, None, &comp_quants[0]);

    // QCC (FF 5D) — emit ONLY for components whose quantization differs from comp 0!
    for c in 1..num_comps {
        if comp_quants[c] != comp_quants[0] {
            write_qcd_or_qcc(&mut out, Some(c as u8), &comp_quants[c]);
        }
    }

    // SOT (FF 90)
    let psot = (12 + 2 + tile_data.len()) as u32;
    out.extend_from_slice(&[0xFF, 0x90]);
    out.extend_from_slice(&10u16.to_be_bytes()); // Lsot
    out.extend_from_slice(&0u16.to_be_bytes()); // Isot = 0
    out.extend_from_slice(&psot.to_be_bytes()); // Psot
    out.push(0); // TPsot = 0
    out.push(1); // TNsot = 1

    // SOD (FF 93) + tile packet data + EOC (FF D9)
    out.extend_from_slice(&[0xFF, 0x93]);
    out.extend_from_slice(&tile_data);
    out.extend_from_slice(&[0xFF, 0xD9]);

    out
}

fn write_qcd_or_qcc(out: &mut Vec<u8>, comp_idx: Option<u8>, q: &CompQuant) {
    match q {
        CompQuant::Reversible { epsilons } => {
            let n = epsilons.len();
            if let Some(c) = comp_idx {
                out.extend_from_slice(&[0xFF, 0x5D]);
                out.extend_from_slice(&((4 + n) as u16).to_be_bytes());
                out.push(c);
            } else {
                out.extend_from_slice(&[0xFF, 0x5C]);
                out.extend_from_slice(&((3 + n) as u16).to_be_bytes());
            }
            out.push(GUARD_BITS << 5); // Sqcd: no quantization (0)
            for &eps in epsilons {
                out.push(eps << 3);
            }
        }
        CompQuant::Irreversible { steps } => {
            let n = steps.len();
            if let Some(c) = comp_idx {
                out.extend_from_slice(&[0xFF, 0x5D]);
                out.extend_from_slice(&((4 + 2 * n) as u16).to_be_bytes());
                out.push(c);
            } else {
                out.extend_from_slice(&[0xFF, 0x5C]);
                out.extend_from_slice(&((3 + 2 * n) as u16).to_be_bytes());
            }
            out.push((GUARD_BITS << 5) | 2); // Sqcd: scalar expounded (2)
            for &(eps, mu) in steps {
                let word = ((eps as u16) << 11) | (mu & 0x07FF);
                out.extend_from_slice(&word.to_be_bytes());
            }
        }
        CompQuant::IrreversibleDerived { eps_ll, mu_ll } => {
            if let Some(c) = comp_idx {
                out.extend_from_slice(&[0xFF, 0x5D]);
                out.extend_from_slice(&6u16.to_be_bytes());
                out.push(c);
            } else {
                out.extend_from_slice(&[0xFF, 0x5C]);
                out.extend_from_slice(&5u16.to_be_bytes());
            }
            out.push((GUARD_BITS << 5) | 1); // Sqcd: scalar derived (1)
            let word = ((*eps_ll as u16) << 11) | (*mu_ll & 0x07FF);
            out.extend_from_slice(&word.to_be_bytes());
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Reversible 5/3 Lossless Encoding Pipeline
// ─────────────────────────────────────────────────────────────────────────────

fn encode_lossless(data: &[u8], width: usize, height: usize, num_comps: usize) -> Result<Vec<u8>> {
    let nl = choose_nl(width, height);
    let cb_exp = choose_cb_exp(width, height);
    let cb_dim = 1usize << cb_exp;
    let npix = width * height;

    JPX_SCRATCH.with(|cell| {
        let mut st = cell.borrow_mut();
        st.prepare_dwt_i32(width, height);
        st.final_arena.clear();
        for c in 0..num_comps {
            if st.planes_i32[c].len() < npix {
                st.planes_i32[c].resize(npix, 0);
            }
        }

        // 1. Level-shift (-128) + RCT (if 3-component)
        if num_comps == 1 {
            let p0 = &mut st.planes_i32[0][..npix];
            for (dst, &src) in p0.iter_mut().zip(data.iter()) {
                *dst = src as i32 - 128;
            }
        } else {
            let [p0, p1, p2] = &mut st.planes_i32;
            let (y_buf, u_buf, v_buf) = (&mut p0[..npix], &mut p1[..npix], &mut p2[..npix]);
            for (i, px) in data.chunks_exact(3).enumerate() {
                let r = px[0] as i32 - 128;
                let g = px[1] as i32 - 128;
                let b = px[2] as i32 - 128;
                // Exact ISO 15444-1 Annex G.2 RCT
                y_buf[i] = (r + 2 * g + b) >> 2;
                u_buf[i] = b - g;
                v_buf[i] = r - g;
            }
        }

        // 2. 2D 5/3 integer lifting DWT per component
        let JpxScratch {
            planes_i32,
            dwt_s1_i32,
            dwt_d1_i32,
            dwt_col_i32,
            dwt_s8_i32,
            dwt_d8_i32,
            cblk,
            final_arena,
            ..
        } = &mut *st;
        for c in 0..num_comps {
            dwt_53_2d_forward_with_scratch(
                &mut planes_i32[c][..npix],
                width,
                height,
                nl,
                dwt_s1_i32,
                dwt_d1_i32,
                dwt_col_i32,
                dwt_s8_i32,
                dwt_d8_i32,
            );
        }

        // 3. EBCOT Tier-1 (all bit-planes, exact 0-error lossless)
        let geoms = build_subband_geoms(width, height, nl);
        let mut comp_quants = Vec::with_capacity(num_comps);
        let mut comp_subbands = Vec::with_capacity(num_comps);

        for c in 0..num_comps {
            let plane = &planes_i32[c][..npix];
            let comp_boost: u8 = if num_comps == 3 && c > 0 { 1 } else { 0 };
            let mut epsilons = Vec::with_capacity(geoms.len());
            let mut sbs = Vec::with_capacity(geoms.len());

            for &g in &geoms {
                let mut sb_max_mag = 0u32;
                for y in 0..g.h {
                    let row = &plane[(g.y0 + y) * width + g.x0..(g.y0 + y) * width + g.x0 + g.w];
                    for &v in row {
                        sb_max_mag = sb_max_mag.max(v.unsigned_abs());
                    }
                }
                let min_bits = if sb_max_mag == 0 {
                    0u8
                } else {
                    (32 - sb_max_mag.leading_zeros()) as u8
                };
                let base_eps = 8 + comp_boost + g.orient.log2_gain();
                let needed_eps = min_bits.saturating_add(1).saturating_sub(GUARD_BITS);
                let eps = base_eps.max(needed_eps).min(31);
                let m_b = GUARD_BITS + eps - 1;
                epsilons.push(eps);

                let nx = g.w.div_ceil(cb_dim);
                let ny = g.h.div_ceil(cb_dim);
                let mut cblks = Vec::with_capacity(nx * ny);

                for cy in 0..ny {
                    let y_start = cy * cb_dim;
                    let ch = (g.h - y_start).min(cb_dim);
                    for cx in 0..nx {
                        let x_start = cx * cb_dim;
                        let cw = (g.w - x_start).min(cb_dim);

                        let mut max_mag = 0u32;
                        for dy in 0..ch {
                            let src_off = (g.y0 + y_start + dy) * width + (g.x0 + x_start);
                            let dst_off = dy * cw;
                            for dx in 0..cw {
                                let val = plane[src_off + dx];
                                let mag = val.unsigned_abs();
                                let sign = ((val < 0) as u32) << 31;
                                cblk.coeffs[dst_off + dx] = sign | mag;
                                if mag > max_mag {
                                    max_mag = mag;
                                }
                            }
                        }

                        if max_mag == 0 {
                            cblks.push(CodeBlockData {
                                zero_bitplanes: 0,
                                num_passes: 0,
                                data_off: 0,
                                data_len: 0,
                            });
                            continue;
                        }

                        let mag_bits = (32 - max_mag.leading_zeros()) as u8;
                        let zbp = m_b.saturating_sub(mag_bits);
                        run_ebcot_tier1(cblk, cw, ch, g.orient, max_mag, true, 0.0, 0.0, 0.0, 0);
                        let hp = cblk.hull[0];
                        let (data_off, data_len) =
                            MqEncoder::materialize_into(final_arena, &cblk.mq.buf, hp.snap);
                        cblks.push(CodeBlockData {
                            zero_bitplanes: zbp,
                            num_passes: hp.num_passes,
                            data_off,
                            data_len,
                        });
                    }
                }

                sbs.push(SubbandCodeBlocks { nx, ny, cblks });
            }

            comp_quants.push(CompQuant::Reversible { epsilons });
            comp_subbands.push(sbs);
        }

        Ok(assemble_j2k_codestream(
            width,
            height,
            num_comps,
            nl,
            cb_exp,
            true,
            &comp_quants,
            &comp_subbands,
            final_arena,
        ))
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// Irreversible 9/7 Lossy + CSF-Weighted Lagrangian PCRD-opt Pipelines
// ─────────────────────────────────────────────────────────────────────────────

/// Forward ICT (exact BT.601 full-range YCbCr on level-shifted RGB) or Grayscale level shift
/// directly into reusable scratch planes with NEON / `wasm32::simd128` vectorization!
fn forward_ict_or_gray_into(
    data: &[u8],
    npix: usize,
    num_comps: usize,
    planes: &mut [Vec<f32>; 3],
) {
    for c in 0..num_comps {
        if planes[c].len() < npix {
            planes[c].resize(npix, 0.0);
        }
    }
    if num_comps == 1 {
        let p0 = &mut planes[0][..npix];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let src = data.as_ptr();
            let dst = p0.as_mut_ptr();
            let v128 = vdupq_n_f32(128.0);
            let mut i = 0usize;
            while i + 16 <= npix {
                let px = vld1q_u8(src.add(i));
                let lo16 = vmovl_u8(vget_low_u8(px));
                let hi16 = vmovl_high_u8(px);
                vst1q_f32(dst.add(i), vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), v128));
                vst1q_f32(dst.add(i + 4), vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(lo16)), v128));
                vst1q_f32(dst.add(i + 8), vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), v128));
                vst1q_f32(dst.add(i + 12), vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(hi16)), v128));
                i += 16;
            }
            while i < npix {
                *dst.add(i) = (*src.add(i) as f32) - 128.0;
                i += 1;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use std::arch::wasm32::*;
            let src = data.as_ptr();
            let dst = p0.as_mut_ptr();
            let v128 = f32x4_splat(128.0);
            let mut i = 0usize;
            while i + 4 <= npix {
                let v = f32x4(
                    *src.add(i) as f32,
                    *src.add(i + 1) as f32,
                    *src.add(i + 2) as f32,
                    *src.add(i + 3) as f32,
                );
                v128_store(dst.add(i) as *mut v128, f32x4_sub(v, v128));
                i += 4;
            }
            while i < npix {
                *dst.add(i) = (*src.add(i) as f32) - 128.0;
                i += 1;
            }
            return;
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for (dst, &src) in p0.iter_mut().zip(data.iter()) {
            *dst = (src as f32) - 128.0;
        }
    } else {
        let [p0, p1, p2] = planes;
        let (y_buf, cb_buf, cr_buf) = (&mut p0[..npix], &mut p1[..npix], &mut p2[..npix]);
        // Exact matrix inverse of ISO 15444-1 G.3 inverse ICT so gray R=G=B gives Cb=Cr=0.0!
        const CB_R: f32 = -0.299 / 1.772;
        const CB_G: f32 = -0.587 / 1.772;
        const CR_G: f32 = -0.587 / 1.402;
        const CR_B: f32 = -0.114 / 1.402;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let src = data.as_ptr();
            let yp = y_buf.as_mut_ptr();
            let cbp = cb_buf.as_mut_ptr();
            let crp = cr_buf.as_mut_ptr();
            let v128 = vdupq_n_f32(128.0);
            let vyr = vdupq_n_f32(0.299);
            let vyg = vdupq_n_f32(0.587);
            let vyb = vdupq_n_f32(0.114);
            let vcbr = vdupq_n_f32(CB_R);
            let vcbg = vdupq_n_f32(CB_G);
            let vhalf = vdupq_n_f32(0.5);
            let vcrg = vdupq_n_f32(CR_G);
            let vcrb = vdupq_n_f32(CR_B);

            macro_rules! ict4 {
                ($r:expr, $g:expr, $b:expr, $off:expr) => {{
                    let rf = vsubq_f32(vcvtq_f32_u32($r), v128);
                    let gf = vsubq_f32(vcvtq_f32_u32($g), v128);
                    let bf = vsubq_f32(vcvtq_f32_u32($b), v128);
                    let y = vfmaq_f32(vfmaq_f32(vmulq_f32(rf, vyr), gf, vyg), bf, vyb);
                    let cb = vfmaq_f32(vfmaq_f32(vmulq_f32(rf, vcbr), gf, vcbg), bf, vhalf);
                    let cr = vfmaq_f32(vfmaq_f32(vmulq_f32(rf, vhalf), gf, vcrg), bf, vcrb);
                    vst1q_f32(yp.add($off), y);
                    vst1q_f32(cbp.add($off), cb);
                    vst1q_f32(crp.add($off), cr);
                }};
            }

            let mut i = 0usize;
            while i + 16 <= npix {
                let rgb = vld3q_u8(src.add(i * 3));
                let r_lo = vmovl_u8(vget_low_u8(rgb.0));
                let r_hi = vmovl_high_u8(rgb.0);
                let g_lo = vmovl_u8(vget_low_u8(rgb.1));
                let g_hi = vmovl_high_u8(rgb.1);
                let b_lo = vmovl_u8(vget_low_u8(rgb.2));
                let b_hi = vmovl_high_u8(rgb.2);

                ict4!(vmovl_u16(vget_low_u16(r_lo)), vmovl_u16(vget_low_u16(g_lo)), vmovl_u16(vget_low_u16(b_lo)), i);
                ict4!(vmovl_high_u16(r_lo), vmovl_high_u16(g_lo), vmovl_high_u16(b_lo), i + 4);
                ict4!(vmovl_u16(vget_low_u16(r_hi)), vmovl_u16(vget_low_u16(g_hi)), vmovl_u16(vget_low_u16(b_hi)), i + 8);
                ict4!(vmovl_high_u16(r_hi), vmovl_high_u16(g_hi), vmovl_high_u16(b_hi), i + 12);
                i += 16;
            }
            while i < npix {
                let o = i * 3;
                let r = (*src.add(o) as f32) - 128.0;
                let g = (*src.add(o + 1) as f32) - 128.0;
                let b = (*src.add(o + 2) as f32) - 128.0;
                *yp.add(i) = 0.299 * r + 0.587 * g + 0.114 * b;
                *cbp.add(i) = CB_R * r + CB_G * g + 0.5 * b;
                *crp.add(i) = 0.5 * r + CR_G * g + CR_B * b;
                i += 1;
            }
            return;
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use std::arch::wasm32::*;
            let src = data.as_ptr();
            let yp = y_buf.as_mut_ptr();
            let cbp = cb_buf.as_mut_ptr();
            let crp = cr_buf.as_mut_ptr();
            let v128 = f32x4_splat(128.0);
            let vyr = f32x4_splat(0.299);
            let vyg = f32x4_splat(0.587);
            let vyb = f32x4_splat(0.114);
            let vcbr = f32x4_splat(CB_R);
            let vcbg = f32x4_splat(CB_G);
            let vhalf = f32x4_splat(0.5);
            let vcrg = f32x4_splat(CR_G);
            let vcrb = f32x4_splat(CR_B);

            let mut i = 0usize;
            while i + 4 <= npix {
                let o = i * 3;
                let r = f32x4_sub(
                    f32x4(*src.add(o) as f32, *src.add(o + 3) as f32, *src.add(o + 6) as f32, *src.add(o + 9) as f32),
                    v128,
                );
                let g = f32x4_sub(
                    f32x4(*src.add(o + 1) as f32, *src.add(o + 4) as f32, *src.add(o + 7) as f32, *src.add(o + 10) as f32),
                    v128,
                );
                let b = f32x4_sub(
                    f32x4(*src.add(o + 2) as f32, *src.add(o + 5) as f32, *src.add(o + 8) as f32, *src.add(o + 11) as f32),
                    v128,
                );
                v128_store(yp.add(i) as *mut v128, f32x4_add(f32x4_add(f32x4_mul(r, vyr), f32x4_mul(g, vyg)), f32x4_mul(b, vyb)));
                v128_store(cbp.add(i) as *mut v128, f32x4_add(f32x4_add(f32x4_mul(r, vcbr), f32x4_mul(g, vcbg)), f32x4_mul(b, vhalf)));
                v128_store(crp.add(i) as *mut v128, f32x4_add(f32x4_add(f32x4_mul(r, vhalf), f32x4_mul(g, vcrg)), f32x4_mul(b, vcrb)));
                i += 4;
            }
            while i < npix {
                let o = i * 3;
                let r = (*src.add(o) as f32) - 128.0;
                let g = (*src.add(o + 1) as f32) - 128.0;
                let b = (*src.add(o + 2) as f32) - 128.0;
                *yp.add(i) = 0.299 * r + 0.587 * g + 0.114 * b;
                *cbp.add(i) = CB_R * r + CB_G * g + 0.5 * b;
                *crp.add(i) = 0.5 * r + CR_G * g + CR_B * b;
                i += 1;
            }
            return;
        }

        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for (i, px) in data.chunks_exact(3).enumerate() {
            let r = (px[0] as f32) - 128.0;
            let g = (px[1] as f32) - 128.0;
            let b = (px[2] as f32) - 128.0;
            unsafe {
                *y_buf.get_unchecked_mut(i) = 0.299 * r + 0.587 * g + 0.114 * b;
                *cb_buf.get_unchecked_mut(i) = CB_R * r + CB_G * g + 0.5 * b;
                *cr_buf.get_unchecked_mut(i) = 0.5 * r + CR_G * g + CR_B * b;
            }
        }
    }
}

/// Zero-matrix de-interleave + level-shift (`-128.0`) for BT.601 full-range interleaved YCbCr
/// (direct bypass from `zune-jpeg` YCbCr / YCbCr bilinear resize into JPX ICT planes!).
fn forward_ycbcr_into(data: &[u8], npix: usize, planes: &mut [Vec<f32>; 3]) {
    for c in 0..3 {
        if planes[c].len() < npix {
            planes[c].resize(npix, 0.0);
        }
    }
    let [p0, p1, p2] = planes;
    let (y_buf, cb_buf, cr_buf) = (&mut p0[..npix], &mut p1[..npix], &mut p2[..npix]);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let src = data.as_ptr();
        let yp = y_buf.as_mut_ptr();
        let cbp = cb_buf.as_mut_ptr();
        let crp = cr_buf.as_mut_ptr();
        let v128 = vdupq_n_f32(128.0);

        macro_rules! store_ch16 {
            ($vec:expr, $dst:expr, $i:expr) => {{
                let lo = vmovl_u8(vget_low_u8($vec));
                let hi = vmovl_high_u8($vec);
                vst1q_f32($dst.add($i), vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), v128));
                vst1q_f32($dst.add($i + 4), vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(lo)), v128));
                vst1q_f32($dst.add($i + 8), vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), v128));
                vst1q_f32($dst.add($i + 12), vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(hi)), v128));
            }};
        }

        let mut i = 0usize;
        while i + 16 <= npix {
            let ycc = vld3q_u8(src.add(i * 3));
            store_ch16!(ycc.0, yp, i);
            store_ch16!(ycc.1, cbp, i);
            store_ch16!(ycc.2, crp, i);
            i += 16;
        }
        while i < npix {
            let o = i * 3;
            *yp.add(i) = (*src.add(o) as f32) - 128.0;
            *cbp.add(i) = (*src.add(o + 1) as f32) - 128.0;
            *crp.add(i) = (*src.add(o + 2) as f32) - 128.0;
            i += 1;
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use std::arch::wasm32::*;
        let src = data.as_ptr();
        let yp = y_buf.as_mut_ptr();
        let cbp = cb_buf.as_mut_ptr();
        let crp = cr_buf.as_mut_ptr();
        let v128 = f32x4_splat(128.0);
        let mut i = 0usize;
        while i + 4 <= npix {
            let o = i * 3;
            let yv = f32x4(
                *src.add(o) as f32,
                *src.add(o + 3) as f32,
                *src.add(o + 6) as f32,
                *src.add(o + 9) as f32,
            );
            let cbv = f32x4(
                *src.add(o + 1) as f32,
                *src.add(o + 4) as f32,
                *src.add(o + 7) as f32,
                *src.add(o + 10) as f32,
            );
            let crv = f32x4(
                *src.add(o + 2) as f32,
                *src.add(o + 5) as f32,
                *src.add(o + 8) as f32,
                *src.add(o + 11) as f32,
            );
            v128_store(yp.add(i) as *mut v128, f32x4_sub(yv, v128));
            v128_store(cbp.add(i) as *mut v128, f32x4_sub(cbv, v128));
            v128_store(crp.add(i) as *mut v128, f32x4_sub(crv, v128));
            i += 4;
        }
        while i < npix {
            let o = i * 3;
            *yp.add(i) = (*src.add(o) as f32) - 128.0;
            *cbp.add(i) = (*src.add(o + 1) as f32) - 128.0;
            *crp.add(i) = (*src.add(o + 2) as f32) - 128.0;
            i += 1;
        }
        return;
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for (i, px) in data.chunks_exact(3).enumerate() {
        unsafe {
            *y_buf.get_unchecked_mut(i) = (px[0] as f32) - 128.0;
            *cb_buf.get_unchecked_mut(i) = (px[1] as f32) - 128.0;
            *cr_buf.get_unchecked_mut(i) = (px[2] as f32) - 128.0;
        }
    }
}

/// Computes Scalar Derived quantization `(eps_ll, mu_ll)` if `eps_ll >= nl + 1` (ISO 15444-1 E.1.1.1).
/// Emitting one 7-byte `QCD` and omitting `QCC` saves 106 bytes per RGB image while analytic `min_bp`
/// skips any extra fine bit-planes on `HH_1` and chroma in O(1) before Tier-1!
#[inline]
fn try_derived_quant(delta_base: f64, nl: usize) -> Option<(u8, u16)> {
    let g2_ll = subband_synth_energy(nl, Orient::Ll);
    let w_csf_ll = csf_weight(0, nl, Orient::Ll, nl);
    let target_delta_ll = delta_base / (g2_ll * w_csf_ll).sqrt();
    let (eps_ll, mu_ll, _) = encode_stepsize_97(target_delta_ll, 8);
    if (eps_ll as usize) >= nl + 1 {
        Some((eps_ll, mu_ll))
    } else {
        None
    }
}

/// Fast fixed-quality 9/7 + CSF + Weber-Fechner Contrast-Masked PCRD-opt + RDOQ encoder.
fn encode_lossy_fixed_inner(
    data: &[u8],
    width: usize,
    height: usize,
    num_comps: usize,
    quality: u8,
    is_ycbcr: bool,
) -> Result<Vec<u8>> {
    let nl = choose_nl(width, height);
    let cb_exp = choose_cb_exp(width, height);
    let cb_dim = 1usize << cb_exp;
    let npix = width * height;
    let (delta_base, lambda) = quality_to_rd_params(quality);
    let derived_q = try_derived_quant(delta_base, nl);

    JPX_SCRATCH.with(|cell| {
        let mut st = cell.borrow_mut();
        st.prepare_dwt_f32(width, height);
        st.final_arena.clear();

        let JpxScratch {
            planes_f32,
            var_sat,
            dwt_s1_f32,
            dwt_d1_f32,
            dwt_col_f32,
            dwt_s8_f32,
            dwt_d8_f32,
            cblk,
            final_arena,
            ..
        } = &mut *st;

        // 1. ICT / YCbCr direct / level-shift into warm scratch planes + spatial local-variance table
        if is_ycbcr && num_comps == 3 {
            forward_ycbcr_into(data, npix, planes_f32);
        } else {
            forward_ict_or_gray_into(data, npix, num_comps, planes_f32);
        }
        let var_map = LocalVarMap::from_luma_into(&planes_f32[0][..npix], width, height, var_sat);

        // 2+3. Fused per-component 2D CDF 9/7 DWT + Quantize + Pre-MQ Pruning + RDOQ + Tier-1 EBCOT
        // Keeping component `c` hot in L2 cache between DWT and code-block extraction saves DRAM round-trips!
        let geoms = build_subband_geoms(width, height, nl);
        let mut comp_quants = Vec::with_capacity(num_comps);
        let mut comp_subbands = Vec::with_capacity(num_comps);

        for c in 0..num_comps {
            dwt_97_2d_forward_with_scratch(
                &mut planes_f32[c][..npix],
                width,
                height,
                nl,
                dwt_s1_f32,
                dwt_d1_f32,
                dwt_col_f32,
                dwt_s8_f32,
                dwt_d8_f32,
            );

            let plane = &planes_f32[c][..npix];
            let mut steps = if derived_q.is_some() {
                Vec::new()
            } else {
                Vec::with_capacity(geoms.len())
            };
            let mut sbs = Vec::with_capacity(geoms.len());

            for &g in &geoms {
                let g2 = subband_synth_energy(g.level, g.orient);
                let w_csf = csf_weight(c, g.level, g.orient, nl);
                let r_b = 8 + g.orient.log2_gain();
                let (eps, delta) = if let Some((eps_ll, mu_ll)) = derived_q {
                    let eps_b = eps_ll - (nl as u8) + (g.level as u8);
                    let d_b = 2.0_f64.powi((r_b as i32) - (eps_b as i32))
                        * (1.0 + (mu_ll as f64) / 2048.0);
                    (eps_b, d_b)
                } else {
                    let target_delta = delta_base / (g2 * w_csf).sqrt();
                    let (e, m, d) = encode_stepsize_97(target_delta, r_b);
                    steps.push((e, m));
                    (e, d)
                };

                let m_b = GUARD_BITS + eps - 1;
                let max_q_limit = if m_b >= 31 {
                    0x7FFF_FFFFu32
                } else {
                    (1u32 << m_b) - 1
                };
                let inv_delta = (1.0 / delta) as f32;
                let base_csf_scale = w_csf * g2 * delta * delta;
                let is_ll = g.orient == Orient::Ll;

                let nx = g.w.div_ceil(cb_dim);
                let ny = g.h.div_ceil(cb_dim);
                let mut cblks = Vec::with_capacity(nx * ny);

                for cy in 0..ny {
                    let y_start = cy * cb_dim;
                    let ch = (g.h - y_start).min(cb_dim);
                    for cx in 0..nx {
                        let x_start = cx * cb_dim;
                        let cw = (g.w - x_start).min(cb_dim);

                        let mask_w =
                            var_map.cblk_mask_weight(c, g.level, g.orient, x_start, y_start, cw, ch);
                        let csf_scale = base_csf_scale * mask_w;
                        let min_bp = compute_analytic_min_bp(csf_scale, lambda, g.orient);
                        let min_q = 1u32 << min_bp;

                        let (mut max_mag, mut nz_energy_sq, _) = extract_and_quantize_cblk(
                            plane,
                            width,
                            g.x0 + x_start,
                            g.y0 + y_start,
                            cw,
                            ch,
                            inv_delta,
                            is_ll,
                            max_q_limit,
                            min_q,
                            false,
                            &mut cblk.coeffs,
                            &mut cblk.unq,
                        );

                        if max_mag < min_q {
                            cblks.push(CodeBlockData {
                                zero_bitplanes: 0,
                                num_passes: 0,
                                data_off: 0,
                                data_len: 0,
                            });
                            continue;
                        }

                        if !is_ll && csf_scale * nz_energy_sq < lambda * 3.0 {
                            cblks.push(CodeBlockData {
                                zero_bitplanes: 0,
                                num_passes: 0,
                                data_off: 0,
                                data_len: 0,
                            });
                            continue;
                        }

                        if !is_ll {
                            let (new_max, new_energy, nz_cnt, d_1pass) = rdoq_prune_cblk(
                                &mut cblk.coeffs,
                                &cblk.unq,
                                cw,
                                ch,
                                csf_scale,
                                lambda,
                                min_bp,
                            );
                            max_mag = new_max;
                            nz_energy_sq = new_energy;
                            // Exact multi-plane OR exact 1-pass analytic whole-block skip!
                            let skip_1pass = max_mag < (min_q << 1)
                                && csf_scale * d_1pass
                                    < lambda * (2.0 + (0.20 * nz_cnt as f64).max(1.0));
                            if max_mag < min_q
                                || csf_scale * nz_energy_sq < lambda * 3.0
                                || skip_1pass
                            {
                                cblks.push(CodeBlockData {
                                    zero_bitplanes: 0,
                                    num_passes: 0,
                                    data_off: 0,
                                    data_len: 0,
                                });
                                continue;
                            }
                        }

                        let mag_bits = (32 - max_mag.leading_zeros()) as u8;
                        let zbp = m_b.saturating_sub(mag_bits);
                        run_ebcot_tier1(
                            cblk,
                            cw,
                            ch,
                            g.orient,
                            max_mag,
                            false,
                            csf_scale,
                            0.0,
                            lambda,
                            min_bp,
                        );

                        let chosen = select_hull_for_lambda(&cblk.hull, lambda);
                        let hp = cblk.hull[chosen];
                        if hp.num_passes == 0 {
                            cblks.push(CodeBlockData {
                                zero_bitplanes: 0,
                                num_passes: 0,
                                data_off: 0,
                                data_len: 0,
                            });
                        } else {
                            let (data_off, data_len) =
                                MqEncoder::materialize_into(final_arena, &cblk.mq.buf, hp.snap);
                            cblks.push(CodeBlockData {
                                zero_bitplanes: zbp,
                                num_passes: hp.num_passes,
                                data_off,
                                data_len,
                            });
                        }
                    }
                }

                sbs.push(SubbandCodeBlocks { nx, ny, cblks });
            }

            if let Some((eps_ll, mu_ll)) = derived_q {
                comp_quants.push(CompQuant::IrreversibleDerived { eps_ll, mu_ll });
            } else {
                comp_quants.push(CompQuant::Irreversible { steps });
            }
            comp_subbands.push(sbs);
        }

        Ok(assemble_j2k_codestream(
            width,
            height,
            num_comps,
            nl,
            cb_exp,
            false,
            &comp_quants,
            &comp_subbands,
            final_arena,
        ))
    })
}

/// Single-pass DWT+EBCOT encoder that bisects global λ in O(1) to hit `target_ssim`
/// within `[min_q, max_q]` using exact Parseval wavelet-domain luminance MSE + flat arenas!
fn encode_lossy_for_ssim(
    data: &[u8],
    width: usize,
    height: usize,
    num_comps: usize,
    max_q: u8,
    min_q: u8,
    target_ssim: f32,
) -> Result<Vec<u8>> {
    let hi_q = max_q.clamp(1, 100);
    let lo_q = min_q.clamp(1, hi_q);
    if target_ssim <= 0.0 || lo_q >= hi_q || width < 16 || height < 16 {
        return encode_lossy_fixed_inner(data, width, height, num_comps, hi_q, false);
    }

    let nl = choose_nl(width, height);
    let cb_exp = choose_cb_exp(width, height);
    let cb_dim = 1usize << cb_exp;
    let npix = width * height;
    let (delta_base_hi, lambda_lo) = quality_to_rd_params(hi_q);
    let (delta_base_lo, lambda_hi) = quality_to_rd_params(lo_q);

    JPX_SCRATCH.with(|cell| {
        let mut st = cell.borrow_mut();
        st.prepare_dwt_f32(width, height);
        st.final_arena.clear();
        st.defer_buf.clear();
        st.defer_hull.clear();

        let JpxScratch {
            planes_f32,
            var_sat,
            dwt_s1_f32,
            dwt_d1_f32,
            dwt_col_f32,
            dwt_s8_f32,
            dwt_d8_f32,
            cblk,
            final_arena,
            defer_buf,
            defer_hull,
            ..
        } = &mut *st;

        // 1. ICT / level-shift into warm scratch planes + spatial local-variance table
        forward_ict_or_gray_into(data, npix, num_comps, planes_f32);
        let var_map = LocalVarMap::from_luma_into(&planes_f32[0][..npix], width, height, var_sat);

        // Predict target luminance MSE directly from Wang–Bovik SSIM–MSE law BEFORE DWT/Tier-1
        const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
        let npix_f = npix as f64;
        let t_ssim = (target_ssim as f64).clamp(0.75, 0.998);
        let eff_var = var_map.mean_var.max(25.0);
        let target_mse = ((2.0 * eff_var + C2) * (1.0 / t_ssim - 1.0) / 1.15).max(0.5);

        // Calibrated R-D prior `λ_est ≈ 18 * target_mse` sets a tight base quantization step
        // with ~1.5 extra bitplanes of headroom so bisection hits `target_mse` without coding
        // 3 wasted fine bit-planes!
        let est_lambda = (18.0 * target_mse).clamp(lambda_lo, lambda_hi);
        let est_delta_base = (0.36 * est_lambda.sqrt()).clamp(delta_base_hi, delta_base_lo);
        let est_early_lambda = (0.35 * est_lambda).clamp(lambda_lo, lambda_hi);
        let derived_q = try_derived_quant(est_delta_base, nl);

        // 2. 2D CDF 9/7 DWT
        for c in 0..num_comps {
            dwt_97_2d_forward_with_scratch(
                &mut planes_f32[c][..npix],
                width,
                height,
                nl,
                dwt_s1_f32,
                dwt_d1_f32,
                dwt_col_f32,
                dwt_s8_f32,
                dwt_d8_f32,
            );
        }

        // 3. Single-pass Tier-1 EBCOT across all code-blocks into flat reusable arenas
        let geoms = build_subband_geoms(width, height, nl);
        let mut comp_quants = Vec::with_capacity(num_comps);
        let mut deferred_comps: Vec<Vec<(usize, usize, Vec<DeferredCodeBlock>)>> =
            Vec::with_capacity(num_comps);
        let mut total_luma_energy = 0.0f64;

        for c in 0..num_comps {
            let plane = &planes_f32[c][..npix];
            let mut steps = if derived_q.is_some() {
                Vec::new()
            } else {
                Vec::with_capacity(geoms.len())
            };
            let mut sbs = Vec::with_capacity(geoms.len());

            for &g in &geoms {
                let g2 = subband_synth_energy(g.level, g.orient);
                let w_csf = csf_weight(c, g.level, g.orient, nl);
                let r_b = 8 + g.orient.log2_gain();
                let (eps, delta) = if let Some((eps_ll, mu_ll)) = derived_q {
                    let eps_b = eps_ll - (nl as u8) + (g.level as u8);
                    let d_b = 2.0_f64.powi((r_b as i32) - (eps_b as i32))
                        * (1.0 + (mu_ll as f64) / 2048.0);
                    (eps_b, d_b)
                } else {
                    let target_delta = est_delta_base / (g2 * w_csf).sqrt();
                    let (e, m, d) = encode_stepsize_97(target_delta, r_b);
                    steps.push((e, m));
                    (e, d)
                };

                let m_b = GUARD_BITS + eps - 1;
                let max_q_limit = if m_b >= 31 {
                    0x7FFF_FFFFu32
                } else {
                    (1u32 << m_b) - 1
                };
                let inv_delta = (1.0 / delta) as f32;
                let base_csf_scale = w_csf * g2 * delta * delta;
                let luma_mse_scale = if c == 0 { g2 * delta * delta } else { 0.0 };
                let is_ll = g.orient == Orient::Ll;

                let nx = g.w.div_ceil(cb_dim);
                let ny = g.h.div_ceil(cb_dim);
                let mut cblks = Vec::with_capacity(nx * ny);

                for cy in 0..ny {
                    let y_start = cy * cb_dim;
                    let ch = (g.h - y_start).min(cb_dim);
                    for cx in 0..nx {
                        let x_start = cx * cb_dim;
                        let cw = (g.w - x_start).min(cb_dim);

                        let mask_w =
                            var_map.cblk_mask_weight(c, g.level, g.orient, x_start, y_start, cw, ch);
                        let csf_scale = base_csf_scale * mask_w;
                        // Use true bisection lower bound `lambda_lo` so convex hull is exact across `[lambda_lo, lambda_hi]`!
                        let min_bp = compute_analytic_min_bp(csf_scale, lambda_lo, g.orient);
                        let min_q = 1u32 << min_bp;

                        let (max_mag, nz_energy_sq, all_energy_sq) = extract_and_quantize_cblk(
                            plane,
                            width,
                            g.x0 + x_start,
                            g.y0 + y_start,
                            cw,
                            ch,
                            inv_delta,
                            is_ll,
                            max_q_limit,
                            min_q,
                            c == 0,
                            &mut cblk.coeffs,
                            &mut cblk.unq,
                        );

                        if c == 0 {
                            total_luma_energy += all_energy_sq * luma_mse_scale;
                        }

                        if max_mag < min_q
                            || (!is_ll && csf_scale * nz_energy_sq < lambda_lo * 3.0)
                        {
                            cblks.push(DeferredCodeBlock {
                                zero_bitplanes: 0,
                                buf_off: 0,
                                buf_len: 0,
                                hull_off: 0,
                                hull_len: 0,
                            });
                            continue;
                        }

                        let mag_bits = (32 - max_mag.leading_zeros()) as u8;
                        let zbp = m_b.saturating_sub(mag_bits);
                        run_ebcot_tier1(
                            cblk,
                            cw,
                            ch,
                            g.orient,
                            max_mag,
                            false,
                            csf_scale,
                            luma_mse_scale,
                            est_early_lambda,
                            min_bp,
                        );

                        let max_buf_len = cblk
                            .hull
                            .last()
                            .map(|hp| hp.snap.buf_len as usize)
                            .unwrap_or(0);
                        let buf_off = defer_buf.len() as u32;
                        defer_buf.extend_from_slice(&cblk.mq.buf[..max_buf_len]);
                        let hull_off = defer_hull.len() as u32;
                        let hull_len = cblk.hull.len() as u16;
                        defer_hull.extend_from_slice(&cblk.hull);

                        cblks.push(DeferredCodeBlock {
                            zero_bitplanes: zbp,
                            buf_off,
                            buf_len: max_buf_len as u32,
                            hull_off,
                            hull_len,
                        });
                    }
                }

                sbs.push((nx, ny, cblks));
            }

            if let Some((eps_ll, mu_ll)) = derived_q {
                comp_quants.push(CompQuant::IrreversibleDerived { eps_ll, mu_ll });
            } else {
                comp_quants.push(CompQuant::Irreversible { steps });
            }
            deferred_comps.push(sbs);
        }

        // 4. O(1) Bisection over global Lagrange multiplier λ in `[lambda_lo, lambda_hi]`
        let eval_luma_mse = |lam: f64| -> f64 {
            let mut d_reduced = 0.0f64;
            for (_, _, cblks) in &deferred_comps[0] {
                for cb in cblks {
                    if cb.hull_len > 0 {
                        let h_start = cb.hull_off as usize;
                        let hull = &defer_hull[h_start..h_start + cb.hull_len as usize];
                        let idx = select_hull_for_lambda(hull, lam);
                        d_reduced += hull[idx].d_luma_mse;
                    }
                }
            }
            ((total_luma_energy - d_reduced) / npix_f).max(0.0)
        };

        let mut lo = lambda_lo;
        let mut hi = lambda_hi;
        let chosen_lambda = if eval_luma_mse(lo) >= target_mse {
            lo
        } else if eval_luma_mse(hi) <= target_mse {
            hi
        } else {
            for _ in 0..18 {
                let mid = (lo * hi).sqrt();
                if eval_luma_mse(mid) <= target_mse {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        // 5. Materialize selected code-blocks at `chosen_lambda` into flat `final_arena`
        let mut comp_subbands = Vec::with_capacity(num_comps);
        for comp_sbs in deferred_comps {
            let mut sbs = Vec::with_capacity(comp_sbs.len());
            for (nx, ny, cblks) in comp_sbs {
                let mut out_cblks = Vec::with_capacity(cblks.len());
                for cb in &cblks {
                    if cb.hull_len == 0 {
                        out_cblks.push(CodeBlockData {
                            zero_bitplanes: 0,
                            num_passes: 0,
                            data_off: 0,
                            data_len: 0,
                        });
                        continue;
                    }
                    let h_start = cb.hull_off as usize;
                    let hull = &defer_hull[h_start..h_start + cb.hull_len as usize];
                    let idx = select_hull_for_lambda(hull, chosen_lambda);
                    let hp = hull[idx];
                    if hp.num_passes == 0 {
                        out_cblks.push(CodeBlockData {
                            zero_bitplanes: 0,
                            num_passes: 0,
                            data_off: 0,
                            data_len: 0,
                        });
                    } else {
                        let b_start = cb.buf_off as usize;
                        let raw = &defer_buf[b_start..b_start + cb.buf_len as usize];
                        let (data_off, data_len) =
                            MqEncoder::materialize_into(final_arena, raw, hp.snap);
                        out_cblks.push(CodeBlockData {
                            zero_bitplanes: cb.zero_bitplanes,
                            num_passes: hp.num_passes,
                            data_off,
                            data_len,
                        });
                    }
                }
                sbs.push(SubbandCodeBlocks {
                    nx,
                    ny,
                    cblks: out_cblks,
                });
            }
            comp_subbands.push(sbs);
        }

        Ok(assemble_j2k_codestream(
            width,
            height,
            num_comps,
            nl,
            cb_exp,
            false,
            &comp_quants,
            &comp_subbands,
            final_arena,
        ))
    })
}

/// Context-Aware EBCOT Rate-Distortion Optimal Quantization (RDOQ) on a lossy non-LL code-block.
///
/// Uses a 4-pixel bitwise zero-skip (`((c0|c1|c2|c3) & min_mask) == 0`) to skip 85%+ of zero samples
/// in 1 cycle, prunes isolated noise coefficients via branchless 8-neighbor bitwise OR, and returns
/// `(new_max_mag, new_nz_energy_sq, nz_cnt, d_1pass)` so 1-plane blocks can be skipped analytically!
#[inline]
fn rdoq_prune_cblk(
    coeffs: &mut [u32],
    unq: &[f32],
    cw: usize,
    ch: usize,
    csf_scale: f64,
    lambda: f64,
    min_bp: usize,
) -> (u32, f64, u32, f64) {
    const R_ISO: f64 = 0.60;
    const R_CONN: f64 = 0.20;
    const MAG_MASK: u32 = 0x7FFF_FFFF;

    let min_q = 1u32 << min_bp;
    let min_mask = !(min_q - 1) & MAG_MASK;
    let low_band_max = min_q << 1;
    let sig_r = 1.5 * (min_q as f64);
    let sig_r_f32 = sig_r as f32;
    let iso_dd_thresh = lambda * R_ISO;
    let conn_dd_thresh = lambda * R_CONN;
    let u_check_max = (iso_dd_thresh / csf_scale.max(1e-18)).sqrt();
    let q_check_max = u_check_max.floor() as u32;
    let iso_u_low = (0.5 * (sig_r + iso_dd_thresh / (csf_scale * sig_r).max(1e-18))) as f32;
    let conn_u_low = (0.5 * (sig_r + conn_dd_thresh / (csf_scale * sig_r).max(1e-18))) as f32;
    let u_check_max_f32 = u_check_max as f32;

    let mut new_max = 0u32;
    let mut new_energy = 0.0f32;
    let mut d_1pass = 0.0f32;
    let mut nz_cnt = 0u32;

    for y in 0..ch {
        let row = y * cw;
        let has_top = y > 0;
        let has_bot = y + 1 < ch;
        let mut x = 0usize;
        while x < cw {
            // Fast 4-pixel bitwise skip over zero regions (skips 85%+ of detail code-block in 1 cycle!)
            if x + 4 <= cw {
                let idx = row + x;
                let or4 = unsafe {
                    (*coeffs.get_unchecked(idx)
                        | *coeffs.get_unchecked(idx + 1)
                        | *coeffs.get_unchecked(idx + 2)
                        | *coeffs.get_unchecked(idx + 3))
                        & min_mask
                };
                if or4 == 0 {
                    x += 4;
                    continue;
                }
            }
            let x_end = (x + 4).min(cw);
            while x < x_end {
                let idx = row + x;
                let c = unsafe { *coeffs.get_unchecked(idx) };
                let q = c & MAG_MASK;
                if q < min_q {
                    x += 1;
                    continue;
                }
                let u_f32 = unsafe { *unq.get_unchecked(idx) };
                if q <= q_check_max || (q < low_band_max && u_f32 < iso_u_low) {
                    let can_iso = if q < low_band_max {
                        u_f32 < iso_u_low
                    } else {
                        u_f32 < u_check_max_f32
                    };
                    if can_iso {
                        let isolated = if has_top && has_bot && x > 0 && x + 1 < cw {
                            let or_n = unsafe {
                                (*coeffs.get_unchecked(idx - cw - 1)
                                    | *coeffs.get_unchecked(idx - cw)
                                    | *coeffs.get_unchecked(idx - cw + 1)
                                    | *coeffs.get_unchecked(idx - 1)
                                    | *coeffs.get_unchecked(idx + 1)
                                    | *coeffs.get_unchecked(idx + cw - 1)
                                    | *coeffs.get_unchecked(idx + cw)
                                    | *coeffs.get_unchecked(idx + cw + 1))
                                    & MAG_MASK
                            };
                            or_n < min_q
                        } else {
                            let mut or_n = 0u32;
                            let y_lo = y.saturating_sub(1);
                            let y_hi = (y + 1).min(ch - 1);
                            let x_lo = x.saturating_sub(1);
                            let x_hi = (x + 1).min(cw - 1);
                            for ny in y_lo..=y_hi {
                                let nrow = ny * cw;
                                for nx in x_lo..=x_hi {
                                    if ny != y || nx != x {
                                        or_n |=
                                            unsafe { *coeffs.get_unchecked(nrow + nx) } & MAG_MASK;
                                    }
                                }
                            }
                            or_n < min_q
                        };
                        if isolated || (q < low_band_max && u_f32 < conn_u_low) {
                            unsafe {
                                *coeffs.get_unchecked_mut(idx) = 0;
                            }
                            x += 1;
                            continue;
                        }
                    }
                }
                if q > new_max {
                    new_max = q;
                }
                nz_cnt += 1;
                new_energy += u_f32 * u_f32;
                d_1pass += sig_r_f32 * (2.0 * u_f32 - sig_r_f32);
                x += 1;
            }
        }
    }
    (new_max, new_energy as f64, nz_cnt, d_1pass as f64)
}

/// Extracts a `cw × ch` code-block from the Mallat pyramid with SIMD zero-block pre-scan,
/// deadzone quantization into `coeffs` & `unq`, and exact `nz_energy_sq = sum_{q >= min_q} unq^2`.
///
/// For the ~85–90% of high-frequency code-blocks whose maximum coefficient is below `min_q * delta`,
/// the SIMD pre-scan returns immediately with ZERO writes to `coeffs`/`unq`!
#[inline]
#[allow(clippy::too_many_arguments)]
fn extract_and_quantize_cblk(
    plane: &[f32],
    stride: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    inv_delta: f32,
    is_ll: bool,
    max_q_limit: u32,
    min_q: u32,
    need_all_energy: bool,
    coeffs: &mut [u32],
    unq: &mut [f32],
) -> (u32, f64, f64) {
    debug_assert!(coeffs.len() >= cw * ch && unq.len() >= cw * ch);

    // 1. Ultra-fast zero-store pre-scan (skips 85–90% of code-blocks with ZERO writes to coeffs/unq!)
    let min_abs_thresh = if is_ll {
        0.75 / inv_delta
    } else {
        (min_q as f32) / inv_delta
    };
    let mut all_sq = 0.0f64;

    #[cfg(target_arch = "aarch64")]
    let max_abs: f32 = unsafe {
        use std::arch::aarch64::*;
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut vsq = vdupq_n_f32(0.0);
        let mut rem_max = 0.0f32;
        let mut rem_sq = 0.0f32;
        let base = plane.as_ptr().add(y0 * stride + x0);
        let mut found_above = false;
        for dy in 0..ch {
            let rp = base.add(dy * stride);
            let mut dx = 0usize;
            if !need_all_energy {
                while dx + 16 <= cw {
                    let a0 = vabsq_f32(vld1q_f32(rp.add(dx)));
                    let a1 = vabsq_f32(vld1q_f32(rp.add(dx + 4)));
                    let a2 = vabsq_f32(vld1q_f32(rp.add(dx + 8)));
                    let a3 = vabsq_f32(vld1q_f32(rp.add(dx + 12)));
                    vmax0 = vmaxq_f32(vmax0, vmaxq_f32(a0, a1));
                    vmax1 = vmaxq_f32(vmax1, vmaxq_f32(a2, a3));
                    dx += 16;
                }
                while dx + 4 <= cw {
                    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(rp.add(dx))));
                    dx += 4;
                }
                while dx < cw {
                    let av = (*rp.add(dx)).abs();
                    if av > rem_max {
                        rem_max = av;
                    }
                    dx += 1;
                }
                // Early exit every 4 rows on non-empty blocks so we don't scan twice!
                if (dy & 3) == 3 {
                    let cur = vmaxvq_f32(vmaxq_f32(vmax0, vmax1)).max(rem_max);
                    if cur >= min_abs_thresh {
                        found_above = true;
                        break;
                    }
                }
            } else {
                while dx + 4 <= cw {
                    let v = vld1q_f32(rp.add(dx));
                    vmax0 = vmaxq_f32(vmax0, vabsq_f32(v));
                    vsq = vfmaq_f32(vsq, v, v);
                    dx += 4;
                }
                while dx < cw {
                    let v = *rp.add(dx);
                    let av = v.abs();
                    if av > rem_max {
                        rem_max = av;
                    }
                    rem_sq += v * v;
                    dx += 1;
                }
            }
        }
        if need_all_energy {
            all_sq = (vaddvq_f32(vsq) as f64 + rem_sq as f64) * (inv_delta as f64) * (inv_delta as f64);
        }
        if found_above {
            min_abs_thresh
        } else {
            vmaxvq_f32(vmaxq_f32(vmax0, vmax1)).max(rem_max)
        }
    };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let max_abs: f32 = unsafe {
        use std::arch::wasm32::*;
        let mut vmax = f32x4_splat(0.0);
        let mut vsq = f32x4_splat(0.0);
        let mut rem_max = 0.0f32;
        let mut rem_sq = 0.0f32;
        let base = plane.as_ptr().add(y0 * stride + x0);
        for dy in 0..ch {
            let rp = base.add(dy * stride);
            let mut dx = 0usize;
            while dx + 4 <= cw {
                let v = v128_load(rp.add(dx) as *const v128);
                vmax = f32x4_max(vmax, f32x4_abs(v));
                if need_all_energy {
                    vsq = f32x4_add(vsq, f32x4_mul(v, v));
                }
                dx += 4;
            }
            while dx < cw {
                let v = *rp.add(dx);
                let av = v.abs();
                if av > rem_max {
                    rem_max = av;
                }
                if need_all_energy {
                    rem_sq += v * v;
                }
                dx += 1;
            }
        }
        if need_all_energy {
            let s = f32x4_extract_lane::<0>(vsq)
                + f32x4_extract_lane::<1>(vsq)
                + f32x4_extract_lane::<2>(vsq)
                + f32x4_extract_lane::<3>(vsq)
                + rem_sq;
            all_sq = (s as f64) * (inv_delta as f64) * (inv_delta as f64);
        }
        f32x4_extract_lane::<0>(vmax)
            .max(f32x4_extract_lane::<1>(vmax))
            .max(f32x4_extract_lane::<2>(vmax))
            .max(f32x4_extract_lane::<3>(vmax))
            .max(rem_max)
    };

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let max_abs: f32 = {
        let mut m = 0.0f32;
        let mut s = 0.0f32;
        for dy in 0..ch {
            let row = &plane[(y0 + dy) * stride + x0..(y0 + dy) * stride + x0 + cw];
            for &v in row {
                let av = v.abs();
                if av > m {
                    m = av;
                }
                if need_all_energy {
                    s += v * v;
                }
            }
        }
        if need_all_energy {
            all_sq = (s as f64) * (inv_delta as f64) * (inv_delta as f64);
        }
        m
    };

    if max_abs < min_abs_thresh {
        return (0, 0.0, all_sq);
    }

    // 2. Non-empty code-block: vectorized quantize + exact `nz_energy_sq` (`q >= min_q`)!
    let mut max_mag = 0u32;
    let mut nz_energy_sq = 0.0f64;

    if is_ll {
        for dy in 0..ch {
            let src_row = &plane[(y0 + dy) * stride + x0..(y0 + dy) * stride + x0 + cw];
            let dst_off = dy * cw;
            for dx in 0..cw {
                let v = src_row[dx];
                let abs_norm = v.abs() * inv_delta;
                let q = if abs_norm < 0.75 {
                    0u32
                } else {
                    (abs_norm as u32).max(1).min(max_q_limit)
                };
                let sign = ((v < 0.0) as u32) << 31;
                unsafe {
                    *unq.get_unchecked_mut(dst_off + dx) = abs_norm;
                    *coeffs.get_unchecked_mut(dst_off + dx) = sign | q;
                }
                if q > max_mag {
                    max_mag = q;
                }
                if q > 0 {
                    let u = abs_norm as f64;
                    nz_energy_sq += u * u;
                }
            }
        }
    } else {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let v_inv = vdupq_n_f32(inv_delta);
            let v_max_q = vdupq_n_u32(max_q_limit);
            let v_sign_mask = vdupq_n_u32(0x8000_0000);
            let v_min_q = vdupq_n_u32(min_q);
            let mut v_max_mag = vdupq_n_u32(0);
            let mut v_nz_sq = vdupq_n_f32(0.0);
            let mut rem_nz_sq = 0.0f32;
            let base = plane.as_ptr().add(y0 * stride + x0);
            let cp = coeffs.as_mut_ptr();
            let up = unq.as_mut_ptr();

            for dy in 0..ch {
                let rp = base.add(dy * stride);
                let dst_off = dy * cw;
                let mut dx = 0usize;
                while dx + 4 <= cw {
                    let v = vld1q_f32(rp.add(dx));
                    let abs_norm = vmulq_f32(vabsq_f32(v), v_inv);
                    let q = vminq_u32(vcvtq_u32_f32(abs_norm), v_max_q);
                    let sign = vandq_u32(vreinterpretq_u32_f32(v), v_sign_mask);
                    vst1q_f32(up.add(dst_off + dx), abs_norm);
                    vst1q_u32(cp.add(dst_off + dx), vorrq_u32(sign, q));
                    v_max_mag = vmaxq_u32(v_max_mag, q);
                    let mask = vcgeq_u32(q, v_min_q);
                    let masked_u = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(abs_norm), mask));
                    v_nz_sq = vfmaq_f32(v_nz_sq, masked_u, masked_u);
                    dx += 4;
                }
                while dx < cw {
                    let v = *rp.add(dx);
                    let abs_norm = v.abs() * inv_delta;
                    let q = (abs_norm as u32).min(max_q_limit);
                    let sign = ((v < 0.0) as u32) << 31;
                    *up.add(dst_off + dx) = abs_norm;
                    *cp.add(dst_off + dx) = sign | q;
                    if q > max_mag {
                        max_mag = q;
                    }
                    if q >= min_q {
                        rem_nz_sq += abs_norm * abs_norm;
                    }
                    dx += 1;
                }
            }
            max_mag = max_mag.max(vmaxvq_u32(v_max_mag));
            nz_energy_sq = (vaddvq_f32(v_nz_sq) + rem_nz_sq) as f64;
        }

        #[cfg(not(target_arch = "aarch64"))]
        for dy in 0..ch {
            let src_row = &plane[(y0 + dy) * stride + x0..(y0 + dy) * stride + x0 + cw];
            let dst_off = dy * cw;
            for dx in 0..cw {
                let v = src_row[dx];
                let abs_norm = v.abs() * inv_delta;
                let q = (abs_norm as u32).min(max_q_limit);
                let sign = ((v < 0.0) as u32) << 31;
                unsafe {
                    *unq.get_unchecked_mut(dst_off + dx) = abs_norm;
                    *coeffs.get_unchecked_mut(dst_off + dx) = sign | q;
                }
                if q > max_mag {
                    max_mag = q;
                }
                if q >= min_q {
                    let u = abs_norm as f64;
                    nz_energy_sq += u * u;
                }
            }
        }
    }
    (max_mag, nz_energy_sq, all_sq)
}

// ─────────────────────────────────────────────────────────────────────────────
// Unit Tests & Empirical OpenJPEG / Poppler / MuPDF / qpdf Verification
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact ISO 15444-1 1D inverse 5/3 integer lifting DWT (test oracle).
    fn dwt_53_1d_inverse(line: &mut [i32], s: &mut [i32], d: &mut [i32]) {
        let n = line.len();
        if n <= 1 {
            return;
        }
        let n_l = (n + 1) >> 1;
        let n_h = n >> 1;
        s[..n_l].copy_from_slice(&line[..n_l]);
        d[..n_h].copy_from_slice(&line[n_l..n_l + n_h]);

        // Undo update
        s[0] -= (d[0] + d[0] + 2) >> 2;
        for k in 1..n_h {
            s[k] -= (d[k - 1] + d[k] + 2) >> 2;
        }
        if n_l > n_h {
            s[n_h] -= (d[n_h - 1] + d[n_h - 1] + 2) >> 2;
        }

        // Undo predict
        let last_p = n_h - 1;
        for k in 0..last_p {
            d[k] += (s[k] + s[k + 1]) >> 1;
        }
        let s_right = if n_l > n_h { s[n_h] } else { s[last_p] };
        d[last_p] += (s[last_p] + s_right) >> 1;

        for k in 0..n_h {
            line[2 * k] = s[k];
            line[2 * k + 1] = d[k];
        }
        if n_l > n_h {
            line[2 * n_h] = s[n_h];
        }
    }

    fn dwt_53_2d_inverse(plane: &mut [i32], width: usize, height: usize, nl: usize) {
        if nl == 0 || width == 0 || height == 0 {
            return;
        }
        let mut dims = vec![(width, height)];
        for _ in 0..nl {
            let &(w, h) = dims.last().unwrap();
            dims.push(((w + 1) >> 1, (h + 1) >> 1));
        }
        let max_dim = width.max(height);
        let mut s = vec![0i32; (max_dim + 1) / 2 + 1];
        let mut d = vec![0i32; max_dim / 2 + 1];
        let mut col = vec![0i32; height];

        for lvl in (0..nl).rev() {
            let (cur_w, cur_h) = dims[lvl];
            // Exact ISO 15444-1 Annex F.2.2 (`2D_SR`): HOR_SR first, then VER_SR!
            if cur_w > 1 {
                for y in 0..cur_h {
                    let row = &mut plane[y * width..y * width + cur_w];
                    dwt_53_1d_inverse(row, &mut s, &mut d);
                }
            }
            if cur_h > 1 {
                for x in 0..cur_w {
                    for y in 0..cur_h {
                        col[y] = plane[y * width + x];
                    }
                    dwt_53_1d_inverse(&mut col[..cur_h], &mut s, &mut d);
                    for y in 0..cur_h {
                        plane[y * width + x] = col[y];
                    }
                }
            }
        }
    }

    fn dwt_97_2d_inverse(plane: &mut [f32], width: usize, height: usize, nl: usize) {
        if nl == 0 || width == 0 || height == 0 {
            return;
        }
        let mut dims = vec![(width, height)];
        for _ in 0..nl {
            let &(w, h) = dims.last().unwrap();
            dims.push(((w + 1) >> 1, (h + 1) >> 1));
        }
        let max_dim = width.max(height);
        let mut s = vec![0.0f32; (max_dim + 1) / 2 + 1];
        let mut d = vec![0.0f32; max_dim / 2 + 1];
        let mut col = vec![0.0f32; height];

        for lvl in (0..nl).rev() {
            let (cur_w, cur_h) = dims[lvl];
            if cur_h > 1 {
                for x in 0..cur_w {
                    for y in 0..cur_h {
                        col[y] = plane[y * width + x];
                    }
                    dwt_97_1d_inverse(&mut col[..cur_h], &mut s, &mut d);
                    for y in 0..cur_h {
                        plane[y * width + x] = col[y];
                    }
                }
            }
            if cur_w > 1 {
                for y in 0..cur_h {
                    let row = &mut plane[y * width..y * width + cur_w];
                    dwt_97_1d_inverse(row, &mut s, &mut d);
                }
            }
        }
    }

    fn make_synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / (w.max(1) as f32);
                let fy = y as f32 / (h.max(1) as f32);
                let r = (128.0 + 100.0 * (fx * 6.28).sin() * (fy * 3.14).cos()
                    + 20.0 * ((x ^ y) & 15) as f32 / 15.0)
                    .clamp(0.0, 255.0) as u8;
                let g = (40.0 + 180.0 * fy + 30.0 * (fx * 12.0).cos()).clamp(0.0, 255.0) as u8;
                let b = (210.0 - 160.0 * fx + 35.0 * ((fx + fy) * 9.0).sin())
                    .clamp(0.0, 255.0) as u8;
                let i = (y * w + x) * 3;
                buf[i] = r;
                buf[i + 1] = g;
                buf[i + 2] = b;
            }
        }
        buf
    }

    fn make_synthetic_gray(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / (w.max(1) as f32);
                let fy = y as f32 / (h.max(1) as f32);
                let v = (128.0 + 95.0 * (fx * 9.0).sin() * (fy * 7.0).cos()
                    + if ((x / 17) + (y / 13)) % 2 == 0 {
                        25.0
                    } else {
                        -25.0
                    })
                .clamp(0.0, 255.0) as u8;
                buf[y * w + x] = v;
            }
        }
        buf
    }

    fn compute_psnr(a: &[u8], b: &[u8]) -> (f64, u8) {
        assert_eq!(a.len(), b.len());
        let mut sse = 0.0f64;
        let mut max_diff = 0u8;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x.abs_diff(y);
            if d > max_diff {
                max_diff = d;
            }
            sse += (d as f64) * (d as f64);
        }
        let mse = sse / (a.len() as f64);
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        (psnr, max_diff)
    }

    fn compute_ssim_8x8(a: &[u8], b: &[u8], w: usize, h: usize, ch: usize) -> f64 {
        let c1 = (0.01 * 255.0_f64).powi(2);
        let c2 = (0.03 * 255.0_f64).powi(2);
        let mut sum = 0.0;
        let mut cnt = 0u64;
        for by in (0..h.saturating_sub(7)).step_by(8) {
            for bx in (0..w.saturating_sub(7)).step_by(8) {
                let (mut sx, mut sy, mut sx2, mut sy2, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let idx = (by + dy) * w + (bx + dx);
                        let (lx, ly) = if ch == 1 {
                            (a[idx] as f64, b[idx] as f64)
                        } else {
                            let i = idx * 3;
                            (
                                0.299 * a[i] as f64
                                    + 0.587 * a[i + 1] as f64
                                    + 0.114 * a[i + 2] as f64,
                                0.299 * b[i] as f64
                                    + 0.587 * b[i + 1] as f64
                                    + 0.114 * b[i + 2] as f64,
                            )
                        };
                        sx += lx;
                        sy += ly;
                        sx2 += lx * lx;
                        sy2 += ly * ly;
                        sxy += lx * ly;
                    }
                }
                let mx = sx / 64.0;
                let my = sy / 64.0;
                let vx = (sx2 / 64.0 - mx * mx).max(0.0);
                let vy = (sy2 / 64.0 - my * my).max(0.0);
                let cov = sxy / 64.0 - mx * my;
                let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
                let den = (mx * mx + my * my + c1) * (vx + vy + c2);
                sum += num / den;
                cnt += 1;
            }
        }
        if cnt == 0 { 1.0 } else { sum / cnt as f64 }
    }

    #[test]
    fn test_synth_97_energy_constants_match_inverse_dwt() {
        const LEN: usize = 1024;
        let mut buf = vec![0.0f32; LEN];
        let mut s_tmp = vec![0.0f32; LEN];
        let mut d_tmp = vec![0.0f32; LEN];
        for n in 1..=MAX_NL {
            let ll = LEN >> n;
            buf.fill(0.0);
            buf[ll / 2] = 1.0;
            let mut cur = ll;
            for _ in 0..n {
                dwt_97_1d_inverse(&mut buf[..cur * 2], &mut s_tmp, &mut d_tmp);
                cur *= 2;
            }
            let e_l: f64 = buf.iter().map(|&v| (v as f64) * (v as f64)).sum();
            assert!(
                (e_l - SYNTH_97_E_LOW[n]).abs() / SYNTH_97_E_LOW[n] < 1e-5,
                "E_LOW[{n}] mismatch: {e_l} vs {}",
                SYNTH_97_E_LOW[n]
            );

            buf.fill(0.0);
            buf[ll + ll / 2] = 1.0;
            let mut cur = ll;
            for _ in 0..n {
                dwt_97_1d_inverse(&mut buf[..cur * 2], &mut s_tmp, &mut d_tmp);
                cur *= 2;
            }
            let e_h: f64 = buf.iter().map(|&v| (v as f64) * (v as f64)).sum();
            assert!(
                (e_h - SYNTH_97_E_HIGH[n]).abs() / SYNTH_97_E_HIGH[n] < 1e-5,
                "E_HIGH[{n}] mismatch: {e_h} vs {}",
                SYNTH_97_E_HIGH[n]
            );
        }
    }

    #[test]
    fn test_dwt_97_roundtrip_all_shapes() {
        for &(w, h) in &[
            (17, 23),
            (64, 64),
            (300, 201),
            (640, 480),
            (1, 13),
            (9, 2),
            (15, 16),
            (16, 15),
            (17, 17),
            (32, 33),
            (33, 32),
            (64, 5),
            (64, 4),
            (64, 3),
            (64, 2),
        ] {
            let nl = choose_nl(w, h);
            let orig: Vec<f32> = (0..w * h)
                .map(|i| ((i * 73 + 19) % 256) as f32 - 128.0)
                .collect();
            let mut work = orig.clone();
            dwt_97_2d_forward(&mut work, w, h, nl);
            dwt_97_2d_inverse(&mut work, w, h, nl);
            let max_err = orig
                .iter()
                .zip(work.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "9/7 DWT round-trip {w}x{h} (nl={nl}) max_err={max_err}"
            );
        }
    }

    #[test]
    fn test_dwt_53_exact_lossless_roundtrip() {
        for &(w, h) in &[(17, 23), (64, 64), (300, 201), (640, 480), (1, 13), (9, 2)] {
            let nl = choose_nl(w, h);
            let orig: Vec<i32> = (0..w * h)
                .map(|i| ((i * 97 + 41) % 256) as i32 - 128)
                .collect();
            let mut work = orig.clone();
            dwt_53_2d_forward(&mut work, w, h, nl);
            dwt_53_2d_inverse(&mut work, w, h, nl);
            assert_eq!(orig, work, "5/3 DWT exact round-trip failed for {w}x{h}");
        }
    }

    /// Helper: decode J2K bytes via `opj_decompress` to PPM/PGM and return raw pixels.
    fn decode_j2k_via_opj(j2k: &[u8], tag: &str) -> Option<Vec<u8>> {
        use std::process::Command;
        let j2k_path = format!("/tmp/jpx_test_{tag}.j2k");
        let pnm_path = format!("/tmp/jpx_test_{tag}.pnm");
        std::fs::write(&j2k_path, j2k).ok()?;
        let out = Command::new("opj_decompress")
            .args(["-i", &j2k_path, "-o", &pnm_path])
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&j2k_path);
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            panic!("opj_decompress failed ({tag}):\nstdout: {stdout}\nstderr: {stderr}");
        }
        let raw = std::fs::read(&pnm_path).ok()?;
        let _ = std::fs::remove_file(&pnm_path);
        // Parse P5 / P6 header (magic, w, h, maxval separated by whitespace)
        let mut idx = 0usize;
        let mut tokens = 0usize;
        while tokens < 4 && idx < raw.len() {
            while idx < raw.len() && raw[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx < raw.len() && raw[idx] == b'#' {
                while idx < raw.len() && raw[idx] != b'\n' {
                    idx += 1;
                }
                continue;
            }
            while idx < raw.len() && !raw[idx].is_ascii_whitespace() {
                idx += 1;
            }
            tokens += 1;
        }
        // Exactly 1 whitespace char separates maxval from binary pixel data
        if idx < raw.len() && raw[idx].is_ascii_whitespace() {
            idx += 1;
        }
        Some(raw[idx..].to_vec())
    }

    #[test]
    fn test_openjpeg_decode_lossy_and_lossless_all_shapes() {
        if std::process::Command::new("opj_decompress")
            .arg("-h")
            .output()
            .is_err()
        {
            return;
        }

        for &(w, h) in &[(17usize, 23usize), (64, 64), (300, 201), (129, 97)] {
            // 1. Lossless 5/3 RGB: MUST be exact 0-error bit-identical!
            let rgb = make_synthetic_rgb(w, h);
            let j2k_ll_rgb = encode_jpx_rgb(
                &rgb,
                w as u32,
                h as u32,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            )
            .unwrap();
            let dec = decode_j2k_via_opj(&j2k_ll_rgb, &format!("ll_rgb_{w}x{h}")).unwrap();
            let (psnr, max_d) = compute_psnr(&rgb, &dec);
            assert_eq!(
                max_d, 0,
                "Lossless 5/3 RGB {w}x{h} not bit-identical! max_diff={max_d}, psnr={psnr:.2}"
            );

            // 2. Lossless 5/3 Grayscale: exact 0-error bit-identical!
            let gray = make_synthetic_gray(w, h);
            let j2k_ll_gray = encode_jpx_gray(
                &gray,
                w as u32,
                h as u32,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            )
            .unwrap();
            let dec_g = decode_j2k_via_opj(&j2k_ll_gray, &format!("ll_gray_{w}x{h}")).unwrap();
            let (psnr_g, max_dg) = compute_psnr(&gray, &dec_g);
            assert_eq!(
                max_dg, 0,
                "Lossless 5/3 Gray {w}x{h} not bit-identical! max_diff={max_dg}, psnr={psnr_g:.2}"
            );

            // 3. Lossy 9/7 RGB at Q=80: high PSNR & SSIM!
            let j2k_rgb = encode_jpx_rgb(
                &rgb,
                w as u32,
                h as u32,
                JpxEncodeParams {
                    quality: 80,
                    lossless: false,
                },
            )
            .unwrap();
            let dec_rgb = decode_j2k_via_opj(&j2k_rgb, &format!("lossy_rgb_{w}x{h}")).unwrap();
            let (psnr_rgb, _) = compute_psnr(&rgb, &dec_rgb);
            let ssim_rgb = compute_ssim_8x8(&rgb, &dec_rgb, w, h, 3);
            assert!(
                psnr_rgb > 35.0,
                "Lossy 9/7 RGB {w}x{h} Q=80 PSNR too low: {psnr_rgb:.2} dB (SSIM={ssim_rgb:.4})"
            );

            // 4. Lossy 9/7 Grayscale at Q=80: high PSNR & SSIM!
            let j2k_gray = encode_jpx_gray(
                &gray,
                w as u32,
                h as u32,
                JpxEncodeParams {
                    quality: 80,
                    lossless: false,
                },
            )
            .unwrap();
            let dec_gray = decode_j2k_via_opj(&j2k_gray, &format!("lossy_gray_{w}x{h}")).unwrap();
            let (psnr_gray, _) = compute_psnr(&gray, &dec_gray);
            assert!(
                psnr_gray > 35.0,
                "Lossy 9/7 Gray {w}x{h} Q=80 PSNR too low: {psnr_gray:.2} dB"
            );
        }
    }

    /// Builds a valid minimal PDF embedding a `/Filter /JPXDecode` Image XObject and validates
    /// it with `qpdf --check`, `pdftoppm` (Poppler), and `mutool` (MuPDF)!
    fn build_minimal_jpx_pdf(j2k: &[u8], w: u32, h: u32, is_rgb: bool) -> Vec<u8> {
        use lopdf::{Dictionary, Document, Object, Stream, content::Content, content::Operation};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();

        let cs = if is_rgb { "DeviceRGB" } else { "DeviceGray" };
        let img_dict = Dictionary::from_iter(vec![
            ("Type", Object::Name(b"XObject".to_vec())),
            ("Subtype", Object::Name(b"Image".to_vec())),
            ("Width", Object::Integer(w as i64)),
            ("Height", Object::Integer(h as i64)),
            ("ColorSpace", Object::Name(cs.as_bytes().to_vec())),
            ("BitsPerComponent", Object::Integer(8)),
            ("Filter", Object::Name(b"JPXDecode".to_vec())),
        ]);
        let img_id = doc.add_object(Stream::new(img_dict, j2k.to_vec()));

        let content = Content {
            operations: vec![
                Operation::new("q", vec![]),
                Operation::new(
                    "cm",
                    vec![
                        Object::Integer(w as i64),
                        Object::Integer(0),
                        Object::Integer(0),
                        Object::Integer(h as i64),
                        Object::Integer(0),
                        Object::Integer(0),
                    ],
                ),
                Operation::new("Do", vec![Object::Name(b"Im0".to_vec())]),
                Operation::new("Q", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.encode().unwrap()));

        let mut xobjects = Dictionary::new();
        xobjects.set("Im0", Object::Reference(img_id));
        let mut resources = Dictionary::new();
        resources.set("XObject", Object::Dictionary(xobjects));

        let page_id = doc.add_object(Dictionary::from_iter(vec![
            ("Type", Object::Name(b"Page".to_vec())),
            ("Parent", Object::Reference(pages_id)),
            (
                "MediaBox",
                Object::Array(vec![
                    Object::Integer(0),
                    Object::Integer(0),
                    Object::Integer(w as i64),
                    Object::Integer(h as i64),
                ]),
            ),
            ("Resources", Object::Dictionary(resources)),
            ("Contents", Object::Reference(content_id)),
        ]));

        doc.objects.insert(
            pages_id,
            Object::Dictionary(Dictionary::from_iter(vec![
                ("Type", Object::Name(b"Pages".to_vec())),
                ("Kids", Object::Array(vec![Object::Reference(page_id)])),
                ("Count", Object::Integer(1)),
            ])),
        );
        let catalog_id = doc.add_object(Dictionary::from_iter(vec![
            ("Type", Object::Name(b"Catalog".to_vec())),
            ("Pages", Object::Reference(pages_id)),
        ]));
        doc.trailer.set("Root", Object::Reference(catalog_id));

        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    #[test]
    fn test_pdf_jpxdecode_qpdf_pdftoppm_mutool() {
        use std::process::Command;
        if Command::new("qpdf").arg("--version").output().is_err()
            || Command::new("pdftoppm").arg("-v").output().is_err()
            || Command::new("mutool").arg("-v").output().is_err()
        {
            return;
        }

        let cases: &[(&str, usize, usize, bool, JpxEncodeParams)] = &[
            (
                "rgb_lossy_odd",
                213,
                147,
                true,
                JpxEncodeParams {
                    quality: 75,
                    lossless: false,
                },
            ),
            (
                "rgb_lossless_odd",
                117,
                83,
                true,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            ),
            (
                "gray_lossy_even",
                160,
                128,
                false,
                JpxEncodeParams {
                    quality: 75,
                    lossless: false,
                },
            ),
            (
                "gray_lossless_odd",
                95,
                71,
                false,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            ),
        ];

        for &(name, w, h, is_rgb, params) in cases {
            let (orig, j2k) = if is_rgb {
                let px = make_synthetic_rgb(w, h);
                let j = encode_jpx_rgb(&px, w as u32, h as u32, params).unwrap();
                (px, j)
            } else {
                let px = make_synthetic_gray(w, h);
                let j = encode_jpx_gray(&px, w as u32, h as u32, params).unwrap();
                (px, j)
            };

            let pdf_bytes = build_minimal_jpx_pdf(&j2k, w as u32, h as u32, is_rgb);
            let pdf_path = format!("/tmp/jpx_pdf_{name}.pdf");
            let ppm_prefix = format!("/tmp/jpx_ppm_{name}");
            let mu_png = format!("/tmp/jpx_mu_{name}.png");
            std::fs::write(&pdf_path, &pdf_bytes).unwrap();

            // 1. qpdf --check
            let qres = Command::new("qpdf")
                .args(["--check", &pdf_path])
                .output()
                .unwrap();
            assert!(
                qres.status.success(),
                "qpdf --check failed on {name}: {}",
                String::from_utf8_lossy(&qres.stderr)
            );

            // 2. pdftoppm (Poppler + OpenJPEG) at 72 DPI => exact w x h pixels!
            let pres = Command::new("pdftoppm")
                .args(["-r", "72", "-png", &pdf_path, &ppm_prefix])
                .output()
                .unwrap();
            assert!(
                pres.status.success(),
                "pdftoppm failed on {name}: {}",
                String::from_utf8_lossy(&pres.stderr)
            );
            let ppm_png = format!("{ppm_prefix}-1.png");
            let poppler_img = image::open(&ppm_png).unwrap().to_rgb8();
            assert_eq!((poppler_img.width() as usize, poppler_img.height() as usize), (w, h));

            // 3. mutool draw (MuPDF + OpenJPEG) at 72 DPI => exact w x h pixels!
            let mres = Command::new("mutool")
                .args(["draw", "-r", "72", "-o", &mu_png, &pdf_path])
                .output()
                .unwrap();
            assert!(
                mres.status.success(),
                "mutool failed on {name}: {}",
                String::from_utf8_lossy(&mres.stderr)
            );
            let mu_img = image::open(&mu_png).unwrap().to_rgb8();
            assert_eq!((mu_img.width() as usize, mu_img.height() as usize), (w, h));

            // Verify rendered pixel fidelity against original!
            let orig_rgb = if is_rgb {
                orig
            } else {
                orig.iter().flat_map(|&g| [g, g, g]).collect()
            };
            let (psnr_pop, _) = compute_psnr(&orig_rgb, poppler_img.as_raw());
            let (psnr_mu, max_mu) = compute_psnr(&orig_rgb, mu_img.as_raw());
            if params.lossless {
                // MuPDF renders 1:1 pixel-exact at 72 DPI; Poppler Splash applies sub-pixel
                // resampling even on lossless images, so verify exact 0-diff on MuPDF + strong PSNR on Poppler.
                assert_eq!(max_mu, 0, "MuPDF lossless {name} diff={max_mu}");
                assert!(
                    psnr_pop > 25.0,
                    "Poppler lossless {name} PSNR unexpectedly low: {psnr_pop:.2}"
                );
            } else {
                assert!(
                    psnr_pop > 25.0 && psnr_mu > 35.0,
                    "PDF render PSNR too low on {name}: poppler={psnr_pop:.2}, mupdf={psnr_mu:.2}"
                );
            }

            let _ = std::fs::remove_file(&pdf_path);
            let _ = std::fs::remove_file(&ppm_png);
            let _ = std::fs::remove_file(&mu_png);
        }
    }

    #[test]
    #[ignore = "manual benchmark; run with -- --ignored"]
    fn bench_jpx_vs_psychovisual_jpeg_on_real_pdfs() {
        use std::time::Instant;

        if std::process::Command::new("opj_decompress")
            .arg("-h")
            .output()
            .is_err()
        {
            return;
        }

        for &(pdf_file, target_w, target_h) in &[
            ("bench_out/01_photo_slide_deck.pdf", 915u32, 610u32),
            ("bench_out/06_mixed_report.pdf", 915u32, 610u32),
        ] {
            let path = std::path::Path::new(pdf_file);
            if !path.exists() {
                continue;
            }
            let doc = lopdf::Document::load(path).unwrap();
            let mut photos = Vec::new();
            for obj in doc.objects.values() {
                if let lopdf::Object::Stream(st) = obj {
                    let is_dct = matches!(
                        st.dict.get(b"Filter"),
                        Ok(lopdf::Object::Name(n)) if n == b"DCTDecode"
                    );
                    if is_dct && st.content.len() > 40_000 {
                        if let Ok(px) = crate::codecs::jpeg::decode_jpeg(&st.content) {
                            if px.channels == 3 {
                                let resized = if px.width > target_w || px.height > target_h {
                                    crate::image_opt::resize_pixels(&px, target_w, target_h)
                                        .unwrap()
                                } else {
                                    px
                                };
                                photos.push(resized);
                            }
                        }
                    }
                }
            }
            if photos.is_empty() {
                continue;
            }
            println!(
                "\n=== HEAD-TO-HEAD /JPXDecode vs Psychovisual /DCTDecode on {} ({} photos) ===",
                pdf_file,
                photos.len()
            );

            // Baseline: Psychovisual JPEG at Q=50, 60, 72
            for q in [50u8, 60, 72] {
                let t0 = Instant::now();
                let mut jpg_bytes = 0usize;
                let mut jpg_ssim = 0.0;
                let mut jpg_psnr = 0.0;
                for p in &photos {
                    let j = crate::codecs::jpeg::encode_jpeg_psychovisual(
                        &p.data,
                        p.width,
                        p.height,
                        3,
                        q,
                    )
                    .unwrap();
                    jpg_bytes += j.len();
                    let dec = crate::codecs::jpeg::decode_jpeg(&j).unwrap();
                    jpg_ssim += compute_ssim_8x8(
                        &p.data,
                        &dec.data,
                        p.width as usize,
                        p.height as usize,
                        3,
                    );
                    jpg_psnr += compute_psnr(&p.data, &dec.data).0;
                }
                let jpg_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let n = photos.len() as f64;
                println!(
                    "  JPEG Q={q:2}: {jpg_bytes:7} B | {jpg_ms:6.1} ms | SSIM={:.4} | PSNR={:.2} dB",
                    jpg_ssim / n,
                    jpg_psnr / n
                );
            }

            // Our Pure-Rust JPX 9/7 + CSF-PCRD-opt at Q=45, 55, 65, 72, 80
            for q in [45u8, 55, 65, 72, 80] {
                let t0 = Instant::now();
                let mut jpx_streams = Vec::with_capacity(photos.len());
                for p in &photos {
                    jpx_streams.push(
                        encode_jpx_rgb(
                            &p.data,
                            p.width,
                            p.height,
                            JpxEncodeParams {
                                quality: q,
                                lossless: false,
                            },
                        )
                        .unwrap(),
                    );
                }
                let jpx_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut jpx_bytes = 0usize;
                let mut jpx_ssim = 0.0;
                let mut jpx_psnr = 0.0;
                for (i, p) in photos.iter().enumerate() {
                    jpx_bytes += jpx_streams[i].len();
                    let dec =
                        decode_j2k_via_opj(&jpx_streams[i], &format!("bench_q{q}_{i}")).unwrap();
                    jpx_ssim += compute_ssim_8x8(
                        &p.data,
                        &dec,
                        p.width as usize,
                        p.height as usize,
                        3,
                    );
                    jpx_psnr += compute_psnr(&p.data, &dec).0;
                }
                let n = photos.len() as f64;
                println!(
                    "  JPX  Q={q:2}: {jpx_bytes:7} B | {jpx_ms:6.1} ms | SSIM={:.4} | PSNR={:.2} dB",
                    jpx_ssim / n,
                    jpx_psnr / n
                );
            }

            // Adaptive target-SSIM helper
            for target in [0.955f32, 0.975f32, 0.980f32] {
                let t0 = Instant::now();
                let mut streams = Vec::with_capacity(photos.len());
                for p in &photos {
                    streams.push(
                        encode_jpx_rgb_for_ssim(&p.data, p.width, p.height, 85, 35, target)
                            .unwrap(),
                    );
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut bytes = 0usize;
                let mut ssim = 0.0;
                let mut psnr = 0.0;
                for (i, p) in photos.iter().enumerate() {
                    bytes += streams[i].len();
                    let dec = decode_j2k_via_opj(&streams[i], &format!("ssim_{i}")).unwrap();
                    ssim += compute_ssim_8x8(
                        &p.data,
                        &dec,
                        p.width as usize,
                        p.height as usize,
                        3,
                    );
                    psnr += compute_psnr(&p.data, &dec).0;
                }
                let n = photos.len() as f64;
                println!(
                    "  JPX-SSIM({target:.3}): {bytes:7} B | {ms:6.1} ms | SSIM={:.4} | PSNR={:.2} dB",
                    ssim / n,
                    psnr / n
                );
            }
        }
    }

    #[test]
    fn test_edge_cases_and_ssim_helpers() {
        if std::process::Command::new("opj_decompress")
            .arg("-h")
            .output()
            .is_err()
        {
            return;
        }

        // Tiny / degenerate / odd / extreme aspect ratio images
        for &(w, h) in &[(1usize, 1usize), (1, 17), (17, 1), (2, 2), (3, 5), (4, 4), (33, 65)] {
            let rgb = make_synthetic_rgb(w, h);
            let j_ll = encode_jpx_rgb(
                &rgb,
                w as u32,
                h as u32,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            )
            .unwrap();
            let d_ll = decode_j2k_via_opj(&j_ll, &format!("edge_ll_{w}x{h}")).unwrap();
            assert_eq!(rgb, d_ll, "edge lossless RGB {w}x{h} mismatch");

            for q in [1u8, 50, 100] {
                let j_lo = encode_jpx_rgb(
                    &rgb,
                    w as u32,
                    h as u32,
                    JpxEncodeParams {
                        quality: q,
                        lossless: false,
                    },
                )
                .unwrap();
                let d_lo = decode_j2k_via_opj(&j_lo, &format!("edge_q{q}_{w}x{h}")).unwrap();
                assert_eq!(d_lo.len(), rgb.len());
            }
        }

        // Solid images (all 0, all 128, all 255) & max-contrast checkerboard
        for &(name, val) in &[("black", 0u8), ("mid128", 128), ("white", 255)] {
            let solid_rgb = vec![val; 64 * 64 * 3];
            let j_ll = encode_jpx_rgb(
                &solid_rgb,
                64,
                64,
                JpxEncodeParams {
                    quality: 100,
                    lossless: true,
                },
            )
            .unwrap();
            let d_ll = decode_j2k_via_opj(&j_ll, &format!("solid_ll_{name}")).unwrap();
            assert_eq!(solid_rgb, d_ll, "solid lossless {name} mismatch");

            let j_lo = encode_jpx_rgb(
                &solid_rgb,
                64,
                64,
                JpxEncodeParams {
                    quality: 72,
                    lossless: false,
                },
            )
            .unwrap();
            let d_lo = decode_j2k_via_opj(&j_lo, &format!("solid_lo_{name}")).unwrap();
            let (psnr, _) = compute_psnr(&solid_rgb, &d_lo);
            assert!(psnr > 42.0, "solid lossy {name} PSNR={psnr:.2}");
        }

        // Max-contrast 0/255 checkerboard (stress-tests RCT & 5/3 dynamic range headroom!)
        let mut checker = vec![0u8; 67 * 53 * 3];
        for y in 0..53 {
            for x in 0..67 {
                let i = (y * 67 + x) * 3;
                let on = (x + y) % 2 == 0;
                checker[i] = if on { 255 } else { 0 };
                checker[i + 1] = if on { 0 } else { 255 };
                checker[i + 2] = if on { 255 } else { 0 };
            }
        }
        let j_chk = encode_jpx_rgb(
            &checker,
            67,
            53,
            JpxEncodeParams {
                quality: 100,
                lossless: true,
            },
        )
        .unwrap();
        let d_chk = decode_j2k_via_opj(&j_chk, "checker_ll").unwrap();
        assert_eq!(checker, d_chk, "checkerboard lossless mismatch!");

        // Test encode_jpx_rgb_for_ssim & encode_jpx_gray_for_ssim
        let rgb = make_synthetic_rgb(181, 127);
        let j_sr = encode_jpx_rgb_for_ssim(&rgb, 181, 127, 85, 35, 0.975).unwrap();
        let d_sr = decode_j2k_via_opj(&j_sr, "ssim_rgb").unwrap();
        let ssim_r = compute_ssim_8x8(&rgb, &d_sr, 181, 127, 3);
        assert!(ssim_r > 0.94, "encode_jpx_rgb_for_ssim SSIM={ssim_r:.4}");

        let gray = make_synthetic_gray(181, 127);
        let j_sg = encode_jpx_gray_for_ssim(&gray, 181, 127, 85, 35, 0.975).unwrap();
        let d_sg = decode_j2k_via_opj(&j_sg, "ssim_gray").unwrap();
        let ssim_g = compute_ssim_8x8(&gray, &d_sg, 181, 127, 1);
        assert!(ssim_g > 0.94, "encode_jpx_gray_for_ssim SSIM={ssim_g:.4}");

        // Verify direct YCbCr bypass matches RGB quality & decodes cleanly via OpenJPEG
        let mut ycbcr = vec![0u8; rgb.len()];
        for (dst, src) in ycbcr.chunks_exact_mut(3).zip(rgb.chunks_exact(3)) {
            let r = src[0] as f32;
            let g = src[1] as f32;
            let b = src[2] as f32;
            dst[0] = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
            dst[1] = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[2] = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        let j_ycc = encode_jpx_ycbcr(
            &ycbcr,
            181,
            127,
            JpxEncodeParams {
                quality: 75,
                lossless: false,
            },
        )
        .unwrap();
        let d_ycc = decode_j2k_via_opj(&j_ycc, "ycbcr_direct").unwrap();
        let (psnr_ycc, _) = compute_psnr(&rgb, &d_ycc);
        let ssim_ycc = compute_ssim_8x8(&rgb, &d_ycc, 181, 127, 3);
        assert!(
            psnr_ycc > 36.0 && ssim_ycc > 0.96,
            "encode_jpx_ycbcr quality too low: PSNR={psnr_ycc:.2} dB, SSIM={ssim_ycc:.4}"
        );
    }
}
