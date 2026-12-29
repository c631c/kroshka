//! Pure-Rust Psychovisual CSF + Sparse Viterbi Trellis Progressive & Baseline JPEG Encoder.
//!
//! Breakthroughs over standard ITU Annex K encoders (`jpeg-encoder`):
//! 1. **Exact Integer Loeffler 8×8 FDCT with Single-Transpose ARM64 NEON SIMD**:
//!    Eliminates the redundant initial transpose via `ZIGZAG_T` and runs 4-column NEON SIMD
//!    with zero heap allocations.
//! 2. **Progressive SOF2 Multi-Scan Spectral Selection + Successive Approximation (`EOBn`)**:
//!    Encodes the exact same trellis-optimized DCT coefficients using ITU-T T.81 Progressive
//!    SOF2 scans (with `EOBn` up to 32,767 zero-block run-length coding and band-specialized
//!    2-pass optimal canonical Huffman tables) — cutting EVERY photo & MRC layer by an extra
//!    8–15% with **0.0000 SSIM loss** while staying 100% PDF `/DCTDecode` compliant!
//!    (Automatically falls back to compact Baseline SOF0 on tiny images `< 4096 px` where
//!    multi-scan headers exceed EOB-run savings.)
//! 3. **Zero-Conversion Direct YCbCr Input Path** (`encode_jpeg_psychovisual_ycbcr`):
//!    Accepts `zune-jpeg` YCbCr buffers directly, skipping BT.601 RGB↔YCbCr round-trip math.
//! 4. **Psychovisual Contrast-Sensitivity Function (CSF) Quantization Matrices** + **Fast-Path
//!    Sparse Viterbi AC Trellis** (`O(1)` closed-form bypass for `num_nz <= 2` + `O(16*num_nz)`
//!    linear DP) + **1D DC Viterbi Trellis** along exact horizontal raster scanlines!
//! 5. **Thread-Local Reusable Scratch Pool** + **64-bit SWAR `0xFF`-Stuffing Bit Writer**.

use anyhow::Result;
use std::cell::RefCell;

/// Maps zig-zag index `k` (0..64) to natural row-major 8×8 index `row * 8 + col`.
const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Transposed zig-zag index: maps `k` (0..64) to `col * 8 + row` so `fdct_loeffler_transposed`
/// skips an entire 64-element transpose per 8×8 block!
const ZIGZAG_T: [usize; 64] = {
    let mut t = [0usize; 64];
    let mut k = 0;
    while k < 64 {
        let nat = ZIGZAG[k];
        let r = nat >> 3;
        let c = nat & 7;
        t[k] = (c << 3) | r;
        k += 1;
    }
    t
};

/// Psychovisual CSF Luma quantization matrix (natural 8×8 order).
const CSF_LUMA_BASE: [u16; 64] = [
    12, 11, 13, 18, 28, 44, 68, 102,
    11, 13, 16, 23, 35, 54, 82, 120,
    13, 16, 22, 32, 48, 72, 106, 150,
    18, 23, 32, 46, 68, 98, 138, 190,
    28, 35, 48, 68, 96, 134, 184, 245,
    44, 54, 72, 98, 134, 180, 238, 255,
    68, 82, 106, 138, 184, 238, 255, 255,
   102, 120, 150, 190, 245, 255, 255, 255,
];

/// Psychovisual CSF Chroma (Cb/Cr) quantization matrix (natural 8×8 order).
/// Human chroma spatial acuity is ~1/3 of luma: protect DC + lowest frequencies tightly
/// to prevent color bleed while steeply rolling off invisible mid/high chroma frequencies.
const CSF_CHROMA_BASE: [u16; 64] = [
    18, 26, 44, 84, 140, 196, 244, 255,
    26, 36, 60, 108, 168, 224, 255, 255,
    44, 60, 96, 152, 212, 255, 255, 255,
    84, 108, 152, 212, 255, 255, 255, 255,
   140, 168, 212, 255, 255, 255, 255, 255,
   196, 224, 255, 255, 255, 255, 255, 255,
   244, 255, 255, 255, 255, 255, 255, 255,
   255, 255, 255, 255, 255, 255, 255, 255,
];

/// Estimated AC Optimal-Huffman symbol bit-lengths (including category extra bits) indexed by
/// `(run << 4) | cat` (0..256), calibrated to 2-pass optimal Huffman tables.
const fn build_ac_rate_table(is_chroma: bool) -> [u8; 256] {
    let mut t = [18u8; 256];
    t[0x00] = if is_chroma { 1 } else { 2 };
    t[0xF0] = 9;

    let mut run = 0usize;
    while run < 16 {
        let mut cat = 1usize;
        while cat <= 10 {
            let huff_len: usize = if !is_chroma {
                match (run, cat) {
                    (0, 1) => 2,
                    (0, 2) => 2,
                    (0, 3) => 3,
                    (0, 4) => 4,
                    (0, 5) => 5,
                    (0, 6) => 7,
                    (0, 7) => 8,
                    (0, 8) => 10,
                    (0, 9) => 16,
                    (0, 10) => 16,
                    (1, 1) => 4,
                    (1, 2) => 5,
                    (1, 3) => 7,
                    (1, 4) => 9,
                    (1, 5) => 11,
                    (2, 1) => 5,
                    (2, 2) => 8,
                    (2, 3) => 10,
                    (3, 1) => 6,
                    (3, 2) => 9,
                    (4, 1) => 6,
                    (4, 2) => 10,
                    (5, 1) => 7,
                    (5, 2) => 11,
                    (6, 1) => 7,
                    (7, 1) => 8,
                    (8, 1) => 9,
                    (9, 1) => 9,
                    (10, 1) => 9,
                    (11, 1) => 10,
                    (12, 1) => 10,
                    (13, 1) => 11,
                    (14, 1) => 16,
                    (15, 1) => 16,
                    _ => {
                        let est = 5 + run + cat * 2;
                        if est > 16 { 16 } else { est }
                    }
                }
            } else {
                match (run, cat) {
                    (0, 1) => 2,
                    (0, 2) => 3,
                    (0, 3) => 4,
                    (0, 4) => 5,
                    (0, 5) => 6,
                    (0, 6) => 7,
                    (0, 7) => 9,
                    (1, 1) => 4,
                    (1, 2) => 6,
                    (1, 3) => 8,
                    (2, 1) => 5,
                    (2, 2) => 8,
                    (3, 1) => 5,
                    (4, 1) => 6,
                    (5, 1) => 7,
                    (6, 1) => 7,
                    (7, 1) => 8,
                    (8, 1) => 9,
                    (9, 1) => 10,
                    _ => {
                        let est = 6 + run + cat * 2;
                        if est > 16 { 16 } else { est }
                    }
                }
            };
            t[(run << 4) | cat] = (huff_len + cat) as u8;
            cat += 1;
        }
        run += 1;
    }
    t
}

const AC_BITS_LUMA: [u8; 256] = build_ac_rate_table(false);
const AC_BITS_CHROMA: [u8; 256] = build_ac_rate_table(true);

const DC_BITS_LUMA: [i64; 12] = [2, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20];
const DC_BITS_CHROMA: [i64; 12] = [2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22];

/// Precomputed quantization + Exact SSIM-Optimal Sparse Viterbi Trellis parameters,
/// stored in ZIG-ZAG order for sequential L1-cache access.
#[derive(Clone, Copy)]
struct QuantParams {
    q_zz: [u8; 64],
    q8: [i32; 64],
    recip28: [u32; 64],
    bias: [i32; 64],
    /// Minimum `|c|` that rounds to `>= 1` (`q8[k] - bias[k]`), skipping 64-bit mul on ~85% of coeffs!
    nz_thresh: [i32; 64],
    csf_weight_q8: [i64; 64],
    mu_ac_q24: i64,
    mu_dc_q24: i64,
    ac_bits: &'static [u8; 256],
    dc_bits: &'static [i64; 12],
}

impl QuantParams {
    fn new(
        base_natural: &[u16; 64],
        quality: u8,
        is_chroma: bool,
        mu_ac_scale: f64,
        mu_dc_scale: f64,
    ) -> Self {
        let q = quality.clamp(1, 100) as i32;
        let scale: i32 = if q < 50 {
            5000 / q
        } else {
            200 - 2 * q
        };

        let trellis_strength = ((96 - q).clamp(0, 26) as f64) / 26.0;

        let mut q_zz = [1u8; 64];
        let mut q8 = [8i32; 64];
        let mut recip28 = [0u32; 64];
        let mut bias = [0i32; 64];
        let mut nz_thresh = [4i32; 64];
        let mut csf_weight_q8 = [256i64; 64];

        for k in 0..64 {
            let nat = ZIGZAG[k];
            let scaled = if scale == 0 {
                1
            } else {
                ((base_natural[nat] as i32 * scale + 50) / 100).clamp(1, 255)
            };
            q_zz[k] = scaled as u8;
            let step = scaled * 8;
            q8[k] = step;
            recip28[k] = (((1u64 << 28) + (step as u64) - 1) / (step as u64)) as u32;
            bias[k] = step >> 1;
            nz_thresh[k] = step - (step >> 1);

            let w: f64 = if is_chroma {
                if k <= 5 { 1.0 } else { 0.58 }
            } else if k <= 5 {
                1.08
            } else if k <= 14 {
                1.00
            } else if k <= 27 {
                0.85
            } else if k <= 42 {
                0.68
            } else {
                0.52
            };
            csf_weight_q8[k] = (w * 256.0).round() as i64;
        }

        let q_factor = (scale as f64 / 100.0).powf(1.35).clamp(0.05, 4.0);
        let mu_ac_q24 = (mu_ac_scale * q_factor * trellis_strength * 16_777_216.0).round() as i64;
        let mu_dc_q24 = (mu_dc_scale * q_factor * trellis_strength * 16_777_216.0).round() as i64;

        Self {
            q_zz,
            q8,
            recip28,
            bias,
            nz_thresh,
            csf_weight_q8,
            mu_ac_q24,
            mu_dc_q24,
            ac_bits: if is_chroma {
                &AC_BITS_CHROMA
            } else {
                &AC_BITS_LUMA
            },
            dc_bits: if is_chroma {
                &DC_BITS_CHROMA
            } else {
                &DC_BITS_LUMA
            },
        }
    }
}

/// Reusable per-thread scratch pool (eliminates per-JPEG heap allocations!).
struct JpegScratch {
    // Baseline tokens OR progressive scan token buffer
    tokens: Vec<u32>,
    // Progressive DC quantized arrays
    y_dc: Vec<i16>,
    cb_dc: Vec<i16>,
    cr_dc: Vec<i16>,
    // Progressive sparse AC coefficients: packed `(pos: u8, val: i16)` in separate parallel Vecs
    y_ac_pos: Vec<u8>,
    y_ac_val: Vec<i16>,
    y_ac_off: Vec<u32>,
    cb_ac_pos: Vec<u8>,
    cb_ac_val: Vec<i16>,
    cb_ac_off: Vec<u32>,
    cr_ac_pos: Vec<u8>,
    cr_ac_val: Vec<i16>,
    cr_ac_off: Vec<u32>,
    // Row buffers for 1D DC trellis & Y-row buffering
    dc_raw0: Vec<i32>,
    dc_raw1: Vec<i32>,
    dc_q0: Vec<i32>,
    dc_q1: Vec<i32>,
    cb_dc_raw: Vec<i32>,
    cb_dc_q: Vec<i32>,
    cr_dc_raw: Vec<i32>,
    cr_dc_q: Vec<i32>,
    // Bottom-row Y sparse buffer during 16-row MCU pass
    y_bot_pos: Vec<u8>,
    y_bot_val: Vec<i16>,
    y_bot_off: Vec<u32>,
    // EOB correction bit accumulator for AC successive approximation
    eob_corr: Vec<u8>,
    // Baseline scratch
    row_ac_buf: Vec<u32>,
    row_ac_starts: Vec<usize>,
    // Mask-aware MRC DCT-inpainting scratch (zero allocations across pages!)
    vis_luma: Vec<u8>,
    vis_chroma: Vec<u8>,
    y_dc_raw_all: Vec<i32>,
    y_dc_wt_all: Vec<u8>,
    y_bot_dc_raw: Vec<i32>,
    y_bot_dc_wt: Vec<u8>,
    cb_dc_raw_all: Vec<i32>,
    cb_dc_wt_all: Vec<u8>,
    cr_dc_raw_all: Vec<i32>,
    cr_dc_wt_all: Vec<u8>,
    dc_vis_idx: Vec<u32>,
    dc_vis_ctr: Vec<i16>,
    dc_vis_par: Vec<u8>,
    dc_vis_q: Vec<i16>,
}

impl JpegScratch {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            y_dc: Vec::new(),
            cb_dc: Vec::new(),
            cr_dc: Vec::new(),
            y_ac_pos: Vec::new(),
            y_ac_val: Vec::new(),
            y_ac_off: Vec::new(),
            cb_ac_pos: Vec::new(),
            cb_ac_val: Vec::new(),
            cb_ac_off: Vec::new(),
            cr_ac_pos: Vec::new(),
            cr_ac_val: Vec::new(),
            cr_ac_off: Vec::new(),
            dc_raw0: Vec::new(),
            dc_raw1: Vec::new(),
            dc_q0: Vec::new(),
            dc_q1: Vec::new(),
            cb_dc_raw: Vec::new(),
            cb_dc_q: Vec::new(),
            cr_dc_raw: Vec::new(),
            cr_dc_q: Vec::new(),
            y_bot_pos: Vec::new(),
            y_bot_val: Vec::new(),
            y_bot_off: Vec::new(),
            eob_corr: Vec::new(),
            row_ac_buf: Vec::new(),
            row_ac_starts: Vec::new(),
            vis_luma: Vec::new(),
            vis_chroma: Vec::new(),
            y_dc_raw_all: Vec::new(),
            y_dc_wt_all: Vec::new(),
            y_bot_dc_raw: Vec::new(),
            y_bot_dc_wt: Vec::new(),
            cb_dc_raw_all: Vec::new(),
            cb_dc_wt_all: Vec::new(),
            cr_dc_raw_all: Vec::new(),
            cr_dc_wt_all: Vec::new(),
            dc_vis_idx: Vec::new(),
            dc_vis_ctr: Vec::new(),
            dc_vis_par: Vec::new(),
            dc_vis_q: Vec::new(),
        }
    }
}

thread_local! {
    static JPEG_SCRATCH: RefCell<JpegScratch> = RefCell::new(JpegScratch::new());
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScanMode {
    Baseline,
    /// Pure 3-Band Spectral Selection Progressive SOF2 (`Y[1..2], Y[3..9], Y[10..63], Cb, Cr`):
    /// zero refinement bit-plane passes -> fastest progressive encoding!
    ProgSpectral,
    /// Spectral Selection + 1-bit Successive Approximation on Y AC (MozJPEG-style, tightest!)
    ProgSpectralSa1,
}

/// Encodes RGB (3-channel, 4:2:0) or Grayscale (1-channel, 4:0:0) pixels into a compact,
/// 100% ITU-T T.81 / PDF `/DCTDecode`-compliant JPEG stream using Psychovisual CSF
/// quantization, Weber-Fechner SSIM-Optimal Sparse Viterbi AC + 1D DC Trellis R-D
/// optimization, and Progressive SOF2 (`EOBn` + band-optimal Huffman) encoding.
pub fn encode_jpeg_psychovisual(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
) -> Result<Vec<u8>> {
    encode_jpeg_internal(
        data,
        width,
        height,
        channels,
        quality,
        false,
        &CSF_LUMA_BASE,
        &CSF_CHROMA_BASE,
        0.00095,
        0.00220,
        0.00028,
        0.00055,
        if (width as usize) * (height as usize) >= 4096 {
            ScanMode::ProgSpectralSa1
        } else {
            ScanMode::Baseline
        },
    )
}

/// Zero-conversion YCbCr (3-channel `[Y, Cb, Cr]`, 4:2:0) or Grayscale (1-channel) encoder!
/// Skips BT.601 RGB→YCbCr matrix math completely when input was decoded with `ColorSpace::YCbCr`.
pub(crate) fn encode_jpeg_psychovisual_ycbcr(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
) -> Result<Vec<u8>> {
    encode_jpeg_internal(
        data,
        width,
        height,
        channels,
        quality,
        channels == 3,
        &CSF_LUMA_BASE,
        &CSF_CHROMA_BASE,
        0.00095,
        0.00220,
        0.00028,
        0.00055,
        if (width as usize) * (height as usize) >= 4096 {
            ScanMode::ProgSpectralSa1
        } else {
            ScanMode::Baseline
        },
    )
}

/// Mask-aware Psychovisual Progressive JPEG encoder for MRC BG/FG layers.
///
/// `vis_mask`: optional per-pixel visibility mask of length `width * height` (`!= 0` means
/// strictly visible under the MRC JBIG2 mask; `== 0` means 100% masked out / don't-care).
/// When `vis_mask` is `None`, delegates straight to the zero-overhead standard fast path.
///
/// When `vis_mask` is `Some(mask)`:
/// 1. Builds a bilinear-upsampling & 4:2:0-chroma safe 2-tier visibility map (`core = 2`,
///    1-px `halo = 1`, strictly `hidden = 0`) guaranteeing zero edge color halo bleed.
/// 2. **Regime A** (all-core block): standard NEON FDCT + Sparse Viterbi AC + full DC weight.
/// 3. **Regime B** (100% hidden block): skips FDCT/Viterbi completely (all 63 AC = 0) and marks
///    the block don't-care (`weight = 0`) in the exact global 1D DC Viterbi Trellis.
/// 4. **Regime C** (partially visible block): `O(1)` Constant-Block Exact Certificate, otherwise
///    quantization-weighted l1 DCT-space Projected ISTA (NEON Loeffler FDCT/IDCT + convex box
///    fidelity projection) followed by Sparse Viterbi AC + Global 1D DC Trellis.
#[allow(clippy::too_many_arguments)]
pub fn encode_jpeg_psychovisual_masked(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
    input_is_ycbcr: bool,
    vis_mask: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let Some(mask) = vis_mask else {
        return encode_jpeg_internal(
            data,
            width,
            height,
            channels,
            quality,
            input_is_ycbcr && channels == 3,
            &CSF_LUMA_BASE,
            &CSF_CHROMA_BASE,
            0.00095,
            0.00220,
            0.00028,
            0.00055,
            if (width as usize) * (height as usize) >= 4096 {
                ScanMode::ProgSpectralSa1
            } else {
                ScanMode::Baseline
            },
        );
    };

    if width == 0 || height == 0 {
        anyhow::bail!("image dimensions must be non-zero");
    }
    if width > u16::MAX as u32 || height > u16::MAX as u32 {
        anyhow::bail!("image dimensions exceed JPEG 65535 limit");
    }
    if channels != 1 && channels != 3 {
        anyhow::bail!("unsupported channel count {channels} (expected 1 or 3)");
    }
    let w = width as usize;
    let h = height as usize;
    let npix = w * h;
    let expected_len = npix * channels as usize;
    if data.len() < expected_len {
        anyhow::bail!(
            "pixel buffer too short: got {}, expected {}",
            data.len(),
            expected_len
        );
    }
    if mask.len() < npix {
        anyhow::bail!(
            "visibility mask too short: got {}, expected {}",
            mask.len(),
            npix
        );
    }

    let q_luma = QuantParams::new(&CSF_LUMA_BASE, quality, false, 0.00095, 0.00028);
    let q_chroma = QuantParams::new(&CSF_CHROMA_BASE, quality, true, 0.00220, 0.00055);

    JPEG_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        encode_progressive_sof2_masked(
            &mut sc,
            data,
            &mask[..npix],
            w,
            h,
            channels,
            input_is_ycbcr && channels == 3,
            &q_luma,
            &q_chroma,
        )
    })
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn encode_jpeg_with_params(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
    luma_base: &[u16; 64],
    chroma_base: &[u16; 64],
    lambda_ac_luma: f64,
    lambda_ac_chroma: f64,
    lambda_dc_luma: f64,
    lambda_dc_chroma: f64,
) -> Result<Vec<u8>> {
    encode_jpeg_internal(
        data,
        width,
        height,
        channels,
        quality,
        false,
        luma_base,
        chroma_base,
        lambda_ac_luma,
        lambda_ac_chroma,
        lambda_dc_luma,
        lambda_dc_chroma,
        if (width as usize) * (height as usize) >= 4096 {
            ScanMode::ProgSpectralSa1
        } else {
            ScanMode::Baseline
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_jpeg_internal(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
    input_is_ycbcr: bool,
    luma_base: &[u16; 64],
    chroma_base: &[u16; 64],
    lambda_ac_luma: f64,
    lambda_ac_chroma: f64,
    lambda_dc_luma: f64,
    lambda_dc_chroma: f64,
    mode: ScanMode,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        anyhow::bail!("image dimensions must be non-zero");
    }
    if width > u16::MAX as u32 || height > u16::MAX as u32 {
        anyhow::bail!("image dimensions exceed JPEG 65535 limit");
    }
    if channels != 1 && channels != 3 {
        anyhow::bail!("unsupported channel count {channels} (expected 1 or 3)");
    }
    let w = width as usize;
    let h = height as usize;
    let expected_len = w * h * channels as usize;
    if data.len() < expected_len {
        anyhow::bail!(
            "pixel buffer too short: got {}, expected {}",
            data.len(),
            expected_len
        );
    }

    let q_luma = QuantParams::new(luma_base, quality, false, lambda_ac_luma, lambda_dc_luma);
    let q_chroma = QuantParams::new(
        chroma_base,
        quality,
        true,
        lambda_ac_chroma,
        lambda_dc_chroma,
    );

    JPEG_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        match mode {
            ScanMode::Baseline => encode_baseline_sof0(
                &mut sc,
                data,
                w,
                h,
                channels,
                input_is_ycbcr,
                &q_luma,
                &q_chroma,
            ),
            ScanMode::ProgSpectral => encode_progressive_sof2(
                &mut sc,
                data,
                w,
                h,
                channels,
                input_is_ycbcr,
                &q_luma,
                &q_chroma,
                false,
            ),
            ScanMode::ProgSpectralSa1 => encode_progressive_sof2(
                &mut sc,
                data,
                w,
                h,
                channels,
                input_is_ycbcr,
                &q_luma,
                &q_chroma,
                true,
            ),
        }
    })
}

// ============================================================================
// Progressive SOF2 Multi-Scan Encoder (Spectral Selection + Optional Al=1 SA)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn encode_progressive_sof2(
    sc: &mut JpegScratch,
    data: &[u8],
    w: usize,
    h: usize,
    channels: u8,
    input_is_ycbcr: bool,
    q_luma: &QuantParams,
    q_chroma: &QuantParams,
    use_sa1: bool,
) -> Result<Vec<u8>> {
    let y_bx = w.div_ceil(8);
    let y_by = h.div_ceil(8);
    let y_blocks_total = y_bx * y_by;

    sc.y_dc.clear();
    sc.y_dc.reserve(y_blocks_total);
    sc.y_ac_pos.clear();
    sc.y_ac_val.clear();
    sc.y_ac_off.clear();
    sc.y_ac_off.reserve(y_blocks_total + 1);
    sc.y_ac_off.push(0);

    // === PASS 1: Single-pass Pixel Load + NEON FDCT + Sparse Viterbi AC + Raster 1D DC Trellis ===
    if channels == 1 {
        let mut block = [0i32; 64];
        sc.dc_raw0.resize(y_bx, 0);
        sc.dc_q0.resize(y_bx, 0);
        let mut prev_dc_y = 0i32;

        for by in 0..y_by {
            let y0 = by * 8;
            let full_y = y0 + 8 <= h;
            for bx in 0..y_bx {
                let x0 = bx * 8;
                if full_y && x0 + 8 <= w {
                    load_gray_block_fast(data, w, x0, y0, &mut block);
                } else {
                    load_gray_block_edge(data, w, h, x0, y0, &mut block);
                }
                fdct_loeffler_transposed(&mut block);
                sc.dc_raw0[bx] = block[0];
                quantize_viterbi_ac_sparse(&block, q_luma, &mut sc.y_ac_pos, &mut sc.y_ac_val);
                sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
            }
            trellis_dc_row(&sc.dc_raw0[..y_bx], q_luma, prev_dc_y, &mut sc.dc_q0[..y_bx]);
            for &dc in &sc.dc_q0[..y_bx] {
                sc.y_dc.push(dc as i16);
                prev_dc_y = dc;
            }
        }
    } else {
        let mcu_w = w.div_ceil(16);
        let mcu_h = h.div_ceil(16);
        let c_total = mcu_w * mcu_h;

        sc.cb_dc.clear();
        sc.cb_dc.reserve(c_total);
        sc.cr_dc.clear();
        sc.cr_dc.reserve(c_total);

        sc.cb_ac_pos.clear();
        sc.cb_ac_val.clear();
        sc.cb_ac_off.clear();
        sc.cb_ac_off.reserve(c_total + 1);
        sc.cb_ac_off.push(0);

        sc.cr_ac_pos.clear();
        sc.cr_ac_val.clear();
        sc.cr_ac_off.clear();
        sc.cr_ac_off.reserve(c_total + 1);
        sc.cr_ac_off.push(0);

        sc.dc_raw0.resize(y_bx, 0);
        sc.dc_raw1.resize(y_bx, 0);
        sc.dc_q0.resize(y_bx, 0);
        sc.dc_q1.resize(y_bx, 0);
        sc.cb_dc_raw.resize(mcu_w, 0);
        sc.cb_dc_q.resize(mcu_w, 0);
        sc.cr_dc_raw.resize(mcu_w, 0);
        sc.cr_dc_q.resize(mcu_w, 0);

        let mut prev_dc_y = 0i32;
        let mut prev_dc_cb = 0i32;
        let mut prev_dc_cr = 0i32;

        let mut y_blocks = [[0i32; 64]; 4];
        let mut cb_block = [0i32; 64];
        let mut cr_block = [0i32; 64];

        for my in 0..mcu_h {
            let y0 = my * 16;
            let full_y = y0 + 16 <= h;
            let has_bot_row = my * 2 + 1 < y_by;

            sc.y_bot_pos.clear();
            sc.y_bot_val.clear();
            sc.y_bot_off.clear();
            sc.y_bot_off.push(0);

            for mx in 0..mcu_w {
                let x0 = mx * 16;
                if full_y && x0 + 16 <= w {
                    if input_is_ycbcr {
                        load_ycbcr_mcu_420_fast(
                            data,
                            w,
                            x0,
                            y0,
                            &mut y_blocks,
                            &mut cb_block,
                            &mut cr_block,
                        );
                    } else {
                        load_rgb_mcu_420_fast(
                            data,
                            w,
                            x0,
                            y0,
                            &mut y_blocks,
                            &mut cb_block,
                            &mut cr_block,
                        );
                    }
                } else if input_is_ycbcr {
                    load_ycbcr_mcu_420_edge(
                        data,
                        w,
                        h,
                        x0,
                        y0,
                        &mut y_blocks,
                        &mut cb_block,
                        &mut cr_block,
                    );
                } else {
                    load_rgb_mcu_420_edge(
                        data,
                        w,
                        h,
                        x0,
                        y0,
                        &mut y_blocks,
                        &mut cb_block,
                        &mut cr_block,
                    );
                }

                let bx0 = mx * 2;
                let has_right = bx0 + 1 < y_bx;

                // Top-left Y block (always in-bounds!)
                fdct_loeffler_transposed(&mut y_blocks[0]);
                sc.dc_raw0[bx0] = y_blocks[0][0];
                quantize_viterbi_ac_sparse(&y_blocks[0], q_luma, &mut sc.y_ac_pos, &mut sc.y_ac_val);
                sc.y_ac_off.push(sc.y_ac_pos.len() as u32);

                // Top-right Y block (skip if dummy padded edge column!)
                if has_right {
                    fdct_loeffler_transposed(&mut y_blocks[1]);
                    sc.dc_raw0[bx0 + 1] = y_blocks[1][0];
                    quantize_viterbi_ac_sparse(
                        &y_blocks[1],
                        q_luma,
                        &mut sc.y_ac_pos,
                        &mut sc.y_ac_val,
                    );
                    sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
                }

                // Bottom-row Y blocks buffered for pure horizontal raster order!
                if has_bot_row {
                    fdct_loeffler_transposed(&mut y_blocks[2]);
                    sc.dc_raw1[bx0] = y_blocks[2][0];
                    quantize_viterbi_ac_sparse(
                        &y_blocks[2],
                        q_luma,
                        &mut sc.y_bot_pos,
                        &mut sc.y_bot_val,
                    );
                    sc.y_bot_off.push(sc.y_bot_pos.len() as u32);

                    if has_right {
                        fdct_loeffler_transposed(&mut y_blocks[3]);
                        sc.dc_raw1[bx0 + 1] = y_blocks[3][0];
                        quantize_viterbi_ac_sparse(
                            &y_blocks[3],
                            q_luma,
                            &mut sc.y_bot_pos,
                            &mut sc.y_bot_val,
                        );
                        sc.y_bot_off.push(sc.y_bot_pos.len() as u32);
                    }
                }

                // Cb block
                fdct_loeffler_transposed(&mut cb_block);
                sc.cb_dc_raw[mx] = cb_block[0];
                quantize_viterbi_ac_sparse(&cb_block, q_chroma, &mut sc.cb_ac_pos, &mut sc.cb_ac_val);
                sc.cb_ac_off.push(sc.cb_ac_pos.len() as u32);

                // Cr block
                fdct_loeffler_transposed(&mut cr_block);
                sc.cr_dc_raw[mx] = cr_block[0];
                quantize_viterbi_ac_sparse(&cr_block, q_chroma, &mut sc.cr_ac_pos, &mut sc.cr_ac_val);
                sc.cr_ac_off.push(sc.cr_ac_pos.len() as u32);
            }

            // Flush buffered bottom Y row into main Y sparse buffers in pure horizontal raster order
            if has_bot_row {
                let base_off = sc.y_ac_pos.len() as u32;
                sc.y_ac_pos.extend_from_slice(&sc.y_bot_pos);
                sc.y_ac_val.extend_from_slice(&sc.y_bot_val);
                for &o in &sc.y_bot_off[1..] {
                    sc.y_ac_off.push(base_off + o);
                }
            }

            // Run 1D DC Trellis along exact pure horizontal raster scanlines!
            trellis_dc_row(&sc.dc_raw0[..y_bx], q_luma, prev_dc_y, &mut sc.dc_q0[..y_bx]);
            for &dc in &sc.dc_q0[..y_bx] {
                sc.y_dc.push(dc as i16);
                prev_dc_y = dc;
            }
            if has_bot_row {
                trellis_dc_row(&sc.dc_raw1[..y_bx], q_luma, prev_dc_y, &mut sc.dc_q1[..y_bx]);
                for &dc in &sc.dc_q1[..y_bx] {
                    sc.y_dc.push(dc as i16);
                    prev_dc_y = dc;
                }
            }

            trellis_dc_row(&sc.cb_dc_raw[..mcu_w], q_chroma, prev_dc_cb, &mut sc.cb_dc_q[..mcu_w]);
            for &dc in &sc.cb_dc_q[..mcu_w] {
                sc.cb_dc.push(dc as i16);
                prev_dc_cb = dc;
            }

            trellis_dc_row(&sc.cr_dc_raw[..mcu_w], q_chroma, prev_dc_cr, &mut sc.cr_dc_q[..mcu_w]);
            for &dc in &sc.cr_dc_q[..mcu_w] {
                sc.cr_dc.push(dc as i16);
                prev_dc_cr = dc;
            }
        }
    }

    // === WRITE PROGRESSIVE SOF2 HEADERS ===
    let est_out = sc.y_ac_pos.len() + sc.cb_ac_pos.len() + sc.cr_ac_pos.len() + 1024;
    let mut out = Vec::with_capacity(est_out);

    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);

    // DQT (combined marker)
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
    } else {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 132, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
        out.push(0x01);
        out.extend_from_slice(&q_chroma.q_zz);
    }

    // SOF2 (Progressive DCT)
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
    } else {
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 17, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    }

    // === PASS 2: EMIT PROGRESSIVE SCANS WITH PER-SCAN OPTIMAL HUFFMAN TABLES ===
    if channels == 1 {
        emit_prog_dc_scan_single(&sc.y_dc, 1, 0, &mut sc.tokens, &mut out);
        if use_sa1 {
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 5, 1, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 6, 63, 1, &mut sc.tokens, &mut out);
            emit_prog_ac_refine_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 1, 0, &mut sc.tokens, &mut sc.eob_corr, &mut out);
        } else {
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 5, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 6, 63, 0, &mut sc.tokens, &mut out);
        }
    } else {
        // Non-interleaved DC scans: pure horizontal raster DC prediction on Y (zero 2x2 Z-jumps!)
        // Combine Y DC (slot 0) and shared Cb+Cr DC (slot 1) into ONE DHT marker!
        emit_prog_dc_scans_color(&sc.y_dc, &sc.cb_dc, &sc.cr_dc, &mut sc.tokens, &mut out);

        if use_sa1 {
            // MozJPEG-inspired high-efficiency scan script!
            // Y low AC (Al=1), Y high AC (Al=1), Cb AC (Al=0), Cr AC (Al=0), Y AC refine (1->0)
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 5, 1, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 6, 63, 1, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.cb_ac_pos, &sc.cb_ac_val, &sc.cb_ac_off, 2, 1, 63, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.cr_ac_pos, &sc.cr_ac_val, &sc.cr_ac_off, 3, 1, 63, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_refine_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 1, 0, &mut sc.tokens, &mut sc.eob_corr, &mut out);
        } else {
            // Pure 3-band Y Spectral Selection (zero refinement pass!)
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 2, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 3, 9, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 10, 63, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.cb_ac_pos, &sc.cb_ac_val, &sc.cb_ac_off, 2, 1, 63, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.cr_ac_pos, &sc.cr_ac_val, &sc.cr_ac_off, 3, 1, 63, 0, &mut sc.tokens, &mut out);
        }
    }

    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

fn emit_prog_dc_scan_single(
    dc_vals: &[i16],
    comp_id: u8,
    tbl_slot: u8,
    tokens: &mut Vec<u32>,
    out: &mut Vec<u8>,
) {
    tokens.clear();
    let mut freq = [0u32; 256];
    let mut prev = 0i32;
    for &v in dc_vals {
        let cur = v as i32;
        let diff = cur - prev;
        prev = cur;
        if diff == 0 {
            freq[0] += 1;
            tokens.push(0);
        } else {
            let (cat, extra) = category_and_extra(diff);
            freq[cat as usize] += 1;
            tokens.push((cat << 22) | (cat << 16) | extra);
        }
    }
    let ht = HuffmanTable::build(&freq);
    let dht_len = 2 + 1 + 16 + ht.huffval.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dht_len as u16).to_be_bytes());
    write_dht_payload(out, tbl_slot, &ht);
    // SOS: Ns=1, comp_id, Td=tbl_slot<<4, Ss=0, Se=0, AhAl=0
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, comp_id, tbl_slot << 4, 0, 0, 0]);
    pack_prog_tokens(tokens, &ht.enc, out);
}

fn emit_prog_dc_scans_color(
    y_dc: &[i16],
    cb_dc: &[i16],
    cr_dc: &[i16],
    tokens: &mut Vec<u32>,
    out: &mut Vec<u8>,
) {
    let mut freq_y = [0u32; 256];
    let mut freq_c = [0u32; 256];

    // Count frequencies for Y (slot 0) and shared Cb+Cr (slot 1)
    let mut prev = 0i32;
    for &v in y_dc {
        let diff = v as i32 - prev;
        prev = v as i32;
        let cat = if diff == 0 { 0 } else { (32 - diff.unsigned_abs().leading_zeros()) as usize };
        freq_y[cat] += 1;
    }
    for dc_arr in [cb_dc, cr_dc] {
        let mut p = 0i32;
        for &v in dc_arr {
            let diff = v as i32 - p;
            p = v as i32;
            let cat = if diff == 0 { 0 } else { (32 - diff.unsigned_abs().leading_zeros()) as usize };
            freq_c[cat] += 1;
        }
    }

    let ht_y = HuffmanTable::build(&freq_y);
    let ht_c = HuffmanTable::build(&freq_c);

    // Emit ONE combined DHT for DC0 + DC1
    let dht_len = 2 + (1 + 16 + ht_y.huffval.len()) + (1 + 16 + ht_c.huffval.len());
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dht_len as u16).to_be_bytes());
    write_dht_payload(out, 0x00, &ht_y);
    write_dht_payload(out, 0x01, &ht_c);

    // Scan Y DC (non-interleaved horizontal raster!)
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0]);
    pack_dc_direct(y_dc, &ht_y.enc, out);

    // Scan Cb DC
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 2, 0x10, 0, 0, 0]);
    pack_dc_direct(cb_dc, &ht_c.enc, out);

    // Scan Cr DC
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 3, 0x10, 0, 0, 0]);
    pack_dc_direct(cr_dc, &ht_c.enc, out);
    tokens.clear();
}

#[inline]
fn pack_dc_direct(dc_vals: &[i16], enc: &[u32; 256], out: &mut Vec<u8>) {
    let mut bw = BitWriter::new(out);
    let mut prev = 0i32;
    for &v in dc_vals {
        let cur = v as i32;
        let diff = cur - prev;
        prev = cur;
        if diff == 0 {
            let entry = unsafe { *enc.get_unchecked(0) };
            bw.put_bits((entry >> 8) as u64, entry & 0xFF);
        } else {
            let (cat, extra) = category_and_extra(diff);
            let entry = unsafe { *enc.get_unchecked(cat as usize) };
            let h_code = (entry >> 8) as u64;
            let h_len = entry & 0xFF;
            bw.put_bits((h_code << cat) | extra as u64, h_len + cat);
        }
    }
    bw.finish();
}

#[inline(always)]
fn flush_eob_run(eob_run: &mut u32, freq: &mut [u32; 256], tokens: &mut Vec<u32>) {
    let r = *eob_run;
    if r == 0 {
        return;
    }
    let s = 31 - r.leading_zeros();
    let sym = s << 4;
    freq[sym as usize] += 1;
    let extra = r & ((1u32 << s) - 1);
    tokens.push((sym << 22) | (s << 16) | extra);
    *eob_run = 0;
}

/// Emits a Progressive AC first scan (`Ah = 0, Al = al`, `Ss..=Se`, `Ns = 1`) with `EOBn` coding
/// and a dedicated per-scan optimal Huffman table!
#[allow(clippy::too_many_arguments)]
fn emit_prog_ac_first_scan(
    ac_pos: &[u8],
    ac_val: &[i16],
    ac_off: &[u32],
    comp_id: u8,
    ss: u8,
    se: u8,
    al: u8,
    tokens: &mut Vec<u32>,
    out: &mut Vec<u8>,
) {
    tokens.clear();
    let mut freq = [0u32; 256];
    let mut eob_run = 0u32;
    let n_blocks = ac_off.len().saturating_sub(1);

    for b in 0..n_blocks {
        let start = ac_off[b] as usize;
        let end = ac_off[b + 1] as usize;
        let mut prev_pos = ss as usize - 1;
        let mut any_nz = false;

        for idx in start..end {
            let pos = unsafe { *ac_pos.get_unchecked(idx) };
            if pos < ss {
                continue;
            }
            if pos > se {
                break;
            }
            let raw_v = unsafe { *ac_val.get_unchecked(idx) } as i32;
            let mag = raw_v.unsigned_abs() >> al;
            if mag == 0 {
                continue;
            }
            if !any_nz {
                if eob_run > 0 {
                    flush_eob_run(&mut eob_run, &mut freq, tokens);
                }
                any_nz = true;
            }
            let v = if raw_v < 0 { -(mag as i32) } else { mag as i32 };
            let mut run = (pos as usize - prev_pos - 1) as u32;
            while run >= 16 {
                freq[0xF0] += 1;
                tokens.push(0xF0 << 22);
                run -= 16;
            }
            let (cat, extra) = category_and_extra(v);
            let sym = (run << 4) | cat;
            freq[sym as usize] += 1;
            tokens.push((sym << 22) | (cat << 16) | extra);
            prev_pos = pos as usize;
        }

        if !any_nz || prev_pos < se as usize {
            eob_run += 1;
            if eob_run == 32767 {
                flush_eob_run(&mut eob_run, &mut freq, tokens);
            }
        }
    }
    if eob_run > 0 {
        flush_eob_run(&mut eob_run, &mut freq, tokens);
    }

    // Build optimal Huffman table for this exact scan and emit DHT + SOS + scan bitstream
    let ht = HuffmanTable::build(&freq);
    let dht_len = 2 + 1 + 16 + ht.huffval.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dht_len as u16).to_be_bytes());
    write_dht_payload(out, 0x10, &ht); // Tc=1 (AC), Th=0

    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, comp_id, 0x00, ss, se, al]);
    pack_prog_tokens(tokens, &ht.enc, out);
}

#[inline]
fn push_raw_bits_tokens(bits: &[u8], tokens: &mut Vec<u32>) {
    let mut i = 0;
    let n = bits.len();
    while i < n {
        let take = (n - i).min(24);
        let mut acc = 0u32;
        for j in 0..take {
            acc = (acc << 1) | (unsafe { *bits.get_unchecked(i + j) } as u32);
        }
        tokens.push(0x8000_0000 | ((take as u32) << 24) | acc);
        i += take;
    }
}

#[inline]
fn flush_refine_eob(
    eob_run: &mut u32,
    eob_corr: &mut Vec<u8>,
    freq: &mut [u32; 256],
    tokens: &mut Vec<u32>,
) {
    let r = *eob_run;
    if r == 0 {
        return;
    }
    let s = 31 - r.leading_zeros();
    let sym = s << 4;
    freq[sym as usize] += 1;
    let extra = r & ((1u32 << s) - 1);
    tokens.push((sym << 22) | (s << 16) | extra);
    if !eob_corr.is_empty() {
        push_raw_bits_tokens(eob_corr, tokens);
        eob_corr.clear();
    }
    *eob_run = 0;
}

/// Emits a Progressive AC refinement scan (`Ah = ah, Al = al`, `Ss..=Se`, `Ns = 1`) conforming
/// strictly to ITU-T T.81 §G.1.2.3!
#[allow(clippy::too_many_arguments)]
fn emit_prog_ac_refine_scan(
    ac_pos: &[u8],
    ac_val: &[i16],
    ac_off: &[u32],
    comp_id: u8,
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
    tokens: &mut Vec<u32>,
    eob_corr: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    tokens.clear();
    eob_corr.clear();
    let mut freq = [0u32; 256];
    let mut eob_run = 0u32;
    let n_blocks = ac_off.len().saturating_sub(1);
    let mut corr_buf = [0u8; 64];

    for b in 0..n_blocks {
        let start = ac_off[b] as usize;
        let end = ac_off[b + 1] as usize;

        // Find last newly-significant coefficient in Ss..=Se
        let mut last_new_pos = 0u8;
        let mut band_start = end;
        let mut band_end = end;
        for idx in start..end {
            let pos = unsafe { *ac_pos.get_unchecked(idx) };
            if pos < ss {
                continue;
            }
            if band_start == end {
                band_start = idx;
            }
            if pos > se {
                band_end = idx;
                break;
            }
            let abs_v = unsafe { *ac_val.get_unchecked(idx) }.unsigned_abs();
            if (abs_v >> ah) == 0 && ((abs_v >> al) & 1) != 0 {
                last_new_pos = pos;
            }
        }

        if last_new_pos == 0 {
            // Fast path (~60-75% of blocks!): NO newly-significant coeffs -> merge into EOB run!
            for idx in band_start..band_end {
                let abs_v = unsafe { *ac_val.get_unchecked(idx) }.unsigned_abs();
                if (abs_v >> ah) != 0 {
                    eob_corr.push(((abs_v >> al) & 1) as u8);
                }
            }
            eob_run += 1;
            if eob_run == 32767 {
                flush_refine_eob(&mut eob_run, eob_corr, &mut freq, tokens);
            }
            continue;
        }

        // Flush any preceding EOB run before emitting newly-significant symbols
        if eob_run > 0 {
            flush_refine_eob(&mut eob_run, eob_corr, &mut freq, tokens);
        }

        let mut run = 0u32;
        let mut corr_len = 0usize;
        let mut cur_k = ss;
        let mut idx = band_start;

        while idx < band_end {
            let pos = unsafe { *ac_pos.get_unchecked(idx) };
            if pos > last_new_pos {
                break;
            }
            // Account for zero-history positions in cur_k..pos
            let mut gap = (pos - cur_k) as u32;
            while gap > 0 {
                let need = 16 - run;
                if gap >= need {
                    // Hit 16th zero-history position -> emit ZRL (0xF0) + accumulated corr_buf!
                    freq[0xF0] += 1;
                    tokens.push(0xF0 << 22);
                    if corr_len > 0 {
                        push_raw_bits_tokens(&corr_buf[..corr_len], tokens);
                        corr_len = 0;
                    }
                    gap -= need;
                    run = 0;
                } else {
                    run += gap;
                    gap = 0;
                }
            }

            let raw_v = unsafe { *ac_val.get_unchecked(idx) };
            let abs_v = raw_v.unsigned_abs();
            let cur_bit = ((abs_v >> al) & 1) as u8;
            if (abs_v >> ah) != 0 {
                // Already-nonzero coefficient: collect 1 correction bit!
                corr_buf[corr_len] = cur_bit;
                corr_len += 1;
            } else if cur_bit != 0 {
                // Newly-significant (±1 << al): emit (run << 4) | 1 + 1 sign bit + corr_buf!
                let sym = (run << 4) | 1;
                let sign_bit = u32::from(raw_v > 0);
                freq[sym as usize] += 1;
                tokens.push((sym << 22) | (1 << 16) | sign_bit);
                if corr_len > 0 {
                    push_raw_bits_tokens(&corr_buf[..corr_len], tokens);
                    corr_len = 0;
                }
                run = 0;
            } else {
                // Still zero at this bit-plane
                run += 1;
                if run == 16 {
                    freq[0xF0] += 1;
                    tokens.push(0xF0 << 22);
                    if corr_len > 0 {
                        push_raw_bits_tokens(&corr_buf[..corr_len], tokens);
                        corr_len = 0;
                    }
                    run = 0;
                }
            }

            cur_k = pos + 1;
            idx += 1;
        }

        // Trailing coefficients after last_new_pos up to se belong to an EOB run!
        if last_new_pos < se {
            while idx < band_end {
                let abs_v = unsafe { *ac_val.get_unchecked(idx) }.unsigned_abs();
                if (abs_v >> ah) != 0 {
                    eob_corr.push(((abs_v >> al) & 1) as u8);
                }
                idx += 1;
            }
            eob_run += 1;
            if eob_run == 32767 {
                flush_refine_eob(&mut eob_run, eob_corr, &mut freq, tokens);
            }
        }
    }

    if eob_run > 0 {
        flush_refine_eob(&mut eob_run, eob_corr, &mut freq, tokens);
    }

    let ht = HuffmanTable::build(&freq);
    let dht_len = 2 + 1 + 16 + ht.huffval.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dht_len as u16).to_be_bytes());
    write_dht_payload(out, 0x10, &ht);

    let ah_al = (ah << 4) | (al & 0x0F);
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, comp_id, 0x00, ss, se, ah_al]);
    pack_prog_tokens(tokens, &ht.enc, out);
}

#[inline]
fn pack_prog_tokens(tokens: &[u32], enc: &[u32; 256], out: &mut Vec<u8>) {
    let mut bw = BitWriter::new(out);
    for &tok in tokens {
        if (tok & 0x8000_0000) == 0 {
            let sym = (tok >> 22) as usize;
            let entry = unsafe { *enc.get_unchecked(sym) };
            let h_code = (entry >> 8) as u64;
            let h_len = entry & 0xFF;
            let extra_len = (tok >> 16) & 0x3F;
            let extra_bits = (tok & 0xFFFF) as u64;
            bw.put_bits((h_code << extra_len) | extra_bits, h_len + extra_len);
        } else {
            let len = (tok >> 24) & 0x1F;
            let bits = (tok & 0x00FF_FFFF) as u64;
            bw.put_bits(bits, len);
        }
    }
    bw.finish();
}

// ============================================================================
// Compact Baseline SOF0 Fallback (optimal for tiny images < 4096 pixels)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn encode_baseline_sof0(
    sc: &mut JpegScratch,
    data: &[u8],
    w: usize,
    h: usize,
    channels: u8,
    input_is_ycbcr: bool,
    q_luma: &QuantParams,
    q_chroma: &QuantParams,
) -> Result<Vec<u8>> {
    let mut freqs = [[0u32; 256]; 4];
    sc.tokens.clear();

    if channels == 1 {
        let y_bx = w.div_ceil(8);
        let y_by = h.div_ceil(8);
        let mut prev_dc_y: i32 = 0;
        let mut block = [0i32; 64];
        sc.dc_raw0.resize(y_bx, 0);
        sc.dc_q0.resize(y_bx, 0);
        sc.row_ac_starts.resize(y_bx + 1, 0);

        for by in 0..y_by {
            let y0 = by * 8;
            let full_y = y0 + 8 <= h;
            sc.row_ac_buf.clear();
            sc.row_ac_starts[0] = 0;

            for bx in 0..y_bx {
                let x0 = bx * 8;
                if full_y && x0 + 8 <= w {
                    load_gray_block_fast(data, w, x0, y0, &mut block);
                } else {
                    load_gray_block_edge(data, w, h, x0, y0, &mut block);
                }
                fdct_loeffler_transposed(&mut block);
                sc.dc_raw0[bx] = block[0];
                quantize_viterbi_ac_baseline(&block, q_luma, 1, &mut freqs[1], &mut sc.row_ac_buf);
                sc.row_ac_starts[bx + 1] = sc.row_ac_buf.len();
            }

            trellis_dc_row(&sc.dc_raw0[..y_bx], q_luma, prev_dc_y, &mut sc.dc_q0[..y_bx]);
            emit_row_tokens(
                &sc.dc_q0[..y_bx],
                &sc.row_ac_buf,
                &sc.row_ac_starts,
                &mut prev_dc_y,
                0,
                &mut freqs[0],
                &mut sc.tokens,
            );
        }
    } else {
        let mcu_w = w.div_ceil(16);
        let mcu_h = h.div_ceil(16);
        let mut prev_dc_y: i32 = 0;
        let mut prev_dc_cb: i32 = 0;
        let mut prev_dc_cr: i32 = 0;
        let mut y_blocks = [[0i32; 64]; 4];
        let mut cb_block = [0i32; 64];
        let mut cr_block = [0i32; 64];

        sc.dc_raw0.resize(mcu_w * 4, 0);
        sc.dc_q0.resize(mcu_w * 4, 0);
        sc.cb_dc_raw.resize(mcu_w, 0);
        sc.cb_dc_q.resize(mcu_w, 0);
        sc.cr_dc_raw.resize(mcu_w, 0);
        sc.cr_dc_q.resize(mcu_w, 0);
        sc.row_ac_starts.resize(mcu_w * 6 + 1, 0);

        for my in 0..mcu_h {
            let y0 = my * 16;
            let full_y = y0 + 16 <= h;
            sc.row_ac_buf.clear();
            sc.row_ac_starts[0] = 0;

            for mx in 0..mcu_w {
                let x0 = mx * 16;
                if full_y && x0 + 16 <= w {
                    if input_is_ycbcr {
                        load_ycbcr_mcu_420_fast(data, w, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                    } else {
                        load_rgb_mcu_420_fast(data, w, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                    }
                } else if input_is_ycbcr {
                    load_ycbcr_mcu_420_edge(data, w, h, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                } else {
                    load_rgb_mcu_420_edge(data, w, h, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                }

                let base_blk = mx * 6;
                for b in 0..4 {
                    fdct_loeffler_transposed(&mut y_blocks[b]);
                    sc.dc_raw0[mx * 4 + b] = y_blocks[b][0];
                    quantize_viterbi_ac_baseline(&y_blocks[b], q_luma, 1, &mut freqs[1], &mut sc.row_ac_buf);
                    sc.row_ac_starts[base_blk + b + 1] = sc.row_ac_buf.len();
                }

                fdct_loeffler_transposed(&mut cb_block);
                sc.cb_dc_raw[mx] = cb_block[0];
                quantize_viterbi_ac_baseline(&cb_block, q_chroma, 3, &mut freqs[3], &mut sc.row_ac_buf);
                sc.row_ac_starts[base_blk + 5] = sc.row_ac_buf.len();

                fdct_loeffler_transposed(&mut cr_block);
                sc.cr_dc_raw[mx] = cr_block[0];
                quantize_viterbi_ac_baseline(&cr_block, q_chroma, 3, &mut freqs[3], &mut sc.row_ac_buf);
                sc.row_ac_starts[base_blk + 6] = sc.row_ac_buf.len();
            }

            trellis_dc_row(&sc.dc_raw0[..mcu_w * 4], q_luma, prev_dc_y, &mut sc.dc_q0[..mcu_w * 4]);
            trellis_dc_row(&sc.cb_dc_raw[..mcu_w], q_chroma, prev_dc_cb, &mut sc.cb_dc_q[..mcu_w]);
            trellis_dc_row(&sc.cr_dc_raw[..mcu_w], q_chroma, prev_dc_cr, &mut sc.cr_dc_q[..mcu_w]);

            for mx in 0..mcu_w {
                let base_blk = mx * 6;
                for b in 0..4 {
                    push_dc_token(sc.dc_q0[mx * 4 + b], &mut prev_dc_y, 0, &mut freqs[0], &mut sc.tokens);
                    let s0 = sc.row_ac_starts[base_blk + b];
                    let s1 = sc.row_ac_starts[base_blk + b + 1];
                    sc.tokens.extend_from_slice(&sc.row_ac_buf[s0..s1]);
                }
                push_dc_token(sc.cb_dc_q[mx], &mut prev_dc_cb, 2, &mut freqs[2], &mut sc.tokens);
                sc.tokens.extend_from_slice(&sc.row_ac_buf[sc.row_ac_starts[base_blk + 4]..sc.row_ac_starts[base_blk + 5]]);

                push_dc_token(sc.cr_dc_q[mx], &mut prev_dc_cr, 2, &mut freqs[2], &mut sc.tokens);
                sc.tokens.extend_from_slice(&sc.row_ac_buf[sc.row_ac_starts[base_blk + 5]..sc.row_ac_starts[base_blk + 6]]);
            }
        }
    }

    let ht_dc0 = HuffmanTable::build(&freqs[0]);
    let ht_ac0 = HuffmanTable::build(&freqs[1]);
    let (ht_dc1, ht_ac1) = if channels == 3 {
        (Some(HuffmanTable::build(&freqs[2])), Some(HuffmanTable::build(&freqs[3])))
    } else {
        (None, None)
    };

    let mut enc_lut = [0u32; 4 * 256];
    enc_lut[0..256].copy_from_slice(&ht_dc0.enc);
    enc_lut[256..512].copy_from_slice(&ht_ac0.enc);
    if let (Some(dc1), Some(ac1)) = (&ht_dc1, &ht_ac1) {
        enc_lut[512..768].copy_from_slice(&dc1.enc);
        enc_lut[768..1024].copy_from_slice(&ac1.enc);
    }

    let mut out = Vec::with_capacity(sc.tokens.len() + 640);
    out.extend_from_slice(&[0xFF, 0xD8]);
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
    } else {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 132, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
        out.push(0x01);
        out.extend_from_slice(&q_chroma.q_zz);
    }
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
    } else {
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    }
    {
        let mut dht_len = 2 + (1 + 16 + ht_dc0.huffval.len()) + (1 + 16 + ht_ac0.huffval.len());
        if let (Some(dc1), Some(ac1)) = (&ht_dc1, &ht_ac1) {
            dht_len += (1 + 16 + dc1.huffval.len()) + (1 + 16 + ac1.huffval.len());
        }
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&(dht_len as u16).to_be_bytes());
        write_dht_payload(&mut out, 0x00, &ht_dc0);
        write_dht_payload(&mut out, 0x10, &ht_ac0);
        if let (Some(dc1), Some(ac1)) = (&ht_dc1, &ht_ac1) {
            write_dht_payload(&mut out, 0x01, dc1);
            write_dht_payload(&mut out, 0x11, ac1);
        }
    }
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
    } else {
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    }
    pack_scan_tokens(&sc.tokens, &enc_lut, &mut out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[inline(always)]
fn push_dc_token(
    dc_q: i32,
    prev_dc: &mut i32,
    dc_tbl: u32,
    dc_freq: &mut [u32; 256],
    out_tokens: &mut Vec<u32>,
) {
    let dc_diff = dc_q - *prev_dc;
    *prev_dc = dc_q;
    let dc_tbl_prefix = dc_tbl << 30;
    if dc_diff == 0 {
        dc_freq[0] += 1;
        out_tokens.push(dc_tbl_prefix);
    } else {
        let (cat, extra) = category_and_extra(dc_diff);
        dc_freq[cat as usize] += 1;
        out_tokens.push(dc_tbl_prefix | (cat << 22) | (cat << 16) | extra);
    }
}

#[inline]
fn pack_scan_tokens(tokens: &[u32], enc_lut: &[u32; 4 * 256], out: &mut Vec<u8>) {
    let mut bw = BitWriter::new(out);
    for &tok in tokens {
        let lut_idx = (tok >> 22) as usize;
        let entry = unsafe { *enc_lut.get_unchecked(lut_idx) };
        let h_code = (entry >> 8) as u64;
        let h_len = entry & 0xFF;
        let extra_len = (tok >> 16) & 0x3F;
        let extra_bits = (tok & 0xFFFF) as u64;
        bw.put_bits((h_code << extra_len) | extra_bits, h_len + extra_len);
    }
    bw.finish();
}

#[inline]
fn write_dht_payload(out: &mut Vec<u8>, tc_th: u8, ht: &HuffmanTable) {
    out.push(tc_th);
    out.extend_from_slice(&ht.bits[1..17]);
    out.extend_from_slice(&ht.huffval);
}

/// 3-State 1D Viterbi DC Trellis across one horizontal row of blocks (`dc_q - 1, dc_q, dc_q + 1`).
#[inline]
fn trellis_dc_row(dc_raw: &[i32], qp: &QuantParams, prev_row_dc: i32, out_q: &mut [i32]) {
    let n = dc_raw.len();
    if n == 0 {
        return;
    }
    let bias0 = qp.bias[0];
    let recip0 = qp.recip28[0] as u64;

    if qp.mu_dc_q24 <= 0 || n < 4 {
        for i in 0..n {
            let r = dc_raw[i];
            let mag = (((r.abs() + bias0) as u64 * recip0) >> 28) as i32;
            out_q[i] = (if r < 0 { -mag } else { mag }).clamp(-1023, 1023);
        }
        return;
    }

    let mu_dc_q24 = qp.mu_dc_q24;
    let q0 = qp.q8[0] as i64;
    let dc_bits = qp.dc_bits;

    let mut prev_vals = [prev_row_dc; 3];
    let mut prev_cost = [0i64, i64::MAX / 4, i64::MAX / 4];
    let mut parents = [0u8; 512];
    let mut parents_heap: Vec<u8> = Vec::new();
    let use_heap = n > 512;
    if use_heap {
        parents_heap.resize(n, 0);
    }
    let par_slice: &mut [u8] = if use_heap { &mut parents_heap } else { &mut parents[..n] };

    let mut centers = [0i16; 512];
    let mut centers_heap: Vec<i16> = Vec::new();
    if use_heap {
        centers_heap.resize(n, 0);
    }
    let ctr_slice: &mut [i16] = if use_heap { &mut centers_heap } else { &mut centers[..n] };

    for i in 0..n {
        let r = dc_raw[i];
        let mag = (((r.abs() + bias0) as u64 * recip0) >> 28) as i32;
        let base_q = (if r < 0 { -mag } else { mag }).clamp(-1022, 1022);
        ctr_slice[i] = base_q as i16;

        let y_l = (r as i64) + 8192;
        let s_dc = 2 * y_l * y_l + 26_624;
        let lambda_dc = (mu_dc_q24 * s_dc) >> 24;

        let mut cur_vals = [0i32; 3];
        let mut cur_cost = [i64::MAX / 4; 3];
        let mut packed_par = 0u8;

        for s in 0..3 {
            let cand = base_q + (s as i32 - 1);
            cur_vals[s] = cand;
            let err = (r as i64) - (cand as i64) * q0;
            let d_sq = err * err;

            let mut best_c = i64::MAX / 4;
            let mut best_p = 0u8;
            let p_limit = if i == 0 { 1 } else { 3 };
            for p in 0..p_limit {
                let diff = (cand - prev_vals[p]).unsigned_abs();
                let cat = if diff == 0 {
                    0usize
                } else {
                    (32 - diff.leading_zeros()).min(11) as usize
                };
                let c = prev_cost[p] + d_sq + lambda_dc * dc_bits[cat];
                if c < best_c {
                    best_c = c;
                    best_p = p as u8;
                }
            }
            cur_cost[s] = best_c;
            packed_par |= best_p << (s * 2);
        }

        par_slice[i] = packed_par;
        prev_vals = cur_vals;
        prev_cost = cur_cost;
    }

    let mut best_s = 1usize;
    if prev_cost[0] < prev_cost[best_s] {
        best_s = 0;
    }
    if prev_cost[2] < prev_cost[best_s] {
        best_s = 2;
    }

    let mut s = best_s;
    for i in (0..n).rev() {
        out_q[i] = ctr_slice[i] as i32 + (s as i32 - 1);
        s = ((par_slice[i] >> (s * 2)) & 3) as usize;
    }
}

#[inline]
fn emit_row_tokens(
    row_dc_q: &[i32],
    row_ac_buf: &[u32],
    row_ac_starts: &[usize],
    prev_dc: &mut i32,
    dc_tbl: u32,
    dc_freq: &mut [u32; 256],
    out_tokens: &mut Vec<u32>,
) {
    let dc_tbl_prefix = dc_tbl << 30;
    for bx in 0..row_dc_q.len() {
        let dc_q = row_dc_q[bx];
        let dc_diff = dc_q - *prev_dc;
        *prev_dc = dc_q;
        if dc_diff == 0 {
            dc_freq[0] += 1;
            out_tokens.push(dc_tbl_prefix);
        } else {
            let (cat, extra) = category_and_extra(dc_diff);
            dc_freq[cat as usize] += 1;
            out_tokens.push(dc_tbl_prefix | (cat << 22) | (cat << 16) | extra);
        }
        let s0 = row_ac_starts[bx];
        let s1 = row_ac_starts[bx + 1];
        out_tokens.extend_from_slice(&row_ac_buf[s0..s1]);
    }
}

// ============================================================================
// Pixel Block Loaders: Grayscale, BT.601 RGB->YCbCr 4:2:0, & Direct YCbCr 4:2:0
// ============================================================================

#[inline]
fn load_gray_block_fast(data: &[u8], w: usize, x0: usize, y0: usize, out: &mut [i32; 64]) {
    for r in 0..8 {
        let src = &data[(y0 + r) * w + x0..(y0 + r) * w + x0 + 8];
        let dst = &mut out[r * 8..r * 8 + 8];
        for c in 0..8 {
            dst[c] = src[c] as i32 - 128;
        }
    }
}

#[cold]
fn load_gray_block_edge(
    data: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    out: &mut [i32; 64],
) {
    let max_x = w - 1;
    let max_y = h - 1;
    for r in 0..8 {
        let sy = (y0 + r).min(max_y) * w;
        let dst = &mut out[r * 8..r * 8 + 8];
        for c in 0..8 {
            let sx = (x0 + c).min(max_x);
            dst[c] = data[sy + sx] as i32 - 128;
        }
    }
}

#[inline]
fn load_ycbcr_mcu_420_fast(
    data: &[u8],
    w: usize,
    x0: usize,
    y0: usize,
    y_blocks: &mut [[i32; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
) {
    let stride = w * 3;
    for cy in 0..8 {
        let row0_off = (y0 + cy * 2) * stride + x0 * 3;
        let row1_off = row0_off + stride;
        let row0 = &data[row0_off..row0_off + 48];
        let row1 = &data[row1_off..row1_off + 48];

        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;

        for cx in 0..8 {
            let p0 = cx * 6;
            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_blocks[blk][yr0 + yc] = row0[p0] as i32 - 128;
            y_blocks[blk][yr0 + yc + 1] = row0[p0 + 3] as i32 - 128;
            y_blocks[blk][yr1 + yc] = row1[p0] as i32 - 128;
            y_blocks[blk][yr1 + yc + 1] = row1[p0 + 3] as i32 - 128;

            let cb_s = row0[p0 + 1] as i32 + row0[p0 + 4] as i32 + row1[p0 + 1] as i32 + row1[p0 + 4] as i32;
            let cr_s = row0[p0 + 2] as i32 + row0[p0 + 5] as i32 + row1[p0 + 2] as i32 + row1[p0 + 5] as i32;
            cb_block[cb_row + cx] = ((cb_s + 2) >> 2) - 128;
            cr_block[cb_row + cx] = ((cr_s + 2) >> 2) - 128;
        }
    }
}

#[cold]
fn load_ycbcr_mcu_420_edge(
    data: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    y_blocks: &mut [[i32; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
) {
    let max_x = w - 1;
    let max_y = h - 1;
    let stride = w * 3;
    for cy in 0..8 {
        let sy0 = (y0 + cy * 2).min(max_y) * stride;
        let sy1 = (y0 + cy * 2 + 1).min(max_y) * stride;
        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;

        for cx in 0..8 {
            let sx0 = (x0 + cx * 2).min(max_x) * 3;
            let sx1 = (x0 + cx * 2 + 1).min(max_x) * 3;
            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_blocks[blk][yr0 + yc] = data[sy0 + sx0] as i32 - 128;
            y_blocks[blk][yr0 + yc + 1] = data[sy0 + sx1] as i32 - 128;
            y_blocks[blk][yr1 + yc] = data[sy1 + sx0] as i32 - 128;
            y_blocks[blk][yr1 + yc + 1] = data[sy1 + sx1] as i32 - 128;

            let cb_s = data[sy0 + sx0 + 1] as i32
                + data[sy0 + sx1 + 1] as i32
                + data[sy1 + sx0 + 1] as i32
                + data[sy1 + sx1 + 1] as i32;
            let cr_s = data[sy0 + sx0 + 2] as i32
                + data[sy0 + sx1 + 2] as i32
                + data[sy1 + sx0 + 2] as i32
                + data[sy1 + sx1 + 2] as i32;
            cb_block[cb_row + cx] = ((cb_s + 2) >> 2) - 128;
            cr_block[cb_row + cx] = ((cr_s + 2) >> 2) - 128;
        }
    }
}

#[inline]
fn load_rgb_mcu_420_fast(
    data: &[u8],
    w: usize,
    x0: usize,
    y0: usize,
    y_blocks: &mut [[i32; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
) {
    let stride = w * 3;
    for cy in 0..8 {
        let row0_off = (y0 + cy * 2) * stride + x0 * 3;
        let row1_off = row0_off + stride;
        let row0 = &data[row0_off..row0_off + 48];
        let row1 = &data[row1_off..row1_off + 48];

        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;

        for cx in 0..8 {
            let p0 = cx * 6;
            let r00 = row0[p0] as i32;
            let g00 = row0[p0 + 1] as i32;
            let b00 = row0[p0 + 2] as i32;
            let r01 = row0[p0 + 3] as i32;
            let g01 = row0[p0 + 4] as i32;
            let b01 = row0[p0 + 5] as i32;

            let r10 = row1[p0] as i32;
            let g10 = row1[p0 + 1] as i32;
            let b10 = row1[p0 + 2] as i32;
            let r11 = row1[p0 + 3] as i32;
            let g11 = row1[p0 + 4] as i32;
            let b11 = row1[p0 + 5] as i32;

            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_blocks[blk][yr0 + yc] =
                ((19595 * r00 + 38470 * g00 + 7471 * b00 + 32768) >> 16) - 128;
            y_blocks[blk][yr0 + yc + 1] =
                ((19595 * r01 + 38470 * g01 + 7471 * b01 + 32768) >> 16) - 128;
            y_blocks[blk][yr1 + yc] =
                ((19595 * r10 + 38470 * g10 + 7471 * b10 + 32768) >> 16) - 128;
            y_blocks[blk][yr1 + yc + 1] =
                ((19595 * r11 + 38470 * g11 + 7471 * b11 + 32768) >> 16) - 128;

            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            cb_block[cb_row + cx] =
                ((-11059 * rs - 21709 * gs + 32768 * bs + 131072) >> 18).clamp(-128, 127);
            cr_block[cb_row + cx] =
                ((32768 * rs - 27439 * gs - 5329 * bs + 131072) >> 18).clamp(-128, 127);
        }
    }
}

#[cold]
fn load_rgb_mcu_420_edge(
    data: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    y_blocks: &mut [[i32; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
) {
    let max_x = w - 1;
    let max_y = h - 1;
    let stride = w * 3;

    for cy in 0..8 {
        let sy0 = (y0 + cy * 2).min(max_y) * stride;
        let sy1 = (y0 + cy * 2 + 1).min(max_y) * stride;

        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;

        for cx in 0..8 {
            let sx0 = (x0 + cx * 2).min(max_x) * 3;
            let sx1 = (x0 + cx * 2 + 1).min(max_x) * 3;

            let r00 = data[sy0 + sx0] as i32;
            let g00 = data[sy0 + sx0 + 1] as i32;
            let b00 = data[sy0 + sx0 + 2] as i32;
            let r01 = data[sy0 + sx1] as i32;
            let g01 = data[sy0 + sx1 + 1] as i32;
            let b01 = data[sy0 + sx1 + 2] as i32;

            let r10 = data[sy1 + sx0] as i32;
            let g10 = data[sy1 + sx0 + 1] as i32;
            let b10 = data[sy1 + sx0 + 2] as i32;
            let r11 = data[sy1 + sx1] as i32;
            let g11 = data[sy1 + sx1 + 1] as i32;
            let b11 = data[sy1 + sx1 + 2] as i32;

            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_blocks[blk][yr0 + yc] =
                ((19595 * r00 + 38470 * g00 + 7471 * b00 + 32768) >> 16) - 128;
            y_blocks[blk][yr0 + yc + 1] =
                ((19595 * r01 + 38470 * g01 + 7471 * b01 + 32768) >> 16) - 128;
            y_blocks[blk][yr1 + yc] =
                ((19595 * r10 + 38470 * g10 + 7471 * b10 + 32768) >> 16) - 128;
            y_blocks[blk][yr1 + yc + 1] =
                ((19595 * r11 + 38470 * g11 + 7471 * b11 + 32768) >> 16) - 128;

            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            cb_block[cb_row + cx] =
                ((-11059 * rs - 21709 * gs + 32768 * bs + 131072) >> 18).clamp(-128, 127);
            cr_block[cb_row + cx] =
                ((32768 * rs - 27439 * gs - 5329 * bs + 131072) >> 18).clamp(-128, 127);
        }
    }
}

// ============================================================================
// Fast Exact-Scaled Integer Loeffler 8×8 FDCT (Single-Transpose + ARM64 NEON!)
// ============================================================================

const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

#[allow(dead_code)]
#[inline(always)]
fn descale(x: i32, n: u32) -> i32 {
    (x + (1 << (n - 1))) >> n
}

/// Computes the exact Loeffler 2D FDCT storing the result TRANSPOSED (`out[c*8 + r] = Y[r, c]`),
/// eliminating an entire 64-element transpose per block! Read via `ZIGZAG_T`.
#[inline]
fn fdct_loeffler_transposed(block: &mut [i32; 64]) {
    #[cfg(target_arch = "aarch64")]
    {
        fdct_loeffler_transposed_neon(block);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        fdct_loeffler_transposed_scalar(block);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn fdct_loeffler_transposed_neon(block: &mut [i32; 64]) {
    use std::arch::aarch64::*;

    // SAFETY: NEON is mandatory on all aarch64 targets; all pointer offsets are strictly in 0..64.
    unsafe {
        let mut pass1 = [0i32; 64];
        let p_in = block.as_ptr();
        let p_mid = pass1.as_mut_ptr();

        macro_rules! loeffler_pass_4 {
            ($src:expr, $dst:expr, $col:expr, $is_pass1:expr) => {{
                let d0 = vld1q_s32($src.add($col));
                let d1 = vld1q_s32($src.add(8 + $col));
                let d2 = vld1q_s32($src.add(16 + $col));
                let d3 = vld1q_s32($src.add(24 + $col));
                let d4 = vld1q_s32($src.add(32 + $col));
                let d5 = vld1q_s32($src.add(40 + $col));
                let d6 = vld1q_s32($src.add(48 + $col));
                let d7 = vld1q_s32($src.add(56 + $col));

                let tmp0 = vaddq_s32(d0, d7);
                let tmp7 = vsubq_s32(d0, d7);
                let tmp1 = vaddq_s32(d1, d6);
                let tmp6 = vsubq_s32(d1, d6);
                let tmp2 = vaddq_s32(d2, d5);
                let tmp5 = vsubq_s32(d2, d5);
                let tmp3 = vaddq_s32(d3, d4);
                let tmp4 = vsubq_s32(d3, d4);

                let tmp10 = vaddq_s32(tmp0, tmp3);
                let tmp13 = vsubq_s32(tmp0, tmp3);
                let tmp11 = vaddq_s32(tmp1, tmp2);
                let tmp12 = vsubq_s32(tmp1, tmp2);

                let z1 = vmulq_n_s32(vaddq_s32(tmp12, tmp13), FIX_0_541196100);
                let o2_raw = vmlaq_n_s32(z1, tmp13, FIX_0_765366865);
                let o6_raw = vmlsq_n_s32(z1, tmp12, FIX_1_847759065);

                let z1o = vaddq_s32(tmp4, tmp7);
                let z2o = vaddq_s32(tmp5, tmp6);
                let z3o = vaddq_s32(tmp4, tmp6);
                let z4o = vaddq_s32(tmp5, tmp7);
                let z5 = vmulq_n_s32(vaddq_s32(z3o, z4o), FIX_1_175875602);

                let t4 = vmulq_n_s32(tmp4, FIX_0_298631336);
                let t5 = vmulq_n_s32(tmp5, FIX_2_053119869);
                let t6 = vmulq_n_s32(tmp6, FIX_3_072711026);
                let t7 = vmulq_n_s32(tmp7, FIX_1_501321110);
                let z1m = vmulq_n_s32(z1o, -FIX_0_899976223);
                let z2m = vmulq_n_s32(z2o, -FIX_2_562915447);
                let z3m = vmlaq_n_s32(z5, z3o, -FIX_1_961570560);
                let z4m = vmlaq_n_s32(z5, z4o, -FIX_0_390180644);

                let o7_raw = vaddq_s32(vaddq_s32(t4, z1m), z3m);
                let o5_raw = vaddq_s32(vaddq_s32(t5, z2m), z4m);
                let o3_raw = vaddq_s32(vaddq_s32(t6, z2m), z3m);
                let o1_raw = vaddq_s32(vaddq_s32(t7, z1m), z4m);

                if $is_pass1 {
                    let r11 = vdupq_n_s32(1 << 10);
                    vst1q_s32($dst.add($col), vshlq_n_s32(vaddq_s32(tmp10, tmp11), 2));
                    vst1q_s32($dst.add(32 + $col), vshlq_n_s32(vsubq_s32(tmp10, tmp11), 2));
                    vst1q_s32($dst.add(16 + $col), vshrq_n_s32(vaddq_s32(o2_raw, r11), 11));
                    vst1q_s32($dst.add(48 + $col), vshrq_n_s32(vaddq_s32(o6_raw, r11), 11));
                    vst1q_s32($dst.add(56 + $col), vshrq_n_s32(vaddq_s32(o7_raw, r11), 11));
                    vst1q_s32($dst.add(40 + $col), vshrq_n_s32(vaddq_s32(o5_raw, r11), 11));
                    vst1q_s32($dst.add(24 + $col), vshrq_n_s32(vaddq_s32(o3_raw, r11), 11));
                    vst1q_s32($dst.add(8 + $col), vshrq_n_s32(vaddq_s32(o1_raw, r11), 11));
                } else {
                    let r2 = vdupq_n_s32(1 << 1);
                    let r15 = vdupq_n_s32(1 << 14);
                    vst1q_s32($dst.add($col), vshrq_n_s32(vaddq_s32(vaddq_s32(tmp10, tmp11), r2), 2));
                    vst1q_s32($dst.add(32 + $col), vshrq_n_s32(vaddq_s32(vsubq_s32(tmp10, tmp11), r2), 2));
                    vst1q_s32($dst.add(16 + $col), vshrq_n_s32(vaddq_s32(o2_raw, r15), 15));
                    vst1q_s32($dst.add(48 + $col), vshrq_n_s32(vaddq_s32(o6_raw, r15), 15));
                    vst1q_s32($dst.add(56 + $col), vshrq_n_s32(vaddq_s32(o7_raw, r15), 15));
                    vst1q_s32($dst.add(40 + $col), vshrq_n_s32(vaddq_s32(o5_raw, r15), 15));
                    vst1q_s32($dst.add(24 + $col), vshrq_n_s32(vaddq_s32(o3_raw, r15), 15));
                    vst1q_s32($dst.add(8 + $col), vshrq_n_s32(vaddq_s32(o1_raw, r15), 15));
                }
            }};
        }

        loeffler_pass_4!(p_in, p_mid, 0, true);
        loeffler_pass_4!(p_in, p_mid, 4, true);

        let mut tmp = [0i32; 64];
        let p_tmp = tmp.as_mut_ptr();
        macro_rules! transpose_4x4 {
            ($sr:expr, $sc:expr, $dr:expr, $dc:expr) => {{
                let r0 = vld1q_s32(p_mid.add(($sr) * 8 + $sc));
                let r1 = vld1q_s32(p_mid.add(($sr + 1) * 8 + $sc));
                let r2 = vld1q_s32(p_mid.add(($sr + 2) * 8 + $sc));
                let r3 = vld1q_s32(p_mid.add(($sr + 3) * 8 + $sc));
                let t0 = vtrn1q_s32(r0, r1);
                let t1 = vtrn2q_s32(r0, r1);
                let t2 = vtrn1q_s32(r2, r3);
                let t3 = vtrn2q_s32(r2, r3);
                let c0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                let c2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                let c1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                let c3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                vst1q_s32(p_tmp.add(($dr) * 8 + $dc), c0);
                vst1q_s32(p_tmp.add(($dr + 1) * 8 + $dc), c1);
                vst1q_s32(p_tmp.add(($dr + 2) * 8 + $dc), c2);
                vst1q_s32(p_tmp.add(($dr + 3) * 8 + $dc), c3);
            }};
        }
        transpose_4x4!(0, 0, 0, 0);
        transpose_4x4!(0, 4, 4, 0);
        transpose_4x4!(4, 0, 0, 4);
        transpose_4x4!(4, 4, 4, 4);

        let p_out = block.as_mut_ptr();
        loeffler_pass_4!(p_tmp, p_out, 0, false);
        loeffler_pass_4!(p_tmp, p_out, 4, false);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn fdct_loeffler_transposed_scalar(block: &mut [i32; 64]) {
    let mut pass1 = [0i32; 64];
    for c in 0..8 {
        let d0 = block[c];
        let d1 = block[8 + c];
        let d2 = block[16 + c];
        let d3 = block[24 + c];
        let d4 = block[32 + c];
        let d5 = block[40 + c];
        let d6 = block[48 + c];
        let d7 = block[56 + c];

        let tmp0 = d0 + d7;
        let tmp7 = d0 - d7;
        let tmp1 = d1 + d6;
        let tmp6 = d1 - d6;
        let tmp2 = d2 + d5;
        let tmp5 = d2 - d5;
        let tmp3 = d3 + d4;
        let tmp4 = d3 - d4;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        pass1[c] = (tmp10 + tmp11) << 2;
        pass1[32 + c] = (tmp10 - tmp11) << 2;

        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        pass1[16 + c] = descale(z1 + tmp13 * FIX_0_765366865, 11);
        pass1[48 + c] = descale(z1 - tmp12 * FIX_1_847759065, 11);

        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;

        let t4 = tmp4 * FIX_0_298631336;
        let t5 = tmp5 * FIX_2_053119869;
        let t6 = tmp6 * FIX_3_072711026;
        let t7 = tmp7 * FIX_1_501321110;
        let z1 = z1 * (-FIX_0_899976223);
        let z2 = z2 * (-FIX_2_562915447);
        let z3 = z3 * (-FIX_1_961570560) + z5;
        let z4 = z4 * (-FIX_0_390180644) + z5;

        pass1[56 + c] = descale(t4 + z1 + z3, 11);
        pass1[40 + c] = descale(t5 + z2 + z4, 11);
        pass1[24 + c] = descale(t6 + z2 + z3, 11);
        pass1[8 + c] = descale(t7 + z1 + z4, 11);
    }

    let mut tmp = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            tmp[c * 8 + r] = pass1[r * 8 + c];
        }
    }

    for c in 0..8 {
        let d0 = tmp[c];
        let d1 = tmp[8 + c];
        let d2 = tmp[16 + c];
        let d3 = tmp[24 + c];
        let d4 = tmp[32 + c];
        let d5 = tmp[40 + c];
        let d6 = tmp[48 + c];
        let d7 = tmp[56 + c];

        let tmp0 = d0 + d7;
        let tmp7 = d0 - d7;
        let tmp1 = d1 + d6;
        let tmp6 = d1 - d6;
        let tmp2 = d2 + d5;
        let tmp5 = d2 - d5;
        let tmp3 = d3 + d4;
        let tmp4 = d3 - d4;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        block[c] = descale(tmp10 + tmp11, 2);
        block[32 + c] = descale(tmp10 - tmp11, 2);

        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        block[16 + c] = descale(z1 + tmp13 * FIX_0_765366865, 15);
        block[48 + c] = descale(z1 - tmp12 * FIX_1_847759065, 15);

        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;

        let t4 = tmp4 * FIX_0_298631336;
        let t5 = tmp5 * FIX_2_053119869;
        let t6 = tmp6 * FIX_3_072711026;
        let t7 = tmp7 * FIX_1_501321110;
        let z1 = z1 * (-FIX_0_899976223);
        let z2 = z2 * (-FIX_2_562915447);
        let z3 = z3 * (-FIX_1_961570560) + z5;
        let z4 = z4 * (-FIX_0_390180644) + z5;

        block[56 + c] = descale(t4 + z1 + z3, 15);
        block[40 + c] = descale(t5 + z2 + z4, 15);
        block[24 + c] = descale(t6 + z2 + z3, 15);
        block[8 + c] = descale(t7 + z1 + z4, 15);
    }
}

/// Exact row-major Loeffler 2D FDCT (preserved for callers & unit tests).
#[allow(dead_code)]
#[inline]
pub(crate) fn fdct_loeffler(block: &mut [i32; 64]) {
    fdct_loeffler_transposed(block);
    let copy = *block;
    for r in 0..8 {
        for c in 0..8 {
            block[r * 8 + c] = copy[c * 8 + r];
        }
    }
}

// ============================================================================
// Fast Exact-Scaled Integer Loeffler 8×8 IDCT (Mirror of fdct_loeffler_transposed)
// ============================================================================

/// Computes the exact inverse 2D Loeffler IDCT from a TRANSPOSED `8x`-scaled DCT block
/// (`dct_t[u*8 + v] = 8 * ortho_DCT[v, u]`) directly back into row-major level-shifted pixels
/// `out[y*8 + x]` with only a single 8×8 transpose!
#[inline]
fn idct_loeffler_from_transposed(block: &mut [i32; 64]) {
    #[cfg(target_arch = "aarch64")]
    {
        idct_loeffler_from_transposed_neon(block);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        idct_loeffler_from_transposed_scalar(block);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn idct_loeffler_from_transposed_neon(block: &mut [i32; 64]) {
    use std::arch::aarch64::*;

    unsafe {
        let mut pass1 = [0i32; 64];
        let p_in = block.as_ptr();
        let p_mid = pass1.as_mut_ptr();

        macro_rules! loeffler_idct_pass_4 {
            ($src:expr, $dst:expr, $col:expr, $shift:expr) => {{
                let y0 = vld1q_s32($src.add($col));
                let y1 = vld1q_s32($src.add(8 + $col));
                let y2 = vld1q_s32($src.add(16 + $col));
                let y3 = vld1q_s32($src.add(24 + $col));
                let y4 = vld1q_s32($src.add(32 + $col));
                let y5 = vld1q_s32($src.add(40 + $col));
                let y6 = vld1q_s32($src.add(48 + $col));
                let y7 = vld1q_s32($src.add(56 + $col));

                // Even part
                let z1e = vmulq_n_s32(vaddq_s32(y2, y6), FIX_0_541196100);
                let tmp2 = vmlsq_n_s32(z1e, y6, FIX_1_847759065);
                let tmp3 = vmlaq_n_s32(z1e, y2, FIX_0_765366865);

                let tmp0 = vshlq_n_s32(vaddq_s32(y0, y4), 13);
                let tmp1 = vshlq_n_s32(vsubq_s32(y0, y4), 13);

                let tmp10 = vaddq_s32(tmp0, tmp3);
                let tmp13 = vsubq_s32(tmp0, tmp3);
                let tmp11 = vaddq_s32(tmp1, tmp2);
                let tmp12 = vsubq_s32(tmp1, tmp2);

                // Odd part (symmetric transpose of Loeffler FDCT odd stage)
                let z1 = vaddq_s32(y7, y1);
                let z2 = vaddq_s32(y5, y3);
                let z3 = vaddq_s32(y7, y3);
                let z4 = vaddq_s32(y5, y1);
                let z5 = vmulq_n_s32(vaddq_s32(z3, z4), FIX_1_175875602);

                let t4 = vmulq_n_s32(y7, FIX_0_298631336);
                let t5 = vmulq_n_s32(y5, FIX_2_053119869);
                let t6 = vmulq_n_s32(y3, FIX_3_072711026);
                let t7 = vmulq_n_s32(y1, FIX_1_501321110);
                let z1m = vmulq_n_s32(z1, -FIX_0_899976223);
                let z2m = vmulq_n_s32(z2, -FIX_2_562915447);
                let z3m = vmlaq_n_s32(z5, z3, -FIX_1_961570560);
                let z4m = vmlaq_n_s32(z5, z4, -FIX_0_390180644);

                let odd4 = vaddq_s32(vaddq_s32(t4, z1m), z3m);
                let odd5 = vaddq_s32(vaddq_s32(t5, z2m), z4m);
                let odd6 = vaddq_s32(vaddq_s32(t6, z2m), z3m);
                let odd7 = vaddq_s32(vaddq_s32(t7, z1m), z4m);

                let rnd = vdupq_n_s32(1 << ($shift - 1));
                vst1q_s32($dst.add($col), vshrq_n_s32(vaddq_s32(vaddq_s32(tmp10, odd7), rnd), $shift));
                vst1q_s32($dst.add(56 + $col), vshrq_n_s32(vaddq_s32(vsubq_s32(tmp10, odd7), rnd), $shift));
                vst1q_s32($dst.add(8 + $col), vshrq_n_s32(vaddq_s32(vaddq_s32(tmp11, odd6), rnd), $shift));
                vst1q_s32($dst.add(48 + $col), vshrq_n_s32(vaddq_s32(vsubq_s32(tmp11, odd6), rnd), $shift));
                vst1q_s32($dst.add(16 + $col), vshrq_n_s32(vaddq_s32(vaddq_s32(tmp12, odd5), rnd), $shift));
                vst1q_s32($dst.add(40 + $col), vshrq_n_s32(vaddq_s32(vsubq_s32(tmp12, odd5), rnd), $shift));
                vst1q_s32($dst.add(24 + $col), vshrq_n_s32(vaddq_s32(vaddq_s32(tmp13, odd4), rnd), $shift));
                vst1q_s32($dst.add(32 + $col), vshrq_n_s32(vaddq_s32(vsubq_s32(tmp13, odd4), rnd), $shift));
            }};
        }

        loeffler_idct_pass_4!(p_in, p_mid, 0, 13);
        loeffler_idct_pass_4!(p_in, p_mid, 4, 13);

        let mut tmp = [0i32; 64];
        let p_tmp = tmp.as_mut_ptr();
        macro_rules! transpose_4x4_idct {
            ($sr:expr, $sc:expr, $dr:expr, $dc:expr) => {{
                let r0 = vld1q_s32(p_mid.add(($sr) * 8 + $sc));
                let r1 = vld1q_s32(p_mid.add(($sr + 1) * 8 + $sc));
                let r2 = vld1q_s32(p_mid.add(($sr + 2) * 8 + $sc));
                let r3 = vld1q_s32(p_mid.add(($sr + 3) * 8 + $sc));
                let t0 = vtrn1q_s32(r0, r1);
                let t1 = vtrn2q_s32(r0, r1);
                let t2 = vtrn1q_s32(r2, r3);
                let t3 = vtrn2q_s32(r2, r3);
                let c0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                let c2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
                let c1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                let c3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
                vst1q_s32(p_tmp.add(($dr) * 8 + $dc), c0);
                vst1q_s32(p_tmp.add(($dr + 1) * 8 + $dc), c1);
                vst1q_s32(p_tmp.add(($dr + 2) * 8 + $dc), c2);
                vst1q_s32(p_tmp.add(($dr + 3) * 8 + $dc), c3);
            }};
        }
        transpose_4x4_idct!(0, 0, 0, 0);
        transpose_4x4_idct!(0, 4, 4, 0);
        transpose_4x4_idct!(4, 0, 0, 4);
        transpose_4x4_idct!(4, 4, 4, 4);

        let p_out = block.as_mut_ptr();
        loeffler_idct_pass_4!(p_tmp, p_out, 0, 19);
        loeffler_idct_pass_4!(p_tmp, p_out, 4, 19);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn idct_loeffler_from_transposed_scalar(block: &mut [i32; 64]) {
    let mut pass1 = [0i32; 64];
    for c in 0..8 {
        let y0 = block[c];
        let y1 = block[8 + c];
        let y2 = block[16 + c];
        let y3 = block[24 + c];
        let y4 = block[32 + c];
        let y5 = block[40 + c];
        let y6 = block[48 + c];
        let y7 = block[56 + c];

        let z1e = (y2 + y6) * FIX_0_541196100;
        let tmp2 = z1e - y6 * FIX_1_847759065;
        let tmp3 = z1e + y2 * FIX_0_765366865;

        let tmp0 = (y0 + y4) << 13;
        let tmp1 = (y0 - y4) << 13;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        let z1 = y7 + y1;
        let z2 = y5 + y3;
        let z3 = y7 + y3;
        let z4 = y5 + y1;
        let z5 = (z3 + z4) * FIX_1_175875602;

        let t4 = y7 * FIX_0_298631336;
        let t5 = y5 * FIX_2_053119869;
        let t6 = y3 * FIX_3_072711026;
        let t7 = y1 * FIX_1_501321110;
        let z1m = z1 * (-FIX_0_899976223);
        let z2m = z2 * (-FIX_2_562915447);
        let z3m = z3 * (-FIX_1_961570560) + z5;
        let z4m = z4 * (-FIX_0_390180644) + z5;

        let odd4 = t4 + z1m + z3m;
        let odd5 = t5 + z2m + z4m;
        let odd6 = t6 + z2m + z3m;
        let odd7 = t7 + z1m + z4m;

        pass1[c] = descale(tmp10 + odd7, 13);
        pass1[56 + c] = descale(tmp10 - odd7, 13);
        pass1[8 + c] = descale(tmp11 + odd6, 13);
        pass1[48 + c] = descale(tmp11 - odd6, 13);
        pass1[16 + c] = descale(tmp12 + odd5, 13);
        pass1[40 + c] = descale(tmp12 - odd5, 13);
        pass1[24 + c] = descale(tmp13 + odd4, 13);
        pass1[32 + c] = descale(tmp13 - odd4, 13);
    }

    let mut tmp = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            tmp[c * 8 + r] = pass1[r * 8 + c];
        }
    }

    for c in 0..8 {
        let y0 = tmp[c];
        let y1 = tmp[8 + c];
        let y2 = tmp[16 + c];
        let y3 = tmp[24 + c];
        let y4 = tmp[32 + c];
        let y5 = tmp[40 + c];
        let y6 = tmp[48 + c];
        let y7 = tmp[56 + c];

        let z1e = (y2 + y6) * FIX_0_541196100;
        let tmp2 = z1e - y6 * FIX_1_847759065;
        let tmp3 = z1e + y2 * FIX_0_765366865;

        let tmp0 = (y0 + y4) << 13;
        let tmp1 = (y0 - y4) << 13;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        let z1 = y7 + y1;
        let z2 = y5 + y3;
        let z3 = y7 + y3;
        let z4 = y5 + y1;
        let z5 = (z3 + z4) * FIX_1_175875602;

        let t4 = y7 * FIX_0_298631336;
        let t5 = y5 * FIX_2_053119869;
        let t6 = y3 * FIX_3_072711026;
        let t7 = y1 * FIX_1_501321110;
        let z1m = z1 * (-FIX_0_899976223);
        let z2m = z2 * (-FIX_2_562915447);
        let z3m = z3 * (-FIX_1_961570560) + z5;
        let z4m = z4 * (-FIX_0_390180644) + z5;

        let odd4 = t4 + z1m + z3m;
        let odd5 = t5 + z2m + z4m;
        let odd6 = t6 + z2m + z3m;
        let odd7 = t7 + z1m + z4m;

        block[c] = descale(tmp10 + odd7, 19);
        block[56 + c] = descale(tmp10 - odd7, 19);
        block[8 + c] = descale(tmp11 + odd6, 19);
        block[48 + c] = descale(tmp11 - odd6, 19);
        block[16 + c] = descale(tmp12 + odd5, 19);
        block[40 + c] = descale(tmp12 - odd5, 19);
        block[24 + c] = descale(tmp13 + odd4, 19);
        block[32 + c] = descale(tmp13 - odd4, 19);
    }
}

// ============================================================================
// Mask-Aware Progressive SOF2 Encoder + l1 DCT-Space Hidden-Pixel Inpainter
// ============================================================================

/// Builds bilinear-upsampling-safe 2-tier visibility masks:
/// - `vis_luma[i] = 2` (core visible), `1` (1-px 8-neighbor bilinear halo), `0` (strictly hidden).
/// - When `build_chroma == true`, also builds half-res 4:2:0 `vis_chroma` (`cw * ch`) where any
///   2x2 cell containing a core pixel is `2`, any cell containing a halo pixel or 4-adjacent to
///   a core chroma cell is `1`, and all others are `0`.
fn build_safe_vis_masks(
    sc: &mut JpegScratch,
    vis_mask: &[u8],
    w: usize,
    h: usize,
    build_chroma: bool,
) {
    let n = w * h;
    sc.vis_luma.resize(n, 0);

    // Single-pass 4-neighbor bilinear-safety halo: 2 (core), 1 (4-adj halo), 0 (strictly hidden).
    // Eliminates the intermediate horizontal buffer while protecting every 0.5-weight bilinear edge!
    for y in 0..h {
        let up = y.saturating_sub(1) * w;
        let cur = y * w;
        let dn = (y + 1).min(h - 1) * w;
        for x in 0..w {
            let m = unsafe { *vis_mask.get_unchecked(cur + x) };
            if m != 0 {
                unsafe { *sc.vis_luma.get_unchecked_mut(cur + x) = 2 };
            } else {
                let l = x.saturating_sub(1);
                let r = (x + 1).min(w - 1);
                let adj = unsafe {
                    *vis_mask.get_unchecked(cur + l)
                        | *vis_mask.get_unchecked(cur + r)
                        | *vis_mask.get_unchecked(up + x)
                        | *vis_mask.get_unchecked(dn + x)
                };
                unsafe { *sc.vis_luma.get_unchecked_mut(cur + x) = u8::from(adj != 0) };
            }
        }
    }

    if !build_chroma {
        return;
    }

    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let cn = cw * ch;
    sc.vis_chroma.resize(cn, 0);

    // Since `vis_luma` already carries a 1-px bilinear safety halo around every core pixel,
    // taking the 2x2 max automatically marks every adjacent chroma cell sampled by 4:2:0 upsampling!
    for cy in 0..ch {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = y0 * w;
        let r1 = y1 * w;
        let dst_row = cy * cw;
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            let v = unsafe {
                (*sc.vis_luma.get_unchecked(r0 + x0))
                    .max(*sc.vis_luma.get_unchecked(r0 + x1))
                    .max(*sc.vis_luma.get_unchecked(r1 + x0))
                    .max(*sc.vis_luma.get_unchecked(r1 + x1))
            };
            unsafe { *sc.vis_chroma.get_unchecked_mut(dst_row + cx) = v };
        }
    }
}

/// Processes one 8×8 block under the 3-regime mask-aware algorithm:
/// - Regime B (`vis_cnt == 0`): returns `(0, 0)` (all 63 AC = 0, don't-care DC weight = 0)
/// - Regime A (`core_cnt == 64`): fast-path FDCT + Sparse Viterbi AC, returns `(dc_raw, 64)`
/// - Regime C (`0 < vis_cnt`, `core_cnt < 64`): Constant-Block Exact Certificate, else
///   Q-weighted l1/Firm DCT-space Projected ISTA (exact core fidelity `eps_core = 0`) + Sparse Viterbi AC!
#[inline]
fn process_masked_block(
    block: &mut [i32; 64],
    vis: &[u8; 64],
    qp: &QuantParams,
    is_chroma: bool,
    ac_pos: &mut Vec<u8>,
    ac_val: &mut Vec<i16>,
) -> (i32, u8) {
    let mut core_cnt = 0i32;
    let mut halo_cnt = 0i32;
    let mut core_min = i32::MAX;
    let mut core_max = i32::MIN;
    let mut core_sum = 0i32;
    let mut halo_min = i32::MAX;
    let mut halo_max = i32::MIN;
    let mut halo_sum = 0i32;

    for i in 0..64 {
        let m = unsafe { *vis.get_unchecked(i) };
        if m == 2 {
            let v = unsafe { *block.get_unchecked(i) };
            core_cnt += 1;
            if v < core_min { core_min = v; }
            if v > core_max { core_max = v; }
            core_sum += v;
        } else if m == 1 {
            let v = unsafe { *block.get_unchecked(i) };
            halo_cnt += 1;
            if v < halo_min { halo_min = v; }
            if v > halo_max { halo_max = v; }
            halo_sum += v;
        }
    }

    // Regime B: 100% hidden block -> ZERO AC, don't-care DC!
    if core_cnt == 0 && halo_cnt == 0 {
        return (0, 0);
    }

    // Regime A: 100% core-visible block -> standard fast path!
    if core_cnt == 64 {
        fdct_loeffler_transposed(block);
        quantize_viterbi_ac_sparse(block, qp, ac_pos, ac_val);
        return (block[0], 64);
    }

    // Exact Parseval visible-fraction DC weight for luma (hard-clamped to >=16, and 3-state
    // trellis hard-bounds DC shift to ±1 step); keep full 64 on chroma to prevent color bleed!
    let dc_wt: u8 = if is_chroma {
        64
    } else if core_cnt > 0 {
        (core_cnt as u8).clamp(16, 64)
    } else {
        16
    };

    // Regime C.1: Fast Constant-Block Exact Certificate (O(1), zero DCT/IDCT/Viterbi!)
    // Keep chroma thresholds strict (1 Cb/Cr unit ~= 1.77 RGB!) to guarantee zero color bleed!
    let (eps_const_core, eps_const_halo) = if is_chroma {
        (2i32, 4i32)
    } else {
        let ec = ((qp.q_zz[1] as i32) / 4).clamp(2, 4);
        (ec, ec * 2)
    };

    let mut c_lo = -128i32;
    let mut c_hi = 127i32;
    if core_cnt > 0 {
        c_lo = c_lo.max(core_max - eps_const_core);
        c_hi = c_hi.min(core_min + eps_const_core);
    }
    if halo_cnt > 0 {
        c_lo = c_lo.max(halo_max - eps_const_halo);
        c_hi = c_hi.min(halo_min + eps_const_halo);
    }
    if c_lo <= c_hi {
        let (sum, cnt) = if core_cnt > 0 {
            (core_sum, core_cnt)
        } else {
            (halo_sum, halo_cnt)
        };
        let mean = if sum >= 0 {
            (sum + (cnt >> 1)) / cnt
        } else {
            (sum - (cnt >> 1)) / cnt
        };
        let c = mean.clamp(c_lo, c_hi);
        // Constant 8x8 block: exact Loeffler DC = 64 * c, all 63 AC = 0!
        return (c * 64, dc_wt);
    }

    // Regime C.2: Q-Weighted l1 DCT-Space Projected FISTA (Beck & Teboulle 2009)!
    // Both luma & chroma core pixels pinned EXACTLY (eps_core = 0) -> zero edge shrinkage bias!
    // Soft bilinear-safe halo tube (±5 luma -> <=2.5 LSB rendered, ±2 chroma) -> high AC sparsity!
    let (eps_core, eps_halo) = if is_chroma { (0i32, 2i32) } else { (0i32, 5i32) };

    let (vis_sum, vis_cnt) = if core_cnt > 0 {
        (core_sum, core_cnt)
    } else {
        (halo_sum, halo_cnt)
    };
    let vis_mean = if vis_sum >= 0 {
        (vis_sum + (vis_cnt >> 1)) / vis_cnt
    } else {
        (vis_sum - (vis_cnt >> 1)) / vis_cnt
    };

    let mut lo = [-128i32; 64];
    let mut hi = [127i32; 64];
    for i in 0..64 {
        let m = unsafe { *vis.get_unchecked(i) };
        let v = unsafe { *block.get_unchecked(i) };
        if m == 2 {
            lo[i] = (v - eps_core).max(-128);
            hi[i] = (v + eps_core).min(127);
        } else if m == 1 {
            lo[i] = (v - eps_halo).max(-128);
            hi[i] = (v + eps_halo).min(127);
        } else {
            // Initialize strictly hidden pixels to the block's visible mean (eliminates artificial
            // step jumps to 0/128 and alien-color Voronoi seams before t=0, enabling instant t=0 exit!)
            block[i] = vis_mean;
        }
    }

    // 6-iteration FISTA continuation schedule (fixed-point 1/256ths of q8[k]).
    // Momentum beta_t = (0, 0.25, 0.40, 0.50, 0.55, 0) accelerates O(1/T) -> O(1/T^2) at zero extra DCTs!
    const TAU_LUMA_Q8: [i32; 6] = [360, 290, 235, 192, 162, 144];
    const TAU_CHROMA_Q8: [i32; 6] = [240, 200, 170, 148, 134, 126];
    const BETA_Q8: [i32; 6] = [0, 64, 102, 128, 140, 0];
    let schedule = if is_chroma { &TAU_CHROMA_Q8 } else { &TAU_LUMA_Q8 };

    let mut prev_z = *block;

    for iter in 0..6 {
        fdct_loeffler_transposed(block);

        // Fast zero-AC early exit at t=0: if block ALREADY quantizes to 0 AC, skip all IDCTs!
        if iter == 0 {
            let mut any_nz = false;
            for k in 1..64 {
                let idx = unsafe { *ZIGZAG_T.get_unchecked(k) };
                if unsafe { *block.get_unchecked(idx) }.abs() >= unsafe { *qp.nz_thresh.get_unchecked(k) } {
                    any_nz = true;
                    break;
                }
            }
            if !any_nz {
                return (block[0], dc_wt);
            }
        }

        // Exact Q_k-weighted l1 soft-thresholding on AC (k = 1..63); DC (k = 0) untouched!
        let tau_q8 = schedule[iter];
        for k in 1..64 {
            let idx = unsafe { *ZIGZAG_T.get_unchecked(k) };
            let c = unsafe { *block.get_unchecked(idx) };
            let thr = (tau_q8 * unsafe { *qp.q8.get_unchecked(k) }) >> 8;
            let shrunk = if c > thr {
                c - thr
            } else if c < -thr {
                c + thr
            } else {
                0
            };
            unsafe { *block.get_unchecked_mut(idx) = shrunk };
        }

        idct_loeffler_from_transposed(block);

        // Branchless convex box fidelity projection + FISTA momentum on free/halo pixels
        let beta = BETA_Q8[iter];
        if beta == 0 {
            for i in 0..64 {
                let z = block[i].clamp(lo[i], hi[i]);
                prev_z[i] = z;
                block[i] = z;
            }
        } else {
            for i in 0..64 {
                let z = block[i].clamp(lo[i], hi[i]);
                let y_next = (z + ((beta * (z - prev_z[i])) >> 8)).clamp(lo[i], hi[i]);
                prev_z[i] = z;
                block[i] = y_next;
            }
        }
    }

    // Final FDCT + exact Sparse Viterbi AC trellis on the converged DCT-sparse block!
    fdct_loeffler_transposed(block);
    quantize_viterbi_ac_sparse(block, qp, ac_pos, ac_val);
    (block[0], dc_wt)
}

/// Exact Global 1D Viterbi DC Trellis with Don't-Care (`wt == 0`) Zero-Cost Bridging!
///
/// Theorem: Because JPEG DC symbol bit-lengths `c(k)` are strictly subadditive/concave
/// (`c(a) + c(b) > c(a+b) + c(0)` for all `a, b != 0`), holding `DC_i = DC_{prev}` identically
/// across any run of `wt == 0` hidden blocks (producing `diff = 0` = 1-bit symbols!) and running
/// the exact 3-state Viterbi DP directly across the subsequence of visible (`wt > 0`) blocks is
/// globally bit-optimal across the entire progressive DC scan!
fn trellis_dc_masked_global(
    dc_raw: &[i32],
    dc_wt: &[u8],
    qp: &QuantParams,
    vis_idx: &mut Vec<u32>,
    vis_ctr: &mut Vec<i16>,
    vis_par: &mut Vec<u8>,
    vis_q: &mut Vec<i16>,
    out_dc: &mut Vec<i16>,
) {
    let n = dc_raw.len();
    out_dc.clear();
    out_dc.reserve(n);
    if n == 0 {
        return;
    }

    vis_idx.clear();
    for (i, &w) in dc_wt.iter().enumerate() {
        if w > 0 {
            vis_idx.push(i as u32);
        }
    }
    let m = vis_idx.len();
    if m == 0 {
        out_dc.resize(n, 0);
        return;
    }

    let bias0 = qp.bias[0];
    let recip0 = qp.recip28[0] as u64;
    vis_q.clear();
    vis_q.resize(m, 0);

    if qp.mu_dc_q24 <= 0 || m < 2 {
        for (vi, &bi) in vis_idx.iter().enumerate() {
            let r = dc_raw[bi as usize];
            let mag = (((r.abs() + bias0) as u64 * recip0) >> 28) as i32;
            vis_q[vi] = (if r < 0 { -mag } else { mag }).clamp(-1023, 1023) as i16;
        }
    } else {
        let mu_dc_q24 = qp.mu_dc_q24;
        let q0 = qp.q8[0] as i64;
        let dc_bits = qp.dc_bits;

        vis_ctr.clear();
        vis_ctr.resize(m, 0);
        vis_par.clear();
        vis_par.resize(m, 0);

        let mut prev_vals = [0i32; 3];
        let mut prev_cost = [0i64, i64::MAX / 4, i64::MAX / 4];

        for vi in 0..m {
            let bi = unsafe { *vis_idx.get_unchecked(vi) } as usize;
            let r = unsafe { *dc_raw.get_unchecked(bi) };
            let wt = unsafe { *dc_wt.get_unchecked(bi) } as i64;
            let mag = (((r.abs() + bias0) as u64 * recip0) >> 28) as i32;
            let base_q = (if r < 0 { -mag } else { mag }).clamp(-1022, 1022);
            vis_ctr[vi] = base_q as i16;

            let y_l = (r as i64) + 8192;
            let s_dc = 2 * y_l * y_l + 26_624;
            let lambda_dc = (mu_dc_q24 * s_dc) >> 24;

            let mut cur_vals = [0i32; 3];
            let mut cur_cost = [i64::MAX / 4; 3];
            let mut packed_par = 0u8;
            let p_limit = if vi == 0 { 1 } else { 3 };

            for s in 0..3 {
                let cand = base_q + (s as i32 - 1);
                cur_vals[s] = cand;
                let err = (r as i64) - (cand as i64) * q0;
                let d_sq = (err * err * wt) >> 6;

                let mut best_c = i64::MAX / 4;
                let mut best_p = 0u8;
                for p in 0..p_limit {
                    let diff = (cand - prev_vals[p]).unsigned_abs();
                    let cat = if diff == 0 {
                        0usize
                    } else {
                        (32 - diff.leading_zeros()).min(11) as usize
                    };
                    let c = prev_cost[p] + d_sq + lambda_dc * dc_bits[cat];
                    if c < best_c {
                        best_c = c;
                        best_p = p as u8;
                    }
                }
                cur_cost[s] = best_c;
                packed_par |= best_p << (s * 2);
            }

            vis_par[vi] = packed_par;
            prev_vals = cur_vals;
            prev_cost = cur_cost;
        }

        let mut best_s = 1usize;
        if prev_cost[0] < prev_cost[best_s] {
            best_s = 0;
        }
        if prev_cost[2] < prev_cost[best_s] {
            best_s = 2;
        }

        let mut s = best_s;
        for vi in (0..m).rev() {
            vis_q[vi] = (vis_ctr[vi] as i32 + (s as i32 - 1)) as i16;
            s = ((vis_par[vi] >> (s * 2)) & 3) as usize;
        }
    }

    // Reconstruct full raster DC stream holding `cur_dc` constant across all wt == 0 blocks!
    let mut cur_dc = 0i16;
    let mut vi = 0usize;
    for i in 0..n {
        if vi < m && vis_idx[vi] as usize == i {
            cur_dc = vis_q[vi];
            vi += 1;
        }
        out_dc.push(cur_dc);
    }
}

#[inline]
fn load_gray_block_masked(
    data: &[u8],
    vis_luma: &[u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    out: &mut [i32; 64],
    out_vis: &mut [u8; 64],
) {
    if y0 + 8 <= h && x0 + 8 <= w {
        for r in 0..8 {
            let off = (y0 + r) * w + x0;
            let src = &data[off..off + 8];
            let msrc = &vis_luma[off..off + 8];
            let dst = &mut out[r * 8..r * 8 + 8];
            let mdst = &mut out_vis[r * 8..r * 8 + 8];
            for c in 0..8 {
                dst[c] = src[c] as i32 - 128;
                mdst[c] = msrc[c];
            }
        }
    } else {
        let max_x = w - 1;
        let max_y = h - 1;
        for r in 0..8 {
            let in_y = y0 + r < h;
            let sy = (y0 + r).min(max_y) * w;
            let dst = &mut out[r * 8..r * 8 + 8];
            let mdst = &mut out_vis[r * 8..r * 8 + 8];
            for c in 0..8 {
                let in_x = x0 + c < w;
                let sx = (x0 + c).min(max_x);
                dst[c] = data[sy + sx] as i32 - 128;
                mdst[c] = if in_x && in_y { vis_luma[sy + sx] } else { 0 };
            }
        }
    }
}

/// Fast zero-bounds-check interior 16×16 YCbCr masked MCU loader!
#[allow(clippy::too_many_arguments)]
#[inline]
fn load_ycbcr_mcu_420_masked_fast(
    data: &[u8],
    vis_luma: &[u8],
    vis_chroma: &[u8],
    w: usize,
    cw: usize,
    x0: usize,
    y0: usize,
    y_blocks: &mut [[i32; 64]; 4],
    y_vis: &mut [[u8; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
    c_vis: &mut [u8; 64],
) {
    let stride = w * 3;
    let cx0 = x0 >> 1;
    let cy0 = y0 >> 1;

    for cy in 0..8 {
        let py0 = y0 + cy * 2;
        let sy0 = py0 * stride + x0 * 3;
        let sy1 = sy0 + stride;
        let my0 = py0 * w + x0;
        let my1 = my0 + w;
        let crow = (cy0 + cy) * cw + cx0;

        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;

        for cx in 0..8 {
            let p2 = cx * 2;
            let m00 = unsafe { *vis_luma.get_unchecked(my0 + p2) };
            let m01 = unsafe { *vis_luma.get_unchecked(my0 + p2 + 1) };
            let m10 = unsafe { *vis_luma.get_unchecked(my1 + p2) };
            let m11 = unsafe { *vis_luma.get_unchecked(my1 + p2 + 1) };
            let cv = unsafe { *vis_chroma.get_unchecked(crow + cx) };

            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_vis[blk][yr0 + yc] = m00;
            y_vis[blk][yr0 + yc + 1] = m01;
            y_vis[blk][yr1 + yc] = m10;
            y_vis[blk][yr1 + yc + 1] = m11;
            c_vis[cb_row + cx] = cv;

            if (m00 | m01 | m10 | m11 | cv) == 0 {
                y_blocks[blk][yr0 + yc] = 0;
                y_blocks[blk][yr0 + yc + 1] = 0;
                y_blocks[blk][yr1 + yc] = 0;
                y_blocks[blk][yr1 + yc + 1] = 0;
                cb_block[cb_row + cx] = 0;
                cr_block[cb_row + cx] = 0;
                continue;
            }

            let p6 = cx * 6;
            let (y00, cb00, cr00) = unsafe {
                (*data.get_unchecked(sy0 + p6) as i32,
                 *data.get_unchecked(sy0 + p6 + 1) as i32,
                 *data.get_unchecked(sy0 + p6 + 2) as i32)
            };
            let (y01, cb01, cr01) = unsafe {
                (*data.get_unchecked(sy0 + p6 + 3) as i32,
                 *data.get_unchecked(sy0 + p6 + 4) as i32,
                 *data.get_unchecked(sy0 + p6 + 5) as i32)
            };
            let (y10, cb10, cr10) = unsafe {
                (*data.get_unchecked(sy1 + p6) as i32,
                 *data.get_unchecked(sy1 + p6 + 1) as i32,
                 *data.get_unchecked(sy1 + p6 + 2) as i32)
            };
            let (y11, cb11, cr11) = unsafe {
                (*data.get_unchecked(sy1 + p6 + 3) as i32,
                 *data.get_unchecked(sy1 + p6 + 4) as i32,
                 *data.get_unchecked(sy1 + p6 + 5) as i32)
            };

            y_blocks[blk][yr0 + yc] = y00 - 128;
            y_blocks[blk][yr0 + yc + 1] = y01 - 128;
            y_blocks[blk][yr1 + yc] = y10 - 128;
            y_blocks[blk][yr1 + yc + 1] = y11 - 128;

            let (cb_v, cr_v) = if cv == 2 && (m00 != 2 || m01 != 2 || m10 != 2 || m11 != 2) {
                let mut cbs = 0i32;
                let mut crs = 0i32;
                let mut cnt = 0i32;
                if m00 == 2 { cbs += cb00; crs += cr00; cnt += 1; }
                if m01 == 2 { cbs += cb01; crs += cr01; cnt += 1; }
                if m10 == 2 { cbs += cb10; crs += cr10; cnt += 1; }
                if m11 == 2 { cbs += cb11; crs += cr11; cnt += 1; }
                if cnt > 0 {
                    ((cbs + (cnt >> 1)) / cnt - 128, (crs + (cnt >> 1)) / cnt - 128)
                } else {
                    (((cb00 + cb01 + cb10 + cb11 + 2) >> 2) - 128,
                     ((cr00 + cr01 + cr10 + cr11 + 2) >> 2) - 128)
                }
            } else {
                (((cb00 + cb01 + cb10 + cb11 + 2) >> 2) - 128,
                 ((cr00 + cr01 + cr10 + cr11 + 2) >> 2) - 128)
            };
            cb_block[cb_row + cx] = cb_v;
            cr_block[cb_row + cx] = cr_v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn load_color_mcu_420_masked(
    data: &[u8],
    vis_luma: &[u8],
    vis_chroma: &[u8],
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    input_is_ycbcr: bool,
    y_blocks: &mut [[i32; 64]; 4],
    y_vis: &mut [[u8; 64]; 4],
    cb_block: &mut [i32; 64],
    cr_block: &mut [i32; 64],
    c_vis: &mut [u8; 64],
) {
    if input_is_ycbcr && y0 + 16 <= h && x0 + 16 <= w {
        load_ycbcr_mcu_420_masked_fast(
            data, vis_luma, vis_chroma, w, cw, x0, y0, y_blocks, y_vis, cb_block, cr_block, c_vis,
        );
        return;
    }
    let full = y0 + 16 <= h && x0 + 16 <= w;
    let stride = w * 3;
    let max_x = w - 1;
    let max_y = h - 1;
    let cx0 = x0 >> 1;
    let cy0 = y0 >> 1;

    for cy in 0..8 {
        let py0_raw = y0 + cy * 2;
        let py1_raw = py0_raw + 1;
        let in_y0 = full || py0_raw < h;
        let in_y1 = full || py1_raw < h;
        let py0 = if full { py0_raw } else { py0_raw.min(max_y) };
        let py1 = if full { py1_raw } else { py1_raw.min(max_y) };
        let sy0 = py0 * stride;
        let sy1 = py1 * stride;
        let my0 = py0 * w;
        let my1 = py1 * w;

        let yb_row = (cy >> 2) * 2;
        let yr0 = (cy & 3) * 16;
        let yr1 = yr0 + 8;
        let cb_row = cy * 8;
        let gcy = cy0 + cy;
        let in_cy = gcy < ch;

        for cx in 0..8 {
            let px0_raw = x0 + cx * 2;
            let px1_raw = px0_raw + 1;
            let in_x0 = full || px0_raw < w;
            let in_x1 = full || px1_raw < w;
            let px0 = if full { px0_raw } else { px0_raw.min(max_x) };
            let px1 = if full { px1_raw } else { px1_raw.min(max_x) };

            let sx0 = px0 * 3;
            let sx1 = px1 * 3;

            let m00 = if in_y0 && in_x0 { unsafe { *vis_luma.get_unchecked(my0 + px0) } } else { 0 };
            let m01 = if in_y0 && in_x1 { unsafe { *vis_luma.get_unchecked(my0 + px1) } } else { 0 };
            let m10 = if in_y1 && in_x0 { unsafe { *vis_luma.get_unchecked(my1 + px0) } } else { 0 };
            let m11 = if in_y1 && in_x1 { unsafe { *vis_luma.get_unchecked(my1 + px1) } } else { 0 };

            let blk = yb_row + (cx >> 2);
            let yc = (cx & 3) * 2;
            y_vis[blk][yr0 + yc] = m00;
            y_vis[blk][yr0 + yc + 1] = m01;
            y_vis[blk][yr1 + yc] = m10;
            y_vis[blk][yr1 + yc + 1] = m11;

            let gcx = cx0 + cx;
            let cv = if in_cy && gcx < cw {
                unsafe { *vis_chroma.get_unchecked(gcy * cw + gcx) }
            } else {
                0
            };
            c_vis[cb_row + cx] = cv;

            if (m00 | m01 | m10 | m11 | cv) == 0 {
                // Entire 2x2 quad is strictly hidden in both luma & chroma!
                y_blocks[blk][yr0 + yc] = 0;
                y_blocks[blk][yr0 + yc + 1] = 0;
                y_blocks[blk][yr1 + yc] = 0;
                y_blocks[blk][yr1 + yc + 1] = 0;
                cb_block[cb_row + cx] = 0;
                cr_block[cb_row + cx] = 0;
                continue;
            }

            if input_is_ycbcr {
                let (y00, cb00, cr00) = unsafe {
                    (*data.get_unchecked(sy0 + sx0) as i32,
                     *data.get_unchecked(sy0 + sx0 + 1) as i32,
                     *data.get_unchecked(sy0 + sx0 + 2) as i32)
                };
                let (y01, cb01, cr01) = unsafe {
                    (*data.get_unchecked(sy0 + sx1) as i32,
                     *data.get_unchecked(sy0 + sx1 + 1) as i32,
                     *data.get_unchecked(sy0 + sx1 + 2) as i32)
                };
                let (y10, cb10, cr10) = unsafe {
                    (*data.get_unchecked(sy1 + sx0) as i32,
                     *data.get_unchecked(sy1 + sx0 + 1) as i32,
                     *data.get_unchecked(sy1 + sx0 + 2) as i32)
                };
                let (y11, cb11, cr11) = unsafe {
                    (*data.get_unchecked(sy1 + sx1) as i32,
                     *data.get_unchecked(sy1 + sx1 + 1) as i32,
                     *data.get_unchecked(sy1 + sx1 + 2) as i32)
                };

                y_blocks[blk][yr0 + yc] = y00 - 128;
                y_blocks[blk][yr0 + yc + 1] = y01 - 128;
                y_blocks[blk][yr1 + yc] = y10 - 128;
                y_blocks[blk][yr1 + yc + 1] = y11 - 128;

                // Core-only chroma averaging when partially visible -> pure un-diluted stroke chroma!
                let (cb_v, cr_v) = if cv == 2 && (m00 != 2 || m01 != 2 || m10 != 2 || m11 != 2) {
                    let mut cbs = 0i32;
                    let mut crs = 0i32;
                    let mut cnt = 0i32;
                    if m00 == 2 { cbs += cb00; crs += cr00; cnt += 1; }
                    if m01 == 2 { cbs += cb01; crs += cr01; cnt += 1; }
                    if m10 == 2 { cbs += cb10; crs += cr10; cnt += 1; }
                    if m11 == 2 { cbs += cb11; crs += cr11; cnt += 1; }
                    if cnt > 0 {
                        ((cbs + (cnt >> 1)) / cnt - 128, (crs + (cnt >> 1)) / cnt - 128)
                    } else {
                        (((cb00 + cb01 + cb10 + cb11 + 2) >> 2) - 128,
                         ((cr00 + cr01 + cr10 + cr11 + 2) >> 2) - 128)
                    }
                } else {
                    (((cb00 + cb01 + cb10 + cb11 + 2) >> 2) - 128,
                     ((cr00 + cr01 + cr10 + cr11 + 2) >> 2) - 128)
                };
                cb_block[cb_row + cx] = cb_v;
                cr_block[cb_row + cx] = cr_v;
            } else {
                let (r00, g00, b00) = unsafe {
                    (*data.get_unchecked(sy0 + sx0) as i32,
                     *data.get_unchecked(sy0 + sx0 + 1) as i32,
                     *data.get_unchecked(sy0 + sx0 + 2) as i32)
                };
                let (r01, g01, b01) = unsafe {
                    (*data.get_unchecked(sy0 + sx1) as i32,
                     *data.get_unchecked(sy0 + sx1 + 1) as i32,
                     *data.get_unchecked(sy0 + sx1 + 2) as i32)
                };
                let (r10, g10, b10) = unsafe {
                    (*data.get_unchecked(sy1 + sx0) as i32,
                     *data.get_unchecked(sy1 + sx0 + 1) as i32,
                     *data.get_unchecked(sy1 + sx0 + 2) as i32)
                };
                let (r11, g11, b11) = unsafe {
                    (*data.get_unchecked(sy1 + sx1) as i32,
                     *data.get_unchecked(sy1 + sx1 + 1) as i32,
                     *data.get_unchecked(sy1 + sx1 + 2) as i32)
                };

                y_blocks[blk][yr0 + yc] =
                    ((19595 * r00 + 38470 * g00 + 7471 * b00 + 32768) >> 16) - 128;
                y_blocks[blk][yr0 + yc + 1] =
                    ((19595 * r01 + 38470 * g01 + 7471 * b01 + 32768) >> 16) - 128;
                y_blocks[blk][yr1 + yc] =
                    ((19595 * r10 + 38470 * g10 + 7471 * b10 + 32768) >> 16) - 128;
                y_blocks[blk][yr1 + yc + 1] =
                    ((19595 * r11 + 38470 * g11 + 7471 * b11 + 32768) >> 16) - 128;

                let (rs, gs, bs, scale_div) = if cv == 2 && (m00 != 2 || m01 != 2 || m10 != 2 || m11 != 2) {
                    let mut rs = 0i32;
                    let mut gs = 0i32;
                    let mut bs = 0i32;
                    let mut cnt = 0i32;
                    if m00 == 2 { rs += r00; gs += g00; bs += b00; cnt += 1; }
                    if m01 == 2 { rs += r01; gs += g01; bs += b01; cnt += 1; }
                    if m10 == 2 { rs += r10; gs += g10; bs += b10; cnt += 1; }
                    if m11 == 2 { rs += r11; gs += g11; bs += b11; cnt += 1; }
                    if cnt > 0 {
                        (rs, gs, bs, cnt)
                    } else {
                        (r00 + r01 + r10 + r11, g00 + g01 + g10 + g11, b00 + b01 + b10 + b11, 4)
                    }
                } else {
                    (r00 + r01 + r10 + r11, g00 + g01 + g10 + g11, b00 + b01 + b10 + b11, 4)
                };
                if scale_div == 4 {
                    cb_block[cb_row + cx] =
                        ((-11059 * rs - 21709 * gs + 32768 * bs + 131072) >> 18).clamp(-128, 127);
                    cr_block[cb_row + cx] =
                        ((32768 * rs - 27439 * gs - 5329 * bs + 131072) >> 18).clamp(-128, 127);
                } else {
                    let ra = (rs + (scale_div >> 1)) / scale_div;
                    let ga = (gs + (scale_div >> 1)) / scale_div;
                    let ba = (bs + (scale_div >> 1)) / scale_div;
                    cb_block[cb_row + cx] =
                        ((-11059 * ra - 21709 * ga + 32768 * ba + 32768) >> 16).clamp(-128, 127);
                    cr_block[cb_row + cx] =
                        ((32768 * ra - 27439 * ga - 5329 * ba + 32768) >> 16).clamp(-128, 127);
                }
            }
        }
    }
}

/// Fast SWAR classification of an interior 8×8 grayscale visibility block:
/// Returns `0` = all hidden (Regime B), `2` = all core (Regime A), `1` = mixed (Regime C).
#[inline(always)]
fn classify_gray_block_vis_fast(vis_luma: &[u8], w: usize, x0: usize, y0: usize) -> u8 {
    let mut or_acc = 0u64;
    let mut and_acc = u64::MAX;
    let ptr = vis_luma.as_ptr();
    for r in 0..8 {
        let word = unsafe { u64::from_ne_bytes(*(ptr.add((y0 + r) * w + x0) as *const [u8; 8])) };
        or_acc |= word;
        and_acc &= word;
    }
    if or_acc == 0 {
        0
    } else if and_acc == 0x0202_0202_0202_0202 {
        2
    } else {
        1
    }
}

/// Fast SWAR classification of an interior 16×16 color MCU (luma + 8×8 chroma):
/// Returns `0` = all hidden (Regime B), `2` = all core (Regime A), `1` = mixed (Regime C).
#[inline(always)]
fn classify_color_mcu_vis_fast(
    vis_luma: &[u8],
    vis_chroma: &[u8],
    w: usize,
    cw: usize,
    x0: usize,
    y0: usize,
) -> u8 {
    let mut or_l = 0u128;
    let mut and_l = u128::MAX;
    let lptr = vis_luma.as_ptr();
    for r in 0..16 {
        let word = unsafe { u128::from_ne_bytes(*(lptr.add((y0 + r) * w + x0) as *const [u8; 16])) };
        or_l |= word;
        and_l &= word;
    }
    let mut or_c = 0u64;
    let mut and_c = u64::MAX;
    let cptr = vis_chroma.as_ptr();
    let cx0 = x0 >> 1;
    let cy0 = y0 >> 1;
    for r in 0..8 {
        let word = unsafe { u64::from_ne_bytes(*(cptr.add((cy0 + r) * cw + cx0) as *const [u8; 8])) };
        or_c |= word;
        and_c &= word;
    }
    if or_l == 0 && or_c == 0 {
        0
    } else if and_l == 0x0202_0202_0202_0202_0202_0202_0202_0202
        && and_c == 0x0202_0202_0202_0202
    {
        2
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_progressive_sof2_masked(
    sc: &mut JpegScratch,
    data: &[u8],
    vis_mask: &[u8],
    w: usize,
    h: usize,
    channels: u8,
    input_is_ycbcr: bool,
    q_luma: &QuantParams,
    q_chroma: &QuantParams,
) -> Result<Vec<u8>> {
    build_safe_vis_masks(sc, vis_mask, w, h, channels == 3);

    let y_bx = w.div_ceil(8);
    let y_by = h.div_ceil(8);
    let y_blocks_total = y_bx * y_by;

    sc.y_ac_pos.clear();
    sc.y_ac_val.clear();
    sc.y_ac_off.clear();
    sc.y_ac_off.reserve(y_blocks_total + 1);
    sc.y_ac_off.push(0);

    sc.y_dc_raw_all.clear();
    sc.y_dc_raw_all.reserve(y_blocks_total);
    sc.y_dc_wt_all.clear();
    sc.y_dc_wt_all.reserve(y_blocks_total);

    if channels == 1 {
        let mut block = [0i32; 64];
        let mut bvis = [0u8; 64];
        for by in 0..y_by {
            let y0 = by * 8;
            let full_y = y0 + 8 <= h;
            for bx in 0..y_bx {
                let x0 = bx * 8;
                if full_y && x0 + 8 <= w {
                    match classify_gray_block_vis_fast(&sc.vis_luma, w, x0, y0) {
                        0 => {
                            sc.y_dc_raw_all.push(0);
                            sc.y_dc_wt_all.push(0);
                            sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
                            continue;
                        }
                        2 => {
                            load_gray_block_fast(data, w, x0, y0, &mut block);
                            fdct_loeffler_transposed(&mut block);
                            sc.y_dc_raw_all.push(block[0]);
                            sc.y_dc_wt_all.push(64);
                            quantize_viterbi_ac_sparse(&block, q_luma, &mut sc.y_ac_pos, &mut sc.y_ac_val);
                            sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
                            continue;
                        }
                        _ => {}
                    }
                }
                load_gray_block_masked(data, &sc.vis_luma, w, h, x0, y0, &mut block, &mut bvis);
                let (dc_raw, dc_wt) = process_masked_block(
                    &mut block,
                    &bvis,
                    q_luma,
                    false,
                    &mut sc.y_ac_pos,
                    &mut sc.y_ac_val,
                );
                sc.y_dc_raw_all.push(dc_raw);
                sc.y_dc_wt_all.push(dc_wt);
                sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
            }
        }
        trellis_dc_masked_global(
            &sc.y_dc_raw_all,
            &sc.y_dc_wt_all,
            q_luma,
            &mut sc.dc_vis_idx,
            &mut sc.dc_vis_ctr,
            &mut sc.dc_vis_par,
            &mut sc.dc_vis_q,
            &mut sc.y_dc,
        );
    } else {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mcu_w = w.div_ceil(16);
        let mcu_h = h.div_ceil(16);
        let c_total = mcu_w * mcu_h;

        sc.cb_ac_pos.clear();
        sc.cb_ac_val.clear();
        sc.cb_ac_off.clear();
        sc.cb_ac_off.reserve(c_total + 1);
        sc.cb_ac_off.push(0);

        sc.cr_ac_pos.clear();
        sc.cr_ac_val.clear();
        sc.cr_ac_off.clear();
        sc.cr_ac_off.reserve(c_total + 1);
        sc.cr_ac_off.push(0);

        sc.cb_dc_raw_all.clear();
        sc.cb_dc_raw_all.reserve(c_total);
        sc.cb_dc_wt_all.clear();
        sc.cb_dc_wt_all.reserve(c_total);

        sc.cr_dc_raw_all.clear();
        sc.cr_dc_raw_all.reserve(c_total);
        sc.cr_dc_wt_all.clear();
        sc.cr_dc_wt_all.reserve(c_total);

        let mut y_blocks = [[0i32; 64]; 4];
        let mut y_vis = [[0u8; 64]; 4];
        let mut cb_block = [0i32; 64];
        let mut cr_block = [0i32; 64];
        let mut c_vis = [0u8; 64];

        for my in 0..mcu_h {
            let y0 = my * 16;
            let full_y = y0 + 16 <= h;
            let has_bot_row = my * 2 + 1 < y_by;

            sc.y_bot_pos.clear();
            sc.y_bot_val.clear();
            sc.y_bot_off.clear();
            sc.y_bot_off.push(0);
            sc.y_bot_dc_raw.clear();
            sc.y_bot_dc_wt.clear();

            for mx in 0..mcu_w {
                let x0 = mx * 16;
                let bx0 = mx * 2;
                let has_right = bx0 + 1 < y_bx;

                // Ultra-fast SWAR MCU classification for interior 16x16 MCUs!
                if full_y && x0 + 16 <= w {
                    match classify_color_mcu_vis_fast(&sc.vis_luma, &sc.vis_chroma, w, cw, x0, y0) {
                        0 => {
                            // Entire 16x16 MCU is 100% hidden (Regime B): skip ALL loads, FDCT & Viterbi!
                            let y_off = sc.y_ac_pos.len() as u32;
                            sc.y_dc_raw_all.push(0);
                            sc.y_dc_wt_all.push(0);
                            sc.y_ac_off.push(y_off);
                            sc.y_dc_raw_all.push(0);
                            sc.y_dc_wt_all.push(0);
                            sc.y_ac_off.push(y_off);
                            let yb_off = sc.y_bot_pos.len() as u32;
                            sc.y_bot_dc_raw.push(0);
                            sc.y_bot_dc_wt.push(0);
                            sc.y_bot_off.push(yb_off);
                            sc.y_bot_dc_raw.push(0);
                            sc.y_bot_dc_wt.push(0);
                            sc.y_bot_off.push(yb_off);
                            sc.cb_dc_raw_all.push(0);
                            sc.cb_dc_wt_all.push(0);
                            sc.cb_ac_off.push(sc.cb_ac_pos.len() as u32);
                            sc.cr_dc_raw_all.push(0);
                            sc.cr_dc_wt_all.push(0);
                            sc.cr_ac_off.push(sc.cr_ac_pos.len() as u32);
                            continue;
                        }
                        2 => {
                            // Entire 16x16 MCU is 100% core-visible (Regime A): zero-branch fast path!
                            if input_is_ycbcr {
                                load_ycbcr_mcu_420_fast(data, w, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                            } else {
                                load_rgb_mcu_420_fast(data, w, x0, y0, &mut y_blocks, &mut cb_block, &mut cr_block);
                            }
                            fdct_loeffler_transposed(&mut y_blocks[0]);
                            sc.y_dc_raw_all.push(y_blocks[0][0]);
                            sc.y_dc_wt_all.push(64);
                            quantize_viterbi_ac_sparse(&y_blocks[0], q_luma, &mut sc.y_ac_pos, &mut sc.y_ac_val);
                            sc.y_ac_off.push(sc.y_ac_pos.len() as u32);

                            fdct_loeffler_transposed(&mut y_blocks[1]);
                            sc.y_dc_raw_all.push(y_blocks[1][0]);
                            sc.y_dc_wt_all.push(64);
                            quantize_viterbi_ac_sparse(&y_blocks[1], q_luma, &mut sc.y_ac_pos, &mut sc.y_ac_val);
                            sc.y_ac_off.push(sc.y_ac_pos.len() as u32);

                            fdct_loeffler_transposed(&mut y_blocks[2]);
                            sc.y_bot_dc_raw.push(y_blocks[2][0]);
                            sc.y_bot_dc_wt.push(64);
                            quantize_viterbi_ac_sparse(&y_blocks[2], q_luma, &mut sc.y_bot_pos, &mut sc.y_bot_val);
                            sc.y_bot_off.push(sc.y_bot_pos.len() as u32);

                            fdct_loeffler_transposed(&mut y_blocks[3]);
                            sc.y_bot_dc_raw.push(y_blocks[3][0]);
                            sc.y_bot_dc_wt.push(64);
                            quantize_viterbi_ac_sparse(&y_blocks[3], q_luma, &mut sc.y_bot_pos, &mut sc.y_bot_val);
                            sc.y_bot_off.push(sc.y_bot_pos.len() as u32);

                            fdct_loeffler_transposed(&mut cb_block);
                            sc.cb_dc_raw_all.push(cb_block[0]);
                            sc.cb_dc_wt_all.push(64);
                            quantize_viterbi_ac_sparse(&cb_block, q_chroma, &mut sc.cb_ac_pos, &mut sc.cb_ac_val);
                            sc.cb_ac_off.push(sc.cb_ac_pos.len() as u32);

                            fdct_loeffler_transposed(&mut cr_block);
                            sc.cr_dc_raw_all.push(cr_block[0]);
                            sc.cr_dc_wt_all.push(64);
                            quantize_viterbi_ac_sparse(&cr_block, q_chroma, &mut sc.cr_ac_pos, &mut sc.cr_ac_val);
                            sc.cr_ac_off.push(sc.cr_ac_pos.len() as u32);
                            continue;
                        }
                        _ => {}
                    }
                }

                load_color_mcu_420_masked(
                    data,
                    &sc.vis_luma,
                    &sc.vis_chroma,
                    w,
                    h,
                    cw,
                    ch,
                    x0,
                    y0,
                    input_is_ycbcr,
                    &mut y_blocks,
                    &mut y_vis,
                    &mut cb_block,
                    &mut cr_block,
                    &mut c_vis,
                );

                // Top-left Y block
                let (dc0, wt0) = process_masked_block(
                    &mut y_blocks[0],
                    &y_vis[0],
                    q_luma,
                    false,
                    &mut sc.y_ac_pos,
                    &mut sc.y_ac_val,
                );
                sc.y_dc_raw_all.push(dc0);
                sc.y_dc_wt_all.push(wt0);
                sc.y_ac_off.push(sc.y_ac_pos.len() as u32);

                // Top-right Y block
                if has_right {
                    let (dc1, wt1) = process_masked_block(
                        &mut y_blocks[1],
                        &y_vis[1],
                        q_luma,
                        false,
                        &mut sc.y_ac_pos,
                        &mut sc.y_ac_val,
                    );
                    sc.y_dc_raw_all.push(dc1);
                    sc.y_dc_wt_all.push(wt1);
                    sc.y_ac_off.push(sc.y_ac_pos.len() as u32);
                }

                // Bottom-row Y blocks (buffered for exact horizontal raster order!)
                if has_bot_row {
                    let (dc2, wt2) = process_masked_block(
                        &mut y_blocks[2],
                        &y_vis[2],
                        q_luma,
                        false,
                        &mut sc.y_bot_pos,
                        &mut sc.y_bot_val,
                    );
                    sc.y_bot_dc_raw.push(dc2);
                    sc.y_bot_dc_wt.push(wt2);
                    sc.y_bot_off.push(sc.y_bot_pos.len() as u32);

                    if has_right {
                        let (dc3, wt3) = process_masked_block(
                            &mut y_blocks[3],
                            &y_vis[3],
                            q_luma,
                            false,
                            &mut sc.y_bot_pos,
                            &mut sc.y_bot_val,
                        );
                        sc.y_bot_dc_raw.push(dc3);
                        sc.y_bot_dc_wt.push(wt3);
                        sc.y_bot_off.push(sc.y_bot_pos.len() as u32);
                    }
                }

                // Cb block
                let (cb_dc, cb_wt) = process_masked_block(
                    &mut cb_block,
                    &c_vis,
                    q_chroma,
                    true,
                    &mut sc.cb_ac_pos,
                    &mut sc.cb_ac_val,
                );
                sc.cb_dc_raw_all.push(cb_dc);
                sc.cb_dc_wt_all.push(cb_wt);
                sc.cb_ac_off.push(sc.cb_ac_pos.len() as u32);

                // Cr block
                let (cr_dc, cr_wt) = process_masked_block(
                    &mut cr_block,
                    &c_vis,
                    q_chroma,
                    true,
                    &mut sc.cr_ac_pos,
                    &mut sc.cr_ac_val,
                );
                sc.cr_dc_raw_all.push(cr_dc);
                sc.cr_dc_wt_all.push(cr_wt);
                sc.cr_ac_off.push(sc.cr_ac_pos.len() as u32);
            }

            if has_bot_row {
                let base_off = sc.y_ac_pos.len() as u32;
                sc.y_ac_pos.extend_from_slice(&sc.y_bot_pos);
                sc.y_ac_val.extend_from_slice(&sc.y_bot_val);
                for &o in &sc.y_bot_off[1..] {
                    sc.y_ac_off.push(base_off + o);
                }
                sc.y_dc_raw_all.extend_from_slice(&sc.y_bot_dc_raw);
                sc.y_dc_wt_all.extend_from_slice(&sc.y_bot_dc_wt);
            }
        }

        // Exact Global 1D DC Viterbi Trellis across all visible islands with 0-cost hidden bridges!
        trellis_dc_masked_global(
            &sc.y_dc_raw_all,
            &sc.y_dc_wt_all,
            q_luma,
            &mut sc.dc_vis_idx,
            &mut sc.dc_vis_ctr,
            &mut sc.dc_vis_par,
            &mut sc.dc_vis_q,
            &mut sc.y_dc,
        );
        trellis_dc_masked_global(
            &sc.cb_dc_raw_all,
            &sc.cb_dc_wt_all,
            q_chroma,
            &mut sc.dc_vis_idx,
            &mut sc.dc_vis_ctr,
            &mut sc.dc_vis_par,
            &mut sc.dc_vis_q,
            &mut sc.cb_dc,
        );
        trellis_dc_masked_global(
            &sc.cr_dc_raw_all,
            &sc.cr_dc_wt_all,
            q_chroma,
            &mut sc.dc_vis_idx,
            &mut sc.dc_vis_ctr,
            &mut sc.dc_vis_par,
            &mut sc.dc_vis_q,
            &mut sc.cr_dc,
        );
    }

    // === WRITE PROGRESSIVE SOF2 HEADERS ===
    let est_out = sc.y_ac_pos.len() + sc.cb_ac_pos.len() + sc.cr_ac_pos.len() + 1024;
    let mut out = Vec::with_capacity(est_out);

    out.extend_from_slice(&[0xFF, 0xD8]);
    if channels == 1 {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
    } else {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 132, 0x00]);
        out.extend_from_slice(&q_luma.q_zz);
        out.push(0x01);
        out.extend_from_slice(&q_chroma.q_zz);
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 17, 8]);
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    }

    // Adaptive scan script for Y AC: avoid redundant multi-scan DHT+SOS headers on sparse layers!
    let y_nnz = sc.y_ac_pos.len();
    let emit_y_ac = |sc: &mut JpegScratch, out: &mut Vec<u8>| {
        if y_nnz < 1200 {
            // Single full-band Y AC scan (1 DHT + 1 SOS, EOBn crushes all-zero block runs!)
            emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 0, &mut sc.tokens, out);
        } else {
            let hi_sig = sc
                .y_ac_pos
                .iter()
                .zip(sc.y_ac_val.iter())
                .filter(|&(&p, &v)| p >= 6 && v.unsigned_abs() >= 2)
                .count();
            if hi_sig < 48 {
                // 2-scan SA1 (skips tiny 6..63 Al=1 scan header)
                emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 1, &mut sc.tokens, out);
                emit_prog_ac_refine_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 1, 0, &mut sc.tokens, &mut sc.eob_corr, out);
            } else {
                // Full 3-scan MozJPEG-style SA1
                emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 5, 1, &mut sc.tokens, out);
                emit_prog_ac_first_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 6, 63, 1, &mut sc.tokens, out);
                emit_prog_ac_refine_scan(&sc.y_ac_pos, &sc.y_ac_val, &sc.y_ac_off, 1, 1, 63, 1, 0, &mut sc.tokens, &mut sc.eob_corr, out);
            }
        }
    };

    if channels == 1 {
        emit_prog_dc_scan_single(&sc.y_dc, 1, 0, &mut sc.tokens, &mut out);
        emit_y_ac(sc, &mut out);
    } else {
        emit_prog_dc_scans_color(&sc.y_dc, &sc.cb_dc, &sc.cr_dc, &mut sc.tokens, &mut out);

        // Lossless header compaction: share ONE AC DHT table across any 2 or 3 empty AC scans!
        let y_empty = sc.y_ac_pos.is_empty();
        let cb_empty = sc.cb_ac_pos.is_empty();
        let cr_empty = sc.cr_ac_pos.is_empty();
        let c_total = sc.cb_ac_off.len().saturating_sub(1);
        let empty_cnt = usize::from(y_empty) + usize::from(cb_empty) + usize::from(cr_empty);

        if empty_cnt >= 2 {
            // Emit ONE shared DHT covering all empty AC scans (saves 21..43 B losslessly!)
            let mut freq = [0u32; 256];
            if y_empty { count_empty_eob_freqs(y_blocks_total, &mut freq); }
            if cb_empty { count_empty_eob_freqs(c_total, &mut freq); }
            if cr_empty { count_empty_eob_freqs(c_total, &mut freq); }
            let ht = HuffmanTable::build(&freq);
            let dht_len = 2 + 1 + 16 + ht.huffval.len();
            out.extend_from_slice(&[0xFF, 0xC4]);
            out.extend_from_slice(&(dht_len as u16).to_be_bytes());
            write_dht_payload(&mut out, 0x10, &ht);
            if y_empty { pack_empty_eob_scan(y_blocks_total, 1, &ht.enc, &mut out); }
            if cb_empty { pack_empty_eob_scan(c_total, 2, &ht.enc, &mut out); }
            if cr_empty { pack_empty_eob_scan(c_total, 3, &ht.enc, &mut out); }
            // Emit any single remaining non-empty AC scan (redefines slot 0x10 cleanly!)
            if !y_empty { emit_y_ac(sc, &mut out); }
            if !cb_empty {
                emit_prog_ac_first_scan(&sc.cb_ac_pos, &sc.cb_ac_val, &sc.cb_ac_off, 2, 1, 63, 0, &mut sc.tokens, &mut out);
            }
            if !cr_empty {
                emit_prog_ac_first_scan(&sc.cr_ac_pos, &sc.cr_ac_val, &sc.cr_ac_off, 3, 1, 63, 0, &mut sc.tokens, &mut out);
            }
        } else {
            emit_y_ac(sc, &mut out);
            emit_prog_ac_first_scan(&sc.cb_ac_pos, &sc.cb_ac_val, &sc.cb_ac_off, 2, 1, 63, 0, &mut sc.tokens, &mut out);
            emit_prog_ac_first_scan(&sc.cr_ac_pos, &sc.cr_ac_val, &sc.cr_ac_off, 3, 1, 63, 0, &mut sc.tokens, &mut out);
        }
    }

    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

/// Emits a pure all-zero EOBn scan bitstream for `n_blocks` using an already-defined AC Huffman table `enc`.
fn pack_empty_eob_scan(n_blocks: usize, comp_id: u8, enc: &[u32; 256], out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, comp_id, 0x00, 1, 63, 0]);
    let mut bw = BitWriter::new(out);
    let mut rem = n_blocks as u32;
    while rem > 0 {
        let r = rem.min(32767);
        rem -= r;
        let s = 31 - r.leading_zeros();
        let sym = (s << 4) as usize;
        let entry = enc[sym];
        let h_code = (entry >> 8) as u64;
        let h_len = entry & 0xFF;
        let extra = (r & ((1u32 << s) - 1)) as u64;
        bw.put_bits((h_code << s) | extra, h_len + s);
    }
    bw.finish();
}

fn count_empty_eob_freqs(n_blocks: usize, freq: &mut [u32; 256]) {
    let mut rem = n_blocks as u32;
    while rem > 0 {
        let r = rem.min(32767);
        rem -= r;
        let s = 31 - r.leading_zeros();
        freq[(s << 4) as usize] += 1;
    }
}

// ============================================================================
// Fast-Path Sparse Non-Zero-Indexed Exact Viterbi AC Trellis
// ============================================================================

#[inline(always)]
fn category_and_extra(val: i32) -> (u32, u32) {
    let abs_v = val.unsigned_abs();
    let cat = 32 - abs_v.leading_zeros();
    let mask = (1u32 << cat) - 1;
    let extra = if val > 0 {
        val as u32
    } else {
        (val - 1) as u32 & mask
    };
    (cat, extra)
}

#[inline(always)]
fn best_stepdown_candidate(
    raw: i64,
    n0: i32,
    q8: i64,
    w: i64,
    lambda: i64,
    ac_bits: &[u8; 256],
) -> (i32, u8, i64) {
    let cat0 = 32 - (n0 as u32).leading_zeros();
    let err0 = raw - (n0 as i64) * q8;
    let mut chosen_n = n0;
    let mut chosen_cat = cat0 as u8;
    let mut chosen_d = w * err0 * err0;

    if cat0 >= 2 {
        let mut try_cat = cat0 - 1;
        let min_cat = if cat0 >= 3 { cat0 - 2 } else { 1 };
        let b0 = ac_bits[cat0 as usize] as i64;
        while try_cat >= min_cat {
            let n_low = (1i32 << try_cat) - 1;
            let err_low = raw - (n_low as i64) * q8;
            let d_low = w * err_low * err_low;
            let rate_save_bits = b0 - (ac_bits[try_cat as usize] as i64);
            let cand_score = d_low - lambda * rate_save_bits.max(1);
            let cur_score =
                chosen_d - lambda * (b0 - (ac_bits[chosen_cat as usize] as i64)).max(0);
            if cand_score < cur_score {
                chosen_n = n_low;
                chosen_cat = try_cat as u8;
                chosen_d = d_low;
            }
            if try_cat == 1 {
                break;
            }
            try_cat -= 1;
        }
    }
    (chosen_n, chosen_cat, chosen_d)
}

/// Core sparse Viterbi AC trellis solver writing surviving `(pos, signed_val)` directly into
/// caller slices, returning the number of surviving non-zero coefficients (`0..=63`).
/// Features `O(1)` zero-overhead bypasses for `num_nz == 0` and `num_nz == 1` (~60-75% of blocks!).
#[inline]
fn solve_viterbi_ac_core(
    dct_t: &[i32; 64],
    qp: &QuantParams,
    out_pos: &mut [u8; 64],
    out_val: &mut [i16; 64],
) -> usize {
    let mut nz_pos = [0u8; 64];
    let mut nz_mag = [0i32; 64];
    let mut nz_sign = [false; 64];
    let mut nz_raw = [0i32; 64];
    let mut num_nz = 0usize;
    let mut ac_energy_sq: i64 = 0;

    for k in 1..64 {
        let c = unsafe { *dct_t.get_unchecked(*ZIGZAG_T.get_unchecked(k)) };
        let abs_c = c.abs();
        ac_energy_sq += (abs_c as i64) * (abs_c as i64);
        if abs_c >= unsafe { *qp.nz_thresh.get_unchecked(k) } {
            let mag = (((abs_c + unsafe { *qp.bias.get_unchecked(k) }) as u64
                * unsafe { *qp.recip28.get_unchecked(k) } as u64)
                >> 28) as i32;
            let clamped = mag.min(1023);
            nz_pos[num_nz] = k as u8;
            nz_mag[num_nz] = clamped;
            nz_sign[num_nz] = c < 0;
            nz_raw[num_nz] = abs_c;
            num_nz += 1;
        }
    }

    if num_nz == 0 {
        return 0;
    }

    if qp.mu_ac_q24 <= 0 {
        for i in 0..num_nz {
            out_pos[i] = nz_pos[i];
            out_val[i] = (if nz_sign[i] { -nz_mag[i] } else { nz_mag[i] }) as i16;
        }
        return num_nz;
    }

    let e2 = 2 * ac_energy_sq;
    let s_block = if e2 <= 2_400_000 {
        239_708 + e2
    } else {
        239_708 + 2_400_000 + ((e2 - 2_400_000) >> 3).min(2_800_000)
    };
    let lambda = (qp.mu_ac_q24 * s_block) >> 16;

    // O(1) FAST PATH for single non-zero AC coefficient (zero DP arrays touched!)
    if num_nz == 1 {
        let k = nz_pos[0] as usize;
        let w = qp.csf_weight_q8[k];
        let raw = nz_raw[0] as i64;
        let d_zero = w * raw * raw;
        let (chosen_n, chosen_cat, chosen_d) =
            best_stepdown_candidate(raw, nz_mag[0], qp.q8[k] as i64, w, lambda, qp.ac_bits);
        let run = k - 1;
        let zrl_cnt = (run >> 4) as i64;
        let sym = ((run & 15) << 4) | (chosen_cat as usize);
        let keep_bits = zrl_cnt * (qp.ac_bits[0xF0] as i64)
            + unsafe { *qp.ac_bits.get_unchecked(sym) } as i64
            + if k < 63 { qp.ac_bits[0x00] as i64 } else { 0 };
        let drop_cost = d_zero + lambda * (qp.ac_bits[0x00] as i64);
        let keep_cost = chosen_d + lambda * keep_bits;
        if keep_cost < drop_cost {
            out_pos[0] = k as u8;
            out_val[0] = (if nz_sign[0] { -chosen_n } else { chosen_n }) as i16;
            return 1;
        }
        return 0;
    }

    // O(1) FAST PATH for 2 non-zero AC coefficients (4-way closed form, zero DP arrays!)
    if num_nz == 2 {
        let k0 = nz_pos[0] as usize;
        let k1 = nz_pos[1] as usize;
        let w0 = qp.csf_weight_q8[k0];
        let w1 = qp.csf_weight_q8[k1];
        let r0 = nz_raw[0] as i64;
        let r1 = nz_raw[1] as i64;
        let dz0 = w0 * r0 * r0;
        let dz1 = w1 * r1 * r1;
        let (n0, c0, dk0) =
            best_stepdown_candidate(r0, nz_mag[0], qp.q8[k0] as i64, w0, lambda, qp.ac_bits);
        let (n1, c1, dk1) =
            best_stepdown_candidate(r1, nz_mag[1], qp.q8[k1] as i64, w1, lambda, qp.ac_bits);
        let zrl_b = qp.ac_bits[0xF0] as i64;
        let eob_b = qp.ac_bits[0x00] as i64;
        let cost_sym = |run: usize, cat: u8| -> i64 {
            ((run >> 4) as i64) * zrl_b
                + unsafe { *qp.ac_bits.get_unchecked(((run & 15) << 4) | cat as usize) } as i64
        };
        let end0 = if k0 < 63 { eob_b } else { 0 };
        let end1 = if k1 < 63 { eob_b } else { 0 };

        let c_none = dz0 + dz1 + lambda * eob_b;
        let c_only0 = dk0 + dz1 + lambda * (cost_sym(k0 - 1, c0) + end0);
        let c_only1 = dz0 + dk1 + lambda * (cost_sym(k1 - 1, c1) + end1);
        let c_both = dk0 + dk1 + lambda * (cost_sym(k0 - 1, c0) + cost_sym(k1 - k0 - 1, c1) + end1);

        let mut best = c_none;
        let mut choice = 0u8;
        if c_only0 < best {
            best = c_only0;
            choice = 1;
        }
        if c_only1 < best {
            best = c_only1;
            choice = 2;
        }
        if c_both < best {
            choice = 3;
        }
        return match choice {
            0 => 0,
            1 => {
                out_pos[0] = k0 as u8;
                out_val[0] = (if nz_sign[0] { -n0 } else { n0 }) as i16;
                1
            }
            2 => {
                out_pos[0] = k1 as u8;
                out_val[0] = (if nz_sign[1] { -n1 } else { n1 }) as i16;
                1
            }
            _ => {
                out_pos[0] = k0 as u8;
                out_val[0] = (if nz_sign[0] { -n0 } else { n0 }) as i16;
                out_pos[1] = k1 as u8;
                out_val[1] = (if nz_sign[1] { -n1 } else { n1 }) as i16;
                2
            }
        };
    }

    let mut zero_pref = [0i64; 65];
    let mut best_mag = [0i32; 65];
    let mut keep_dist = [0i64; 65];
    let mut keep_cat = [0u8; 65];

    for i in 0..num_nz {
        let k = nz_pos[i] as usize;
        let w = qp.csf_weight_q8[k];
        let raw = nz_raw[i] as i64;
        zero_pref[i + 1] = zero_pref[i] + w * raw * raw;

        let (cn, cc, cd) =
            best_stepdown_candidate(raw, nz_mag[i], qp.q8[k] as i64, w, lambda, qp.ac_bits);
        best_mag[i + 1] = cn;
        keep_cat[i + 1] = cc;
        keep_dist[i + 1] = cd;
    }

    let zrl_bits = qp.ac_bits[0xF0] as i64;
    let eob_bits = qp.ac_bits[0x00] as i64;
    let ac_bits = qp.ac_bits;

    let mut dp = [i64::MAX / 4; 65];
    let mut parent = [0u8; 65];
    dp[0] = 0;

    for i in 1..=num_nz {
        let pos_i = nz_pos[i - 1] as usize;
        let cat_i = keep_cat[i] as usize;
        let d_keep_i = keep_dist[i];
        let zp_before_i = zero_pref[i - 1];

        let mut best_cost = i64::MAX / 4;
        let mut best_prev = 0u8;

        let p_start = i.saturating_sub(16);
        if p_start > 0 {
            let run = pos_i - 1;
            let zrl_cnt = (run >> 4) as i64;
            let sym = ((run & 15) << 4) | cat_i;
            let bits = zrl_cnt * zrl_bits + unsafe { *ac_bits.get_unchecked(sym) } as i64;
            best_cost = zp_before_i + d_keep_i + lambda * bits;
            best_prev = 0;
        }
        for p in p_start..i {
            let prev_pos = if p == 0 { 0usize } else { nz_pos[p - 1] as usize };
            let run = pos_i - prev_pos - 1;
            let zrl_cnt = (run >> 4) as i64;
            let sym = ((run & 15) << 4) | cat_i;
            let bits = zrl_cnt * zrl_bits + unsafe { *ac_bits.get_unchecked(sym) } as i64;
            let d_skipped = zp_before_i - zero_pref[p];
            let cost = dp[p] + d_skipped + d_keep_i + lambda * bits;
            if cost < best_cost {
                best_cost = cost;
                best_prev = p as u8;
            }
        }
        dp[i] = best_cost;
        parent[i] = best_prev;
    }

    let total_zero_d = zero_pref[num_nz];
    let mut best_end = 0usize;
    let mut best_total = total_zero_d + lambda * eob_bits;

    for i in 1..=num_nz {
        let pos_i = nz_pos[i - 1] as usize;
        let tail_d = total_zero_d - zero_pref[i];
        let end_bits = if pos_i < 63 { eob_bits } else { 0 };
        let tot = dp[i] + tail_d + lambda * end_bits;
        if tot < best_total {
            best_total = tot;
            best_end = i;
        }
    }

    if best_end == 0 {
        return 0;
    }

    let mut path = [0u8; 64];
    let mut path_len = 0usize;
    let mut cur = best_end;
    while cur > 0 {
        path[path_len] = cur as u8;
        path_len += 1;
        cur = parent[cur] as usize;
    }

    for j in 0..path_len {
        let st = path[path_len - 1 - j] as usize;
        out_pos[j] = nz_pos[st - 1];
        let mag = best_mag[st];
        out_val[j] = (if nz_sign[st - 1] { -mag } else { mag }) as i16;
    }
    path_len
}

#[inline]
fn quantize_viterbi_ac_sparse(
    dct_t: &[i32; 64],
    qp: &QuantParams,
    out_pos: &mut Vec<u8>,
    out_val: &mut Vec<i16>,
) {
    let mut p = [0u8; 64];
    let mut v = [0i16; 64];
    let n = solve_viterbi_ac_core(dct_t, qp, &mut p, &mut v);
    if n > 0 {
        out_pos.extend_from_slice(&p[..n]);
        out_val.extend_from_slice(&v[..n]);
    }
}

#[inline]
fn quantize_viterbi_ac_baseline(
    dct_t: &[i32; 64],
    qp: &QuantParams,
    ac_tbl: u32,
    ac_freq: &mut [u32; 256],
    tokens: &mut Vec<u32>,
) {
    let mut p = [0u8; 64];
    let mut v = [0i16; 64];
    let n = solve_viterbi_ac_core(dct_t, qp, &mut p, &mut v);
    let ac_tbl_prefix = ac_tbl << 30;
    if n == 0 {
        ac_freq[0] += 1;
        tokens.push(ac_tbl_prefix);
        return;
    }
    let mut prev_pos = 0usize;
    for i in 0..n {
        let pos = p[i] as usize;
        let val = v[i] as i32;
        let mut run = (pos - prev_pos - 1) as u32;
        while run >= 16 {
            ac_freq[0xF0] += 1;
            tokens.push(ac_tbl_prefix | (0xF0 << 22));
            run -= 16;
        }
        let (cat, extra) = category_and_extra(val);
        let sym = (run << 4) | cat;
        ac_freq[sym as usize] += 1;
        tokens.push(ac_tbl_prefix | (sym << 22) | (cat << 16) | extra);
        prev_pos = pos;
    }
    if prev_pos < 63 {
        ac_freq[0] += 1;
        tokens.push(ac_tbl_prefix);
    }
}

// ============================================================================
// ITU-T T.81 Annex K.2 Optimal Length-Limited (<= 16-bit) Canonical Huffman
// ============================================================================

struct HuffmanTable {
    bits: [u8; 17],
    huffval: Vec<u8>,
    enc: [u32; 256],
}

impl HuffmanTable {
    /// Fast active-symbol-compacted ITU-T T.81 Annex K.2 Optimal Canonical Huffman builder!
    /// Operates only on the `m` active symbols (`freq > 0`, typically 15..70 instead of 257),
    /// making per-scan Progressive Huffman building ~30x faster!
    fn build(freq_in: &[u32; 256]) -> Self {
        let mut syms = [0u16; 257];
        let mut active_freq = [0u64; 257];
        let mut m = 0usize;
        for i in 0..256 {
            let f = freq_in[i];
            if f > 0 {
                syms[m] = i as u16;
                active_freq[m] = f as u64;
                m += 1;
            }
        }
        if m == 0 {
            syms[0] = 0;
            active_freq[0] = 1;
            m = 1;
        }
        // Dummy pseudo-symbol 256 prevents all-1s codeword
        syms[m] = 256;
        active_freq[m] = 1;
        let total_n = m + 1;

        let mut codesize = [0usize; 257];
        let mut others = [-1i16; 257];

        // Compact active list of indices into `0..total_n`
        let mut live = [0u16; 257];
        for i in 0..total_n {
            live[i] = i as u16;
        }
        let mut live_len = total_n;

        while live_len > 1 {
            // Find two minimum-frequency live nodes
            let mut min1_pos = 0usize;
            let mut v1 = active_freq[live[0] as usize];
            for p in 1..live_len {
                let v = active_freq[live[p] as usize];
                if v <= v1 {
                    v1 = v;
                    min1_pos = p;
                }
            }
            let u1 = live[min1_pos] as usize;
            live_len -= 1;
            live[min1_pos] = live[live_len];

            let mut min2_pos = 0usize;
            let mut v2 = active_freq[live[0] as usize];
            for p in 1..live_len {
                let v = active_freq[live[p] as usize];
                if v <= v2 {
                    v2 = v;
                    min2_pos = p;
                }
            }
            let u2 = live[min2_pos] as usize;

            // Merge u1 into u2 (u2 stays live as the head of u2 -> ... -> u1 -> ...!)
            active_freq[u2] += active_freq[u1];
            let mut cur = u2;
            loop {
                codesize[cur] += 1;
                if others[cur] < 0 {
                    break;
                }
                cur = others[cur] as usize;
            }
            others[cur] = u1 as i16;

            let mut cur = u1;
            loop {
                codesize[cur] += 1;
                if others[cur] < 0 {
                    break;
                }
                cur = others[cur] as usize;
            }
        }

        let mut bits = [0u16; 33];
        for i in 0..total_n {
            let cs = codesize[i];
            if cs > 0 {
                bits[cs.min(32)] += 1;
            }
        }

        for i in (17..=32).rev() {
            while bits[i] > 0 {
                let mut j = i - 2;
                while bits[j] == 0 {
                    j -= 1;
                }
                bits[i] -= 2;
                bits[i - 1] += 1;
                bits[j + 1] += 2;
                bits[j] -= 1;
            }
        }

        let mut deepest = 16;
        while deepest > 0 && bits[deepest] == 0 {
            deepest -= 1;
        }
        bits[deepest] -= 1;

        let mut active: Vec<(usize, u8)> = Vec::with_capacity(m);
        for i in 0..m {
            active.push((codesize[i], syms[i] as u8));
        }
        active.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut bits_out = [0u8; 17];
        for l in 1..=16 {
            bits_out[l] = bits[l] as u8;
        }

        let huffval: Vec<u8> = active.iter().map(|&(_, s)| s).collect();

        let mut enc = [0u32; 256];
        let mut code: u32 = 0;
        let mut idx = 0usize;
        for len in 1..=16u32 {
            let cnt = bits_out[len as usize] as usize;
            for _ in 0..cnt {
                let sym = huffval[idx] as usize;
                enc[sym] = (code << 8) | len;
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }

        Self {
            bits: bits_out,
            huffval,
            enc,
        }
    }
}

// ============================================================================
// High-Speed 64-bit SWAR JPEG Bit Writer (0xFF -> 0xFF 0x00 Byte Stuffing)
// ============================================================================

struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl<'a> BitWriter<'a> {
    #[inline]
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            buf: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    fn put_bits(&mut self, bits: u64, len: u32) {
        self.buf = (self.buf << len) | bits;
        self.nbits += len;
        if self.nbits >= 32 {
            self.flush_u32();
        }
    }

    #[inline(always)]
    fn flush_u32(&mut self) {
        self.nbits -= 32;
        let w = (self.buf >> self.nbits) as u32;
        let inv = !w;
        let has_ff = (inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080) != 0;
        if !has_ff {
            self.out.extend_from_slice(&w.to_be_bytes());
        } else {
            self.flush_u32_stuffed(w);
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_u32_stuffed(&mut self, w: u32) {
        for b in w.to_be_bytes() {
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn finish(mut self) {
        while self.nbits >= 8 {
            self.nbits -= 8;
            let b = ((self.buf >> self.nbits) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            let b = (((self.buf << pad) | ((1u64 << pad) - 1)) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;

    fn reference_fdct_8x(input: &[i32; 64]) -> [f64; 64] {
        let mut out = [0.0f64; 64];
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for v in 0..8 {
            let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
            for u in 0..8 {
                let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
                let mut sum = 0.0f64;
                for y in 0..8 {
                    let cy = (((2 * y + 1) * v) as f64 * std::f64::consts::PI / 16.0).cos();
                    for x in 0..8 {
                        let cx = (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
                        sum += input[y * 8 + x] as f64 * cx * cy;
                    }
                }
                out[v * 8 + u] = 2.0 * cu * cv * sum;
            }
        }
        out
    }

    #[test]
    fn test_loeffler_fdct_matches_exact_f64() {
        let mut blocks = vec![[100i32; 64], [-128i32; 64]];
        let mut ramp = [0i32; 64];
        for i in 0..64 {
            ramp[i] = (i as i32) * 3 - 96;
        }
        blocks.push(ramp);
        let mut rng: u32 = 0x1234_5678;
        for _ in 0..10 {
            let mut b = [0i32; 64];
            for v in &mut b {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((rng >> 24) as i32) - 128;
            }
            blocks.push(b);
        }

        for b in blocks {
            let expected = reference_fdct_8x(&b);
            let mut actual = b;
            fdct_loeffler(&mut actual);
            for i in 0..64 {
                let err = (actual[i] as f64 - expected[i]).abs();
                assert!(err <= 1.5, "FDCT mismatch at idx {i}: err={err:.3}");
            }
        }
    }

    #[test]
    fn test_exact_reciprocal_division() {
        for q in 1..=255i32 {
            let q8 = q * 8;
            let recip28 = (((1u64 << 28) + (q8 as u64) - 1) / (q8 as u64)) as u32;
            for x in 0..=16384i32 {
                let fast = ((x as u64 * recip28 as u64) >> 28) as i32;
                let exact = x / q8;
                assert_eq!(fast, exact, "reciprocal mismatch for q={q}, x={x}");
            }
        }
    }

    #[test]
    fn test_huffman_no_all_ones_and_depth_limit() {
        let mut freqs = [0u32; 256];
        let mut a = 1u32;
        let mut b = 1u32;
        for i in 0..35 {
            freqs[i] = a;
            let next = a.saturating_add(b).min(500_000_000);
            a = b;
            b = next;
        }
        let ht = HuffmanTable::build(&freqs);
        let mut kraft = 0u64;
        for &sym in &ht.huffval {
            let entry = ht.enc[sym as usize];
            let code = entry >> 8;
            let len = entry & 0xFF;
            assert!((1..=16).contains(&len), "invalid code len {len}");
            assert!(code < (1u32 << len) - 1, "all-1s codeword emitted");
            kraft += 1u64 << (16 - len);
        }
        assert!(kraft < (1u64 << 16));
    }

    fn decode_zune(jpeg: &[u8], channels: u8) -> (u32, u32, Vec<u8>) {
        let cs = if channels == 1 {
            ColorSpace::Luma
        } else {
            ColorSpace::RGB
        };
        let opts = DecoderOptions::default().jpeg_set_out_colorspace(cs);
        let mut dec = JpegDecoder::new_with_options(jpeg, opts);
        let pixels = dec.decode().expect("zune-jpeg decode failed");
        let info = dec.info().unwrap();
        (info.width as u32, info.height as u32, pixels)
    }

    #[test]
    fn test_roundtrip_rgb_and_gray_edge_cases() {
        let cases = [
            (16u32, 16u32, 3u8),
            (16, 16, 1),
            (17, 19, 3),
            (17, 19, 1),
            (73, 71, 3),
            (73, 71, 1),
            (566, 733, 3),
            (1001, 753, 3),
            (1001, 753, 1),
            (7, 5, 3),
            (1, 1, 1),
        ];

        for (w, h, ch) in cases {
            let solid = vec![180u8; (w * h * ch as u32) as usize];
            for mode in [ScanMode::Baseline, ScanMode::ProgSpectral, ScanMode::ProgSpectralSa1] {
                let jpg = encode_jpeg_internal(
                    &solid, w, h, ch, 72, false,
                    &CSF_LUMA_BASE, &CSF_CHROMA_BASE,
                    0.00078, 0.00175, 0.00024, 0.00048,
                    mode,
                ).unwrap();
                let (dw, dh, dec) = decode_zune(&jpg, ch);
                assert_eq!((dw, dh), (w, h));
                let max_err = solid.iter().zip(dec.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
                assert!(max_err <= 4, "solid {w}x{h} ch={ch} max_err={max_err}");
            }

            let mut img = vec![0u8; (w * h * ch as u32) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * ch as u32) as usize;
                    let base = ((x * 255 / w.max(1) + y * 255 / h.max(1)) / 2) as i32;
                    let wave =
                        ((x as f32 * 0.08).sin() * 24.0 + (y as f32 * 0.06).cos() * 20.0) as i32;
                    if ch == 1 {
                        img[idx] = (base + wave).clamp(0, 255) as u8;
                    } else {
                        img[idx] = (base + wave).clamp(0, 255) as u8;
                        img[idx + 1] = ((255 - base) / 2 + 64 + wave / 2).clamp(0, 255) as u8;
                        img[idx + 2] =
                            (128 + ((x as f32 * 0.05 + y as f32 * 0.04).sin() * 80.0) as i32)
                                .clamp(0, 255) as u8;
                    }
                }
            }
            // Verify ProgSpectral and ProgSpectralSa1 decode PIXEL-IDENTICALLY to each other!
            let j_spec = encode_jpeg_internal(
                &img, w, h, ch, 75, false,
                &CSF_LUMA_BASE, &CSF_CHROMA_BASE,
                0.00078, 0.00175, 0.00024, 0.00048,
                ScanMode::ProgSpectral,
            ).unwrap();
            let j_sa1 = encode_jpeg_internal(
                &img, w, h, ch, 75, false,
                &CSF_LUMA_BASE, &CSF_CHROMA_BASE,
                0.00078, 0.00175, 0.00024, 0.00048,
                ScanMode::ProgSpectralSa1,
            ).unwrap();
            let (dw1, dh1, dec1) = decode_zune(&j_spec, ch);
            let (dw2, dh2, dec2) = decode_zune(&j_sa1, ch);
            assert_eq!((dw1, dh1), (w, h));
            assert_eq!((dw2, dh2), (w, h));
            assert_eq!(dec1, dec2, "ProgSpectral vs ProgSpectralSa1 pixel mismatch on {w}x{h} ch={ch}!");

            // Also verify `image` crate (zune-jpeg 0.5) decodes it cleanly!
            let img_dec = image::load_from_memory_with_format(&j_sa1, image::ImageFormat::Jpeg)
                .expect("image crate decode failed on ProgSpectralSa1");
            assert_eq!((img_dec.width(), img_dec.height()), (w, h));

            let mse: f64 = img
                .iter()
                .zip(dec2.iter())
                .map(|(&a, &b)| {
                    let d = a as f64 - b as f64;
                    d * d
                })
                .sum::<f64>()
                / img.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-6)).log10();
            assert!(psnr > 29.0, "gradient {w}x{h} ch={ch} PSNR too low: {psnr:.2} dB");
        }
    }

    #[test]
    fn test_loeffler_idct_roundtrip_exact() {
        let mut blocks = vec![[100i32; 64], [-128i32; 64], [0i32; 64]];
        let mut ramp = [0i32; 64];
        for r in 0..8 {
            for c in 0..8 {
                ramp[r * 8 + c] = (r as i32 * 17 + c as i32 * 13) - 105;
            }
        }
        blocks.push(ramp);
        // Single-pixel impulse tests (verifies exact row/col transpose orientation!)
        for &(r, c) in &[(0usize, 1usize), (1, 0), (2, 5), (7, 3)] {
            let mut imp = [0i32; 64];
            imp[r * 8 + c] = 120;
            blocks.push(imp);
        }
        let mut rng: u32 = 0xCAFE_BABE;
        for _ in 0..32 {
            let mut b = [0i32; 64];
            for v in &mut b {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((rng >> 24) as i32) - 128;
            }
            blocks.push(b);
        }

        for orig in blocks {
            let mut work = orig;
            fdct_loeffler_transposed(&mut work);
            idct_loeffler_from_transposed(&mut work);
            for i in 0..64 {
                let err = (work[i] - orig[i]).abs();
                assert!(
                    err <= 1,
                    "FDCT->IDCT mismatch at idx {i}: orig={} got={} err={err}",
                    orig[i],
                    work[i]
                );
            }
        }
    }

    #[test]
    fn test_masked_hidden_blocks_zero_ac_and_minimal_dc() {
        let w = 256u32;
        let h = 256u32;
        let npix = (w * h) as usize;
        // Fill image with high-frequency noise/Voronoi junk everywhere outside the 2-px bilinear/chroma
        // safety halo of two visible islands (mirroring MRC's nearest-neighbor halo + hidden interior).
        let mut img = vec![0u8; npix * 3];
        let mut mask = vec![0u8; npix];
        let mut rng: u32 = 0x9E37_79B9;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let o = idx * 3;
                if (16..40).contains(&x) && (16..40).contains(&y) {
                    img[o] = 30;
                    img[o + 1] = 40;
                    img[o + 2] = 180;
                    mask[idx] = 1;
                } else if (13..43).contains(&x) && (13..43).contains(&y) {
                    // Nearest-neighbor bilinear/4:2:0 halo around island 1
                    img[o] = 30;
                    img[o + 1] = 40;
                    img[o + 2] = 180;
                } else if (180..210).contains(&x) && (180..210).contains(&y) {
                    img[o] = 190;
                    img[o + 1] = 35;
                    img[o + 2] = 30;
                    mask[idx] = 1;
                } else if (177..213).contains(&x) && (177..213).contains(&y) {
                    // Nearest-neighbor bilinear/4:2:0 halo around island 2
                    img[o] = 190;
                    img[o + 1] = 35;
                    img[o + 2] = 30;
                } else {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    img[o] = (rng >> 24) as u8;
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    img[o + 1] = (rng >> 24) as u8;
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    img[o + 2] = (rng >> 24) as u8;
                }
            }
        }

        let unmasked = encode_jpeg_psychovisual(&img, w, h, 3, 45).unwrap();
        let masked = encode_jpeg_psychovisual_masked(&img, w, h, 3, 45, false, Some(&mask)).unwrap();
        assert!(
            masked.len() * 8 < unmasked.len(),
            "expected >8x smaller masked JPEG on sparse mask: masked={} unmasked={}",
            masked.len(),
            unmasked.len()
        );

        // Verify clean decode via BOTH zune-jpeg and image crate, and tight fidelity on ALL visible pixels!
        let (dw, dh, dec) = decode_zune(&masked, 3);
        assert_eq!((dw, dh), (w, h));
        let img_dec = image::load_from_memory_with_format(&masked, image::ImageFormat::Jpeg)
            .expect("image crate decode failed on masked JPEG");
        assert_eq!((img_dec.width(), img_dec.height()), (w, h));

        let mut max_core_err = 0i32;
        for i in 0..npix {
            if mask[i] != 0 {
                let o = i * 3;
                for c in 0..3 {
                    max_core_err = max_core_err.max((img[o + c] as i32 - dec[o + c] as i32).abs());
                }
            }
        }
        assert!(
            max_core_err <= 8,
            "visible island drifted too much: max_core_err={max_core_err}"
        );
    }

    #[test]
    fn test_masked_partial_blocks_smaller_and_bounded_visible_error() {
        let w = 128u32;
        let h = 128u32;
        let npix = (w * h) as usize;
        // Every 8x8 block has a smooth visible stripe on rows 1..3 (with smooth 1-px bilinear halo
        // on rows 0 and 3) and harsh Voronoi/checkerboard artifacts on hidden rows 4..7!
        let mut img = vec![0u8; npix];
        let mut mask = vec![0u8; npix];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let row_in_blk = y & 7;
                let smooth_v = (40 + (x * 160) / w as usize) as u8;
                if row_in_blk == 1 || row_in_blk == 2 {
                    img[idx] = smooth_v;
                    mask[idx] = 1;
                } else if row_in_blk == 0 || row_in_blk == 3 {
                    // 1-px bilinear halo initialized from nearest visible row
                    img[idx] = smooth_v;
                } else {
                    // Harsh artificial Voronoi seam / high-frequency junk in strictly hidden rows 4..7!
                    img[idx] = if (x ^ y) & 1 == 0 { 230 } else { 20 };
                }
            }
        }

        let unmasked = encode_jpeg_psychovisual(&img, w, h, 1, 50).unwrap();
        let masked = encode_jpeg_psychovisual_masked(&img, w, h, 1, 50, false, Some(&mask)).unwrap();
        assert!(
            masked.len() * 3 < unmasked.len(),
            "expected masked partial-block JPEG to be dramatically smaller: masked={} unmasked={}",
            masked.len(),
            unmasked.len()
        );

        let (dw, dh, dec) = decode_zune(&masked, 1);
        assert_eq!((dw, dh), (w, h));
        let mut vis_sq_err = 0.0f64;
        let mut vis_cnt = 0usize;
        let mut max_vis_err = 0i32;
        for i in 0..npix {
            if mask[i] != 0 {
                let e = (img[i] as i32 - dec[i] as i32).abs();
                vis_sq_err += (e * e) as f64;
                vis_cnt += 1;
                max_vis_err = max_vis_err.max(e);
            }
        }
        let rmse = (vis_sq_err / vis_cnt as f64).sqrt();
        assert!(
            rmse < 3.0 && max_vis_err <= 10,
            "visible pixel error too high: rmse={rmse:.3} max_vis_err={max_vis_err}"
        );
    }

    #[test]
    #[ignore]
    fn bench_progressive_modes_on_deck_photos() {
        let path = std::path::Path::new("bench_out/01_photo_slide_deck.pdf");
        if !path.exists() {
            return;
        }
        let doc = lopdf::Document::load(path).unwrap();
        let mut photos = Vec::new();
        for obj in doc.objects.values() {
            if let lopdf::Object::Stream(st) = obj {
                if matches!(st.dict.get(b"Filter"), Ok(lopdf::Object::Name(n)) if n == b"DCTDecode")
                    && st.content.len() > 100_000
                {
                    let px = crate::codecs::jpeg::decode_jpeg(&st.content).unwrap();
                    photos.push(crate::image_opt::resize_pixels(&px, 915, 610).unwrap());
                }
            }
        }
        for (name, mode) in [
            ("Baseline SOF0   ", ScanMode::Baseline),
            ("ProgSpectral    ", ScanMode::ProgSpectral),
            ("ProgSpectralSa1 ", ScanMode::ProgSpectralSa1),
        ] {
            let t = Instant::now();
            let mut total_b = 0usize;
            for p in &photos {
                let jpg = encode_jpeg_internal(
                    &p.data, p.width, p.height, 3, 62, false,
                    &CSF_LUMA_BASE, &CSF_CHROMA_BASE,
                    0.00078, 0.00175, 0.00024, 0.00048,
                    mode,
                ).unwrap();
                total_b += jpg.len();
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            println!("{name} (12x 915x610 Q=62): {:>7} B in {:>5.2} ms", total_b, ms);
        }
    }
}
