#[path = "psychovisual_jpeg.rs"]
pub mod psychovisual;

pub use psychovisual::encode_jpeg_psychovisual;

use anyhow::{Context, Result};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

#[derive(Debug, Clone)]
pub struct DecodedPixels {
    pub width: u32,
    pub height: u32,
    /// 1 = Grayscale, 3 = RGB
    pub channels: u8,
    pub data: Vec<u8>,
}

/// Ultra-fast SIMD JPEG decoder using zune-jpeg (single header parse!).
pub fn decode_jpeg(bytes: &[u8]) -> Result<DecodedPixels> {
    let mut decoder = JpegDecoder::new(bytes);
    decoder
        .decode_headers()
        .map_err(|e| anyhow::anyhow!("jpeg header decode failed: {e:?}"))?;
    let info = decoder.info().context("missing jpeg info")?;
    let is_gray = info.components == 1;
    let target_cs = if is_gray {
        ColorSpace::Luma
    } else {
        ColorSpace::RGB
    };
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(target_cs);
    decoder.set_options(opts);
    let data = decoder
        .decode()
        .map_err(|e| anyhow::anyhow!("jpeg decode failed: {e:?}"))?;
    Ok(DecodedPixels {
        width: info.width as u32,
        height: info.height as u32,
        channels: if is_gray { 1 } else { 3 },
        data,
    })
}

/// Zero-`mmap` warm-buffer JPEG decoder!
///
/// Decodes directly into caller's reusable scratch buffer `buf` via `zune-jpeg::decode_into`,
/// eliminating macOS kernel `mmap`/page-fault overhead across multi-page scans & photo decks.
/// When `prefer_ycbcr == true` and the image has 3 components, decodes directly into
/// `ColorSpace::YCbCr` (skipping `zune-jpeg`'s full-frame YCbCr→RGB conversion!).
///
/// Returns `(width, height, channels, is_ycbcr)` with decoded pixels in `buf[..w*h*ch]`.
pub(crate) fn decode_jpeg_into(
    bytes: &[u8],
    prefer_ycbcr: bool,
    buf: &mut Vec<u8>,
) -> Result<(u32, u32, u8, bool)> {
    let mut decoder = JpegDecoder::new(bytes);
    decoder
        .decode_headers()
        .map_err(|e| anyhow::anyhow!("jpeg header decode failed: {e:?}"))?;
    let info = decoder.info().context("missing jpeg info")?;
    let w = info.width as u32;
    let h = info.height as u32;
    if w == 0 || h == 0 || w > 20_000 || h > 20_000 {
        anyhow::bail!("invalid jpeg dimensions {w}x{h}");
    }
    let is_gray = info.components == 1;
    let (target_cs, ch, is_ycbcr) = if is_gray {
        (ColorSpace::Luma, 1u8, false)
    } else if prefer_ycbcr && info.components == 3 {
        (ColorSpace::YCbCr, 3u8, true)
    } else {
        (ColorSpace::RGB, 3u8, false)
    };
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(target_cs);
    decoder.set_options(opts);
    let need = decoder
        .output_buffer_size()
        .context("missing jpeg output buffer size")?;
    if buf.len() < need {
        buf.resize(need, 0);
    }
    decoder
        .decode_into(&mut buf[..need])
        .map_err(|e| anyhow::anyhow!("jpeg decode_into failed: {e:?}"))?;
    Ok((w, h, ch, is_ycbcr))
}

/// Exact BT.601 full-range YCbCr → RGB in-place conversion (matches `zune-jpeg` to ±1 LSB).
#[inline]
pub(crate) fn ycbcr_to_rgb_slice(buf: &mut [u8]) {
    for px in buf.chunks_exact_mut(3) {
        let y = px[0] as i32;
        let cb = px[1] as i32 - 128;
        let cr = px[2] as i32 - 128;
        px[0] = (y + ((91881 * cr + 32768) >> 16)).clamp(0, 255) as u8;
        px[1] = (y - ((22554 * cb + 46802 * cr + 32768) >> 16)).clamp(0, 255) as u8;
        px[2] = (y + ((116130 * cb + 32768) >> 16)).clamp(0, 255) as u8;
    }
}

/// Converts a single BT.601 full-range `[Y, Cb, Cr]` triple (0..255) into `[R, G, B]` (0.0..=1.0).
#[inline]
pub(crate) fn ycbcr_pixel_to_rgb_f32(y: f64, cb: f64, cr: f64) -> [f32; 3] {
    let cb0 = cb - 128.0;
    let cr0 = cr - 128.0;
    let r = (y + 1.402 * cr0).clamp(0.0, 255.0) as f32 / 255.0;
    let g = (y - 0.344136 * cb0 - 0.714136 * cr0).clamp(0.0, 255.0) as f32 / 255.0;
    let b = (y + 1.772 * cb0).clamp(0.0, 255.0) as f32 / 255.0;
    [r, g, b]
}

/// Encodes RGB or Grayscale pixels to a compact PDF-compatible JPEG stream
/// using our Psychovisual CSF + Fast-Trellis + Progressive SOF2 Optimal Huffman encoder
/// with 4:2:0 chroma subsampling (for color) or 4:0:0 (for grayscale).
pub fn encode_jpeg(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
) -> Result<Vec<u8>> {
    encode_jpeg_psychovisual(data, width, height, channels, quality)
}

/// Zero-conversion direct YCbCr / Grayscale JPEG encoder.
pub(crate) fn encode_jpeg_ycbcr(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    quality: u8,
) -> Result<Vec<u8>> {
    psychovisual::encode_jpeg_psychovisual_ycbcr(data, width, height, channels, quality)
}

#[inline]
fn select_adaptive_quality(
    complexity: f32,
    base_quality: u8,
    min_quality: u8,
    target_ssim: f32,
) -> u8 {
    // Psychovisual CSF + Weber-Fechner Viterbi + Progressive SOF2 achieves >=0.988 rendered SSIM
    // at ~6-10 quality points lower than standard Annex K JPEG on ebook/screen targets!
    let t = ((complexity - 3.5) / 16.5).clamp(0.0, 1.0);
    let (eff_min, eff_base) = if target_ssim <= 0.965 {
        let lo = if complexity < 8.5 {
            min_quality.saturating_sub(15).max(26)
        } else {
            min_quality.saturating_sub(9).max(32)
        };
        let hi = base_quality.saturating_sub(7).max(lo);
        (lo, hi)
    } else {
        (min_quality, base_quality)
    };
    let ssim_bias = ((target_ssim - 0.955) * 6.0).clamp(0.0, 0.35);
    let factor = (t + ssim_bias).clamp(0.0, 1.0);
    let q = (eff_min as f32 + factor * (eff_base - eff_min) as f32).round() as u8;
    q.clamp(eff_min, eff_base)
}

/// 1-Shot Spatial Complexity Adaptive JPEG Encoder (RGB or Grayscale).
pub fn encode_jpeg_adaptive(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    base_quality: u8,
    min_quality: u8,
    target_ssim: f32,
) -> Result<Vec<u8>> {
    if target_ssim <= 0.0 || min_quality >= base_quality || width < 32 || height < 32 {
        return encode_jpeg(data, width, height, channels, base_quality);
    }

    let complexity =
        estimate_spatial_complexity(data, width as usize, height as usize, channels as usize, false);
    let q = select_adaptive_quality(complexity, base_quality, min_quality, target_ssim);
    encode_jpeg(data, width, height, channels, q)
}

/// 1-Shot Spatial Complexity Adaptive JPEG Encoder for direct YCbCr (or Grayscale) buffers!
pub(crate) fn encode_jpeg_adaptive_ycbcr(
    data: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    base_quality: u8,
    min_quality: u8,
    target_ssim: f32,
) -> Result<Vec<u8>> {
    if target_ssim <= 0.0 || min_quality >= base_quality || width < 32 || height < 32 {
        return encode_jpeg_ycbcr(data, width, height, channels, base_quality);
    }

    let complexity = estimate_spatial_complexity(
        data,
        width as usize,
        height as usize,
        channels as usize,
        channels == 3,
    );
    let q = select_adaptive_quality(complexity, base_quality, min_quality, target_ssim);
    encode_jpeg_ycbcr(data, width, height, channels, q)
}

/// Computes mean local luminance gradient magnitude across up to ~128 strided 8x8 blocks (<0.05 ms).
#[inline]
fn estimate_spatial_complexity(data: &[u8], w: usize, h: usize, ch: usize, is_ycbcr: bool) -> f32 {
    let step_x = ((w / 8) / 12).max(1) * 8;
    let step_y = ((h / 8) / 12).max(1) * 8;

    let mut grad_sum: u64 = 0;
    let mut samples: u64 = 0;

    let mut y = 0;
    while y + 8 <= h {
        let mut x = 0;
        while x + 8 <= w {
            for dy in (0..7).step_by(2) {
                let row0 = (y + dy) * w;
                let row1 = (y + dy + 1) * w;
                for dx in (0..7).step_by(2) {
                    let c00 = luma_at(data, row0 + x + dx, ch, is_ycbcr);
                    let c01 = luma_at(data, row0 + x + dx + 1, ch, is_ycbcr);
                    let c10 = luma_at(data, row1 + x + dx, ch, is_ycbcr);
                    grad_sum +=
                        (c00 - c01).unsigned_abs() as u64 + (c00 - c10).unsigned_abs() as u64;
                    samples += 2;
                }
            }
            x += step_x;
        }
        y += step_y;
    }

    if samples == 0 {
        return 10.0;
    }
    grad_sum as f32 / samples as f32
}

#[inline(always)]
fn luma_at(data: &[u8], px_idx: usize, ch: usize, is_ycbcr: bool) -> i32 {
    if ch == 1 {
        unsafe { *data.get_unchecked(px_idx) as i32 }
    } else if is_ycbcr {
        unsafe { *data.get_unchecked(px_idx * 3) as i32 }
    } else {
        let i = px_idx * 3;
        unsafe {
            let r = *data.get_unchecked(i) as i32;
            let g = *data.get_unchecked(i + 1) as i32;
            let b = *data.get_unchecked(i + 2) as i32;
            (77 * r + 150 * g + 29 * b) >> 8
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
    use std::time::Instant;

    fn encode_ref_jpeg_encoder(
        data: &[u8],
        w: u32,
        h: u32,
        ch: u8,
        q: u8,
        opt_huff: bool,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity((w as usize * h as usize) / 10 + 1024);
        let mut enc = Encoder::new(&mut out, q.clamp(1, 100));
        enc.set_optimized_huffman_tables(opt_huff);
        if ch == 3 {
            enc.set_sampling_factor(SamplingFactor::F_2_2);
            enc.encode(data, w as u16, h as u16, ColorType::Rgb)
                .unwrap();
        } else {
            enc.encode(data, w as u16, h as u16, ColorType::Luma)
                .unwrap();
        }
        out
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
        if cnt == 0 {
            1.0
        } else {
            sum / cnt as f64
        }
    }

    #[test]
    #[ignore = "manual benchmark; run with -- --ignored"]
    fn bench_psychovisual_vs_jpeg_encoder_on_deck_photos() {
        let path = std::path::Path::new("bench_out/01_photo_slide_deck.pdf");
        if !path.exists() {
            return;
        }
        let doc = lopdf::Document::load(path).unwrap();
        let mut photos = Vec::new();
        for obj in doc.objects.values() {
            if let lopdf::Object::Stream(st) = obj {
                let is_dct = matches!(
                    st.dict.get(b"Filter"),
                    Ok(lopdf::Object::Name(n)) if n == b"DCTDecode"
                );
                if is_dct && st.content.len() > 100_000 {
                    if let Ok(px) = decode_jpeg(&st.content) {
                        photos.push(px);
                    }
                }
            }
        }
        assert!(!photos.is_empty());
        let ebook_photos: Vec<DecodedPixels> = photos
            .iter()
            .map(|p| crate::image_opt::resize_pixels(p, 915, 610).unwrap())
            .collect();

        println!(
            "\n=== Rate-SSIM-PSNR-Speed on {} Ebook Photos (915x610) ===",
            ebook_photos.len()
        );
        for q in [50u8, 60, 72] {
            let mut ref_bytes = 0usize;
            let mut psy_bytes = 0usize;
            let mut psy_ssim = 0.0;

            let t0 = Instant::now();
            let ref_jpegs_opt: Vec<Vec<u8>> = ebook_photos
                .iter()
                .map(|p| encode_ref_jpeg_encoder(&p.data, p.width, p.height, p.channels, q, true))
                .collect();
            let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let psy_jpegs: Vec<Vec<u8>> = ebook_photos
                .iter()
                .map(|p| {
                    encode_jpeg_psychovisual(&p.data, p.width, p.height, p.channels, q).unwrap()
                })
                .collect();
            let psy_ms = t1.elapsed().as_secs_f64() * 1000.0;

            for (i, p) in ebook_photos.iter().enumerate() {
                ref_bytes += ref_jpegs_opt[i].len();
                psy_bytes += psy_jpegs[i].len();
                let p_dec = decode_jpeg(&psy_jpegs[i]).unwrap();
                psy_ssim +=
                    compute_ssim_8x8(&p.data, &p_dec.data, p.width as usize, p.height as usize, 3);
            }
            let n = ebook_photos.len() as f64;
            let chg = (psy_bytes as f64 / ref_bytes as f64 - 1.0) * 100.0;
            println!(
                "Q={q}: ref={ref_bytes}B ({ref_ms:.1}ms) | psy={psy_bytes}B ({psy_ms:.1}ms, SSIM={:.4}, {chg:+.1}%)",
                psy_ssim / n
            );
        }
    }
}
