use super::*;
use image::codecs::{jpeg::JpegDecoder, webp::WebPDecoder};
use image::imageops::FilterType;

fn oriented(mut decoder: impl ImageDecoder) -> Result<DynamicImage> {
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

fn encode_tiff(image: &DynamicImage) -> Result<Vec<u8>> {
    use tiff::encoder::{Compression, DeflateLevel, Predictor, TiffEncoder, colortype::*};
    let mut buf = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut buf)?
        .with_compression(Compression::Deflate(DeflateLevel::Balanced))
        .with_predictor(Predictor::Horizontal);
    let (w, h) = image.dimensions();
    match image {
        DynamicImage::ImageLuma8(g) => encoder.write_image::<Gray8>(w, h, g)?,
        DynamicImage::ImageLuma16(g) => encoder.write_image::<Gray16>(w, h, g)?,
        DynamicImage::ImageRgb8(rgb) => encoder.write_image::<RGB8>(w, h, rgb)?,
        DynamicImage::ImageRgb16(rgb) => encoder.write_image::<RGB16>(w, h, rgb)?,
        DynamicImage::ImageRgba8(rgb) => encoder.write_image::<RGBA8>(w, h, rgb)?,
        DynamicImage::ImageRgba16(rgb) => encoder.write_image::<RGBA16>(w, h, rgb)?,
        _ => anyhow::bail!("unsupported TIFF sample format"),
    }
    Ok(buf.into_inner())
}

fn encode(
    image: &DynamicImage,
    kind: FileKind,
    quality: QualityMode,
    goal: usize,
) -> Result<Vec<u8>> {
    let (w, h) = image.dimensions();
    let compact = quality == QualityMode::Compact;
    match kind {
        FileKind::Jpeg => {
            let (base, min, ssim) = if compact {
                (70, 48, 0.94)
            } else {
                (82, 62, 0.965)
            };
            Ok(match image {
                DynamicImage::ImageLuma8(g) => encode_jpeg_adaptive(g, w, h, 1, base, min, ssim)?,
                DynamicImage::ImageRgb8(rgb) => {
                    encode_jpeg_adaptive(rgb, w, h, 3, base, min, ssim)?
                }
                _ => encode_jpeg_adaptive(&image.to_rgb8(), w, h, 3, base, min, ssim)?,
            })
        }
        FileKind::Png | FileKind::Bmp => {
            let mut best = encode_png_optimal_lossless(image)?;
            if best.len() > goal && quality != QualityMode::Lossless {
                let (lo, hi) = if compact { (62, 85) } else { (78, 95) };
                if let Ok(palette) = encode_png_quantized(image, lo, hi) {
                    if palette.len() < best.len() {
                        best = palette;
                    }
                }
            }
            Ok(best)
        }
        FileKind::Tiff => encode_tiff(image),
        FileKind::Gif | FileKind::Webp => {
            let mut buf = Cursor::new(Vec::new());
            let format = if kind == FileKind::Gif {
                ImageFormat::Gif
            } else {
                ImageFormat::WebP
            };
            image.write_to(&mut buf, format)?;
            Ok(buf.into_inner())
        }
        _ => anyhow::bail!("not a raster image"),
    }
}

pub(super) fn optimize_raster(
    input: &[u8],
    kind: FileKind,
    quality: QualityMode,
    goal: usize,
) -> Result<Optimization> {
    let reader = Cursor::new(input);
    let img = match kind {
        FileKind::Jpeg => {
            if quality == QualityMode::Lossless {
                return Ok(Optimization::default());
            }
            oriented(JpegDecoder::new(reader)?)?
        }
        FileKind::Png => {
            let decoder = PngDecoder::new(reader)?;
            if decoder.is_apng()? {
                return Ok(Optimization::skip(Skip::Animation));
            }
            oriented(decoder)?
        }
        FileKind::Bmp => image::load_from_memory_with_format(input, ImageFormat::Bmp)?,
        FileKind::Webp => {
            let decoder = WebPDecoder::new(reader)?;
            if decoder.has_animation() {
                return Ok(Optimization::skip(Skip::Animation));
            }
            oriented(decoder)?
        }
        FileKind::Tiff => {
            use tiff::tags::Tag;
            let mut d = tiff::decoder::Decoder::new(reader)?;
            if d.more_images() || d.find_tag(Tag::SubIfd)?.is_some() {
                return Ok(Optimization::skip(Skip::MultiPage));
            }
            if d.find_tag(Tag::IccProfile)?.is_some()
                || d.find_tag_unsigned::<u16>(Tag::Orientation)?.unwrap_or(1) != 1
                || !matches!(
                    d.colortype()?,
                    tiff::ColorType::Gray(8 | 16)
                        | tiff::ColorType::RGB(8 | 16)
                        | tiff::ColorType::RGBA(8 | 16)
                )
            {
                return Ok(Optimization::skip(Skip::Special));
            }
            image::load_from_memory_with_format(input, ImageFormat::Tiff)?
        }
        FileKind::Gif => {
            let mut frames = GifDecoder::new(reader)?.into_frames();
            let first = frames.next().context("empty GIF")??;
            if frames.next().is_some() {
                return Ok(Optimization::skip(Skip::Animation));
            }
            if quality == QualityMode::Lossless {
                return Ok(Optimization::default());
            }
            DynamicImage::ImageRgba8(first.into_buffer())
        }
        _ => anyhow::bail!("not a raster image"),
    };

    // Keep high precision and transparency intact. Don't downsample small
    // images or icons, and never compound loss by resizing an encoded result.
    let preserve = quality == QualityMode::Lossless
        || img.color().bits_per_pixel() / img.color().channel_count() as u16 > 8
        || (img.color().has_alpha() && has_non_opaque_alpha(&img));
    let mode = if preserve {
        QualityMode::Lossless
    } else {
        quality
    };
    let mut best = encode(&img, kind, mode, goal)?;
    if !preserve && best.len() > goal {
        let (w, h) = img.dimensions();
        let min_long = match (kind, quality) {
            (FileKind::Jpeg, QualityMode::Compact) => 800.0,
            (FileKind::Jpeg, _) | (_, QualityMode::Compact) => 1024.0,
            _ => 1280.0,
        };
        let floor = (min_long / w.max(h) as f64)
            .max(360.0 / w.min(h) as f64)
            .max(0.40);
        let mut scale = 1.0;
        // Encoded size roughly follows pixel count. Measure the first
        // encoding to estimate the next dimensions, then allow one correction.
        for _ in 0..2 {
            let next = (scale * (0.92 * goal as f64 / best.len() as f64).sqrt()).max(floor);
            if next >= scale * 0.98 {
                break;
            }
            let reduced = img.resize(
                (w as f64 * next).round() as u32,
                (h as f64 * next).round() as u32,
                FilterType::Triangle,
            );
            let candidate = encode(&reduced, kind, mode, goal)?;
            if candidate.len() >= best.len() {
                break;
            }
            best = candidate;
            if best.len() <= goal {
                break;
            }
            scale = next;
        }
    }
    Ok(Optimization {
        bytes: (best.len() < input.len()).then_some(best),
        extension: (kind == FileKind::Bmp).then_some("png"),
        skipped: None,
    })
}
