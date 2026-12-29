//! Shared native image, SVG and Office compression for the CLI and desktop.
mod raster;
mod svg;
use self::svg::minify_svg;
use crate::codecs::flate::apply_png_predictors;
use crate::codecs::jpeg::encode_jpeg_adaptive;
use anyhow::{Context, Result};
use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::{
    AnimationDecoder, ColorType, DynamicImage, GenericImageView, ImageDecoder, ImageFormat,
};
use libdeflater::{CompressionLvl, Compressor};
use raster::optimize_raster;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfficeKind {
    Docx,
    Xlsx,
    Pptx,
    Odt,
    Ods,
    Odp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Pdf,
    Video,
    Jpeg,
    Png,
    Webp,
    Bmp,
    Tiff,
    Gif,
    Svg,
    Office(OfficeKind),
}

pub fn detect_kind_from_path(path: &Path) -> Option<FileKind> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;
    match ext.as_str() {
        "pdf" => Some(FileKind::Pdf),
        ext if crate::video::EXTENSIONS.contains(&ext) => Some(FileKind::Video),
        "jpg" | "jpeg" => Some(FileKind::Jpeg),
        "png" => Some(FileKind::Png),
        "webp" => Some(FileKind::Webp),
        "bmp" => Some(FileKind::Bmp),
        "tif" | "tiff" => Some(FileKind::Tiff),
        "gif" => Some(FileKind::Gif),
        "svg" => Some(FileKind::Svg),
        "docx" => Some(FileKind::Office(OfficeKind::Docx)),
        "xlsx" => Some(FileKind::Office(OfficeKind::Xlsx)),
        "pptx" => Some(FileKind::Office(OfficeKind::Pptx)),
        "odt" => Some(FileKind::Office(OfficeKind::Odt)),
        "ods" => Some(FileKind::Office(OfficeKind::Ods)),
        "odp" => Some(FileKind::Office(OfficeKind::Odp)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityMode {
    Balanced,
    Compact,
    Lossless,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skip {
    Animation,
    MultiPage,
    Special,
    Signed,
}

#[derive(Default)]
pub struct Optimization {
    pub bytes: Option<Vec<u8>>,
    pub extension: Option<&'static str>,
    pub skipped: Option<Skip>,
}

impl Optimization {
    fn skip(reason: Skip) -> Self {
        Self {
            skipped: Some(reason),
            ..Self::default()
        }
    }
}

pub fn optimize(input: &[u8], kind: FileKind, quality: QualityMode) -> Result<Optimization> {
    let mut result = Optimization::default();
    let bytes = match kind {
        FileKind::Svg => minify_svg(input),
        FileKind::Office(office) => {
            let archive = ZipArchive::new(Cursor::new(input)).context("invalid Office archive")?;
            if archive.file_names().any(|name| {
                let lower = name.to_ascii_lowercase();
                lower.starts_with("_xmlsignatures/")
                    || (lower.starts_with("meta-inf/") && lower.ends_with("signatures.xml"))
            }) {
                return Ok(Optimization::skip(Skip::Signed));
            }
            Some(optimize_office(archive, office, quality)?)
        }
        FileKind::Pdf | FileKind::Video => anyhow::bail!("use the PDF or video compressor"),
        _ => {
            return optimize_raster(
                input,
                kind,
                quality,
                crate::target_bytes(input.len() as u64) as usize,
            );
        }
    };
    result.bytes = bytes.filter(|v| v.len() < input.len());
    Ok(result)
}

fn encode_png_optimal_lossless(img: &DynamicImage) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    // PNG stores each 16-bit sample in network order. Filter bytes only
    // after converting, with the full pixel stride including alpha.
    let png16 = match img.color() {
        ColorType::L16 => Some(0),
        ColorType::Rgb16 => Some(2),
        ColorType::La16 => Some(4),
        ColorType::Rgba16 => Some(6),
        _ => None,
    };
    if let Some(color_type) = png16 {
        let bpp = img.color().bytes_per_pixel() as usize;
        let mut raw = img.as_bytes().to_vec();
        if cfg!(target_endian = "little") {
            for sample in raw.chunks_exact_mut(2) {
                sample.swap(0, 1);
            }
        }
        let filtered = apply_png_predictors(&raw, w as usize * bpp, h as usize, bpp);
        let compressed = zlib_compress_level12(&filtered)?;
        return Ok(build_png_bytes(
            w,
            h,
            16,
            color_type,
            None,
            None,
            &compressed,
        ));
    }
    let has_alpha = img.color().has_alpha() && has_non_opaque_alpha(img);

    let (color_type, bpp, raw): (u8, usize, Vec<u8>) = if !has_alpha {
        if is_grayscale(img) {
            (0u8, 1usize, img.to_luma8().into_raw())
        } else {
            (2u8, 3usize, img.to_rgb8().into_raw())
        }
    } else {
        (6u8, 4usize, img.to_rgba8().into_raw())
    };

    let row_bytes = (w as usize) * bpp;
    let filtered = apply_png_predictors(&raw, row_bytes, h as usize, bpp);
    let compressed = zlib_compress_level12(&filtered)?;
    Ok(build_png_bytes(
        w,
        h,
        8,
        color_type,
        None,
        None,
        &compressed,
    ))
}

fn encode_png_quantized(img: &DynamicImage, min_q: u8, max_q: u8) -> Result<Vec<u8>> {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        anyhow::bail!("empty image");
    }

    let mut liq = imagequant::new();
    liq.set_quality(min_q, max_q)?;
    liq.set_speed(7)?;

    let pixels: Vec<imagequant::RGBA> = rgba
        .as_raw()
        .chunks_exact(4)
        .map(|p| imagequant::RGBA::new(p[0], p[1], p[2], p[3]))
        .collect();
    let mut liq_img = liq.new_image_borrowed(&pixels, w as usize, h as usize, 0.0)?;
    let mut res = liq.quantize(&mut liq_img)?;
    res.set_dithering_level(0.7)?;
    let (palette, indices) = res.remapped(&mut liq_img)?;

    let mut plte = Vec::with_capacity(palette.len() * 3);
    let mut trns = Vec::with_capacity(palette.len());
    let mut has_alpha = false;
    for c in &palette {
        plte.push(c.r);
        plte.push(c.g);
        plte.push(c.b);
        trns.push(c.a);
        if c.a < 255 {
            has_alpha = true;
        }
    }
    let trns_slice = if has_alpha {
        while trns.last() == Some(&255) {
            trns.pop();
        }
        Some(trns.as_slice())
    } else {
        None
    };

    // Pack palette indices at 8-bit depth with filter=0 (best for indexed images)
    let row_bytes = w as usize;
    let mut raw_filtered = Vec::with_capacity((row_bytes + 1) * h as usize);
    for row in indices.chunks_exact(row_bytes) {
        raw_filtered.push(0);
        raw_filtered.extend_from_slice(row);
    }
    let compressed = zlib_compress_level12(&raw_filtered)?;
    Ok(build_png_bytes(
        w,
        h,
        8,
        3, // Indexed-color
        Some(&plte),
        trns_slice,
        &compressed,
    ))
}

fn build_png_bytes(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    plte: Option<&[u8]>,
    trns: Option<&[u8]>,
    idat: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + idat.len() + plte.map_or(0, |p| p.len() + 12));
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    if let Some(p) = plte {
        write_png_chunk(&mut out, b"PLTE", p);
    }
    if let Some(t) = trns {
        if !t.is_empty() {
            write_png_chunk(&mut out, b"tRNS", t);
        }
    }
    write_png_chunk(&mut out, b"IDAT", idat);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(tag);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
}

fn zlib_compress_level12(data: &[u8]) -> Result<Vec<u8>> {
    let mut comp = Compressor::new(CompressionLvl::best());
    let max_len = comp.zlib_compress_bound(data.len());
    let mut out = vec![0u8; max_len];
    let n = comp
        .zlib_compress(data, &mut out)
        .map_err(|e| anyhow::anyhow!("zlib compression failed: {e:?}"))?;
    out.truncate(n);
    Ok(out)
}

fn optimize_office(
    mut archive: ZipArchive<Cursor<&[u8]>>,
    office_kind: OfficeKind,
    quality: QualityMode,
) -> Result<Vec<u8>> {
    let is_opendoc = matches!(
        office_kind,
        OfficeKind::Odt | OfficeKind::Ods | OfficeKind::Odp
    );

    // Collect entry indices so `mimetype` is always first & Stored for OpenDocument (ODT/ODS/ODP)
    let mut order: Vec<usize> = (0..archive.len()).collect();
    if is_opendoc {
        if let Some(pos) = order.iter().position(|&idx| {
            archive
                .by_index(idx)
                .map(|f| f.name() == "mimetype")
                .unwrap_or(false)
        }) {
            let mime_idx = order.remove(pos);
            order.insert(0, mime_idx);
        }
    }

    let mut out_buf = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut out_buf);

        for idx in order {
            let mut file = archive.by_index(idx)?;
            let name = file.name().to_string();
            let is_dir = file.is_dir();

            if is_dir {
                let opts =
                    SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
                writer.add_directory(&name, opts)?;
                continue;
            }

            let mut data = Vec::with_capacity(file.size().min(64 * 1024 * 1024) as usize);
            file.read_to_end(&mut data)?;

            let lower = name.to_ascii_lowercase();
            let is_media = lower.starts_with("word/media/")
                || lower.starts_with("xl/media/")
                || lower.starts_with("ppt/media/")
                || lower.starts_with("pictures/");

            if is_media {
                // Skip formats that would need new file names and relationship
                // edits. Each embedded image is re-encoded from its source.
                let opt = match detect_kind_from_path(Path::new(&name)) {
                    Some(FileKind::Svg) => minify_svg(&data),
                    Some(
                        kind @ (FileKind::Jpeg
                        | FileKind::Png
                        | FileKind::Tiff
                        | FileKind::Gif
                        | FileKind::Webp),
                    ) => {
                        let goal = crate::target_bytes(data.len() as u64) as usize;
                        optimize_raster(&data, kind, quality, goal)
                            .ok()
                            .and_then(|r| r.bytes)
                    }
                    _ => None,
                };
                if let Some(smaller) = opt {
                    data = smaller;
                }
            }

            let must_store = name == "mimetype"
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".png")
                || lower.ends_with(".webp")
                || lower.ends_with(".gif")
                || lower.ends_with(".mp4")
                || lower.ends_with(".mp3");

            if must_store || data.is_empty() {
                let opts =
                    SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
                writer.start_file(&name, opts)?;
                writer.write_all(&data)?;
            } else {
                let opts = SimpleFileOptions::default()
                    .compression_method(CompressionMethod::Deflated)
                    .compression_level(Some(9));
                writer.start_file(&name, opts)?;
                writer.write_all(&data)?;
            }
        }

        writer.finish()?;
    }

    Ok(out_buf.into_inner())
}

fn has_non_opaque_alpha(img: &DynamicImage) -> bool {
    let rgba = img.to_rgba8();
    rgba.as_raw().chunks_exact(4).any(|p| p[3] < 255)
}

fn is_grayscale(img: &DynamicImage) -> bool {
    let rgb = img.to_rgb8();
    rgb.as_raw()
        .chunks_exact(3)
        .all(|p| p[0] == p[1] && p[1] == p[2])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multipage_tiff_is_never_replaced_with_its_first_page() {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut encoder = tiff::encoder::TiffEncoder::new(&mut bytes).unwrap();
            for value in [33, 88] {
                encoder
                    .write_image::<tiff::encoder::colortype::Gray8>(64, 64, &[value; 4096])
                    .unwrap();
            }
        }
        let output = optimize(bytes.get_ref(), FileKind::Tiff, QualityMode::Balanced).unwrap();
        assert!(output.bytes.is_none());
        assert_eq!(output.skipped, Some(Skip::MultiPage));
    }

    #[test]
    fn lossless_png_preserves_16_bit_samples_including_alpha() {
        for img in [
            DynamicImage::ImageLuma16(image::ImageBuffer::from_fn(256, 256, |x, y| {
                image::Luma([(y * 256 + x) as u16])
            })),
            DynamicImage::ImageLumaA16(image::ImageBuffer::from_pixel(
                32,
                32,
                image::LumaA([12, 65534]),
            )),
            DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
                32,
                32,
                image::Rgb([1, 2, 3]),
            )),
            DynamicImage::ImageRgba16(image::ImageBuffer::from_pixel(
                32,
                32,
                image::Rgba([1, 2, 3, 12345]),
            )),
        ] {
            let out = encode_png_optimal_lossless(&img).unwrap();
            let decoded = image::load_from_memory(&out).unwrap();
            assert_eq!(decoded.color(), img.color());
            assert_eq!(decoded.as_bytes(), img.as_bytes());
        }
    }
}
