#![cfg(feature = "cli")]

use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, Rgb, RgbImage};
use kroshka::media::{FileKind, OfficeKind, QualityMode, Skip, optimize};
use kroshka::{meets_target, target_bytes};
use std::fs;
use std::io::{Cursor, Read, Write};
use std::process::Command;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

#[test]
fn size_goal_counts_every_byte() {
    assert_eq!(target_bytes(104), 20);
    assert!(meets_target(104, 20));
    assert!(!meets_target(104, 21));
    assert!(!meets_target(104, 0));
    assert!(!meets_target(0, 0));
}

fn slides(signed: bool) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    writer.start_file("ppt/slides/slide1.xml", options).unwrap();
    writer.write_all(b"<slide>Test</slide>").unwrap();
    writer.start_file("ppt/media/image1.svg", options).unwrap();
    write!(
        writer,
        "<svg><!--{}--><text>AB</text></svg>",
        "a".repeat(8192)
    )
    .unwrap();
    if signed {
        writer
            .start_file("_xmlsignatures/sig1.xml", options)
            .unwrap();
        writer.write_all(b"<Signature/>").unwrap();
    }
    writer.finish().unwrap().into_inner()
}

#[test]
fn mixed_batch_reports_hits_and_misses_without_overwriting_inputs() {
    let dir = std::env::temp_dir().join(format!("kroshka-size-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let pixels = RgbImage::from_pixel(128, 128, Rgb([0, 165, 255]));
    pixels.save(dir.join("chart.bmp")).unwrap();
    let original = fs::read(dir.join("chart.bmp")).unwrap();
    fs::write(dir.join("tiny.svg"), "<svg/>").unwrap();
    let deck = slides(false);
    fs::write(dir.join("deck.pptx"), &deck).unwrap();
    fs::create_dir(dir.join("out")).unwrap();
    fs::write(dir.join("out/chart.png"), b"existing").unwrap();
    let cli = Command::new(env!("CARGO_BIN_EXE_kroshka"))
        .current_dir(&dir)
        .args(["chart.bmp", "tiny.svg", "deck.pptx", "-o", "out"])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{cli:?}");
    let report = String::from_utf8(cli.stdout).unwrap();
    assert_eq!(report.matches("5x goal met").count(), 2, "{report}");
    assert!(
        report.contains("tiny.svg | unchanged | 5x goal missed"),
        "{report}"
    );
    assert!(!dir.join("out/tiny.svg").exists());
    assert_eq!(fs::read(dir.join("chart.bmp")).unwrap(), original);
    assert_eq!(fs::read(dir.join("out/chart.png")).unwrap(), b"existing");
    let png = fs::read(dir.join("out/chart_2.png")).unwrap();
    assert!(meets_target(original.len() as u64, png.len() as u64));
    assert_eq!(image::load_from_memory(&png).unwrap().into_rgb8(), pixels);
    let pptx = fs::read(dir.join("out/deck.pptx")).unwrap();
    assert!(meets_target(deck.len() as u64, pptx.len() as u64));
    let mut archive = ZipArchive::new(Cursor::new(pptx)).unwrap();
    for (file, expected) in [
        ("ppt/slides/slide1.xml", "<slide>Test</slide>"),
        ("ppt/media/image1.svg", "<svg><text>AB</text></svg>"),
    ] {
        let mut data = String::new();
        archive
            .by_name(file)
            .unwrap()
            .read_to_string(&mut data)
            .unwrap();
        assert_eq!(data, expected);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn signed_office_files_are_skipped() {
    let out = optimize(
        &slides(true),
        FileKind::Office(OfficeKind::Pptx),
        QualityMode::Compact,
    )
    .unwrap();
    assert_eq!(out.skipped, Some(Skip::Signed));
    assert!(out.bytes.is_none());
}

#[test]
fn compact_mode_preserves_high_precision_tiff_pixels() {
    let pixels = DynamicImage::ImageLuma16(ImageBuffer::from_fn(256, 256, |x, y| {
        Luma([(x + y * 256) as u16])
    }));
    let mut raw = Cursor::new(Vec::new());
    pixels.write_to(&mut raw, ImageFormat::Tiff).unwrap();
    let result = optimize(raw.get_ref(), FileKind::Tiff, QualityMode::Compact).unwrap();
    let bytes = result.bytes.unwrap();
    assert!(meets_target(raw.get_ref().len() as u64, bytes.len() as u64));
    assert_eq!(image::load_from_memory(&bytes).unwrap(), pixels);
}

#[test]
fn jpeg_resizing_stops_at_the_readability_floor() {
    let mut seed = 10u32;
    let pixels = RgbImage::from_fn(1536, 864, |_, _| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        Rgb([(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8])
    });
    let mut raw = Vec::new();
    jpeg_encoder::Encoder::new(&mut raw, 85)
        .encode(&pixels, 1536, 864, jpeg_encoder::ColorType::Rgb)
        .unwrap();
    let result = optimize(&raw, FileKind::Jpeg, QualityMode::Balanced).unwrap();
    let bytes = result.bytes.unwrap();
    assert!(bytes.len() < raw.len());
    let image = image::load_from_memory(&bytes).unwrap();
    assert!((1024..1536).contains(&image.width()));
    assert!((image.width() as f64 / image.height() as f64 - 16.0 / 9.0).abs() < 0.01);
    let lossless = optimize(&raw, FileKind::Jpeg, QualityMode::Lossless).unwrap();
    assert!(lossless.bytes.is_none());
}
