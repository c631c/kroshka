use crate::formats::{FileKind, detect_kind_from_path};
use anyhow::{Context, Result};
use kroshka::folder::{self, Mirror};
use kroshka::config::{CompressConfig, Preset};
use kroshka::pipeline::compress_bytes as compress_pdf_bytes;
use kroshka::{media, video};
pub use kroshka::media::QualityMode;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub trait QualityLabels {
    fn label_ru(self) -> &'static str;
    fn hint_ru(self) -> &'static str;
}

impl QualityLabels for QualityMode {
    fn label_ru(self) -> &'static str {
        match self {
            Self::Balanced => "Сбалансированный",
            Self::Compact => "Максимум сжатия",
            Self::Lossless => "Без потерь",
        }
    }

    fn hint_ru(self) -> &'static str {
        match self {
            Self::Balanced => "Цель — уменьшить каждый файл в 5 раз и сохранить читаемость",
            Self::Compact => "Цель — уменьшить каждый файл в 5 раз для отправки и просмотра на экране",
            Self::Lossless => "Без потери качества, даже если размер уменьшится меньше чем в 5 раз",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveMode {
    SaveAsNew,
    ReplaceOriginal,
}

#[derive(Debug, Clone)]
pub struct FileOutcome {
    pub original_bytes: u64,
    pub final_bytes: u64,
    pub output_path: PathBuf,
    pub compressed: bool,
    pub note: Option<String>,
}

/// Minimum relative savings to accept a re-encoded output (never inflate, avoid pointless churn).
const MIN_SAVED_BYTES: usize = 64;

#[cfg(test)]
fn compress_one_file(
    input_path: &Path,
    quality: QualityMode,
    save_mode: SaveMode,
) -> Result<FileOutcome> {
    compress_with_progress(input_path, quality, save_mode, &AtomicBool::new(false), |_| {})
}

pub fn compress_with_progress(
    input_path: &Path,
    quality: QualityMode,
    save_mode: SaveMode,
    cancel: &AtomicBool,
    progress: impl FnMut(u8),
) -> Result<FileOutcome> {
    let name = |ext: Option<&str>| unique_compressed_path(input_path, ext);
    compress_named(input_path, quality, save_mode, cancel, progress, name)
}

/// Compress one file of a folder into its mirrored copy. Whatever happens short
/// of a cancellation, the copy gets the file.
pub fn compress_into_folder(
    input_path: &Path,
    relative: &Path,
    mirror: &Mirror,
    quality: QualityMode,
    cancel: &AtomicBool,
    progress: impl FnMut(u8),
) -> Result<FileOutcome> {
    let name = |ext: Option<&str>| mirror.target(relative, ext);
    let result = folder::guard(|| {
        compress_named(
            input_path,
            quality,
            SaveMode::SaveAsNew,
            cancel,
            progress,
            name,
        )
    });
    match result {
        Ok(outcome) if outcome.compressed => Ok(outcome),
        Ok(mut outcome) => {
            outcome.output_path = mirror
                .copy(input_path, relative)
                .map_err(|e| anyhow::anyhow!("Файл не скопирован. {e:#}"))?;
            Ok(outcome)
        }
        Err(e) if cancel.load(Ordering::Relaxed) => Err(e),
        Err(e) => match mirror.copy(input_path, relative) {
            Ok(_) => Err(anyhow::anyhow!("{e:#}. В папку скопирован оригинал")),
            Err(copy) => Err(anyhow::anyhow!("{e:#}. Файл не скопирован. {copy:#}")),
        },
    }
}

fn compress_named(
    input_path: &Path,
    quality: QualityMode,
    save_mode: SaveMode,
    cancel: &AtomicBool,
    progress: impl FnMut(u8),
    name: impl Fn(Option<&str>) -> PathBuf,
) -> Result<FileOutcome> {
    let kind = detect_kind_from_path(input_path)
        .ok_or_else(|| anyhow::anyhow!("Неподдерживаемый формат файла"))?;
    // Videos can be many gigabytes. Route them before reading any file into memory.
    if kind == FileKind::Video {
        let mode = match quality {
            QualityMode::Balanced => video::Mode::Balanced,
            QualityMode::Compact => video::Mode::Compact,
            QualityMode::Lossless => video::Mode::Lossless,
        };
        let target = name(Some(mode.extension(input_path)));
        let report = video::compress_video(input_path, &target, mode, true, cancel, progress)
            .map_err(|e| anyhow::anyhow!("Не удалось сжать видео. {e:#}"))?;
        let compressed = report.output.is_some();
        return Ok(FileOutcome {
            original_bytes: report.input_bytes,
            final_bytes: report.output_bytes,
            output_path: report.output.unwrap_or_else(|| input_path.to_owned()),
            compressed,
            note: (!compressed).then(|| "Размер не уменьшился, оригинал сохранён".to_string()),
        });
    }
    let input = fs::read(input_path)
        .with_context(|| format!("Не удалось прочитать файл {}", input_path.display()))?;
    let original_bytes = input.len() as u64;

    if input.is_empty() {
        return Ok(FileOutcome {
            original_bytes: 0,
            final_bytes: 0,
            output_path: input_path.to_path_buf(),
            compressed: false,
            note: Some("Пустой файл".to_string()),
        });
    }

    let (best_bytes, out_ext_override, note) = match kind {
        FileKind::Video => unreachable!("video handled before reading"),
        FileKind::Pdf => {
            let preset = match quality {
                QualityMode::Balanced => Preset::Ebook,
                QualityMode::Compact => Preset::Screen,
                QualityMode::Lossless => Preset::Lossless,
            };
            let cfg = CompressConfig::from_preset(preset);
            match compress_pdf_bytes(&input, &cfg) {
                Ok((out, _report)) => (Some(out), None, None),
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("encrypted") {
                        return Ok(FileOutcome {
                            original_bytes,
                            final_bytes: original_bytes,
                            output_path: input_path.to_path_buf(),
                            compressed: false,
                            note: Some("Защищён паролем (пропущен)".to_string()),
                        });
                    }
                    if msg.contains("digitally signed") || msg.contains("ByteRange") {
                        return Ok(FileOutcome {
                            original_bytes,
                            final_bytes: original_bytes,
                            output_path: input_path.to_path_buf(),
                            compressed: false,
                            note: Some("Содержит электронную подпись (пропущен)".to_string()),
                        });
                    }
                    return Err(anyhow::anyhow!("Ошибка PDF: {msg}"));
                }
            }
        }
        FileKind::Bmp if save_mode == SaveMode::ReplaceOriginal => (
            None, None, Some("Для BMP выберите «Сохранить как новые» (PNG)".into())
        ),
        kind => {
            let result = media::optimize(&input, kind, quality)?;
            let note = result.skipped.map(|reason| match reason {
                media::Skip::Animation => "Анимация сохранена без изменений",
                media::Skip::MultiPage => "Многостраничный TIFF сохранён без изменений",
                media::Skip::Special => "Особый формат изображения сохранён без изменений",
                media::Skip::Signed => "Документ с подписью сохранён без изменений",
            }.to_string());
            (result.bytes, result.extension, note)
        }
    };

    let Some(compressed_bytes) = best_bytes else {
        return Ok(FileOutcome {
            original_bytes,
            final_bytes: original_bytes,
            output_path: input_path.to_path_buf(),
            compressed: false,
            note: note.or_else(|| Some("Уже оптимизирован".to_string())),
        });
    };

    if compressed_bytes.len() + MIN_SAVED_BYTES >= input.len() {
        return Ok(FileOutcome {
            original_bytes,
            final_bytes: original_bytes,
            output_path: input_path.to_path_buf(),
            compressed: false,
            note: note.or_else(|| Some("Уже оптимизирован".to_string())),
        });
    }

    let final_bytes = compressed_bytes.len() as u64;
    let output_path = match save_mode {
        SaveMode::SaveAsNew => {
            let target = name(out_ext_override);
            write_file_atomic(&target, &compressed_bytes)?;
            target
        }
        SaveMode::ReplaceOriginal => {
            if let Some(new_ext) = out_ext_override {
                let target = name(Some(new_ext));
                write_file_atomic(&target, &compressed_bytes)?;
                target
            } else {
                write_file_atomic(input_path, &compressed_bytes)?;
                input_path.to_path_buf()
            }
        }
    };

    Ok(FileOutcome {
        original_bytes,
        final_bytes,
        output_path,
        compressed: true,
        note,
    })
}

fn unique_compressed_path(input: &Path, ext_override: Option<&str>) -> PathBuf {
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let ext = ext_override
        .map(|s| s.to_string())
        .or_else(|| input.extension().and_then(|e| e.to_str()).map(|s| s.to_string()))
        .unwrap_or_default();

    let make_name = |suffix: &str| -> PathBuf {
        if ext.is_empty() {
            parent.join(format!("{stem}{suffix}"))
        } else {
            parent.join(format!("{stem}{suffix}.{ext}"))
        }
    };

    let candidate = make_name("_compressed");
    if !candidate.exists() {
        return candidate;
    }
    for n in 2..=999 {
        let c = make_name(&format!("_compressed_{n}"));
        if !c.exists() {
            return c;
        }
    }
    make_name("_compressed_new")
}

/// Atomically writes `bytes` to `target` without leaving a half-written file,
/// including safe replacement of an existing file on Windows 10/11.
fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let pid = std::process::id();

    let mut tmp_path = parent.join(format!(".{file_name}.kroshka.{pid}.tmp"));
    let mut attempt = 0u32;
    while tmp_path.exists() && attempt < 64 {
        attempt += 1;
        tmp_path = parent.join(format!(".{file_name}.kroshka.{pid}.{attempt}.tmp"));
    }

    {
        let mut f = fs::File::create(&tmp_path)
            .with_context(|| format!("Не удалось создать временный файл {}", tmp_path.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("Не удалось записать файл {}", tmp_path.display()))?;
        f.sync_all().ok();
    }

    if let Err(err) = replace_file_platform(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn replace_file_platform(tmp_path: &Path, target: &Path) -> Result<()> {
    fs::rename(tmp_path, target)
        .with_context(|| format!("Не удалось сохранить файл {}", target.display()))
}

#[cfg(target_os = "windows")]
fn replace_file_platform(tmp_path: &Path, target: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    unsafe extern "system" {
        fn MoveFileExW(
            lpExistingFileName: *const u16,
            lpNewFileName: *const u16,
            dwFlags: u32,
        ) -> i32;
    }

    let src: Vec<u16> = tmp_path.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();

    let ok = unsafe {
        MoveFileExW(
            src.as_ptr(),
            dst.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        let io_err = std::io::Error::last_os_error();
        Err(anyhow::anyhow!(
            "Не удалось сохранить файл {}: {io_err}",
            target.display()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::{ZipWriter, CompressionMethod, write::SimpleFileOptions};
    use crate::formats::{ALL_SUPPORTED_EXTENSIONS, MAX_FILES_PER_BATCH, detect_kind_from_path};

    #[test]
    fn all_advertised_extensions_are_detected() {
        assert_eq!(MAX_FILES_PER_BATCH, 30);
        for ext in ALL_SUPPORTED_EXTENSIONS {
            let p = PathBuf::from(format!("sample.{ext}"));
            assert!(
                detect_kind_from_path(&p).is_some(),
                "expected extension .{ext} to be recognized"
            );
        }
        assert!(detect_kind_from_path(Path::new("archive.zip")).is_none());
        for ext in video::EXTENSIONS {
            assert!(ALL_SUPPORTED_EXTENSIONS.contains(ext));
            let path = PathBuf::from(format!("movie.{}", ext.to_uppercase()));
            assert_eq!(detect_kind_from_path(&path), Some(FileKind::Video));
        }
    }

    #[test]
    fn save_as_new_and_replace_original_work_on_svg_png_and_docx() {
        let dir = std::env::temp_dir().join(format!("kroshka_desktop_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. SVG: SaveAsNew leaves original untouched + creates _compressed.svg, then _compressed_2.svg
        let svg_path = dir.join("diagram.svg");
        let svg_src = format!(
            "<?xml version=\"1.0\"?>\n<!-- big editor comment {} -->\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"100\">\n  <metadata>lots of editor metadata {}</metadata>\n  <rect   x=\"0\"   y=\"0\"   width=\"100\"   height=\"100\"   fill=\"#2563EB\"  />\n</svg>\n",
            "x".repeat(200),
            "y".repeat(200)
        );
        fs::write(&svg_path, &svg_src).unwrap();

        let out1 = compress_one_file(&svg_path, QualityMode::Balanced, SaveMode::SaveAsNew).unwrap();
        assert!(out1.compressed);
        assert!(out1.final_bytes < out1.original_bytes);
        assert_eq!(out1.output_path, dir.join("diagram_compressed.svg"));
        assert_eq!(fs::read_to_string(&svg_path).unwrap(), svg_src);

        let out2 = compress_one_file(&svg_path, QualityMode::Balanced, SaveMode::SaveAsNew).unwrap();
        assert!(out2.compressed);
        assert_eq!(out2.output_path, dir.join("diagram_compressed_2.svg"));

        // 2. SVG: ReplaceOriginal atomically overwrites in-place
        let out3 = compress_one_file(&svg_path, QualityMode::Balanced, SaveMode::ReplaceOriginal).unwrap();
        assert!(out3.compressed);
        assert_eq!(out3.output_path, svg_path);
        assert_eq!(fs::metadata(&svg_path).unwrap().len(), out3.final_bytes);

        // 3. PNG: uncompressed/suboptimal PNG shrinks cleanly
        let png_path = dir.join("test_кириллица.png");
        let img = image::RgbImage::from_fn(256, 256, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x ^ y) % 256) as u8])
        });
        img.save(&png_path).unwrap();
        let png_out = compress_one_file(&png_path, QualityMode::Balanced, SaveMode::SaveAsNew).unwrap();
        assert!(png_out.compressed, "expected PNG to compress");
        assert!(png_out.final_bytes < png_out.original_bytes);

        // 4. DOCX: Office ZIP with uncompressed XML shrinks cleanly
        let docx_path = dir.join("report.docx");
        {
            let f = fs::File::create(&docx_path).unwrap();
            let mut zw = ZipWriter::new(f);
            let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            zw.start_file("word/document.xml", stored).unwrap();
            let xml = format!(
                "<w:document>{}</w:document>",
                "<w:p><w:r><w:t>Привет мир! Тест документа Office.</w:t></w:r></w:p>".repeat(80)
            );
            zw.write_all(xml.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        let docx_out = compress_one_file(&docx_path, QualityMode::Balanced, SaveMode::SaveAsNew).unwrap();
        assert!(docx_out.compressed, "expected DOCX to compress");
        assert!(docx_out.final_bytes < docx_out.original_bytes);

        // 5. Real PDF, when the local benchmark files exist
        let sample_pdf = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../bench_out/05_office_vector_bloated.pdf"
        ));
        if sample_pdf.exists() {
            let copied = dir.join("office_copy.pdf");
            fs::copy(sample_pdf, &copied).unwrap();
            let pdf_out = compress_one_file(&copied, QualityMode::Balanced, SaveMode::SaveAsNew).unwrap();
            assert!(pdf_out.compressed);
            assert!(pdf_out.final_bytes < pdf_out.original_bytes / 10);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
