use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use kroshka::config::{CompressConfig, MrcMode, Preset};
use kroshka::folder::{self, Mirror};
use kroshka::media::{self, FileKind, QualityMode};
use kroshka::pipeline::{compress_bytes, compress_file};
use kroshka::video::{self, Mode};
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

#[derive(Parser, Debug)]
#[command(
    name = "kroshka",
    version,
    subcommand_negates_reqs = true,
    subcommand_precedence_over_arg = true,
    about = "Compress PDFs, videos, images, Office files and whole folders locally with a per-file 5x goal"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Shortcut>,

    /// Input PDFs, videos, images, Office documents or folders. Folders are read at any depth
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Output file (single file) or directory. Folders default to a new NAME_compressed beside the original
    #[arg(short, long, global = true)]
    output: Option<PathBuf>,

    /// PDF preset. For video, screen selects compact and lossless preserves samples
    #[arg(short, long, value_enum, default_value_t = Preset::Ebook)]
    preset: Preset,

    /// Override video mode (balanced for normal inputs, compact for the video command)
    #[arg(long, value_enum, global = true)]
    video_mode: Option<Mode>,

    /// Override target DPI for photos & graphics
    #[arg(long)]
    dpi: Option<f32>,

    /// Override target DPI for 1-bit masks & MRC text
    #[arg(long)]
    mask_dpi: Option<f32>,

    /// Override base JPEG quality (1-100)
    #[arg(short, long)]
    quality: Option<u8>,

    /// MRC (Mixed Raster Content) mode for scanned pages
    #[arg(long, value_enum)]
    mrc: Option<MrcMode>,

    /// Use Zopfli for maximum Flate compression (slower, ~3-6% smaller streams)
    #[arg(long)]
    ultra: bool,

    /// Keep XMP and Info metadata dictionaries
    #[arg(long)]
    keep_metadata: bool,

    /// Disable JBIG2 encoding (use CCITT Group 4 / Flate for 1-bit masks instead)
    #[arg(long)]
    no_jbig2: bool,

    /// Disable PDF 1.5 compressed Object Streams (use classic xref table)
    #[arg(long)]
    no_objstm: bool,

    /// Number of worker threads (default: all CPU cores)
    #[arg(short = 'j', long)]
    threads: Option<usize>,

    /// Show video progress or detailed PDF compression statistics
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Debug, Subcommand)]
enum Shortcut {
    /// Compress videos in Compact mode and save smaller copies beside the originals
    #[command(visible_alias = "squeeze")]
    Video {
        /// MP4, MOV or M4V files
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },
}

impl Cli {
    fn inputs_and_mode(&self) -> Result<(&[PathBuf], Mode)> {
        let (inputs, mode) = match &self.command {
            Some(Shortcut::Video { inputs }) => {
                anyhow::ensure!(
                    self.inputs.is_empty(),
                    "put the video command before the files"
                );
                for input in inputs {
                    anyhow::ensure!(
                        video::is_video(input) && !input.is_dir(),
                        "expected an MP4, MOV or M4V video, got {}",
                        input.display()
                    );
                }
                let mode = if self.preset == Preset::Lossless {
                    Mode::Lossless
                } else {
                    Mode::Compact
                };
                (inputs, mode)
            }
            None => {
                let mode = match self.preset {
                    Preset::Lossless => Mode::Lossless,
                    Preset::Screen => Mode::Compact,
                    _ => Mode::Balanced,
                };
                (&self.inputs, mode)
            }
        };
        Ok((inputs, self.video_mode.unwrap_or(mode)))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (inputs, mode) = cli.inputs_and_mode()?;

    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .ok();
    }

    let mut cfg = CompressConfig::from_preset(cli.preset);
    // A flag pins the requested setting even if it matches a preset default.
    cfg.allow_size_retries &= cli.dpi.is_none() && cli.mask_dpi.is_none() && cli.quality.is_none();
    if let Some(dpi) = cli.dpi {
        cfg.photo_dpi = dpi;
    }
    if let Some(mdpi) = cli.mask_dpi {
        cfg.mask_dpi = mdpi;
    }
    if let Some(q) = cli.quality {
        cfg.jpeg_quality = q.clamp(1, 100);
        cfg.min_jpeg_quality = (q.saturating_sub(18)).max(25);
    }
    if let Some(mrc) = cli.mrc {
        cfg.mrc_mode = mrc;
    }
    if cli.ultra {
        cfg.ultra_flate = true;
    }
    if cli.keep_metadata {
        cfg.strip_metadata = false;
    }
    if cli.no_jbig2 {
        cfg.use_jbig2 = false;
    }
    if cli.no_objstm {
        cfg.object_streams = false;
    }
    cfg.verbose = cli.verbose;

    let multi = inputs.len() > 1;
    let automatic_name = multi || cli.output.as_ref().is_none_or(|p| p.is_dir());
    let mut total_in = 0u64;
    let mut total_out = 0u64;
    let mut files = 0usize;
    let mut failures = Vec::new();

    for input in inputs {
        if input.is_dir() {
            match compress_folder(input, cli.output.as_deref(), multi, mode, cli.preset, &cfg) {
                Ok(done) => {
                    total_in += done.before;
                    total_out += done.after;
                    files += done.files;
                    failures.extend(done.failures);
                }
                Err(e) if multi => failures.push(format!("{}: {e:#}", input.display())),
                Err(e) => return Err(e),
            }
            continue;
        }
        let output = resolve_output_path(input, cli.output.as_ref(), multi);
        let result = folder::guard(|| {
            compress_input(input, output, automatic_name, mode, cli.preset, &cfg)
        });
        match result {
            Ok(saved) => {
                total_in += saved.before;
                total_out += saved.after;
                files += 1;
            }
            // One bad file must not abandon the rest of a batch.
            Err(e) if multi => failures.push(format!("{}: {e:#}", input.display())),
            Err(e) => return Err(e),
        }
    }

    if multi && total_in > 0 {
        let pct = (1.0 - total_out as f64 / total_in as f64) * 100.0;
        println!(
            "TOTAL ({files} files): {} -> {} (-{pct:.1}%)",
            fmt_bytes(total_in),
            fmt_bytes(total_out),
        );
    }
    if !failures.is_empty() {
        for failure in &failures {
            eprintln!("FAILED {failure}");
        }
        anyhow::bail!("{} item(s) failed", failures.len());
    }
    Ok(())
}

struct Saved {
    before: u64,
    after: u64,
    /// None when there is no smaller file to save.
    output: Option<PathBuf>,
}

#[derive(Default)]
struct FolderReport {
    before: u64,
    after: u64,
    files: usize,
    failures: Vec<String>,
}

/// Write a complete copy of a folder with every supported file compressed.
fn compress_folder(
    input: &Path,
    output: Option<&Path>,
    multi: bool,
    mode: Mode,
    preset: Preset,
    cfg: &CompressConfig,
) -> Result<FolderReport> {
    let scan = folder::scan(input)?;
    let mirror = match output {
        Some(out) if !multi && !out.exists() => Mirror::create_at(&scan, out)?,
        parent => Mirror::create(&scan, parent)?,
    };
    let mut done = FolderReport {
        failures: scan
            .errors
            .iter()
            .map(|(path, e)| format!("{}: not copied, {e}", path.display()))
            .collect(),
        ..Default::default()
    };
    let mut compressed = 0usize;
    for entry in &scan.entries {
        let result = match entry.kind {
            None => Ok(None),
            Some(kind) => {
                let ext = match kind {
                    FileKind::Video => Some(mode.extension(&entry.source)),
                    FileKind::Bmp => Some("png"),
                    _ => None,
                };
                let target = mirror.target(&entry.relative, ext);
                folder::guard(|| {
                    compress_input(&entry.source, target, true, mode, preset, cfg)
                })
                .map(Some)
            }
        };
        let saved = match result {
            Ok(saved) => saved,
            Err(e) => {
                let reason = format!("{e:#}");
                // Protected documents are left alone on purpose.
                if reason.contains("encrypted PDFs") || reason.contains("digitally signed") {
                    println!("{} | copied unchanged, {reason}", entry.source.display());
                } else {
                    done.failures.push(format!(
                        "{}: original kept, {reason}",
                        entry.source.display()
                    ));
                }
                None
            }
        };
        let after = match saved {
            Some(Saved {
                before,
                after,
                output: Some(_),
            }) => {
                compressed += usize::from(after < before);
                after
            }
            _ => match mirror.copy(&entry.source, &entry.relative) {
                Ok(_) => entry.size,
                Err(e) => {
                    done.failures
                        .push(format!("{}: not copied, {e:#}", entry.source.display()));
                    continue;
                }
            },
        };
        done.before += entry.size;
        done.after += after;
        done.files += 1;
    }
    println!(
        "FOLDER {} -> {} | {} -> {} | {compressed} compressed, {} copied unchanged",
        input.display(),
        mirror.root.display(),
        fmt_bytes(done.before),
        fmt_bytes(done.after),
        done.files - compressed,
    );
    if scan.skipped > 0 {
        println!("  {} symlink(s) or special file(s) left out", scan.skipped);
    }
    Ok(done)
}

fn compress_input(
    input: &Path,
    output: PathBuf,
    automatic_name: bool,
    mode: Mode,
    preset: Preset,
    cfg: &CompressConfig,
) -> Result<Saved> {
    let kind = media::detect_kind_from_path(input).unwrap_or(FileKind::Pdf);
    if kind == FileKind::Video {
        let mut output = output;
        if automatic_name {
            output.set_extension(mode.extension(input));
        }
        let report = video::compress_video(
            input,
            &output,
            mode,
            automatic_name,
            &AtomicBool::new(false),
            |pct| {
                if cfg.verbose {
                    eprintln!("{} {pct}%", input.display());
                }
            },
        )
        .with_context(|| format!("compressing video {}", input.display()))?;
        if let Some(path) = &report.output {
            let elapsed = report.elapsed.as_secs_f64();
            println!(
                "{} -> {} | {} -> {} (-{:.1}%) in {:.2} s ({:.1}x realtime){} | {}",
                input.display(),
                path.display(),
                fmt_bytes(report.input_bytes),
                fmt_bytes(report.output_bytes),
                100.0 * (1.0 - report.output_bytes as f64 / report.input_bytes as f64),
                elapsed,
                report.seconds / elapsed,
                if report.screen_optimized {
                    " | screen recording, HEVC, variable frame rate"
                } else {
                    ""
                },
                goal_label(report.input_bytes, report.output_bytes)
            );
        } else {
            println!(
                "{} | unchanged, no smaller video to save | 5x goal missed",
                input.display()
            );
        }
        return Ok(Saved {
            before: report.input_bytes,
            after: report.output_bytes,
            output: report.output,
        });
    }
    if kind != FileKind::Pdf {
        let quality = match preset {
            Preset::Screen => QualityMode::Compact,
            Preset::Lossless | Preset::Prepress => QualityMode::Lossless,
            _ => QualityMode::Balanced,
        };
        return compress_media_file(input, output, automatic_name, kind, quality)
            .with_context(|| format!("compressing {}", input.display()));
    }
    let (output, report) = if automatic_name {
        let raw = fs::read(input).with_context(|| format!("reading {}", input.display()))?;
        let (bytes, report) = compress_bytes(&raw, cfg)?;
        (write_new_output(&output, &bytes, true)?, report)
    } else {
        let report = compress_file(input, &output, cfg)?;
        (output, report)
    };
    println!(
        "{} -> {} | {} -> {} ({:+.1}%, {:.2}x smaller) in {:.1} ms | {}",
        input.display(),
        output.display(),
        fmt_bytes(report.input_bytes as u64),
        fmt_bytes(report.output_bytes as u64),
        -report.reduction_pct(),
        if report.output_bytes > 0 {
            report.input_bytes as f64 / report.output_bytes as f64
        } else {
            0.0
        },
        report.elapsed.as_secs_f64() * 1000.0,
        goal_label(report.input_bytes as u64, report.output_bytes as u64)
    );

    if cfg.verbose {
        let t = &report.timings;
        println!(
            "  timings (ms):   load={:.1} strip={:.1} dedup={:.1} analyze={:.1} par(mrc+img+dec)={:.1} jb2={:.1} img_fb={:.1} vec={:.1} font={:.1} text+flate={:.1} write={:.1}",
            t.load_ms,
            t.strip_ms,
            t.dedup_ms,
            t.analyze_ms,
            t.mrc_ms,
            t.jbig2_sym_ms,
            t.images_ms,
            t.vector_ms,
            t.font_ms,
            t.streams_ms,
            t.write_ms
        );
        println!(
            "  bloat stripped: {} keys, {} orphan objs, {} opaque SMasks",
            report.strip_stats.stripped_keys,
            report.strip_stats.pruned_objects,
            report.strip_stats.dropped_opaque_smasks
        );
        println!(
            "  deduplicated:   {} streams ({}), {} dicts",
            report.dedup_stats.merged_streams,
            fmt_bytes(report.dedup_stats.bytes_saved as u64),
            report.dedup_stats.merged_dicts
        );
        if report.mrc_stats.applied_pages > 0 {
            println!(
                "  MRC scans:      {}/{} pages ({} -> {})",
                report.mrc_stats.applied_pages,
                report.mrc_stats.candidates,
                fmt_bytes(report.mrc_stats.bytes_before as u64),
                fmt_bytes(report.mrc_stats.bytes_after as u64)
            );
        }
        if report.vector_stats.raw_bytes_saved > 0 {
            let v = &report.vector_stats;
            println!(
                "  vector opt:     {} rects->re, {} AP-dashes (-{} rects), {} Type3 fonts ({} glyphs, {} instances), saved {} raw",
                v.rects_collapsed,
                v.dash_runs_synthesized,
                v.dash_rects_eliminated,
                v.type3_fonts_created,
                v.type3_glyphs_defined,
                v.type3_instances_replaced,
                fmt_bytes(v.raw_bytes_saved as u64)
            );
        }
        if report.font_stats.type0_unified > 0
            || report.font_stats.fontfiles_merged > 0
            || report.font_stats.fonts_reencoded_1byte > 0
        {
            let f = &report.font_stats;
            println!(
                "  font opt:       {} Type0 unified, {} FontFiles merged, {} ToUnicode merged, {} 1-byte CMaps (saved {} font + {} raw)",
                f.type0_unified,
                f.fontfiles_merged,
                f.tounicode_merged,
                f.fonts_reencoded_1byte,
                fmt_bytes(f.font_bytes_saved as u64),
                fmt_bytes(f.stream_bytes_saved as u64)
            );
        }
        println!(
            "  images:         {}/{} optimized (downsampled {}, bilevel {}, indexed {}, gray {}, jpeg {}) [{} -> {}]",
            report.image_stats.optimized_images,
            report.image_stats.total_images,
            report.image_stats.downsampled_images,
            report.image_stats.converted_bilevel,
            report.image_stats.converted_indexed,
            report.image_stats.converted_grayscale,
            report.image_stats.converted_jpeg,
            fmt_bytes(report.image_stats.bytes_before as u64),
            fmt_bytes(report.image_stats.bytes_after as u64)
        );
        println!(
            "  other streams:  {} recompressed (saved {})",
            report.recompressed_streams,
            fmt_bytes(report.stream_bytes_saved as u64)
        );
    }
    Ok(Saved {
        before: report.input_bytes as u64,
        after: report.output_bytes as u64,
        output: Some(output),
    })
}

fn goal_label(input: u64, output: u64) -> &'static str {
    if kroshka::meets_target(input, output) {
        "5x goal met"
    } else {
        "5x goal missed"
    }
}

fn compress_media_file(
    input: &Path,
    mut output: PathBuf,
    automatic: bool,
    kind: FileKind,
    quality: QualityMode,
) -> Result<Saved> {
    let raw = fs::read(input)?;
    let size = raw.len() as u64;
    let result = media::optimize(&raw, kind, quality)?;
    let Some(data) = result.bytes else {
        let reason = match result.skipped {
            Some(media::Skip::Animation) => "animation preserved",
            Some(media::Skip::MultiPage) => "multipage TIFF preserved",
            Some(media::Skip::Special) => "special image format preserved",
            Some(media::Skip::Signed) => "signed document preserved",
            None => "unchanged",
        };
        println!("{} | {reason} | 5x goal missed", input.display());
        return Ok(Saved {
            before: size,
            after: size,
            output: None,
        });
    };
    if automatic {
        output.set_extension(
            result
                .extension
                .map(std::ffi::OsStr::new)
                .or(input.extension())
                .unwrap_or_default(),
        );
    } else {
        let expected = if result.extension == Some("png") {
            FileKind::Png
        } else {
            kind
        };
        anyhow::ensure!(
            media::detect_kind_from_path(&output) == Some(expected),
            "output extension must match the encoded format ({expected:?})"
        );
    }
    let saved = write_new_output(&output, &data, automatic)?;
    let after = data.len() as u64;
    println!(
        "{} -> {} | {} -> {} ({:.2}x smaller) | {}",
        input.display(),
        saved.display(),
        fmt_bytes(size),
        fmt_bytes(after),
        size as f64 / after as f64,
        goal_label(size, after)
    );
    Ok(Saved {
        before: size,
        after,
        output: Some(saved),
    })
}

// Claim the name atomically, including when an output directory contains inputs
// yet to be processed or two paths differ only by case on a case-insensitive volume.
fn write_new_output(path: &Path, bytes: &[u8], automatic: bool) -> Result<PathBuf> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut candidate = path.to_owned();
    let mut number = 1u64;
    loop {
        match fs::File::create_new(&candidate) {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes) {
                    drop(file);
                    let _ = fs::remove_file(&candidate);
                    return Err(err).with_context(|| format!("writing {}", candidate.display()));
                }
                return Ok(candidate);
            }
            Err(e) if automatic && e.kind() == ErrorKind::AlreadyExists => {
                number += 1;
                let mut name = path.file_stem().unwrap_or_default().to_owned();
                name.push(format!("_{number}"));
                if let Some(ext) = path.extension() {
                    name.push(".");
                    name.push(ext);
                }
                candidate = path.with_file_name(name);
            }
            Err(e) => return Err(e).with_context(|| format!("creating {}", candidate.display())),
        }
    }
}

fn resolve_output_path(input: &PathBuf, output: Option<&PathBuf>, multi: bool) -> PathBuf {
    match output {
        Some(out) if multi || out.is_dir() => {
            let name = input.file_name().unwrap_or_default();
            out.join(name)
        }
        Some(out) => out.clone(),
        None => {
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("output");
            input.with_file_name(format!("{stem}.compressed.pdf"))
        }
    }
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1024 * 1024 {
        format!("{:.2} MiB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.1} KiB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_shortcuts_leave_regular_defaults_alone() {
        for name in ["video", "squeeze"] {
            let cli = Cli::try_parse_from(["kroshka", name, "my clip.MOV", "-v"]).unwrap();
            let (inputs, mode) = cli.inputs_and_mode().unwrap();
            assert_eq!(inputs, &[PathBuf::from("my clip.MOV")]);
            assert_eq!(mode, Mode::Compact);
            assert!(cli.verbose);
        }
        let normal = Cli::try_parse_from(["kroshka", "file.pdf", "clip.mov"]).unwrap();
        assert_eq!(normal.preset, Preset::Ebook);
        assert_eq!(normal.inputs_and_mode().unwrap().1, Mode::Balanced);

        let verbose = Cli::try_parse_from(["kroshka", "-v", "video", "clip.mov"]).unwrap();
        assert_eq!(verbose.inputs_and_mode().unwrap().1, Mode::Compact);
        assert!(verbose.verbose);
        let mixed = Cli::try_parse_from(["kroshka", "file.pdf", "video", "clip.mov"]).unwrap();
        assert!(mixed.inputs_and_mode().is_err());
    }
}
