//! Local, file-to-file video compression for the native clients.
mod budget;
mod movie;
use crate::clock::Instant;
use anyhow::{Context, Result, ensure};
use budget::Budget;
use movie::Movie;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

pub const EXTENSIONS: &[&str] = &["mp4", "mov", "m4v"];

pub fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| EXTENSIONS.iter().any(|ext| s.eq_ignore_ascii_case(ext)))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Mode {
    Balanced,
    Compact,
    Lossless,
}

impl Mode {
    pub fn extension(self, input: &Path) -> &str {
        if self == Self::Lossless {
            input.extension().and_then(|s| s.to_str()).unwrap_or("mp4")
        } else {
            "mp4"
        }
    }
}

#[derive(Debug)]
pub struct Report {
    pub input_bytes: u64,
    pub output_bytes: u64,
    /// None when the source is already smaller.
    pub output: Option<PathBuf>,
    /// The selected output used the adaptive screen recording encoder.
    pub screen_optimized: bool,
    pub seconds: f64,
    pub elapsed: Duration,
}

// The encoder gets its own directory on the destination volume. Even if it
// truncates its output or exits abruptly it cannot damage the source.
struct WorkDir(PathBuf);

impl WorkDir {
    fn create(parent: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(parent)?;
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".kroshka-{}-{n}", std::process::id()));
            #[cfg(unix)]
            let created = {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new().mode(0o700).create(&dir)
            };
            #[cfg(not(unix))]
            let created = fs::create_dir(&dir);
            match created {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn publish(temp: &Path, requested: &Path, unique: bool) -> Result<PathBuf> {
    let mut candidate = requested.to_owned();
    let mut number = 1u64;
    loop {
        // Reserve before renaming. This also works on volumes without hard links.
        match File::create_new(&candidate) {
            Ok(file) => {
                drop(file);
                if let Err(e) = fs::rename(temp, &candidate) {
                    let _ = fs::remove_file(&candidate);
                    return Err(e.into());
                }
                return Ok(candidate);
            }
            Err(e) if unique && e.kind() == io::ErrorKind::AlreadyExists => {
                number += 1;
                let mut name = requested.file_stem().unwrap_or_default().to_owned();
                name.push(format!("_{number}."));
                name.push(requested.extension().unwrap_or_default());
                candidate = requested.with_file_name(name);
            }
            Err(e) => return Err(e.into()),
        }
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(
        !cancel.load(Ordering::Relaxed),
        "video compression cancelled"
    );
    Ok(())
}

/// Allow one bitrate correction and publish the smallest valid result. Existing
/// files are never replaced. With automatic names, resolve collisions by suffix.
pub fn compress_video(
    input: &Path,
    requested: &Path,
    mode: Mode,
    automatic_name: bool,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u8),
) -> Result<Report> {
    let start = Instant::now();
    check_cancel(cancel)?;
    ensure!(is_video(input), "expected an MP4, MOV or M4V video");
    let ext = mode.extension(input);
    ensure!(
        requested
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case(ext)),
        "expected a .{ext} video output"
    );
    ensure!(
        automatic_name || !requested.try_exists()?,
        "video output already exists"
    );
    let input = std::path::absolute(input)?;
    let meta = fs::metadata(&input)?;
    ensure!(meta.is_file(), "expected a regular video file");
    let movie = Movie::inspect(&input).context("cannot read video")?;
    let input_bytes = meta.len();
    let mut report = Report {
        input_bytes,
        output_bytes: input_bytes,
        output: None,
        screen_optimized: false,
        seconds: movie.seconds,
        elapsed: Duration::ZERO,
    };
    if mode == Mode::Lossless && movie.unpadded_len == input_bytes {
        report.elapsed = start.elapsed();
        progress(100);
        return Ok(report);
    }
    let parent = std::path::absolute(requested)?
        .parent()
        .context("missing output directory")?
        .to_owned();
    let work = WorkDir::create(&parent)?;
    let mut temp = work.0.join(format!("video.{ext}"));
    let candidate = if mode == Mode::Lossless {
        let mut src = File::open(&input)?.take(movie.unpadded_len);
        let mut dst = File::create_new(&temp)?;
        while src.limit() > 0 {
            check_cancel(cancel)?;
            let copied = io::copy(&mut (&mut src).take(8 << 20), &mut dst)?;
            ensure!(copied > 0, "video changed while reading");
            progress(
                ((movie.unpadded_len - src.limit()) as f64 * 99.0 / movie.unpadded_len as f64)
                    as u8,
            );
        }
        true
    } else {
        #[cfg(target_os = "macos")]
        let helper = mac_helper()?;
        let mut plan = Budget::plan(&movie, input_bytes, mode);
        let mut best = input_bytes;
        let mut sent = 0;
        for pass in 0..2 {
            let path = work.0.join(format!("pass-{pass}.mp4"));
            #[cfg(target_os = "macos")]
            let cmd = {
                let mut cmd = encoder(&helper, &input, &path, &movie, plan);
                if mode == Mode::Compact && pass == 0 {
                    cmd.arg("compact");
                }
                cmd
            };
            #[cfg(not(target_os = "macos"))]
            let cmd = encoder(&input, &path, &movie, plan)?;
            let mut update = |pct: u8| {
                let mapped = if pass == 0 {
                    pct.saturating_sub(pct / 5)
                } else {
                    80 + pct / 5
                };
                if mapped > sent {
                    progress(mapped);
                    sent = mapped;
                }
            };
            let finished = run_encoder(cmd, &work, &path, best, movie.seconds, cancel, &mut update);
            check_cancel(cancel)?;
            if pass > 0 && best < input_bytes && finished.is_err() {
                break;
            }
            if !finished? {
                break;
            }
            let size = path.metadata()?.len();
            if size >= best {
                break;
            }
            let valid = Movie::inspect(&path).and_then(|out| movie.check_output(&out));
            if pass > 0 && valid.is_err() {
                break;
            }
            valid.context("invalid encoded movie")?;
            best = size;
            temp = path;
            // A screen export already spent its budget on spatial detail.
            // A preset retry would lower the resolution of small text.
            #[cfg(target_os = "macos")]
            if File::open(work.0.join("progress"))
                .and_then(|mut log| tail(&mut log))
                .is_ok_and(|log| log.lines().last() == Some("screen=hevc"))
            {
                report.screen_optimized = true;
                break;
            }
            let Some(next) = plan.retry(movie.seconds, best, crate::target_bytes(input_bytes))
            else {
                break;
            };
            plan = next;
        }
        best < input_bytes
    };
    check_cancel(cancel)?;
    if candidate {
        let size = temp.metadata()?.len();
        if size < input_bytes {
            if mode == Mode::Lossless {
                movie.check_output(&Movie::inspect(&temp)?)?;
            }
            let now = fs::metadata(&input)?;
            ensure!(
                meta.len() == now.len() && meta.modified().ok() == now.modified().ok(),
                "video changed during compression"
            );
            check_cancel(cancel)?;
            report.output = Some(publish(&temp, requested, automatic_name)?);
            report.output_bytes = size;
        }
    }
    report.elapsed = start.elapsed();
    progress(100);
    Ok(report)
}

#[cfg(target_os = "macos")]
fn mac_helper() -> Result<WorkDir> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    // Use a private directory on the system temp volume, never load code
    // from the input directory or require developer tools at runtime.
    let dir = WorkDir::create(&std::env::temp_dir())?;
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .mode(0o700)
        .open(dir.0.join("video-export"))?;
    file.write_all(include_bytes!(concat!(env!("OUT_DIR"), "/video-export")))?;
    Ok(dir)
}

#[cfg(target_os = "macos")]
fn encoder(helper: &WorkDir, input: &Path, output: &Path, movie: &Movie, plan: Budget) -> Command {
    let mut cmd = Command::new(helper.0.join("video-export"));
    cmd.arg(input)
        .arg(output)
        .arg(plan.video_bytes(movie.seconds).to_string())
        .arg(plan.lines.to_string());
    cmd
}

#[cfg(target_os = "windows")]
fn encoder(input: &Path, output: &Path, movie: &Movie, plan: Budget) -> Result<Command> {
    use std::os::windows::process::CommandExt;
    let system = std::env::var_os("SystemRoot").context("missing Windows system directory")?;
    let shell = PathBuf::from(system).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
    let mut cmd = Command::new(shell);
    let (width, height) = plan.dimensions(movie);
    File::create_new(output)?;
    // File names are data, never part of the command or the script.
    cmd.creation_flags(0x08000000) // CREATE_NO_WINDOW
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            include_str!("transcode.ps1"),
        ])
        .env("KROSHKA_INPUT", input)
        .env("KROSHKA_OUTPUT", output)
        .env("KROSHKA_WIDTH", width.to_string())
        .env("KROSHKA_HEIGHT", height.to_string())
        .env("KROSHKA_VIDEO_BPS", plan.video_bps.to_string())
        .env("KROSHKA_AUDIO_BPS", plan.audio_bps.to_string());
    Ok(cmd)
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn encoder(input: &Path, output: &Path, movie: &Movie, plan: Budget) -> Result<Command> {
    let (w, h) = plan.dimensions(movie);
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-n",
        "-progress",
        "pipe:1",
        "-nostats",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-i",
    ])
    .arg(input)
    .args([
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "0:s?",
        "-c:s",
        "copy",
        "-vf",
        &format!("scale={w}:{h}:flags=fast_bilinear,setsar=1"),
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-b:v",
        &plan.video_bps.to_string(),
        "-maxrate",
        &(plan.video_bps * 3 / 2).to_string(),
        "-bufsize",
        &(plan.video_bps * 2).to_string(),
        "-c:a",
        "aac",
        "-b:a",
        &plan.audio_bps.to_string(),
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
    ])
    .arg(output);
    Ok(cmd)
}

fn tail(file: &mut File) -> io::Result<String> {
    let end = file.metadata()?.len();
    file.seek(SeekFrom::Start(end.saturating_sub(1024)))?;
    let mut bytes = [0; 1024];
    let count = file.read(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes[..count]).into_owned())
}

fn parse_progress(text: &str, seconds: f64) -> Option<u8> {
    text.rsplit(['\r', '\n']).find_map(|line| {
        let value = if let Some(micros) = line.strip_prefix("out_time_us=") {
            micros.parse::<f64>().ok()? / (seconds * 10_000.0)
        } else {
            line.strip_prefix("percent=")?.parse().ok()?
        };
        Some((value as u8).min(99))
    })
}

fn run_encoder(
    mut cmd: Command,
    work: &WorkDir,
    output: &Path,
    limit: u64,
    seconds: f64,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(u8),
) -> Result<bool> {
    // Redirect both streams so a full pipe cannot block the encoder or cancellation.
    let log = work.0.join("progress");
    let errors = work.0.join("errors");
    cmd.stdin(Stdio::null())
        .stdout(File::create(&log)?)
        .stderr(File::create(&errors)?);
    let mut reader = File::open(&log)?;
    let mut child = cmd
        .spawn()
        .with_context(|| format!("cannot start {:?}", cmd.get_program()))?;
    let mut last = 0;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(true),
            Ok(Some(status)) => {
                let detail = tail(&mut File::open(&errors)?)?;
                anyhow::bail!("video encoder failed ({status}) {}", detail.trim());
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e.into());
            }
            Ok(None) => {}
        }
        if cancel.load(Ordering::Relaxed) || output.metadata().is_ok_and(|m| m.len() >= limit) {
            let _ = child.kill();
            let _ = child.wait();
            check_cancel(cancel)?;
            return Ok(false);
        }
        if let Some(pct) = tail(&mut reader)
            .ok()
            .and_then(|s| parse_progress(&s, seconds))
        {
            if pct > last {
                progress(pct);
                last = pct;
            }
        }
        std::thread::sleep(Duration::from_millis(60));
    }
}

#[cfg(test)]
mod tests;
