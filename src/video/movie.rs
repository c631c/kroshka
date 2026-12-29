//! Read just the container headers. Never load a movie or its sample tables into memory.
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Copy)]
struct Atom {
    kind: [u8; 4],
    start: u64, // first byte after the header
    end: u64,
}

impl Atom {
    fn read<const N: usize>(&self, f: &mut File, offset: u64) -> Result<[u8; N]> {
        ensure!(
            offset + N as u64 <= self.end - self.start,
            "truncated movie header"
        );
        f.seek(SeekFrom::Start(self.start + offset))?;
        let mut bytes = [0; N];
        f.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn children(self, f: &mut File) -> Result<Vec<Self>> {
        let mut rest = self;
        let mut atoms = Vec::new();
        while rest.start < self.end {
            ensure!(atoms.len() < 4096, "too many movie atoms");
            let head = rest.read::<8>(f, 0)?;
            let remaining = self.end - rest.start;
            let (header, len) = match u32::from_be_bytes(head[..4].try_into().unwrap()) {
                0 => (8, remaining),
                1 => (16, u64::from_be_bytes(rest.read(f, 8)?)),
                size => (8, u64::from(size)),
            };
            ensure!(
                len >= header && len <= remaining,
                "invalid movie atom length"
            );
            atoms.push(Self {
                kind: head[4..].try_into().unwrap(),
                start: rest.start + header,
                end: rest.start + len,
            });
            rest.start += len;
        }
        Ok(atoms)
    }

    fn extended_time(self, f: &mut File) -> Result<bool> {
        match self.read::<1>(f, 0)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => anyhow::bail!("unsupported movie header version"),
        }
    }
}

fn find(atoms: &[Atom], kind: &[u8; 4]) -> Result<Atom> {
    atoms
        .iter()
        .find(|a| &a.kind == kind)
        .copied()
        .with_context(|| format!("missing {} movie atom", String::from_utf8_lossy(kind)))
}

#[derive(Debug, Default)]
pub(super) struct Movie {
    pub width: u32,
    pub height: u32,
    pub seconds: f64,
    pub audio: Vec<f64>,
    pub subtitles: usize,
    pub unpadded_len: u64,
}

impl Movie {
    pub fn inspect(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let root = Atom {
            kind: *b"root",
            start: 0,
            end: f.metadata()?.len(),
        };
        let atoms = root.children(&mut f)?;
        ensure!(
            atoms.iter().any(|a| &a.kind == b"mdat" && a.end > a.start),
            "no media data"
        );
        ensure!(
            !atoms.iter().any(|a| &a.kind == b"moof"),
            "fragmented video is unsupported"
        );
        // A trailing free box has no samples and removing it shifts no file offsets.
        let mut movie = Movie {
            unpadded_len: atoms.iter().rev().find(|a| &a.kind != b"free").unwrap().end,
            ..Movie::default()
        };
        let moov = find(&atoms, b"moov")?.children(&mut f)?;
        let mvhd = find(&moov, b"mvhd")?;
        let scale_offset = if mvhd.extended_time(&mut f)? { 20 } else { 12 };
        let scale = u32::from_be_bytes(mvhd.read(&mut f, scale_offset)?);
        ensure!(scale > 0, "invalid movie timescale");
        for track in moov.iter().filter(|a| &a.kind == b"trak") {
            let fields = track.children(&mut f)?;
            let media = find(&fields, b"mdia")?.children(&mut f)?;
            let kind = find(&media, b"hdlr")?.read::<4>(&mut f, 8)?;
            let tkhd = find(&fields, b"tkhd")?;
            let (duration, matrix) = if tkhd.extended_time(&mut f)? {
                (u64::from_be_bytes(tkhd.read(&mut f, 28)?), 52)
            } else {
                (u32::from_be_bytes(tkhd.read(&mut f, 20)?) as u64, 40)
            };
            let seconds = duration as f64 / scale as f64;
            match &kind {
                b"vide" => {
                    ensure!(movie.width == 0, "multiple video tracks are unsupported");
                    let dimension = |bytes| u32::from_be_bytes(bytes) >> 16;
                    let w = dimension(tkhd.read(&mut f, matrix + 36)?);
                    let h = dimension(tkhd.read(&mut f, matrix + 40)?);
                    ensure!(w > 0 && h > 0 && seconds > 0.0, "invalid video track");
                    // Phone recordings often carry a 90° display matrix.
                    let a = i32::from_be_bytes(tkhd.read(&mut f, matrix)?);
                    let b = i32::from_be_bytes(tkhd.read(&mut f, matrix + 4)?);
                    (movie.width, movie.height) = if b.unsigned_abs() > a.unsigned_abs() {
                        (h, w)
                    } else {
                        (w, h)
                    };
                    movie.seconds = seconds;
                }
                b"soun" => movie.audio.push(seconds),
                b"subt" | b"sbtl" | b"text" | b"clcp" => movie.subtitles += 1,
                _ => {}
            }
        }
        ensure!(movie.width > 0, "no video track");
        movie.audio.sort_by(f64::total_cmp);
        Ok(movie)
    }

    pub fn check_output(&self, out: &Self) -> Result<()> {
        // Allow a small timestamp rounding difference or AAC encoder delay.
        let close = |a: f64, b: f64| (a - b).abs() <= 0.20_f64.min(a * 0.1);
        ensure!(close(self.seconds, out.seconds), "video duration changed");
        ensure!(
            self.audio.len() == out.audio.len()
                && self
                    .audio
                    .iter()
                    .zip(&out.audio)
                    .all(|(&a, &b)| close(a, b)),
            "audio track count or duration changed"
        );
        ensure!(
            self.subtitles == out.subtitles,
            "subtitle track count changed"
        );
        let ratio =
            (self.width as f64 * out.height as f64) / (self.height as f64 * out.width as f64);
        ensure!(
            (ratio - 1.0).abs() < 0.02,
            "video display aspect ratio changed"
        );
        Ok(())
    }
}
