use super::{Mode, Movie};

/// Estimate the video payload after reserving space for the audio tracks,
/// container tables, and normal rate-control error. Never lower the video
/// rate indefinitely to chase an infeasible budget.
#[derive(Debug, Copy, Clone)]
pub(super) struct Budget {
    pub video_bps: u32,
    #[cfg(not(target_os = "macos"))]
    pub audio_bps: u32,
    pub lines: u32,
}

impl Budget {
    const MIN_BPS: u32 = 200_000;

    pub fn plan(movie: &Movie, input_bytes: u64, mode: Mode) -> Self {
        let audio_bps = if mode == Mode::Compact {
            96_000
        } else {
            128_000
        };
        let audio_bits = movie.audio.iter().sum::<f64>() * f64::from(audio_bps);
        let available = crate::target_bytes(input_bytes).saturating_sub(4096) as f64 * 8.0;
        let video_bps = ((available * 0.96 - audio_bits) / movie.seconds) as u32;
        let lines = if video_bps < 360_000
            || (mode == Mode::Compact && movie.width.max(movie.height) <= 1280)
        {
            540
        } else if mode == Mode::Compact || video_bps < 1_200_000 {
            720
        } else {
            1080
        };
        let max = match lines {
            540 => 1_800_000,
            720 => 3_500_000,
            _ => 7_000_000,
        };
        Self {
            video_bps: video_bps.clamp(Self::MIN_BPS, max),
            #[cfg(not(target_os = "macos"))]
            audio_bps,
            lines,
        }
    }

    /// One correction using measured file size. Skip negligible gains and
    /// stop at a bitrate floor even when the goal is much smaller.
    pub fn retry(self, seconds: f64, actual: u64, target: u64) -> Option<Self> {
        if actual <= target || self.video_bps == Self::MIN_BPS {
            return None;
        }
        let excess = ((actual - target) as f64 * 8.0 / seconds).ceil() as u32;
        let rate = self.video_bps.saturating_sub(excess) * 9 / 10;
        let video_bps = rate.max(Self::MIN_BPS);
        if video_bps > self.video_bps * 95 / 100 {
            return None;
        }
        Some(Self { video_bps, ..self })
    }

    #[cfg(any(test, not(target_os = "macos")))]
    pub fn dimensions(self, movie: &Movie) -> (u32, u32) {
        let (w, h) = (movie.width, movie.height);
        let short = self.lines as f64;
        let long = short * 16.0 / 9.0;
        let factor = (long / w.max(h) as f64)
            .min(short / w.min(h) as f64)
            .min(1.0);
        let scale = |d| ((d as f64 * factor / 2.0).round() as u32).max(1) * 2;
        (scale(w), scale(h))
    }

    #[cfg(any(test, target_os = "macos"))]
    pub fn video_bytes(self, seconds: f64) -> u64 {
        ((self.video_bps as f64 * seconds / 8.0) as u64).max(32 * 1024)
    }
}
