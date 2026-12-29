mod clock;
pub mod codecs;
pub mod config;
#[cfg(all(feature = "media", not(target_arch = "wasm32")))]
pub mod folder;
pub mod image_opt;
#[cfg(all(feature = "media", not(target_arch = "wasm32")))]
pub mod media;
pub mod mrc;
pub mod par;
pub mod pdf;
pub mod pipeline;
pub(crate) mod progress;
#[cfg(target_arch = "wasm32")]
pub mod wasm;
#[cfg(not(target_arch = "wasm32"))]
pub mod video;

/// Size goal for each file, including all container overhead. Round down so
/// even a one-byte overshoot is reported as a miss.
pub const fn target_bytes(original: u64) -> u64 {
    original / 5
}

pub const fn meets_target(original: u64, result: u64) -> bool {
    original != 0 && result != 0 && result <= target_bytes(original)
}
