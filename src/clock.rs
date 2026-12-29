//! Portable monotonic clock wrapper (uses `std::time::Instant` natively and
//! a zero-cost no-op on bare `wasm32-unknown-unknown` where `Instant::now()` panics).

use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct Instant(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl Instant {
    #[inline]
    pub fn now() -> Self {
        Self(std::time::Instant::now())
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub struct Instant;

#[cfg(target_arch = "wasm32")]
impl Instant {
    #[inline]
    pub fn now() -> Self {
        Self
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}
