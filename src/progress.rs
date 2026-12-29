//! Lightweight per-stage progress reporting (forwards to JS host on `wasm32`, no-op natively).

#[cfg(target_arch = "wasm32")]
use std::cell::Cell;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
unsafe extern "C" {
    /// Host-provided progress callback receiving a permille value in `0..=1000`.
    fn kroshka_progress(permille: u32);
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static RANGE_START: Cell<u32> = const { Cell::new(0) };
    static RANGE_END: Cell<u32> = const { Cell::new(1000) };
}

/// Maps local pipeline progress `0..=1000` into the active global `[start, end]` permille window.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn set_range(start_permille: u32, end_permille: u32) {
    RANGE_START.with(|s| s.set(start_permille.min(1000)));
    RANGE_END.with(|e| e.set(end_permille.min(1000)));
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
#[inline]
pub fn set_range(_start_permille: u32, _end_permille: u32) {}

/// Reports local progress in `0..=1000` (permille).
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn report(local_permille: u32) {
    let clamped = local_permille.min(1000);
    let start = RANGE_START.with(|s| s.get());
    let end = RANGE_END.with(|e| e.get());
    let span = end.saturating_sub(start);
    let mapped = start + (span * clamped) / 1000;
    unsafe {
        kroshka_progress(mapped.min(1000));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn report(_local_permille: u32) {}

/// Reports an exact global permille value in `0..=1000` bypassing sub-range mapping.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn report_raw(permille: u32) {
    unsafe {
        kroshka_progress(permille.min(1000));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
#[inline]
pub fn report_raw(_permille: u32) {}
