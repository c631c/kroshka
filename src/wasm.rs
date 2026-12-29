//! WebAssembly (`wasm32-unknown-unknown`) C-ABI entrypoints for standalone JS/TS usage.
//!
//! Zero `wasm-bindgen` overhead: communicates via linear memory using exact `Layout::from_size_align(len, 1)`
//! allocation/deallocation pairs so JS can transfer buffers cleanly with zero UB.

use crate::config::{CompressConfig, Preset};
use crate::pipeline::compress_to_size;
use crate::progress;
use std::alloc::{Layout, alloc, dealloc};

/// ABI version packed as `(major << 16) | (minor << 8) | patch`.
#[unsafe(no_mangle)]
pub extern "C" fn kroshka_version() -> u32 {
    0x00_03_00
}

/// Allocates `len` bytes in WASM linear memory (1-byte aligned).
/// Pair every call with `kroshka_free(ptr, len)`.
#[unsafe(no_mangle)]
pub extern "C" fn kroshka_alloc(len: usize) -> *mut u8 {
    let alloc_len = len.max(1);
    let Ok(layout) = Layout::from_size_align(alloc_len, 1) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Frees a buffer returned by `kroshka_alloc` or `kroshka_compress`.
#[unsafe(no_mangle)]
pub extern "C" fn kroshka_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let alloc_len = len.max(1);
    if let Ok(layout) = Layout::from_size_align(alloc_len, 1) {
        unsafe {
            dealloc(ptr, layout);
        }
    }
}

fn preset_from_code(code: u32) -> Preset {
    match code {
        1 => Preset::Screen,
        2 => Preset::Ebook,
        3 => Preset::Printer,
        4 => Preset::Prepress,
        5 => Preset::Scan,
        6 => Preset::Lossless,
        _ => Preset::Ebook,
    }
}

fn code_from_preset(preset: Preset) -> u32 {
    match preset {
        Preset::Screen => 1,
        Preset::Ebook => 2,
        Preset::Printer => 3,
        Preset::Prepress => 4,
        Preset::Scan => 5,
        Preset::Lossless => 6,
    }
}

/// Compresses a PDF in WASM linear memory.
///
/// Arguments:
/// - `ptr`, `len`: input PDF byte slice in WASM memory
/// - `preset_code`: `0` = auto (starts at `ebook` and adapts to the size goal),
///   `1` = `screen`, `2` = `ebook`, `3` = `printer`, `4` = `prepress`, `5` = `scan`, `6` = `lossless`
/// - `target_max_bytes`: optional target upper bound (`0` = one fifth of the input size)
/// - `out_len_ptr`: out-parameter receiving compressed byte length (or `0` on null return)
/// - `out_preset_ptr`: optional out-parameter receiving the winning preset code (`1..=6`)
///
/// Returns a newly allocated pointer to the compressed PDF bytes (caller must free with
/// `kroshka_free(out_ptr, out_len)`), or NULL if the PDF is invalid, encrypted, digitally signed,
/// or cannot be reduced strictly below `len`.
#[unsafe(no_mangle)]
pub extern "C" fn kroshka_compress(
    ptr: *const u8,
    len: usize,
    preset_code: u32,
    target_max_bytes: usize,
    out_len_ptr: *mut usize,
    out_preset_ptr: *mut u32,
) -> *mut u8 {
    unsafe {
        if !out_len_ptr.is_null() {
            *out_len_ptr = 0;
        }
        if !out_preset_ptr.is_null() {
            *out_preset_ptr = 0;
        }
    }

    if ptr.is_null() || len < 64 {
        return std::ptr::null_mut();
    }

    let input = unsafe { std::slice::from_raw_parts(ptr, len) };
    if !input.starts_with(b"%PDF-") {
        return std::ptr::null_mut();
    }

    let cfg = CompressConfig::from_preset(preset_from_code(preset_code));
    let goal = if target_max_bytes == 0 {
        crate::target_bytes(len as u64) as usize
    } else {
        target_max_bytes
    };
    let result = compress_to_size(input, &cfg, goal);
    progress::report_raw(1000);
    let Ok((out_vec, _, used)) = result else {
        return std::ptr::null_mut();
    };
    if out_vec.len() >= len {
        return std::ptr::null_mut();
    }
    let used_code = code_from_preset(used);
    let out_len = out_vec.len();
    let out_ptr = kroshka_alloc(out_len);
    if out_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(out_vec.as_ptr(), out_ptr, out_len);
        if !out_len_ptr.is_null() {
            *out_len_ptr = out_len;
        }
        if !out_preset_ptr.is_null() {
            *out_preset_ptr = used_code;
        }
    }
    out_ptr
}
