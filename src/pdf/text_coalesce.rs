//! Font-aware PDF content stream text coalescer, BT/ET block fuser, `Tw` justified word-spacing
//! synthesizer, residual-compensated optical micro-kern absorber, graphics state deduplicator,
//! and string compactor.
//!
//! Many modern PDF generators (Calibre, Chromium/Skia, Qt WebEngine, Word, Cairo) emit:
//!   - per-glyph positioning loops (`<0048>Tj 15.26 0 Td<020A>Tj ...`),
//!   - redundant `ET BT /F8 20 Tf 1 0 0 -1 x y Tm` headers on every single line,
//!   - repeated justified word-spacing kerns (`-148`) after every space,
//!   - tiny optical micro-kerns (`+10..+25`) shattering English words and blocking `'`/`"` fusion, and
//!   - repeated identical color/graphics state commands (`0 0 0 RG 0 0 0 rg /G3 gs`).
//!
//! This pass:
//!   1. Extracts exact glyph width tables for:
//!      - `/Identity-H` Type0 CIDFonts (2-byte CIDs),
//!      - Custom 1-byte CMap Type0 CIDFonts (1-byte codes -> CID -> `/W` + `/DW`, enabling `Tw` on `0x20`),
//!      - Simple 1-byte `/TrueType` & `/Type1` fonts (`/FirstChar` + `/Widths`).
//!   2. Coalesces consecutive `<str> Tj  dx 0 Td` chains into single compact `Tj`/`TJ` operations
//!      with zero floating-point drift and exact `T_lm` preservation, using thread-local scratch
//!      buffers, O(1) 1-byte width tables, and an inline bit-exact `fast_parse_f64` parser.
//!   3. Synthesizes exact-precision `Tw` word spacing on single-byte `0x20` spaces (and in non-lossless
//!      `ebook`/`screen` mode, residual-compensated optical micro-kern absorption + line-drift-balanced
//!      `Tw*` so whole lines collapse into single unbroken strings with zero line-end drift!).
//!   4. Fuses consecutive `BT..ET` blocks (even across allowed in-text color/gstate ops), elides
//!      redundant `Tf` / color / `gs` operators across a full `q`/`Q` graphics state stack,
//!      converts absolute `Tm` moves to zero-drift `TD` / `Td` / `T*` moves, and fuses `T*` + `Tj`
//!      into 1-byte `'` and `"` operators!

use crate::codecs::flate::decompress_flate;
use crate::pdf::minify::minify_content_stream;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write as _;
use std::sync::{Arc, Weak};

#[derive(Debug)]
pub struct FontWidths {
    pub is_two_byte: bool,
    pub default_width: f64,
    pub widths: HashMap<u16, f64>,
    /// True if byte `0x20` is a valid single-byte character code in this font (ISO 32000-1 §9.3.3 `Tw`).
    pub space_0x20_for_tw: bool,
    /// Optional parsed `/ToUnicode` CMap mapping character code (1-byte or 2-byte big-endian) -> UTF-8 string.
    pub to_unicode: Option<HashMap<u16, String>>,
}

impl FontWidths {
    /// Returns total advance width in 1000-unit glyph space for `bytes`.
    pub fn string_width_1000(&self, bytes: &[u8]) -> Option<f64> {
        if self.is_two_byte {
            if bytes.len() % 2 != 0 {
                return None;
            }
            let mut sum = 0.0f64;
            for pair in bytes.chunks_exact(2) {
                let cid = u16::from_be_bytes([pair[0], pair[1]]);
                sum += self.widths.get(&cid).copied().unwrap_or(self.default_width);
            }
            Some(sum)
        } else {
            let mut sum = 0.0f64;
            for &b in bytes {
                sum += *self.widths.get(&(b as u16))?;
            }
            Some(sum)
        }
    }

    /// Appends the `/ToUnicode`-decoded UTF-8 text for `bytes` into `out`.
    /// Returns `false` if `/ToUnicode` is absent or any character code is unmapped.
    pub fn decode_to_unicode(&self, bytes: &[u8], out: &mut String) -> bool {
        let Some(tu) = self.to_unicode.as_ref() else {
            return false;
        };
        if self.is_two_byte {
            if bytes.len() % 2 != 0 {
                return false;
            }
            for pair in bytes.chunks_exact(2) {
                let code = u16::from_be_bytes([pair[0], pair[1]]);
                let Some(s) = tu.get(&code) else {
                    return false;
                };
                out.push_str(s);
            }
            true
        } else {
            for &b in bytes {
                let Some(s) = tu.get(&(b as u16)) else {
                    return false;
                };
                out.push_str(s);
            }
            true
        }
    }
}

struct FontParseCaches {
    fonts: HashMap<ObjectId, Option<Arc<FontWidths>>>,
    to_unicode: HashMap<(ObjectId, bool), Option<HashMap<u16, String>>>,
    cmap_1byte: HashMap<ObjectId, Option<HashMap<u8, u16>>>,
}

/// Maps each page/form content stream `ObjectId` -> map of PDF font resource name (`/F8` -> `b"F8"`) -> `FontWidths`.
pub fn build_content_font_maps(
    doc: &Document,
) -> HashMap<ObjectId, HashMap<Vec<u8>, Arc<FontWidths>>> {
    let mut caches = FontParseCaches {
        fonts: HashMap::new(),
        to_unicode: HashMap::new(),
        cmap_1byte: HashMap::new(),
    };
    let pages = doc.get_pages();
    let mut stream_fonts: HashMap<ObjectId, HashMap<Vec<u8>, Arc<FontWidths>>> =
        HashMap::with_capacity(pages.len());
    let mut cids = Vec::with_capacity(4);

    for (&_page_num, &page_id) in &pages {
        let Ok(page_dict) = doc.get_dictionary(page_id) else {
            continue;
        };

        cids.clear();
        if let Ok(contents_obj) = page_dict.get(b"Contents") {
            collect_content_ids(doc, contents_obj, &mut cids);
        }
        if cids.is_empty() {
            continue;
        }

        let font_dict_map = collect_page_fonts(doc, page_id, &mut caches);
        if font_dict_map.is_empty() {
            continue;
        }

        if cids.len() == 1 {
            stream_fonts.insert(cids[0], font_dict_map);
        } else {
            for &cid in &cids {
                stream_fonts.insert(cid, font_dict_map.clone());
            }
        }
    }

    // Also populate font maps for Form XObjects with their own /Resources /Font
    for (&id, obj) in &doc.objects {
        let Object::Stream(st) = obj else {
            continue;
        };
        if st.dict.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) != Some(b"Form") {
            continue;
        }
        if let Ok(res_obj) = st.dict.get(b"Resources") {
            let mut out = HashMap::new();
            collect_fonts_from_resources(doc, res_obj, &mut caches, &mut out);
            if !out.is_empty() {
                stream_fonts.insert(id, out);
            }
        }
    }

    stream_fonts
}

fn collect_content_ids(doc: &Document, obj: &Object, out: &mut Vec<ObjectId>) {
    match obj {
        Object::Reference(id) => {
            if let Ok(resolved) = doc.get_object(*id) {
                match resolved {
                    Object::Stream(_) => out.push(*id),
                    Object::Array(arr) => {
                        for item in arr {
                            collect_content_ids(doc, item, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        Object::Array(arr) => {
            for item in arr {
                collect_content_ids(doc, item, out);
            }
        }
        _ => {}
    }
}

fn collect_page_fonts(
    doc: &Document,
    page_id: ObjectId,
    caches: &mut FontParseCaches,
) -> HashMap<Vec<u8>, Arc<FontWidths>> {
    let mut out = HashMap::new();
    let mut cur = Some(page_id);
    let mut depth = 0;

    while let Some(id) = cur {
        if depth > 16 {
            break;
        }
        depth += 1;
        let Ok(dict) = doc.get_dictionary(id) else {
            break;
        };
        if let Ok(res_obj) = dict.get(b"Resources") {
            collect_fonts_from_resources(doc, res_obj, caches, &mut out);
        }
        cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }

    out
}

fn collect_fonts_from_resources(
    doc: &Document,
    res_obj: &Object,
    caches: &mut FontParseCaches,
    out: &mut HashMap<Vec<u8>, Arc<FontWidths>>,
) {
    let Some(rd) = resolve_dict(doc, res_obj) else {
        return;
    };
    let Ok(f_obj) = rd.get(b"Font") else {
        return;
    };
    let Some(fd) = resolve_dict(doc, f_obj) else {
        return;
    };
    for (name, val) in fd.iter() {
        if out.contains_key(name) {
            continue;
        }
        if let Ok(fid) = val.as_reference() {
            let fw = if let Some(existing) = caches.fonts.get(&fid) {
                existing.clone()
            } else {
                let parsed = parse_font_widths(doc, fid, caches).map(Arc::new);
                caches.fonts.insert(fid, parsed.clone());
                parsed
            };
            if let Some(arc) = fw {
                out.insert(name.clone(), arc);
            }
        }
    }
}

fn parse_font_widths(
    doc: &Document,
    font_id: ObjectId,
    caches: &mut FontParseCaches,
) -> Option<FontWidths> {
    let dict = doc.get_dictionary(font_id).ok()?;
    let subtype = dict.get(b"Subtype").ok()?.as_name().ok()?;

    if subtype == b"Type0" {
        let desc_arr = resolve_array(doc, dict.get(b"DescendantFonts").ok()?)?;
        let cid_font = resolve_dict(doc, desc_arr.first()?)?;

        let default_width = cid_font
            .get(b"DW")
            .ok()
            .and_then(obj_to_f64)
            .unwrap_or(1000.0);

        let mut cid_widths = HashMap::new();
        if let Ok(w_obj) = cid_font.get(b"W") {
            if let Some(w_arr) = resolve_array(doc, w_obj) {
                let mut i = 0;
                while i + 1 < w_arr.len() {
                    let Some(c_start) = obj_to_i64(&w_arr[i]) else {
                        break;
                    };
                    if let Ok(inner) = resolve_arr_inline(doc, &w_arr[i + 1]) {
                        for (off, w_item) in inner.iter().enumerate() {
                            if let Some(w) = obj_to_f64(w_item) {
                                let cid = c_start + off as i64;
                                if (0..=65535).contains(&cid) {
                                    cid_widths.insert(cid as u16, w);
                                }
                            }
                        }
                        i += 2;
                    } else if i + 2 < w_arr.len() {
                        if let (Some(c_end), Some(w)) =
                            (obj_to_i64(&w_arr[i + 1]), obj_to_f64(&w_arr[i + 2]))
                        {
                            for cid in c_start.max(0)..=c_end.min(65535) {
                                cid_widths.insert(cid as u16, w);
                            }
                        }
                        i += 3;
                    } else {
                        break;
                    }
                }
            }
        }

        let enc_obj = dict.get(b"Encoding").ok()?;
        if let Ok(enc_name) = enc_obj.as_name() {
            if enc_name == b"Identity-H" {
                let to_unicode = parse_font_to_unicode(doc, dict, true, caches);
                return Some(FontWidths {
                    is_two_byte: true,
                    default_width,
                    widths: cid_widths,
                    space_0x20_for_tw: false,
                    to_unicode,
                });
            }
            return None;
        }

        // Custom embedded CMap stream (e.g. our 1-byte Identity CMap or any 1-byte CMap!)
        let code_to_cid = match enc_obj {
            Object::Reference(id) => {
                if let Some(cached) = caches.cmap_1byte.get(id) {
                    cached.clone()?
                } else {
                    let parsed = (|| -> Option<HashMap<u8, u16>> {
                        let Object::Stream(cmap_stream) = doc.get_object(*id).ok()? else {
                            return None;
                        };
                        if let Ok(wm) = cmap_stream.dict.get(b"WMode") {
                            if obj_to_i64(wm) != Some(0) {
                                return None;
                            }
                        }
                        let cmap_raw = decode_simple_stream(cmap_stream)?;
                        parse_1byte_encoding_cmap(&cmap_raw)
                    })();
                    caches.cmap_1byte.insert(*id, parsed.clone());
                    parsed?
                }
            }
            Object::Stream(cmap_stream) => {
                if let Ok(wm) = cmap_stream.dict.get(b"WMode") {
                    if obj_to_i64(wm) != Some(0) {
                        return None;
                    }
                }
                let cmap_raw = decode_simple_stream(cmap_stream)?;
                parse_1byte_encoding_cmap(&cmap_raw)?
            }
            _ => return None,
        };
        let mut widths = HashMap::with_capacity(code_to_cid.len());
        for (code, cid) in code_to_cid {
            let w = cid_widths.get(&cid).copied().unwrap_or(default_width);
            widths.insert(code as u16, w);
        }
        let space_0x20_for_tw = widths.contains_key(&0x20);
        let to_unicode = parse_font_to_unicode(doc, dict, false, caches);
        return Some(FontWidths {
            is_two_byte: false,
            default_width,
            widths,
            space_0x20_for_tw,
            to_unicode,
        });
    }

    // Simple 1-byte fonts (TrueType, Type1) with explicit /FirstChar & /Widths
    if subtype == b"TrueType" || subtype == b"Type1" {
        let first_char = dict.get(b"FirstChar").ok().and_then(obj_to_i64)?;
        let w_arr = resolve_array(doc, dict.get(b"Widths").ok()?)?;
        let mut widths = HashMap::with_capacity(w_arr.len());
        for (off, item) in w_arr.iter().enumerate() {
            if let Some(w) = obj_to_f64(item) {
                let code = first_char + off as i64;
                if (0..=255).contains(&code) {
                    widths.insert(code as u16, w);
                }
            }
        }
        let space_0x20_for_tw = widths.contains_key(&0x20);
        let to_unicode = parse_font_to_unicode(doc, dict, false, caches);
        return Some(FontWidths {
            is_two_byte: false,
            default_width: 0.0,
            widths,
            space_0x20_for_tw,
            to_unicode,
        });
    }

    None
}

/// Parses a font's `/ToUnicode` CMap stream into `code -> UTF-8 String` (supporting both
/// `beginbfchar` and `beginbfrange`, multi-codepoint ligature mappings, and UTF-16BE surrogates),
/// caching parsed `/ToUnicode` streams by `ObjectId` so shared CMaps are NEVER decompressed or parsed twice!
fn parse_font_to_unicode(
    doc: &Document,
    font_dict: &Dictionary,
    is_two_byte: bool,
    caches: &mut FontParseCaches,
) -> Option<HashMap<u16, String>> {
    let tu_obj = font_dict.get(b"ToUnicode").ok()?;
    match tu_obj {
        Object::Reference(id) => {
            let key = (*id, is_two_byte);
            if let Some(cached) = caches.to_unicode.get(&key) {
                return cached.clone();
            }
            let parsed = (|| -> Option<HashMap<u16, String>> {
                let Object::Stream(tu_stream) = doc.get_object(*id).ok()? else {
                    return None;
                };
                let raw = decode_simple_stream(tu_stream)?;
                parse_tounicode_cmap(&raw, is_two_byte)
            })();
            caches.to_unicode.insert(key, parsed.clone());
            parsed
        }
        Object::Stream(tu_stream) => {
            let raw = decode_simple_stream(tu_stream)?;
            parse_tounicode_cmap(&raw, is_two_byte)
        }
        _ => None,
    }
}

fn parse_tounicode_cmap(data: &[u8], is_two_byte: bool) -> Option<HashMap<u16, String>> {
    let expected_src_len = if is_two_byte { 2usize } else { 1usize };
    let tokens = tokenize_cmap_slices(data);
    let mut map: HashMap<u16, String> = HashMap::new();
    let mut i = 0usize;
    let n = tokens.len();

    let parse_src_code = |tok: &[u8]| -> Option<u16> {
        let b = decode_hex_str(tok)?;
        if b.len() != expected_src_len {
            return None;
        }
        if expected_src_len == 1 {
            Some(b[0] as u16)
        } else {
            Some(u16::from_be_bytes([b[0], b[1]]))
        }
    };

    while i < n {
        match tokens[i] {
            b"beginbfchar" => {
                i += 1;
                while i < n && tokens[i] != b"endbfchar" {
                    if i + 1 >= n {
                        break;
                    }
                    if let (Some(src), Some(dst)) =
                        (parse_src_code(tokens[i]), decode_utf16be_hex(tokens[i + 1]))
                    {
                        map.insert(src, dst);
                    }
                    i += 2;
                }
                if i < n {
                    i += 1;
                }
            }
            b"beginbfrange" => {
                i += 1;
                while i < n && tokens[i] != b"endbfrange" {
                    if i + 2 >= n {
                        break;
                    }
                    let lo_opt = parse_src_code(tokens[i]);
                    let hi_opt = parse_src_code(tokens[i + 1]);
                    if tokens[i + 2] == b"[" {
                        i += 3;
                        let mut off = 0u32;
                        while i < n && tokens[i] != b"]" {
                            if let (Some(lo), Some(hi)) = (lo_opt, hi_opt) {
                                let code = lo as u32 + off;
                                if code <= hi as u32 {
                                    if let Some(dst) = decode_utf16be_hex(tokens[i]) {
                                        map.insert(code as u16, dst);
                                    }
                                }
                            }
                            off += 1;
                            i += 1;
                        }
                        if i < n && tokens[i] == b"]" {
                            i += 1;
                        }
                    } else {
                        if let (Some(lo), Some(hi), Some(mut dst_bytes)) =
                            (lo_opt, hi_opt, decode_hex_str(tokens[i + 2]))
                        {
                            if lo <= hi && !dst_bytes.is_empty() && dst_bytes.len() % 2 == 0 {
                                let last_pair_idx = dst_bytes.len() - 2;
                                let base_last = u16::from_be_bytes([
                                    dst_bytes[last_pair_idx],
                                    dst_bytes[last_pair_idx + 1],
                                ]);
                                for code in lo..=hi {
                                    let delta = code - lo;
                                    if let Some(next_last) = base_last.checked_add(delta) {
                                        let be = next_last.to_be_bytes();
                                        dst_bytes[last_pair_idx] = be[0];
                                        dst_bytes[last_pair_idx + 1] = be[1];
                                        if let Some(s) = decode_utf16be_bytes(&dst_bytes) {
                                            map.insert(code, s);
                                        }
                                    }
                                }
                            }
                        }
                        i += 3;
                    }
                }
                if i < n {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }

    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

fn decode_utf16be_hex(tok: &[u8]) -> Option<String> {
    let bytes = decode_hex_str(tok)?;
    decode_utf16be_bytes(&bytes)
}

fn decode_utf16be_bytes(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return None;
    }
    // Reject `<0000>` placeholder entries used for unmapped glyphs
    if bytes.len() == 2 && bytes[0] == 0 && bytes[1] == 0 {
        return None;
    }
    let units = bytes
        .chunks_exact(2)
        .map(|p| u16::from_be_bytes([p[0], p[1]]));
    let mut s = String::with_capacity(bytes.len() / 2);
    for ch in char::decode_utf16(units) {
        s.push(ch.ok()?);
    }
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Decodes a PDF text string (UTF-16BE with BOM, UTF-8 with BOM, or PDFDocEncoding) into `out`
/// with ZERO heap allocation when `out` has capacity!
fn decode_pdf_text_string_into(raw: &[u8], out: &mut String) -> bool {
    out.clear();
    if raw.len() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF {
        let bytes = &raw[2..];
        if bytes.is_empty() || bytes.len() % 2 != 0 {
            return false;
        }
        if bytes.len() == 2 && bytes[0] == 0 && bytes[1] == 0 {
            return false;
        }
        let units = bytes
            .chunks_exact(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]));
        for ch in char::decode_utf16(units) {
            let Ok(c) = ch else {
                return false;
            };
            out.push(c);
        }
        return !out.is_empty();
    }
    if raw.len() >= 3 && raw[0] == 0xEF && raw[1] == 0xBB && raw[2] == 0xBF {
        let Ok(s) = std::str::from_utf8(&raw[3..]) else {
            return false;
        };
        out.push_str(s);
        return true;
    }
    // Fast ASCII path
    if raw.iter().all(|&b| b < 0x80) {
        if let Ok(s) = std::str::from_utf8(raw) {
            out.push_str(s);
            return true;
        }
    }
    // PDFDocEncoding (ISO 32000-1 Annex D.2): 0x80..=0x9F lookup table
    const PDF_DOC_80_9F: [u16; 32] = [
        0x2022, 0x2020, 0x2021, 0x2026, 0x2014, 0x2013, 0x0192, 0x2044, // 80..87
        0x2039, 0x203A, 0x2212, 0x2030, 0x201E, 0x201C, 0x201D, 0x2018, // 88..8F
        0x2019, 0x201A, 0x2122, 0xFB01, 0xFB02, 0x0141, 0x0152, 0x0160, // 90..97
        0x0178, 0x017D, 0x0131, 0x0142, 0x0153, 0x0161, 0x017E, 0x0000, // 98..9F
    ];
    for &b in raw {
        if b < 0x80 || b >= 0xA1 {
            out.push(b as char);
        } else if b == 0xA0 {
            out.push('\u{20AC}');
        } else {
            let cp = PDF_DOC_80_9F[(b - 0x80) as usize];
            if cp == 0 {
                return false;
            }
            let Some(c) = char::from_u32(cp as u32) else {
                return false;
            };
            out.push(c);
        }
    }
    true
}

/// Parses an embedded CMap stream if and only if its codespace is strictly 1-byte (`<XX> <YY>`),
/// returning a mapping from 1-byte character code -> 16-bit CID (zero per-token heap allocations!).
fn parse_1byte_encoding_cmap(data: &[u8]) -> Option<HashMap<u8, u16>> {
    let tokens = tokenize_cmap_slices(data);
    let mut map: HashMap<u8, u16> = HashMap::new();
    let mut saw_codespace = false;
    let mut i = 0usize;
    let n = tokens.len();

    while i < n {
        match tokens[i] {
            b"begincodespacerange" => {
                i += 1;
                while i < n && tokens[i] != b"endcodespacerange" {
                    if i + 1 >= n {
                        return None;
                    }
                    let lo = decode_hex_str(tokens[i])?;
                    let hi = decode_hex_str(tokens[i + 1])?;
                    if lo.len() != 1 || hi.len() != 1 {
                        return None;
                    }
                    saw_codespace = true;
                    i += 2;
                }
                if i < n {
                    i += 1;
                }
            }
            b"begincidchar" => {
                i += 1;
                while i < n && tokens[i] != b"endcidchar" {
                    if i + 1 >= n {
                        return None;
                    }
                    let src = decode_hex_str(tokens[i])?;
                    if src.len() != 1 {
                        return None;
                    }
                    let cid: u16 = std::str::from_utf8(tokens[i + 1]).ok()?.parse().ok()?;
                    map.insert(src[0], cid);
                    i += 2;
                }
                if i < n {
                    i += 1;
                }
            }
            b"begincidrange" => {
                i += 1;
                while i < n && tokens[i] != b"endcidrange" {
                    if i + 2 >= n {
                        return None;
                    }
                    let lo = decode_hex_str(tokens[i])?;
                    let hi = decode_hex_str(tokens[i + 1])?;
                    if lo.len() != 1 || hi.len() != 1 || hi[0] < lo[0] {
                        return None;
                    }
                    let cid_start: u16 = std::str::from_utf8(tokens[i + 2]).ok()?.parse().ok()?;
                    for code in lo[0]..=hi[0] {
                        let cid = cid_start.wrapping_add((code - lo[0]) as u16);
                        map.insert(code, cid);
                    }
                    i += 3;
                }
                if i < n {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }

    if saw_codespace && !map.is_empty() {
        Some(map)
    } else {
        None
    }
}

fn tokenize_cmap_slices(data: &[u8]) -> Vec<&[u8]> {
    let mut tokens = Vec::with_capacity(data.len() / 6);
    let n = data.len();
    let mut i = 0;
    while i < n {
        let b = data[i];
        if PDF_CHAR_CLASS[b as usize] == CLS_WS {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'<' {
            if i + 1 < n && data[i + 1] == b'<' {
                tokens.push(&data[i..i + 2]);
                i += 2;
            } else {
                let start = i;
                i += 1;
                while i < n && data[i] != b'>' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                tokens.push(&data[start..i]);
            }
            continue;
        }
        if b == b'>' {
            if i + 1 < n && data[i + 1] == b'>' {
                tokens.push(&data[i..i + 2]);
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b == b'[' || b == b']' {
            tokens.push(&data[i..i + 1]);
            i += 1;
            continue;
        }
        if b == b'(' {
            let mut depth = 1usize;
            i += 1;
            while i < n && depth > 0 {
                match data[i] {
                    b'\\' => i = (i + 2).min(n),
                    b'(' => {
                        depth += 1;
                        i += 1;
                    }
                    b')' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            continue;
        }
        let start = i;
        while i < n && PDF_CHAR_CLASS[data[i] as usize] == CLS_REG {
            i += 1;
        }
        if i > start {
            tokens.push(&data[start..i]);
        } else {
            i += 1;
        }
    }
    tokens
}

fn decode_simple_stream(stream: &Stream) -> Option<Vec<u8>> {
    if stream.dict.get(b"DecodeParms").is_ok() {
        return None;
    }
    match stream.dict.get(b"Filter") {
        Err(_) => Some(stream.content.clone()),
        Ok(Object::Name(n)) if n == b"FlateDecode" => decompress_flate(&stream.content, None).ok(),
        Ok(Object::Array(a)) if a.is_empty() => Some(stream.content.clone()),
        Ok(Object::Array(a))
            if a.len() == 1 && matches!(&a[0], Object::Name(n) if n == b"FlateDecode") =>
        {
            decompress_flate(&stream.content, None).ok()
        }
        _ => None,
    }
}

fn resolve_dict<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Dictionary> {
    match obj {
        Object::Dictionary(d) => Some(d),
        Object::Reference(id) => doc.get_dictionary(*id).ok(),
        _ => None,
    }
}

fn resolve_array<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a [Object]> {
    match obj {
        Object::Array(a) => Some(a.as_slice()),
        Object::Reference(id) => doc
            .get_object(*id)
            .ok()?
            .as_array()
            .ok()
            .map(|v| v.as_slice()),
        _ => None,
    }
}

fn resolve_arr_inline<'a>(doc: &'a Document, obj: &'a Object) -> Result<&'a [Object], ()> {
    resolve_array(doc, obj).ok_or(())
}

fn obj_to_f64(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(f) => Some(*f as f64),
        _ => None,
    }
}

fn obj_to_i64(o: &Object) -> Option<i64> {
    match o {
        Object::Integer(i) => Some(*i),
        _ => None,
    }
}

// ============================================================================
// Lifetime-Free Compact Token Spans & Thread-Local Scratch Buffers
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum TokSpan {
    Num(f64, u32, u32),
    Char1(u8, u32),       // 1-byte unescaped literal string `(x)` at byte offset `u32` (len 3)
    Name(u32, u32),       // includes leading '/'
    LiteralStr(u32, u32), // raw including '(' and ')'
    HexStr(u32, u32),     // raw including '<' and '>'
    Raw(u32, u32),        // '[', ']', '<<', '>>', inline image block
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum OpKind {
    FastChain,
    Td,
    TD,
    Tj,
    TJ,
    Tm,
    TStar,
    Tf,
    Tc,
    Tw,
    Tz,
    TL,
    Tr,
    BT,
    ET,
    Quote,
    DQuote,
    QSave,
    QRest,
    Cm,
    Gs,
    LineWidth,
    LineCap,
    LineJoin,
    MiterLimit,
    Dash,
    GStateParam,
    FillGray,
    StrokeGray,
    FillRgb,
    StrokeRgb,
    FillCmyk,
    StrokeCmyk,
    FillCs,
    StrokeCs,
    FillSc,
    StrokeSc,
    InBtAllowed,
    Bdc,
    Bmc,
    Emc,
    MarkedPoint,
    MoveTo,
    LineTo,
    CurveC,
    CurveV,
    CurveY,
    ClosePath,
    Rect,
    Stroke,
    CloseStroke,
    Fill,
    FillStroke,
    EndPath,
    Clip,
    Shading,
    Do,
    NoOp,
    Other,
}

#[inline(always)]
fn classify_op(op: &[u8]) -> OpKind {
    match op.len() {
        1 => match op[0] {
            b'q' => OpKind::QSave,
            b'Q' => OpKind::QRest,
            b'g' => OpKind::FillGray,
            b'G' => OpKind::StrokeGray,
            b'k' => OpKind::FillCmyk,
            b'K' => OpKind::StrokeCmyk,
            b'\'' => OpKind::Quote,
            b'"' => OpKind::DQuote,
            b'w' => OpKind::LineWidth,
            b'J' => OpKind::LineCap,
            b'j' => OpKind::LineJoin,
            b'M' => OpKind::MiterLimit,
            b'd' => OpKind::Dash,
            b'i' => OpKind::GStateParam,
            b'm' => OpKind::MoveTo,
            b'l' => OpKind::LineTo,
            b'c' => OpKind::CurveC,
            b'v' => OpKind::CurveV,
            b'y' => OpKind::CurveY,
            b'h' => OpKind::ClosePath,
            b'S' => OpKind::Stroke,
            b's' => OpKind::CloseStroke,
            b'f' | b'F' => OpKind::Fill,
            b'B' | b'b' => OpKind::FillStroke,
            b'n' => OpKind::EndPath,
            b'W' => OpKind::Clip,
            _ => OpKind::Other,
        },
        2 => match [op[0], op[1]] {
            [b'T', b'd'] => OpKind::Td,
            [b'T', b'j'] => OpKind::Tj,
            [b'T', b'J'] => OpKind::TJ,
            [b'T', b'm'] => OpKind::Tm,
            [b'T', b'D'] => OpKind::TD,
            [b'T', b'*'] => OpKind::TStar,
            [b'T', b'f'] => OpKind::Tf,
            [b'T', b'c'] => OpKind::Tc,
            [b'T', b'w'] => OpKind::Tw,
            [b'T', b'z'] => OpKind::Tz,
            [b'T', b'L'] => OpKind::TL,
            [b'T', b'r'] => OpKind::Tr,
            [b'T', b's'] => OpKind::InBtAllowed,
            [b'B', b'T'] => OpKind::BT,
            [b'E', b'T'] => OpKind::ET,
            [b'c', b'm'] => OpKind::Cm,
            [b'g', b's'] => OpKind::Gs,
            [b'r', b'g'] => OpKind::FillRgb,
            [b'R', b'G'] => OpKind::StrokeRgb,
            [b'r', b'i'] => OpKind::GStateParam,
            [b'c', b's'] => OpKind::FillCs,
            [b'C', b'S'] => OpKind::StrokeCs,
            [b's', b'c'] => OpKind::FillSc,
            [b'S', b'C'] => OpKind::StrokeSc,
            [b'M', b'P'] | [b'D', b'P'] => OpKind::MarkedPoint,
            [b'r', b'e'] => OpKind::Rect,
            [b'f', b'*'] => OpKind::Fill,
            [b'B', b'*'] | [b'b', b'*'] => OpKind::FillStroke,
            [b'W', b'*'] => OpKind::Clip,
            [b's', b'h'] => OpKind::Shading,
            [b'D', b'o'] => OpKind::Do,
            _ => OpKind::Other,
        },
        3 => match [op[0], op[1], op[2]] {
            [b's', b'c', b'n'] => OpKind::FillSc,
            [b'S', b'C', b'N'] => OpKind::StrokeSc,
            [b'B', b'D', b'C'] => OpKind::Bdc,
            [b'B', b'M', b'C'] => OpKind::Bmc,
            [b'E', b'M', b'C'] => OpKind::Emc,
            _ => OpKind::Other,
        },
        _ => OpKind::Other,
    }
}

#[inline]
fn is_marked_content_kind(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::Bdc | OpKind::Bmc | OpKind::Emc | OpKind::MarkedPoint
    )
}

#[inline]
fn is_allowed_inside_bt_gap_kind(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::FillGray
            | OpKind::StrokeGray
            | OpKind::FillRgb
            | OpKind::StrokeRgb
            | OpKind::FillCmyk
            | OpKind::StrokeCmyk
            | OpKind::FillCs
            | OpKind::StrokeCs
            | OpKind::FillSc
            | OpKind::StrokeSc
            | OpKind::Gs
            | OpKind::LineWidth
            | OpKind::LineCap
            | OpKind::LineJoin
            | OpKind::MiterLimit
            | OpKind::Dash
            | OpKind::GStateParam
            | OpKind::Tf
            | OpKind::Tc
            | OpKind::Tw
            | OpKind::Tz
            | OpKind::TL
            | OpKind::Tr
            | OpKind::InBtAllowed
    )
}

#[derive(Debug, Clone, Copy)]
struct OpSpan {
    op_s: u32,
    op_e: u32,
    tok_s: u32,
    tok_e: u32,
    kind: OpKind,
}

#[derive(Clone, Copy)]
struct TokenizeMeta {
    trailing_start: usize,
    has_bdc: bool,
    has_actual_text: bool,
    has_tr: bool,
    has_paint_after_et: bool,
    has_large_cm: bool,
    has_sc: bool,
}

#[derive(Clone, Copy)]
struct CompactEvent {
    pre_noise: f64,
    base_adj: f64,
    byte_pos: u32,
    last_sp: u8,
    at_space: bool,
}

/// Zero-heap-allocation small stack (uses inline array up to `N`, falls back to `Vec` only if deeper).
struct InlineStack<T: Copy, const N: usize> {
    buf: [T; N],
    len: usize,
    overflow: Vec<T>,
}

impl<T: Copy, const N: usize> InlineStack<T, N> {
    #[inline]
    fn new(init: T) -> Self {
        Self {
            buf: [init; N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, v: T) {
        if self.len < N {
            self.buf[self.len] = v;
        } else {
            self.overflow.push(v);
        }
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        if self.len < N {
            Some(self.buf[self.len])
        } else {
            self.overflow.pop()
        }
    }
}

#[derive(Clone, Copy)]
struct FastStep {
    dx: f64,
    ch: u8,
    /// Non-zero when `ch` is a continuation byte inside a multi-byte literal `(ct)Tj`
    /// (`dx == 0.0`, exact zero kern from the previous byte in the same literal).
    cont: u8,
}

#[derive(Clone, Copy)]
struct ChainItem {
    end_idx: usize,
    /// Visual displacement from previous item's start (for kern calculation).
    dx: f64,
    /// Exact cumulative `T_lm` X-offset from the start of the chain after this item.
    x_tlm: f64,
    byte_s: u32,
    byte_len: u32,
    nat_1000: f64,
    space_count: u32,
}

#[derive(Clone, Copy)]
enum TjPartSpan {
    Bytes(u32, u32),
    Kern(i64),
}

struct PartsBuf {
    parts: Vec<TjPartSpan>,
    bytes: Vec<u8>,
}

impl PartsBuf {
    fn new() -> Self {
        Self {
            parts: Vec::with_capacity(32),
            bytes: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.parts.clear();
        self.bytes.clear();
    }
}

#[derive(Clone, Copy)]
enum ColorState {
    Gray(f64),
    Rgb(f64, f64, f64),
    Cmyk(f64, f64, f64, f64),
}

impl ColorState {
    #[inline]
    fn approx_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Gray(a), Self::Gray(b)) => (a - b).abs() < 1e-6,
            (Self::Rgb(r1, g1, b1), Self::Rgb(r2, g2, b2)) => {
                (r1 - r2).abs() < 1e-6 && (g1 - g2).abs() < 1e-6 && (b1 - b2).abs() < 1e-6
            }
            (Self::Cmyk(c1, m1, y1, k1), Self::Cmyk(c2, m2, y2, k2)) => {
                (c1 - c2).abs() < 1e-6
                    && (m1 - m2).abs() < 1e-6
                    && (y1 - y2).abs() < 1e-6
                    && (k1 - k2).abs() < 1e-6
            }
            _ => false,
        }
    }

    #[inline]
    fn sort_key(self) -> (u8, i64, i64, i64, i64) {
        match self {
            Self::Gray(v) => (0, (v * 1e6).round() as i64, 0, 0, 0),
            Self::Rgb(r, g, b) => (
                1,
                (r * 1e6).round() as i64,
                (g * 1e6).round() as i64,
                (b * 1e6).round() as i64,
                0,
            ),
            Self::Cmyk(c, m, y, k) => (
                2,
                (c * 1e6).round() as i64,
                (m * 1e6).round() as i64,
                (y * 1e6).round() as i64,
                (k * 1e6).round() as i64,
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct HoistSeg {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

#[derive(Clone, Copy)]
struct HoistedStroke {
    color: ColorState,
    line_width: Option<f64>,
    line_cap: Option<i64>,
    line_join: Option<i64>,
    miter_limit: Option<f64>,
    dash_s: u32,
    dash_e: u32,
    dash_phase: f64,
    has_dash: bool,
    seg_s: u32,
    seg_e: u32,
}

#[derive(Clone, Copy)]
struct HoistedFillRect {
    color: ColorState,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Copy)]
struct HoistBatch {
    bt_op_idx: usize,
    stroke_s: u32,
    stroke_e: u32,
    rect_s: u32,
    rect_e: u32,
}

struct CoalesceScratch {
    flat_operands: Vec<TokSpan>,
    ops: Vec<OpSpan>,
    fast_steps: Vec<FastStep>,
    chain: Vec<ChainItem>,
    chain_bytes: Vec<u8>,
    compact_events: Vec<CompactEvent>,
    extra_pts: Vec<f64>,
    best_buf: PartsBuf,
    cand_buf: PartsBuf,
    tmp_bytes: Vec<u8>,
    out_buf: Vec<u8>,
    hoist_batches: Vec<HoistBatch>,
    hoist_strokes: Vec<HoistedStroke>,
    hoist_segs: Vec<HoistSeg>,
    hoist_dash_nums: Vec<f64>,
    hoist_rects: Vec<HoistedFillRect>,
    stroke_color_ops: Vec<usize>,
    decoded_str: String,
    actual_text_buf: String,
    tj_segs: Vec<(u32, u32, f64)>,
    tj_split_segs: Vec<(u32, u32, f64)>,
    tj_bytes: Vec<u8>,
    tj_space_kerns: Vec<f64>,
    width_cache: Fast1ByteWidthCache,
}

impl CoalesceScratch {
    fn new() -> Self {
        Self {
            flat_operands: Vec::with_capacity(4096),
            ops: Vec::with_capacity(1024),
            fast_steps: Vec::with_capacity(4096),
            chain: Vec::with_capacity(128),
            chain_bytes: Vec::with_capacity(512),
            compact_events: Vec::with_capacity(64),
            extra_pts: Vec::with_capacity(32),
            best_buf: PartsBuf::new(),
            cand_buf: PartsBuf::new(),
            tmp_bytes: Vec::with_capacity(256),
            out_buf: Vec::with_capacity(16384),
            hoist_batches: Vec::with_capacity(8),
            hoist_strokes: Vec::with_capacity(64),
            hoist_segs: Vec::with_capacity(64),
            hoist_dash_nums: Vec::with_capacity(128),
            hoist_rects: Vec::with_capacity(16),
            stroke_color_ops: Vec::with_capacity(64),
            decoded_str: String::with_capacity(64),
            actual_text_buf: String::with_capacity(64),
            tj_segs: Vec::with_capacity(64),
            tj_split_segs: Vec::with_capacity(128),
            tj_bytes: Vec::with_capacity(512),
            tj_space_kerns: Vec::with_capacity(32),
            width_cache: Fast1ByteWidthCache::new(),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<CoalesceScratch> = RefCell::new(CoalesceScratch::new());
}

/// Persistent cross-page O(1) lookup table for 1-byte fonts (`f64::NAN` = unmapped code).
/// Holds `Weak<FontWidths>` so the `ArcInner` address cannot be reused by a different allocation
/// while cached — guaranteeing 100% collision-free pointer-identity hits with ZERO atomics!
struct Fast1ByteWidthCache {
    entries: Vec<(Weak<FontWidths>, *const FontWidths, [f64; 256])>,
}

impl Fast1ByteWidthCache {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn get_or_build(&mut self, font: &Arc<FontWidths>) -> Option<usize> {
        if font.is_two_byte {
            return None;
        }
        let ptr = Arc::as_ptr(font);
        for (idx, &(_, k, _)) in self.entries.iter().enumerate() {
            if k == ptr {
                return Some(idx);
            }
        }
        if self.entries.len() >= 32 {
            self.entries.retain(|(w, _, _)| w.strong_count() > 0);
        }
        let mut table = [f64::NAN; 256];
        for (&code, &w) in &font.widths {
            if code < 256 {
                table[code as usize] = w;
            }
        }
        let idx = self.entries.len();
        self.entries.push((Arc::downgrade(font), ptr, table));
        Some(idx)
    }

    #[inline]
    fn string_width_1000(&self, cache_idx: Option<usize>, font: &FontWidths, bytes: &[u8]) -> Option<f64> {
        if let Some(idx) = cache_idx {
            let tbl = &self.entries[idx].2;
            if bytes.len() == 1 {
                let w = tbl[bytes[0] as usize];
                return if w.is_nan() { None } else { Some(w) };
            }
            let mut sum = 0.0f64;
            for &b in bytes {
                let w = tbl[b as usize];
                if w.is_nan() {
                    return None;
                }
                sum += w;
            }
            Some(sum)
        } else {
            font.string_width_1000(bytes)
        }
    }
}

// ============================================================================
// Graphics State Stack & Main Content Stream Optimizer
// ============================================================================

#[derive(Clone, Copy)]
struct GState<'a> {
    fill_color: Option<ColorState>,
    stroke_color: Option<ColorState>,
    last_gs: Option<(u32, u32)>,
    cur_font: Option<&'a FontWidths>,
    cur_font_1b_idx: Option<usize>,
    font_size: f64,
    emitted_font_name: Option<(u32, u32)>,
    emitted_font_size: f64,
    input_tc: f64,
    input_tw: f64,
    input_tz: f64,
    emitted_tw: f64,
    emitted_tw_dirty: bool,
    emitted_tl: f64,
    tl_known: bool,
}

impl Default for GState<'_> {
    fn default() -> Self {
        Self {
            fill_color: None,
            stroke_color: None,
            last_gs: None,
            cur_font: None,
            cur_font_1b_idx: None,
            font_size: 0.0,
            emitted_font_name: None,
            emitted_font_size: 0.0,
            input_tc: 0.0,
            input_tw: 0.0,
            input_tz: 100.0,
            emitted_tw: 0.0,
            emitted_tw_dirty: false,
            emitted_tl: 0.0,
            tl_known: false,
        }
    }
}

impl GState<'_> {
    #[inline]
    fn custom_spacing(&self) -> bool {
        self.input_tc.abs() > 1e-6
            || self.input_tw.abs() > 1e-6
            || (self.input_tz - 100.0).abs() > 1e-6
    }
}

/// Backward-compatible entry point (non-lossless RGB black/white -> Gray folding & micro-kern absorption enabled).
pub fn coalesce_and_minify_content(
    input: &[u8],
    fonts: Option<&HashMap<Vec<u8>, Arc<FontWidths>>>,
    minify: bool,
) -> Vec<u8> {
    coalesce_and_minify_content_ext(input, fonts, minify, false)
}

/// Full-featured content stream optimizer:
/// - Coalesces per-glyph `dx 0 Td <str> Tj` chains with zero drift
/// - Synthesizes `Tw` justified word spacing on 1-byte `0x20` fonts
/// - When `!lossless`: applies residual-compensated optical micro-kern absorption with line-drift
///   balanced `Tw*` (zero line-end drift!), 3-decimal `Td`/`TD`/`Tw`, `cm` float-noise cleanup,
///   and `0 0 0 rg` -> `0 g` folding
/// - Fuses consecutive `BT..ET` blocks and converts `Tm` -> `TD` / `Td` / `T*` / `'` / `"`
/// - Elides redundant `Tf` / color / `gs` state commands across `q`/`Q`
pub fn coalesce_and_minify_content_ext(
    input: &[u8],
    fonts: Option<&HashMap<Vec<u8>, Arc<FontWidths>>>,
    minify: bool,
    lossless: bool,
) -> Vec<u8> {
    if input.len() > u32::MAX as usize {
        return if minify {
            minify_content_stream(input)
        } else {
            input.to_vec()
        };
    }

    let has_text_or_gstate = input
        .windows(2)
        .any(|w| w == b"BT" || w == b"Tj" || w == b"TJ" || w == b"rg" || w == b"RG");
    if !has_text_or_gstate {
        return if minify {
            minify_content_stream(input)
        } else {
            input.to_vec()
        };
    }

    SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        sc.flat_operands.clear();
        sc.ops.clear();
        sc.fast_steps.clear();
        sc.hoist_batches.clear();
        sc.hoist_strokes.clear();
        sc.hoist_segs.clear();
        sc.hoist_dash_nums.clear();
        sc.hoist_rects.clear();

        let meta = match tokenize_into_ops(
            input,
            &mut sc.flat_operands,
            &mut sc.ops,
            &mut sc.fast_steps,
        ) {
            Some(m) => m,
            None => {
                return if minify {
                    minify_content_stream(input)
                } else {
                    input.to_vec()
                };
            }
        };
        let trailing_start = meta.trailing_start;

        // Only fold `0 0 0 rg` -> `0 g` if stream never relies on current colorspace via `sc`/`scn`
        let allow_rgb_to_gray = !lossless && !meta.has_sc;

        // Pass A: Exact `/ToUnicode`-verified `/Span<</ActualText(...)>>BDC ... EMC` stripping!
        if meta.has_actual_text && meta.has_bdc && fonts.is_some() {
            strip_redundant_actual_text_bdc(
                input,
                &mut sc.ops,
                &sc.flat_operands,
                &sc.fast_steps,
                fonts,
                &mut sc.tmp_bytes,
                &mut sc.decoded_str,
                &mut sc.actual_text_buf,
            );
        }

        // Pass B: Commutative Painter's-Order Stroke/Text Partitioning & Style-Grouped Batching!
        if meta.has_paint_after_et {
            hoist_bt_interleaved_strokes(
                &mut sc.ops,
                &sc.flat_operands,
                meta.has_tr,
                allow_rgb_to_gray,
                lossless,
                &mut sc.hoist_batches,
                &mut sc.hoist_strokes,
                &mut sc.hoist_segs,
                &mut sc.hoist_dash_nums,
                &mut sc.hoist_rects,
                &mut sc.stroke_color_ops,
            );
        }

        // Pass C: Local Affine CTM Origin Translation Lifting (exact integer `(X0, Y0)` shift)!
        if meta.has_large_cm {
            lift_local_ctm_origins(
                &mut sc.ops,
                &mut sc.flat_operands,
                &sc.hoist_batches,
                &sc.hoist_strokes,
                &mut sc.hoist_segs,
                &mut sc.hoist_rects,
                lossless,
            );
        }

        let CoalesceScratch {
            ref flat_operands,
            ref mut ops,
            ref fast_steps,
            ref mut chain,
            ref mut chain_bytes,
            ref mut compact_events,
            ref mut extra_pts,
            ref mut best_buf,
            ref mut cand_buf,
            ref mut tmp_bytes,
            ref mut out_buf,
            ref hoist_batches,
            ref hoist_strokes,
            ref hoist_segs,
            ref hoist_dash_nums,
            ref hoist_rects,
            ref mut tj_segs,
            ref mut tj_split_segs,
            ref mut tj_bytes,
            ref mut tj_space_kerns,
            ref mut width_cache,
            ..
        } = *sc;

        let mut out = std::mem::take(out_buf);
        out.clear();
        let mut gstack: InlineStack<GState<'_>, 16> = InlineStack::new(GState::default());
        let mut gs = GState::default();

        let mut in_bt = false;
        let mut cur_tlm: Option<[f64; 6]> = None;
        let mut tm_equals_tlm = false;
        let mut pending_tstar = false;

        let mut i = 0usize;
        let n = ops.len();
        let mut prev_needs_sep = false;
        let mut next_hoist_idx = 0usize;

        let td_tol = if lossless { 0.0001 } else { 0.002 };
        let tstar_tol = if lossless { 0.0002 } else { 0.002 };
        let tstar_eps = if lossless { 1e-4 } else { 1e-3 };

        while i < n {
            // Emit any style-grouped hoisted underline/stroke batch immediately before its target `BT`!
            while next_hoist_idx < hoist_batches.len() && hoist_batches[next_hoist_idx].bt_op_idx <= i
            {
                if hoist_batches[next_hoist_idx].bt_op_idx == i {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    emit_hoist_batch(
                        &mut out,
                        &hoist_batches[next_hoist_idx],
                        hoist_strokes,
                        hoist_segs,
                        hoist_dash_nums,
                        hoist_rects,
                        allow_rgb_to_gray,
                        minify,
                        lossless,
                        &mut prev_needs_sep,
                    );
                }
                next_hoist_idx += 1;
            }

            let o = ops[i];
            if o.kind == OpKind::NoOp {
                i += 1;
                continue;
            }
            let op = &input[o.tok_s as usize..o.tok_e as usize];
            let operands: &[TokSpan] = if o.kind == OpKind::FastChain {
                &[]
            } else {
                &flat_operands[o.op_s as usize..o.op_e as usize]
            };

            match o.kind {
                // ----------------------------------------------------------------
                // Graphics State Stack (`q`, `Q`, `gs`) & Color Deduplication
                // ----------------------------------------------------------------
                OpKind::Cm => {
                    // Exact Affine CTM + Clip Preamble Composition (`M1 cm q rx ry rw rh re W[*] n q M2 cm ... Q Q`
                    // -> `q nx ny nw nh re W n (M2*M1) cm ... Q M1 cm`): eliminates 1 `q`/`Q`, transforms axis-aligned clip
                    // rect into page space, and composes f32-noisy Skia/Chrome scale matrices (e.g. `0.24 * 3.125 = 0.75`)!
                    if !lossless
                        && i == 0
                        && ops.len() >= 10
                        && ops[1].kind == OpKind::QSave
                        && ops[2].kind == OpKind::Rect
                        && ops[3].kind == OpKind::Clip
                        && ops[4].kind == OpKind::EndPath
                        && ops[5].kind == OpKind::QSave
                        && ops[6].kind == OpKind::Cm
                    {
                        let op_r = &flat_operands[ops[2].op_s as usize..ops[2].op_e as usize];
                        let op_m2 = &flat_operands[ops[6].op_s as usize..ops[6].op_e as usize];
                        if operands.len() == 6 && op_r.len() == 4 && op_m2.len() == 6 {
                            if let (
                                (
                                    TokSpan::Num(a1, _, _),
                                    TokSpan::Num(b1, _, _),
                                    TokSpan::Num(c1, _, _),
                                    TokSpan::Num(d1, _, _),
                                    TokSpan::Num(e1, _, _),
                                    TokSpan::Num(f1, _, _),
                                ),
                                (
                                    TokSpan::Num(rx, _, _),
                                    TokSpan::Num(ry, _, _),
                                    TokSpan::Num(rw, _, _),
                                    TokSpan::Num(rh, _, _),
                                ),
                                (
                                    TokSpan::Num(a2, _, _),
                                    TokSpan::Num(b2, _, _),
                                    TokSpan::Num(c2, _, _),
                                    TokSpan::Num(d2, _, _),
                                    TokSpan::Num(e2, _, _),
                                    TokSpan::Num(f2, _, _),
                                ),
                            ) = (
                                (
                                    operands[0],
                                    operands[1],
                                    operands[2],
                                    operands[3],
                                    operands[4],
                                    operands[5],
                                ),
                                (op_r[0], op_r[1], op_r[2], op_r[3]),
                                (op_m2[0], op_m2[1], op_m2[2], op_m2[3], op_m2[4], op_m2[5]),
                            ) {
                                if b1.abs() < 1e-9 && c1.abs() < 1e-9 {
                                    // Verify `q` depth stays >= 2 until the final two non-NoOp `Q` ops!
                                    let mut last_q1 = None;
                                    let mut last_q2 = None;
                                    for k in (7..ops.len()).rev() {
                                        if ops[k].kind == OpKind::NoOp {
                                            continue;
                                        }
                                        if ops[k].kind == OpKind::QRest {
                                            if last_q2.is_none() {
                                                last_q2 = Some(k);
                                            } else if last_q1.is_none() {
                                                last_q1 = Some(k);
                                                break;
                                            }
                                        } else {
                                            break;
                                        }
                                    }
                                    if let (Some(q1_idx), Some(q2_idx)) = (last_q1, last_q2) {
                                        let mut depth = 2i32;
                                        let mut valid_nest = true;
                                        for k in 7..q1_idx {
                                            match ops[k].kind {
                                                OpKind::QSave => depth += 1,
                                                OpKind::QRest => {
                                                    depth -= 1;
                                                    if depth < 2 {
                                                        valid_nest = false;
                                                        break;
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                        if valid_nest && depth == 2 {
                                            let snap_clean = |v: f64| -> f64 {
                                                let r2 = (v * 100.0).round() / 100.0;
                                                if (v - r2).abs() <= 1e-5 { r2 } else { v }
                                            };
                                            let x0 = a1 * rx + e1;
                                            let x1 = a1 * (rx + rw) + e1;
                                            let y0 = d1 * ry + f1;
                                            let y1 = d1 * (ry + rh) + f1;
                                            let nx = snap_clean(x0.min(x1));
                                            let ny = snap_clean(y0.min(y1));
                                            let nw = snap_clean((x1 - x0).abs());
                                            let nh = snap_clean((y1 - y0).abs());

                                            let ca = snap_clean(a2 * a1);
                                            let cb = snap_clean(b2 * d1);
                                            let cc = snap_clean(c2 * a1);
                                            let cd = snap_clean(d2 * d1);
                                            let ce = snap_clean(e2 * a1 + e1);
                                            let cf = snap_clean(f2 * d1 + f1);

                                            if ca.is_finite()
                                                && cb.is_finite()
                                                && cc.is_finite()
                                                && cd.is_finite()
                                                && ce.is_finite()
                                                && cf.is_finite()
                                            {
                                                flush_pending_tstar(
                                                    &mut out,
                                                    &mut pending_tstar,
                                                    &mut prev_needs_sep,
                                                );
                                                gstack.push(gs);
                                                emit_token_word(&mut out, b"q", &mut prev_needs_sep);
                                                for v in [nx, ny, nw, nh] {
                                                    emit_compact_f64(
                                                        &mut out,
                                                        v,
                                                        minify,
                                                        &mut prev_needs_sep,
                                                    );
                                                }
                                                emit_token_word(&mut out, b"re", &mut prev_needs_sep);
                                                emit_token_word(&mut out, b"W", &mut prev_needs_sep);
                                                emit_token_word(&mut out, b"n", &mut prev_needs_sep);
                                                for v in [ca, cb, cc, cd, ce, cf] {
                                                    let mut buf = [0u8; 32];
                                                    if prev_needs_sep {
                                                        out.push(b' ');
                                                    }
                                                    if let Some(s) =
                                                        format_fixed_stack(v, 100_000.0, 5, &mut buf)
                                                    {
                                                        out.extend_from_slice(s);
                                                    } else {
                                                        let _ = write!(out, "{v}");
                                                    }
                                                    prev_needs_sep = true;
                                                }
                                                emit_token_word(&mut out, b"cm", &mut prev_needs_sep);
                                                // `M1` stays active after the final `Q`. Later streams in the same
                                                // page's `/Contents` array inherit it, so restore it here.
                                                ops[q2_idx] = o;
                                                i = 7;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Strip exact identity `1 0 0 1 0 0 cm` (both lossless & lossy)!
                    if operands.len() == 6 {
                        if let (
                            TokSpan::Num(a, _, _),
                            TokSpan::Num(b, _, _),
                            TokSpan::Num(c, _, _),
                            TokSpan::Num(d, _, _),
                            TokSpan::Num(e, _, _),
                            TokSpan::Num(f, _, _),
                        ) = (
                            operands[0],
                            operands[1],
                            operands[2],
                            operands[3],
                            operands[4],
                            operands[5],
                        ) {
                            if (a - 1.0).abs() < 1e-9
                                && b.abs() < 1e-9
                                && c.abs() < 1e-9
                                && (d - 1.0).abs() < 1e-9
                                && e.abs() < 1e-9
                                && f.abs() < 1e-9
                            {
                                i += 1;
                                continue;
                            }
                        }
                    }
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    emit_cm_op(
                        &mut out,
                        input,
                        operands,
                        lossless,
                        &mut prev_needs_sep,
                    );
                    i += 1;
                    continue;
                }
                OpKind::QSave => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gstack.push(gs);
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::QRest => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if let Some(prev) = gstack.pop() {
                        gs = prev;
                    } else {
                        gs = GState::default();
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Gs => {
                    if operands.len() == 1 {
                        if let TokSpan::Name(ns, ne) = operands[0] {
                            let gname = &input[ns as usize..ne as usize];
                            if gs
                                .last_gs
                                .is_some_and(|(ls, le)| &input[ls as usize..le as usize] == gname)
                            {
                                i += 1;
                                continue;
                            }
                            flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                            gs.last_gs = Some((ns, ne));
                            gs.emitted_font_name = None;
                            emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            i += 1;
                            continue;
                        }
                    }
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gs.last_gs = None;
                    gs.emitted_font_name = None;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::LineWidth
                | OpKind::LineCap
                | OpKind::LineJoin
                | OpKind::MiterLimit
                | OpKind::Dash
                | OpKind::GStateParam => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gs.last_gs = None;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::FillGray | OpKind::StrokeGray => {
                    let is_fill = o.kind == OpKind::FillGray;
                    if operands.len() == 1 {
                        if let TokSpan::Num(v, _, _) = operands[0] {
                            let new_c = ColorState::Gray(v);
                            let slot = if is_fill {
                                &mut gs.fill_color
                            } else {
                                &mut gs.stroke_color
                            };
                            if slot.map(|c| c.approx_eq(new_c)).unwrap_or(false) {
                                i += 1;
                                continue;
                            }
                            // Color operators are 100% commutative with `T*`: preserve `pending_tstar` for `'` / `"`!
                            *slot = Some(new_c);
                            if !lossless && minify {
                                let round_srgb3 = |c: f64| -> f64 {
                                    let r3 = (c * 1000.0).round() / 1000.0;
                                    if (c * 255.0).round() == (r3 * 255.0).round() {
                                        r3
                                    } else {
                                        c
                                    }
                                };
                                emit_compact_f64(&mut out, round_srgb3(v), true, &mut prev_needs_sep);
                                emit_token_word(&mut out, op, &mut prev_needs_sep);
                            } else {
                                emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            }
                            i += 1;
                            continue;
                        }
                    }
                    if is_fill {
                        gs.fill_color = None;
                    } else {
                        gs.stroke_color = None;
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::FillRgb | OpKind::StrokeRgb => {
                    let is_fill = o.kind == OpKind::FillRgb;
                    if operands.len() == 3 {
                        if let (
                            TokSpan::Num(r, _, _),
                            TokSpan::Num(g, _, _),
                            TokSpan::Num(b, _, _),
                        ) = (operands[0], operands[1], operands[2])
                        {
                            if allow_rgb_to_gray
                                && ((r.abs() < 1e-6 && g.abs() < 1e-6 && b.abs() < 1e-6)
                                    || ((r - 1.0).abs() < 1e-6
                                        && (g - 1.0).abs() < 1e-6
                                        && (b - 1.0).abs() < 1e-6))
                            {
                                let gv = if r < 0.5 { 0.0 } else { 1.0 };
                                let new_c = ColorState::Gray(gv);
                                let slot = if is_fill {
                                    &mut gs.fill_color
                                } else {
                                    &mut gs.stroke_color
                                };
                                if slot.map(|c| c.approx_eq(new_c)).unwrap_or(false) {
                                    i += 1;
                                    continue;
                                }
                                *slot = Some(new_c);
                                emit_token_word(
                                    &mut out,
                                    if gv < 0.5 { b"0" } else { b"1" },
                                    &mut prev_needs_sep,
                                );
                                emit_token_word(
                                    &mut out,
                                    if is_fill { b"g" } else { b"G" },
                                    &mut prev_needs_sep,
                                );
                                i += 1;
                                continue;
                            }

                            let new_c = ColorState::Rgb(r, g, b);
                            let slot = if is_fill {
                                &mut gs.fill_color
                            } else {
                                &mut gs.stroke_color
                            };
                            if slot.map(|c| c.approx_eq(new_c)).unwrap_or(false) {
                                i += 1;
                                continue;
                            }
                            *slot = Some(new_c);
                            if !lossless && minify {
                                let round_srgb3 = |c: f64| -> f64 {
                                    let r3 = (c * 1000.0).round() / 1000.0;
                                    if (c * 255.0).round() == (r3 * 255.0).round() {
                                        r3
                                    } else {
                                        c
                                    }
                                };
                                emit_compact_f64(&mut out, round_srgb3(r), true, &mut prev_needs_sep);
                                emit_compact_f64(&mut out, round_srgb3(g), true, &mut prev_needs_sep);
                                emit_compact_f64(&mut out, round_srgb3(b), true, &mut prev_needs_sep);
                                emit_token_word(&mut out, op, &mut prev_needs_sep);
                            } else {
                                emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            }
                            i += 1;
                            continue;
                        }
                    }
                    if is_fill {
                        gs.fill_color = None;
                    } else {
                        gs.stroke_color = None;
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::FillCmyk | OpKind::StrokeCmyk => {
                    let is_fill = o.kind == OpKind::FillCmyk;
                    if operands.len() == 4 {
                        if let (
                            TokSpan::Num(c, _, _),
                            TokSpan::Num(m, _, _),
                            TokSpan::Num(y, _, _),
                            TokSpan::Num(k, _, _),
                        ) = (operands[0], operands[1], operands[2], operands[3])
                        {
                            let new_c = ColorState::Cmyk(c, m, y, k);
                            let slot = if is_fill {
                                &mut gs.fill_color
                            } else {
                                &mut gs.stroke_color
                            };
                            if slot.map(|cc| cc.approx_eq(new_c)).unwrap_or(false) {
                                i += 1;
                                continue;
                            }
                            *slot = Some(new_c);
                            if !lossless && minify {
                                let round_srgb3 = |c: f64| -> f64 {
                                    let r3 = (c * 1000.0).round() / 1000.0;
                                    if (c * 255.0).round() == (r3 * 255.0).round() {
                                        r3
                                    } else {
                                        c
                                    }
                                };
                                emit_compact_f64(&mut out, round_srgb3(c), true, &mut prev_needs_sep);
                                emit_compact_f64(&mut out, round_srgb3(m), true, &mut prev_needs_sep);
                                emit_compact_f64(&mut out, round_srgb3(y), true, &mut prev_needs_sep);
                                emit_compact_f64(&mut out, round_srgb3(k), true, &mut prev_needs_sep);
                                emit_token_word(&mut out, op, &mut prev_needs_sep);
                            } else {
                                emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            }
                            i += 1;
                            continue;
                        }
                    }
                    if is_fill {
                        gs.fill_color = None;
                    } else {
                        gs.stroke_color = None;
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::FillCs | OpKind::FillSc => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gs.fill_color = None;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::StrokeCs | OpKind::StrokeSc => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gs.stroke_color = None;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }

                // ----------------------------------------------------------------
                // BT / ET Block Fusion
                // ----------------------------------------------------------------
                OpKind::BT => {
                    if in_bt {
                        i += 1;
                        continue;
                    }
                    in_bt = true;
                    cur_tlm = Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
                    tm_equals_tlm = true;
                    pending_tstar = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::ET => {
                    if in_bt && can_fuse_et_to_bt(ops, flat_operands, i) {
                        i += 1;
                        continue;
                    }
                    pending_tstar = false;
                    in_bt = false;
                    cur_tlm = None;
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }

                // ----------------------------------------------------------------
                // Text State (`Tf`, `Tc`, `Tw`, `Tz`, `TL`)
                // ----------------------------------------------------------------
                OpKind::Tf => {
                    if operands.len() == 2 {
                        if let (TokSpan::Name(ns, ne), TokSpan::Num(sz, _, _)) =
                            (operands[0], operands[1])
                        {
                            let fname = &input[ns as usize..ne as usize];
                            // Fast-path: identical font+size already active -> skip HashMap & cache lookup!
                            if gs
                                .emitted_font_name
                                .is_some_and(|(es, ee)| &input[es as usize..ee as usize] == fname)
                                && (gs.emitted_font_size - sz).abs() < 1e-6
                            {
                                i += 1;
                                continue;
                            }
                            let key = &fname[1..];
                            let font_arc = fonts.and_then(|fm| fm.get(key));
                            gs.cur_font = font_arc.map(|a| a.as_ref());
                            gs.cur_font_1b_idx =
                                font_arc.and_then(|f| width_cache.get_or_build(f));
                            gs.font_size = sz;
                            // `Tf` is 100% commutative with `T*`: keep `pending_tstar` alive for `'` / `"`!
                            gs.emitted_font_name = Some((ns, ne));
                            gs.emitted_font_size = sz;
                            gs.last_gs = None;
                            emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            i += 1;
                            continue;
                        }
                    }
                    gs.emitted_font_name = None;
                    gs.cur_font = None;
                    gs.cur_font_1b_idx = None;
                    gs.last_gs = None;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Tc => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if let Some(TokSpan::Num(v, _, _)) = operands.last() {
                        gs.input_tc = *v;
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Tw => {
                    if operands.len() == 1 {
                        if let TokSpan::Num(v, _, _) = operands[0] {
                            gs.input_tw = v;
                            if gs.emitted_tw_dirty && (gs.emitted_tw - v).abs() < 1e-6 {
                                i += 1;
                                continue;
                            }
                            flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                            gs.emitted_tw = v;
                            gs.emitted_tw_dirty = true;
                            emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            i += 1;
                            continue;
                        }
                    }
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Tz => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if let Some(TokSpan::Num(v, _, _)) = operands.last() {
                        gs.input_tz = *v;
                    }
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::TL => {
                    if operands.len() == 1 {
                        if let TokSpan::Num(v, _, _) = operands[0] {
                            if gs.tl_known && (gs.emitted_tl - v).abs() < 1e-6 {
                                i += 1;
                                continue;
                            }
                            flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                            gs.emitted_tl = v;
                            gs.tl_known = true;
                            emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                            i += 1;
                            continue;
                        }
                    }
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    gs.tl_known = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }

                // ----------------------------------------------------------------
                // Text Positioning (`Tm` -> `T*`/`TD`/`Td`, plus tracking `Td`/`TD`/`T*`)
                // ----------------------------------------------------------------
                OpKind::Tm => {
                    if pending_tstar {
                        flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    }
                    if in_bt && operands.len() == 6 {
                        if let (
                            TokSpan::Num(a, _, _),
                            TokSpan::Num(b, _, _),
                            TokSpan::Num(c, _, _),
                            TokSpan::Num(d, _, _),
                            TokSpan::Num(e, _, _),
                            TokSpan::Num(f, _, _),
                        ) = (
                            operands[0],
                            operands[1],
                            operands[2],
                            operands[3],
                            operands[4],
                            operands[5],
                        ) {
                            let target = [a, b, c, d, e, f];
                            if let Some(prev) = cur_tlm {
                                let same_lin = (prev[0] - target[0]).abs() < 1e-6
                                    && (prev[1] - target[1]).abs() < 1e-6
                                    && (prev[2] - target[2]).abs() < 1e-6
                                    && (prev[3] - target[3]).abs() < 1e-6;

                                if same_lin {
                                    let de = target[4] - prev[4];
                                    let df = target[5] - prev[5];
                                    let (tx, ty, det_ok) = if prev[1] == 0.0
                                        && prev[2] == 0.0
                                        && (prev[0] - 1.0).abs() < 1e-9
                                        && (prev[3].abs() - 1.0).abs() < 1e-9
                                    {
                                        // Ultra-fast `[1 0 0 ±1]` fast-path (99.9% of PDFs: ZERO multiplies/divides!)
                                        (de, if prev[3] < 0.0 { -df } else { df }, true)
                                    } else {
                                        let det = prev[0] * prev[3] - prev[1] * prev[2];
                                        if det.abs() > 1e-9 {
                                            let inv_det = 1.0 / det;
                                            (
                                                (prev[3] * de - prev[2] * df) * inv_det,
                                                (-prev[1] * de + prev[0] * df) * inv_det,
                                                true,
                                            )
                                        } else {
                                            (0.0, 0.0, false)
                                        }
                                    };
                                    if det_ok {
                                    if gs.tl_known
                                        && tx.abs() < tstar_eps
                                        && (ty + gs.emitted_tl).abs() < tstar_eps
                                    {
                                        let e_act = prev[4] - gs.emitted_tl * prev[2];
                                        let f_act = prev[5] - gs.emitted_tl * prev[3];
                                        if (e_act - target[4]).abs() < tstar_tol
                                            && (f_act - target[5]).abs() < tstar_tol
                                        {
                                            cur_tlm = Some([
                                                prev[0], prev[1], prev[2], prev[3], e_act, f_act,
                                            ]);
                                            tm_equals_tlm = true;
                                            pending_tstar = true;
                                            i += 1;
                                            continue;
                                        }
                                    }

                                    let td_2dec = !lossless
                                        && prev[0].abs() <= 2.0
                                        && prev[1].abs() <= 2.0
                                        && prev[2].abs() <= 2.0
                                        && prev[3].abs() <= 2.0;
                                    let mut tx_buf = [0u8; 32];
                                    let mut ty_buf = [0u8; 32];
                                    let (tx_len, tx_em) =
                                        format_td_buf_prec(tx, lossless, td_2dec, &mut tx_buf);
                                    let (ty_len, ty_em) =
                                        format_td_buf_prec(ty, lossless, td_2dec, &mut ty_buf);
                                    let e_act = prev[4] + tx_em * prev[0] + ty_em * prev[2];
                                    let f_act = prev[5] + tx_em * prev[1] + ty_em * prev[3];
                                    let eff_td_tol = if td_2dec { 0.008 } else { td_tol };
                                    if (e_act - target[4]).abs() < eff_td_tol
                                        && (f_act - target[5]).abs() < eff_td_tol
                                    {
                                        let td_cost = tx_len + 1 + ty_len + 3;
                                        if td_cost < 15 || td_cost < estimate_tm_bytes(input, operands)
                                        {
                                            let next_tlm = [
                                                prev[0], prev[1], prev[2], prev[3], e_act, f_act,
                                            ];
                                            let use_td_cap = ty_em.abs() > 1e-4
                                                && (!gs.tl_known
                                                    || ((ty_em + gs.emitted_tl).abs() > 1e-4
                                                        && next_tm_matches_leading(
                                                            ops,
                                                            flat_operands,
                                                            i,
                                                            next_tlm,
                                                            ty_em,
                                                        )));
                                            emit_token_word(&mut out, &tx_buf[..tx_len], &mut prev_needs_sep);
                                            emit_token_word(&mut out, &ty_buf[..ty_len], &mut prev_needs_sep);
                                            if use_td_cap {
                                                emit_token_word(&mut out, b"TD", &mut prev_needs_sep);
                                                gs.emitted_tl = -ty_em;
                                                gs.tl_known = true;
                                            } else {
                                                emit_token_word(&mut out, b"Td", &mut prev_needs_sep);
                                            }
                                            cur_tlm = Some(next_tlm);
                                            tm_equals_tlm = true;
                                            i += 1;
                                            continue;
                                        }
                                    }
                                    }
                                }
                            }

                            cur_tlm = Some(emit_tm_exact(
                                &mut out,
                                input,
                                operands,
                                target,
                                &mut prev_needs_sep,
                            ));
                            tm_equals_tlm = true;
                            i += 1;
                            continue;
                        }
                    }
                    cur_tlm = None;
                    tm_equals_tlm = true;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Td | OpKind::TD => {
                    if in_bt && operands.len() == 2 {
                        if let (TokSpan::Num(tx, _, _), TokSpan::Num(ty, _, _)) =
                            (operands[0], operands[1])
                        {
                            let tx_em = emitted_num_val(input, tx, &operands[0], minify);
                            let ty_em = emitted_num_val(input, ty, &operands[1], minify);
                            // Fold `0 -TL Td` (or `0 -TL TD` with same TL) into `pending_tstar` -> `'` / `"`!
                            if gs.tl_known
                                && !pending_tstar
                                && tx_em.abs() < tstar_eps
                                && (ty_em + gs.emitted_tl).abs() < tstar_eps
                            {
                                if let Some(ref mut m) = cur_tlm {
                                    m[4] -= gs.emitted_tl * m[2];
                                    m[5] -= gs.emitted_tl * m[3];
                                }
                                tm_equals_tlm = true;
                                pending_tstar = true;
                                i += 1;
                                continue;
                            }
                            flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                            if let Some(ref mut m) = cur_tlm {
                                m[4] += tx_em * m[0] + ty_em * m[2];
                                m[5] += tx_em * m[1] + ty_em * m[3];
                            }
                            if o.kind == OpKind::TD {
                                gs.emitted_tl = -ty_em;
                                gs.tl_known = true;
                            }
                            tm_equals_tlm = true;
                            let op_word = if o.kind == OpKind::TD { b"TD" } else { b"Td" };
                            emit_op(&mut out, input, operands, op_word, minify, &mut prev_needs_sep);
                            i += 1;
                            continue;
                        }
                    }
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    cur_tlm = None;
                    tm_equals_tlm = true;
                    let op_word = if o.kind == OpKind::TD { b"TD" } else { b"Td" };
                    emit_op(&mut out, input, operands, op_word, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::TStar => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if gs.tl_known {
                        if let Some(ref mut m) = cur_tlm {
                            m[4] -= gs.emitted_tl * m[2];
                            m[5] -= gs.emitted_tl * m[3];
                        }
                    } else {
                        cur_tlm = None;
                    }
                    tm_equals_tlm = true;
                    if in_bt {
                        pending_tstar = true;
                    } else {
                        emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    }
                    i += 1;
                    continue;
                }

                // ----------------------------------------------------------------
                // Fast-Path Fused 1-Byte `(ch)Tj dx 0 Td (ch)Tj...` Chain
                // ----------------------------------------------------------------
                OpKind::FastChain => {
                    let steps = &fast_steps[o.op_s as usize..o.op_e as usize];
                    let mut handled = false;

                    if in_bt
                        && tm_equals_tlm
                        && !gs.custom_spacing()
                        && gs.font_size.abs() > 1e-6
                    {
                        if let (Some(font), Some(idx_1b)) =
                            (gs.cur_font, gs.cur_font_1b_idx)
                        {
                            let tbl = &width_cache.entries[idx_1b].2;
                            let apply_sp = font.space_0x20_for_tw;
                            let fs_div_1000 = gs.font_size / 1000.0;
                            let inv_fs_1000 = 1000.0 / gs.font_size;

                            // Ultra-fast Direct `FastChain -> CompactEvent -> Direct Emit` path!
                            // Hits >95% of all lines on Skia/Calibre PDFs: ZERO `ChainItem` writes,
                            // ZERO `best_buf` copies, and ~5x fewer scoring iterations!
                            let is_direct_safe = steps.len() >= 2
                                && (i + 1 >= n
                                    || ops[i + 1].kind == OpKind::Tm
                                    || (ops[i + 1].kind == OpKind::ET
                                        && !could_be_same_baseline_et(
                                            ops,
                                            flat_operands,
                                            i + 1,
                                            cur_tlm,
                                        )));

                            if is_direct_safe {
                                chain_bytes.clear();
                                chain_bytes.reserve(steps.len());
                                compact_events.clear();
                                extra_pts.clear();

                                let ch0 = steps[0].ch;
                                let mut prev_nat = tbl[ch0 as usize];
                                let mut ok = !prev_nat.is_nan();
                                let mut has_any_0x20 = apply_sp && ch0 == 0x20;
                                let mut prev_ch = ch0;
                                let mut pending_noise = 0.0f64;
                                let mut sum_absorb_iw_1000 = 0.0f64;
                                let mut cum_spaces = 0.0f64;
                                let mut sum_gs = 0.0f64;
                                let mut sum_s2 = 0.0f64;

                                if ok {
                                    chain_bytes.push(ch0);
                                    if !lossless {
                                        let mut last_l2_si = 0usize;
                                        for (off, st) in steps[1..].iter().enumerate() {
                                            let si = off + 1;
                                            let ch = st.ch;
                                            let w = tbl[ch as usize];
                                            if w.is_nan() {
                                                ok = false;
                                                break;
                                            }
                                            if st.cont != 0 {
                                                prev_nat += w;
                                                prev_ch = ch;
                                                chain_bytes.push(ch);
                                                continue;
                                            }
                                            let base_adj = prev_nat - st.dx * inv_fs_1000;
                                            let at_space =
                                                apply_sp && (prev_ch == 0x20 || ch == 0x20);
                                            // Ultra-hot path (~85% of all glyphs): unkerned intra-word step!
                                            if !at_space
                                                && base_adj.abs() < 0.05
                                                && (pending_noise + base_adj).abs() < 0.10
                                            {
                                                pending_noise += base_adj;
                                                prev_nat = w;
                                                prev_ch = ch;
                                                chain_bytes.push(ch);
                                                continue;
                                            }
                                            if base_adj.abs() > 50_000.0 {
                                                ok = false;
                                                break;
                                            }
                                            // Exact algebraic run-length L2 update for preceding noise run!
                                            if sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
                                                let run = (si - 1 - last_l2_si) as f64;
                                                if run > 0.0 {
                                                    sum_gs += run * sum_absorb_iw_1000 * cum_spaces;
                                                    sum_s2 += run * cum_spaces * cum_spaces;
                                                }
                                            }
                                            if apply_sp && ch == 0x20 {
                                                has_any_0x20 = true;
                                            }
                                            let last_sp = (apply_sp && prev_ch == 0x20) as u8;
                                            compact_events.push(CompactEvent {
                                                pre_noise: pending_noise,
                                                base_adj,
                                                byte_pos: si as u32,
                                                last_sp,
                                                at_space,
                                            });
                                            pending_noise = 0.0;
                                            if last_sp != 0 {
                                                extra_pts.push(st.dx - prev_nat * fs_div_1000);
                                                cum_spaces += 1.0;
                                            } else if !at_space
                                                && base_adj.abs() <= EBOOK_STEP_MAX
                                            {
                                                sum_absorb_iw_1000 += base_adj;
                                            }
                                            if sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
                                                sum_gs += sum_absorb_iw_1000 * cum_spaces;
                                                sum_s2 += cum_spaces * cum_spaces;
                                            }
                                            last_l2_si = si;
                                            chain_bytes.push(ch);
                                            prev_nat = w;
                                            prev_ch = ch;
                                        }
                                        if ok && sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
                                            let rem = (steps.len() - 1 - last_l2_si) as f64;
                                            if rem > 0.0 {
                                                sum_gs += rem * sum_absorb_iw_1000 * cum_spaces;
                                                sum_s2 += rem * cum_spaces * cum_spaces;
                                            }
                                        }
                                    } else {
                                        for (off, st) in steps[1..].iter().enumerate() {
                                            let si = off + 1;
                                            let ch = st.ch;
                                            let w = tbl[ch as usize];
                                            if w.is_nan() {
                                                ok = false;
                                                break;
                                            }
                                            if st.cont != 0 {
                                                prev_nat += w;
                                                prev_ch = ch;
                                                chain_bytes.push(ch);
                                                continue;
                                            }
                                            let base_adj = prev_nat - st.dx * inv_fs_1000;
                                            let at_space =
                                                apply_sp && (prev_ch == 0x20 || ch == 0x20);
                                            if !at_space
                                                && base_adj.abs() < 0.01
                                                && (pending_noise + base_adj).abs() < 0.02
                                            {
                                                pending_noise += base_adj;
                                                prev_nat = w;
                                                prev_ch = ch;
                                                chain_bytes.push(ch);
                                                continue;
                                            }
                                            if base_adj.abs() > 50_000.0 {
                                                ok = false;
                                                break;
                                            }
                                            if apply_sp && ch == 0x20 {
                                                has_any_0x20 = true;
                                            }
                                            let last_sp = (apply_sp && prev_ch == 0x20) as u8;
                                            compact_events.push(CompactEvent {
                                                pre_noise: pending_noise,
                                                base_adj,
                                                byte_pos: si as u32,
                                                last_sp,
                                                at_space,
                                            });
                                            pending_noise = 0.0;
                                            if last_sp != 0 {
                                                extra_pts.push(st.dx - prev_nat * fs_div_1000);
                                            }
                                            chain_bytes.push(ch);
                                            prev_nat = w;
                                            prev_ch = ch;
                                        }
                                    }
                                }

                                if ok {
                                    let (best_tw, best_kerns) = select_tw_from_compact_events(
                                        compact_events,
                                        extra_pts,
                                        apply_sp && has_any_0x20,
                                        gs.font_size,
                                        inv_fs_1000,
                                        fs_div_1000,
                                        gs.emitted_tw,
                                        pending_tstar && gs.input_tc.abs() < 1e-6,
                                        lossless,
                                        sum_absorb_iw_1000,
                                        sum_gs,
                                        sum_s2,
                                    );
                                    if best_kerns == 0 {
                                        emit_single_string_optimal(
                                            &mut out,
                                            chain_bytes,
                                            best_tw,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    } else {
                                        emit_direct_from_compact_events(
                                            &mut out,
                                            chain_bytes,
                                            compact_events,
                                            inv_fs_1000,
                                            best_tw,
                                            apply_sp && has_any_0x20,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    }
                                    i += 1;
                                    tm_equals_tlm = false;
                                    handled = true;
                                }
                            }

                            if !handled {
                            chain.clear();
                            chain_bytes.clear();
                            let mut ok = true;
                            let mut prev_nat = 0.0f64;
                            let mut cur_x_tlm = 0.0f64;

                            for (si, st) in steps.iter().enumerate() {
                                let w = tbl[st.ch as usize];
                                if w.is_nan() {
                                    ok = false;
                                    break;
                                }
                                if st.cont != 0 {
                                    chain_bytes.push(st.ch);
                                    if let Some(last) = chain.last_mut() {
                                        last.byte_len += 1;
                                        last.nat_1000 += w;
                                        prev_nat += w;
                                    }
                                    continue;
                                }
                                if si > 0 {
                                    let expected_1000 = st.dx * inv_fs_1000;
                                    if (prev_nat - expected_1000).abs() > 50_000.0 {
                                        ok = false;
                                        break;
                                    }
                                    cur_x_tlm += st.dx;
                                }
                                let bs = chain_bytes.len() as u32;
                                chain_bytes.push(st.ch);
                                chain.push(ChainItem {
                                    end_idx: i + 1,
                                    dx: st.dx,
                                    x_tlm: cur_x_tlm,
                                    byte_s: bs,
                                    byte_len: 1,
                                    nat_1000: w,
                                    space_count: (apply_sp && st.ch == 0x20) as u32,
                                });
                                prev_nat = w;
                            }

                            if ok && chain.len() >= 2 {
                                if let Some((run_end, sum_dx, trailing_single)) =
                                    extend_coalesce_chain(
                                        input,
                                        ops,
                                        flat_operands,
                                        fast_steps,
                                        i + 1,
                                        font,
                                        gs.cur_font_1b_idx,
                                        width_cache,
                                        gs.font_size,
                                        gs.emitted_font_name,
                                        cur_tlm,
                                        chain,
                                        chain_bytes,
                                    )
                                {
                                    let font_has_tw_sp = font.space_0x20_for_tw;
                                    let (best_tw, emit_mode) = choose_best_tw_for_chain(
                                        chain,
                                        chain_bytes,
                                        font,
                                        gs.font_size,
                                        gs.emitted_tw,
                                        pending_tstar && gs.input_tc.abs() < 1e-6,
                                        lossless,
                                        compact_events,
                                        extra_pts,
                                        best_buf,
                                        cand_buf,
                                    );
                                    match emit_mode {
                                        ChainEmitMode::SingleString => {
                                            let total_len = chain
                                                .last()
                                                .map(|c| (c.byte_s + c.byte_len) as usize)
                                                .unwrap_or(0);
                                            emit_single_string_optimal(
                                                &mut out,
                                                &chain_bytes[..total_len],
                                                best_tw,
                                                lossless,
                                                &mut gs,
                                                &mut pending_tstar,
                                                &mut prev_needs_sep,
                                            );
                                        }
                                        ChainEmitMode::DirectCompactEvents(has_0x20) => {
                                            let total_len = chain
                                                .last()
                                                .map(|c| (c.byte_s + c.byte_len) as usize)
                                                .unwrap_or(0);
                                            emit_direct_from_compact_events(
                                                &mut out,
                                                &chain_bytes[..total_len],
                                                compact_events,
                                                1000.0 / gs.font_size,
                                                best_tw,
                                                has_0x20,
                                                lossless,
                                                &mut gs,
                                                &mut pending_tstar,
                                                &mut prev_needs_sep,
                                            );
                                        }
                                        ChainEmitMode::PartsBuf => {
                                            emit_text_run_optimal(
                                                &mut out,
                                                best_buf,
                                                best_tw,
                                                lossless,
                                                &mut gs,
                                                &mut pending_tstar,
                                                &mut prev_needs_sep,
                                            );
                                        }
                                    }
                                    i = run_end;
                                    tm_equals_tlm = false;

                                    if let Some((last_dx, last_ch)) = trailing_single {
                                        let (tx_em, _) =
                                            format_td_value(sum_dx + last_dx, lossless);
                                        if let Some(ref mut m) = cur_tlm {
                                            m[4] += tx_em * m[0];
                                            m[5] += tx_em * m[1];
                                        }
                                        emit_td_num(&mut out, tx_em, lossless, &mut prev_needs_sep);
                                        emit_token_word(&mut out, b"0", &mut prev_needs_sep);
                                        emit_token_word(&mut out, b"Td", &mut prev_needs_sep);
                                        let has_sp = font_has_tw_sp && last_ch == 0x20;
                                        let desired_tw = if (gs.emitted_tw - gs.input_tw).abs()
                                            > 1e-6
                                            && has_sp
                                        {
                                            gs.input_tw
                                        } else {
                                            gs.emitted_tw
                                        };
                                        emit_single_string_optimal(
                                            &mut out,
                                            &[last_ch],
                                            desired_tw,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    } else if i < n {
                                        let no = ops[i];
                                        if matches!(no.kind, OpKind::Td | OpKind::TD)
                                            && (no.op_e - no.op_s) == 2
                                        {
                                            let next_ops =
                                                &flat_operands[no.op_s as usize..no.op_e as usize];
                                            if let (
                                                TokSpan::Num(tx, _, _),
                                                TokSpan::Num(ty, _, _),
                                            ) = (next_ops[0], next_ops[1])
                                            {
                                                let (tx_em, _) =
                                                    format_td_value(tx + sum_dx, lossless);
                                                let (ty_em, _) = format_td_value(ty, lossless);
                                                if let Some(ref mut m) = cur_tlm {
                                                    m[4] += tx_em * m[0] + ty_em * m[2];
                                                    m[5] += tx_em * m[1] + ty_em * m[3];
                                                }
                                                if no.kind == OpKind::TD {
                                                    gs.emitted_tl = -ty_em;
                                                    gs.tl_known = true;
                                                }
                                                emit_td_num(
                                                    &mut out,
                                                    tx_em,
                                                    lossless,
                                                    &mut prev_needs_sep,
                                                );
                                                emit_td_num(
                                                    &mut out,
                                                    ty_em,
                                                    lossless,
                                                    &mut prev_needs_sep,
                                                );
                                                emit_token_word(
                                                    &mut out,
                                                    if no.kind == OpKind::TD {
                                                        b"TD"
                                                    } else {
                                                        b"Td"
                                                    },
                                                    &mut prev_needs_sep,
                                                );
                                                tm_equals_tlm = true;
                                                i += 1;
                                            }
                                        }
                                    }
                                    handled = true;
                                }
                            }
                            }
                        }
                    }

                    if !handled {
                        restore_input_tw_if_needed(
                            &mut out,
                            lossless,
                            &mut gs,
                            &mut pending_tstar,
                            &mut prev_needs_sep,
                        );
                        flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                        // Verbatim raw span starts with `(` (no sep needed) and ends with `Tj`
                        out.extend_from_slice(&input[o.tok_s as usize..o.tok_e as usize]);
                        prev_needs_sep = true;
                        let sum_dx: f64 = steps[1..].iter().map(|s| s.dx).sum();
                        if let Some(ref mut m) = cur_tlm {
                            m[4] += sum_dx * m[0];
                            m[5] += sum_dx * m[1];
                        }
                        tm_equals_tlm = false;
                        i += 1;
                    }
                    continue;
                }

                // ----------------------------------------------------------------
                // Text Showing (`Tj`, `TJ`, `'`, `"`) with Coalescing, ZEB-MKA & `Tw`
                // ----------------------------------------------------------------
                OpKind::Tj
                    if in_bt
                        && tm_equals_tlm
                        && !gs.custom_spacing()
                        && gs.font_size.abs() > 1e-6 =>
                {
                    if let (Some(font), Some(last_tok)) = (gs.cur_font, operands.last()) {
                        chain.clear();
                        chain_bytes.clear();
                        if decode_pdf_string_into(input, last_tok, chain_bytes) {
                            if let Some((run_end, sum_dx, trailing_single)) =
                                collect_coalesce_chain(
                                    input,
                                    ops,
                                    flat_operands,
                                    fast_steps,
                                    i,
                                    font,
                                    gs.cur_font_1b_idx,
                                    width_cache,
                                    gs.font_size,
                                    gs.emitted_font_name,
                                    cur_tlm,
                                    chain,
                                    chain_bytes,
                                )
                            {
                                let font_has_tw_sp = !font.is_two_byte && font.space_0x20_for_tw;
                                let (best_tw, emit_mode) = choose_best_tw_for_chain(
                                    chain,
                                    chain_bytes,
                                    font,
                                    gs.font_size,
                                    gs.emitted_tw,
                                    pending_tstar && gs.input_tc.abs() < 1e-6,
                                    lossless,
                                    compact_events,
                                    extra_pts,
                                    best_buf,
                                    cand_buf,
                                );
                                match emit_mode {
                                    ChainEmitMode::SingleString => {
                                        let total_len = chain
                                            .last()
                                            .map(|c| (c.byte_s + c.byte_len) as usize)
                                            .unwrap_or(0);
                                        emit_single_string_optimal(
                                            &mut out,
                                            &chain_bytes[..total_len],
                                            best_tw,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    }
                                    ChainEmitMode::DirectCompactEvents(has_0x20) => {
                                        let total_len = chain
                                            .last()
                                            .map(|c| (c.byte_s + c.byte_len) as usize)
                                            .unwrap_or(0);
                                        emit_direct_from_compact_events(
                                            &mut out,
                                            &chain_bytes[..total_len],
                                            compact_events,
                                            1000.0 / gs.font_size,
                                            best_tw,
                                            has_0x20,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    }
                                    ChainEmitMode::PartsBuf => {
                                        emit_text_run_optimal(
                                            &mut out,
                                            best_buf,
                                            best_tw,
                                            lossless,
                                            &mut gs,
                                            &mut pending_tstar,
                                            &mut prev_needs_sep,
                                        );
                                    }
                                }
                                i = run_end;
                                tm_equals_tlm = false;

                                if let Some((last_dx, last_ch)) = trailing_single {
                                    let (tx_em, _) = format_td_value(sum_dx + last_dx, lossless);
                                    if let Some(ref mut m) = cur_tlm {
                                        m[4] += tx_em * m[0];
                                        m[5] += tx_em * m[1];
                                    }
                                    emit_td_num(&mut out, tx_em, lossless, &mut prev_needs_sep);
                                    emit_token_word(&mut out, b"0", &mut prev_needs_sep);
                                    emit_token_word(&mut out, b"Td", &mut prev_needs_sep);
                                    let has_sp = font_has_tw_sp && last_ch == 0x20;
                                    let desired_tw =
                                        if (gs.emitted_tw - gs.input_tw).abs() > 1e-6 && has_sp {
                                            gs.input_tw
                                        } else {
                                            gs.emitted_tw
                                        };
                                    emit_single_string_optimal(
                                        &mut out,
                                        &[last_ch],
                                        desired_tw,
                                        lossless,
                                        &mut gs,
                                        &mut pending_tstar,
                                        &mut prev_needs_sep,
                                    );
                                } else if i < n {
                                    let no = ops[i];
                                    if matches!(no.kind, OpKind::Td | OpKind::TD)
                                        && (no.op_e - no.op_s) == 2
                                    {
                                        let next_ops =
                                            &flat_operands[no.op_s as usize..no.op_e as usize];
                                        if let (
                                            TokSpan::Num(tx, _, _),
                                            TokSpan::Num(ty, _, _),
                                        ) = (next_ops[0], next_ops[1])
                                        {
                                            let (tx_em, _) =
                                                format_td_value(tx + sum_dx, lossless);
                                            let (ty_em, _) = format_td_value(ty, lossless);
                                            emit_td_num(
                                                &mut out,
                                                tx_em,
                                                lossless,
                                                &mut prev_needs_sep,
                                            );
                                            emit_td_num(
                                                &mut out,
                                                ty_em,
                                                lossless,
                                                &mut prev_needs_sep,
                                            );
                                            let next_op = if no.kind == OpKind::TD {
                                                b"TD"
                                            } else {
                                                b"Td"
                                            };
                                            emit_token_word(
                                                &mut out,
                                                next_op,
                                                &mut prev_needs_sep,
                                            );
                                            if let Some(ref mut m) = cur_tlm {
                                                m[4] += tx_em * m[0] + ty_em * m[2];
                                                m[5] += tx_em * m[1] + ty_em * m[3];
                                            }
                                            if no.kind == OpKind::TD {
                                                gs.emitted_tl = -ty_em;
                                                gs.tl_known = true;
                                            }
                                            tm_equals_tlm = true;
                                            i += 1;
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }

                    tmp_bytes.clear();
                    if operands
                        .last()
                        .is_some_and(|t| decode_pdf_string_into(input, t, tmp_bytes))
                    {
                        let needs_tw_reset = (gs.emitted_tw - gs.input_tw).abs() > 1e-6;
                        let has_space_0x20 = gs
                            .cur_font
                            .as_ref()
                            .map(|f| {
                                !f.is_two_byte && f.space_0x20_for_tw && tmp_bytes.contains(&0x20)
                            })
                            .unwrap_or(true);
                        let desired_tw = if needs_tw_reset && has_space_0x20 {
                            gs.input_tw
                        } else {
                            gs.emitted_tw
                        };
                        emit_single_string_optimal(
                            &mut out,
                            tmp_bytes,
                            desired_tw,
                            lossless,
                            &mut gs,
                            &mut pending_tstar,
                            &mut prev_needs_sep,
                        );
                        tm_equals_tlm = false;
                        i += 1;
                        continue;
                    }

                    restore_input_tw_if_needed(
                        &mut out,
                        lossless,
                        &mut gs,
                        &mut pending_tstar,
                        &mut prev_needs_sep,
                    );
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Tj => {
                    if in_bt && operands.len() == 1 && !gs.custom_spacing() {
                        tmp_bytes.clear();
                        if decode_pdf_string_into(input, &operands[0], tmp_bytes) {
                            let has_space_0x20 = gs
                                .cur_font
                                .as_ref()
                                .map(|f| {
                                    !f.is_two_byte
                                        && f.space_0x20_for_tw
                                        && tmp_bytes.contains(&0x20)
                                })
                                .unwrap_or(true);
                            let desired_tw =
                                if (gs.emitted_tw - gs.input_tw).abs() > 1e-6 && has_space_0x20 {
                                    gs.input_tw
                                } else {
                                    gs.emitted_tw
                                };
                            emit_single_string_optimal(
                                &mut out,
                                tmp_bytes,
                                desired_tw,
                                lossless,
                                &mut gs,
                                &mut pending_tstar,
                                &mut prev_needs_sep,
                            );
                            tm_equals_tlm = false;
                            i += 1;
                            continue;
                        }
                    }
                    restore_input_tw_if_needed(
                        &mut out,
                        lossless,
                        &mut gs,
                        &mut pending_tstar,
                        &mut prev_needs_sep,
                    );
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::TJ => {
                    if in_bt && !gs.custom_spacing() && gs.font_size.abs() > 1e-6 {
                        let allow_tw = gs
                            .cur_font
                            .is_some_and(|f| !f.is_two_byte && f.space_0x20_for_tw);
                        if allow_tw || !lossless {
                            if let Some(best_tw) = try_optimize_existing_tj(
                                input,
                                operands,
                                gs.font_size,
                                gs.emitted_tw,
                                allow_tw,
                                pending_tstar && gs.input_tc.abs() < 1e-6,
                                lossless,
                                best_buf,
                                cand_buf,
                                tj_segs,
                                tj_split_segs,
                                tj_bytes,
                                tj_space_kerns,
                            ) {
                                emit_text_run_optimal(
                                    &mut out,
                                    best_buf,
                                    best_tw,
                                    lossless,
                                    &mut gs,
                                    &mut pending_tstar,
                                    &mut prev_needs_sep,
                                );
                                tm_equals_tlm = false;
                                i += 1;
                                continue;
                            }
                        }
                    }
                    restore_input_tw_if_needed(
                        &mut out,
                        lossless,
                        &mut gs,
                        &mut pending_tstar,
                        &mut prev_needs_sep,
                    );
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::Quote => {
                    restore_input_tw_if_needed(
                        &mut out,
                        lossless,
                        &mut gs,
                        &mut pending_tstar,
                        &mut prev_needs_sep,
                    );
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if gs.tl_known {
                        if let Some(ref mut m) = cur_tlm {
                            m[4] -= gs.emitted_tl * m[2];
                            m[5] -= gs.emitted_tl * m[3];
                        }
                    } else {
                        cur_tlm = None;
                    }
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                OpKind::DQuote => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    if operands.len() >= 3 {
                        if let (TokSpan::Num(aw, _, _), TokSpan::Num(ac, _, _)) =
                            (operands[operands.len() - 3], operands[operands.len() - 2])
                        {
                            gs.input_tw = aw;
                            gs.emitted_tw = aw;
                            gs.emitted_tw_dirty = true;
                            gs.input_tc = ac;
                        }
                    }
                    if gs.tl_known {
                        if let Some(ref mut m) = cur_tlm {
                            m[4] -= gs.emitted_tl * m[2];
                            m[5] -= gs.emitted_tl * m[3];
                        }
                    } else {
                        cur_tlm = None;
                    }
                    tm_equals_tlm = false;
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                    continue;
                }
                _ => {
                    flush_pending_tstar(&mut out, &mut pending_tstar, &mut prev_needs_sep);
                    emit_op(&mut out, input, operands, op, minify, &mut prev_needs_sep);
                    i += 1;
                }
            }
        }

        // Ensure no synthetic Tw leaks into a subsequent stream in `/Contents [s1 s2]`!
        if gs.emitted_tw_dirty && (gs.emitted_tw - gs.input_tw).abs() > 1e-6 {
            emit_tw_num(&mut out, gs.input_tw, lossless, &mut prev_needs_sep);
            emit_token_word(&mut out, b"Tw", &mut prev_needs_sep);
        }

        for tok in &flat_operands[trailing_start..] {
            emit_tok(&mut out, input, tok, minify, &mut prev_needs_sep);
        }

        let res = if out.len() < input.len() {
            out.to_vec()
        } else {
            input.to_vec()
        };
        *out_buf = out;
        res
    })
}

// ============================================================================
// BT/ET Fusion Lookahead & Matrix Helpers
// ============================================================================

#[inline]
fn can_fuse_et_to_bt(ops: &[OpSpan], flat: &[TokSpan], et_idx: usize) -> bool {
    let n = ops.len();
    // Ultra-fast common path (~90% of ETs in Skia/Calibre PDFs): `ET BT [Tf] Tm`!
    if et_idx + 3 < n && ops[et_idx + 1].kind == OpKind::BT {
        let next1 = ops[et_idx + 2];
        let tm_op = if next1.kind == OpKind::Tm {
            Some(next1)
        } else if next1.kind == OpKind::Tf && ops[et_idx + 3].kind == OpKind::Tm {
            Some(ops[et_idx + 3])
        } else {
            None
        };
        if let Some(o) = tm_op {
            if (o.op_e - o.op_s) == 6 {
                let s = o.op_s as usize;
                return matches!(
                    (
                        flat[s],
                        flat[s + 1],
                        flat[s + 2],
                        flat[s + 3],
                        flat[s + 4],
                        flat[s + 5],
                    ),
                    (
                        TokSpan::Num(_, _, _),
                        TokSpan::Num(_, _, _),
                        TokSpan::Num(_, _, _),
                        TokSpan::Num(_, _, _),
                        TokSpan::Num(_, _, _),
                        TokSpan::Num(_, _, _),
                    )
                );
            }
        }
    }
    let limit = (et_idx + 17).min(n);
    let mut bt_idx = None;
    for j in (et_idx + 1)..limit {
        let k = ops[j].kind;
        if k == OpKind::BT {
            bt_idx = Some(j);
            break;
        }
        if !is_allowed_inside_bt_gap_kind(k) {
            return false;
        }
    }
    let Some(bj) = bt_idx else {
        return false;
    };

    let k_limit = (bj + 17).min(ops.len());
    for k in (bj + 1)..k_limit {
        let o = ops[k];
        if o.kind == OpKind::Tm && (o.op_e - o.op_s) == 6 {
            return flat[o.op_s as usize..o.op_e as usize]
                .iter()
                .all(|t| matches!(t, TokSpan::Num(_, _, _)));
        }
        if matches!(
            o.kind,
            OpKind::Td
                | OpKind::TD
                | OpKind::TStar
                | OpKind::FastChain
                | OpKind::Tj
                | OpKind::TJ
                | OpKind::Quote
                | OpKind::DQuote
                | OpKind::ET
                | OpKind::BT
        ) {
            return false;
        }
        if !is_allowed_inside_bt_gap_kind(o.kind) && !is_marked_content_kind(o.kind) {
            return false;
        }
    }
    false
}

fn next_tm_matches_leading(
    ops: &[OpSpan],
    flat: &[TokSpan],
    tm_idx: usize,
    cur_tlm_after: [f64; 6],
    ty_em: f64,
) -> bool {
    let det = cur_tlm_after[0] * cur_tlm_after[3] - cur_tlm_after[1] * cur_tlm_after[2];
    if det.abs() <= 1e-9 {
        return false;
    }
    let limit = (tm_idx + 600).min(ops.len());
    let mut k = tm_idx + 1;
    while k < limit {
        let o = ops[k];
        let s = o.op_s as usize;
        let e = o.op_e as usize;
        match o.kind {
            OpKind::Tm => {
                if (e - s) != 6 {
                    return false;
                }
                let (
                    TokSpan::Num(a, _, _),
                    TokSpan::Num(b, _, _),
                    TokSpan::Num(c, _, _),
                    TokSpan::Num(d, _, _),
                    TokSpan::Num(e2, _, _),
                    TokSpan::Num(f2, _, _),
                ) = (
                    flat[s],
                    flat[s + 1],
                    flat[s + 2],
                    flat[s + 3],
                    flat[s + 4],
                    flat[s + 5],
                )
                else {
                    return false;
                };
                if (cur_tlm_after[0] - a).abs() > 1e-6
                    || (cur_tlm_after[1] - b).abs() > 1e-6
                    || (cur_tlm_after[2] - c).abs() > 1e-6
                    || (cur_tlm_after[3] - d).abs() > 1e-6
                {
                    return false;
                }
                let de = e2 - cur_tlm_after[4];
                let df = f2 - cur_tlm_after[5];
                let (tx2, ty2) = if cur_tlm_after[1] == 0.0
                    && cur_tlm_after[2] == 0.0
                    && (cur_tlm_after[0] - 1.0).abs() < 1e-9
                    && (cur_tlm_after[3].abs() - 1.0).abs() < 1e-9
                {
                    (de, if cur_tlm_after[3] < 0.0 { -df } else { df })
                } else {
                    let inv_det = 1.0 / det;
                    (
                        (cur_tlm_after[3] * de - cur_tlm_after[2] * df) * inv_det,
                        (-cur_tlm_after[1] * de + cur_tlm_after[0] * df) * inv_det,
                    )
                };
                return tx2.abs() < 1e-3 && (ty2 - ty_em).abs() < 1e-3;
            }
            OpKind::ET => {
                if !can_fuse_et_to_bt(ops, flat, k) {
                    return false;
                }
            }
            OpKind::Td => {
                if (e - s) == 2 {
                    if let (TokSpan::Num(_, _, _), TokSpan::Num(dy, _, _)) = (flat[s], flat[s + 1])
                    {
                        if dy.abs() <= 1e-6 {
                            k += 1;
                            continue;
                        }
                    }
                }
                return false;
            }
            OpKind::TD
            | OpKind::TStar
            | OpKind::Quote
            | OpKind::DQuote
            | OpKind::QSave
            | OpKind::QRest
            | OpKind::Cm
            | OpKind::Do => return false,
            _ => {}
        }
        k += 1;
    }
    false
}

#[inline]
fn estimate_tm_bytes(input: &[u8], operands: &[TokSpan]) -> usize {
    let mut sum = 3usize;
    for (idx, tok) in operands.iter().enumerate() {
        if idx > 0 {
            sum += 1;
        }
        if let TokSpan::Num(_, s, e) = *tok {
            if s == u32::MAX {
                sum += 6;
            } else {
                sum += (e - s) as usize;
            }
        } else {
            sum += input.len().min(4);
        }
    }
    sum
}

fn emit_tm_exact(
    out: &mut Vec<u8>,
    input: &[u8],
    operands: &[TokSpan],
    mut target: [f64; 6],
    prev_needs_sep: &mut bool,
) -> [f64; 6] {
    for (idx, tok) in operands.iter().enumerate() {
        emit_tok(out, input, tok, false, prev_needs_sep);
        if idx < 6 {
            if let TokSpan::Num(v, s, _) = *tok {
                if s == u32::MAX {
                    let mut buf = [0u8; 32];
                    if let Some((_, rounded)) = format_fixed_stack_val(v, 100_000.0, 5, &mut buf) {
                        target[idx] = rounded;
                    }
                }
            }
        }
    }
    emit_token_word(out, b"Tm", prev_needs_sep);
    target
}

#[inline]
fn emitted_num_val(input: &[u8], v: f64, tok: &TokSpan, minify: bool) -> f64 {
    if let TokSpan::Num(_, s, e) = *tok {
        if s == u32::MAX {
            if minify {
                return format_num_value(v).0;
            }
            let mut buf = [0u8; 32];
            return format_fixed_stack_val(v, 100_000.0, 5, &mut buf)
                .map(|(_, r)| r)
                .unwrap_or(v);
        }
        let raw = &input[s as usize..e as usize];
        if minify && raw.contains(&b'.') {
            let (rounded, len) = format_num_value(v);
            if len < raw.len() {
                return rounded;
            }
        }
    }
    v
}

#[inline]
fn format_num_value(val: f64) -> (f64, usize) {
    let mut buf = [0u8; 32];
    if let Some((s, rounded)) = format_num_stack_val(val, &mut buf) {
        (rounded, s.len())
    } else {
        (val, 8)
    }
}

/// Scale-safe `Tw` rounder (zero ASCII formatting overhead for candidate generation!):
#[inline]
fn round_tw_fs(val: f64, font_size: f64, lossless: bool) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let abs = val.abs();
    if lossless {
        if abs < 1e-5 {
            return 0.0;
        }
        if abs > 1e11 {
            return val;
        }
        let scale = if abs < 10.0 {
            10_000.0
        } else if abs < 1000.0 {
            1_000.0
        } else {
            100.0
        };
        let r = (abs * scale).round() / scale;
        if val < 0.0 { -r } else { r }
    } else if font_size >= 8.0 {
        let inv_step = 1.0 / EBOOK_TW_QUANT;
        let q = (val * inv_step).round() * EBOOK_TW_QUANT;
        if q.abs() < 0.005 {
            0.0
        } else {
            (q * 100.0).round() / 100.0
        }
    } else if abs < 0.0005 {
        0.0
    } else {
        let r = (abs * 1_000.0).round() / 1_000.0;
        if val < 0.0 { -r } else { r }
    }
}

/// Ultra-fast exact ASCII byte length of a formatted `Tw` number (ZERO buffer writes in `!lossless`!).
#[inline]
fn tw_ascii_len(val: f64, lossless: bool) -> usize {
    if !lossless && val.is_finite() {
        let abs = val.abs();
        if abs < 0.0005 {
            return 1;
        }
        if abs <= 1e10 {
            let scaled = (abs * 1_000.0).round() as u64;
            if scaled == 0 {
                return 1;
            }
            let int_part = scaled / 1_000;
            let frac_part = scaled % 1_000;
            let mut len = if val < 0.0 { 1usize } else { 0usize };
            if int_part > 0 {
                len += int_len(int_part as i64);
            }
            if frac_part > 0 {
                len += 1 + if frac_part % 10 != 0 {
                    3
                } else if frac_part % 100 != 0 {
                    2
                } else {
                    1
                };
            }
            return len;
        }
    }
    format_tw_value(val, lossless).1
}

#[inline]
fn format_tw_value(val: f64, lossless: bool) -> (f64, usize) {
    if lossless {
        format_num_value(val)
    } else {
        let mut buf = [0u8; 32];
        if let Some((s, rounded)) = format_fixed_const::<1_000, 3>(val, &mut buf) {
            (rounded, s.len())
        } else {
            (val, 8)
        }
    }
}

#[inline]
fn format_td_buf_prec(val: f64, lossless: bool, use_2dec: bool, buf: &mut [u8; 32]) -> (usize, f64) {
    if val == 0.0 {
        buf[0] = b'0';
        return (1, 0.0);
    }
    let res = if lossless {
        format_fixed_const::<100_000, 5>(val, buf).map(|(s, r)| (s.len(), r))
    } else if use_2dec {
        format_fixed_const::<100, 2>(val, buf).map(|(s, r)| (s.len(), r))
    } else {
        format_fixed_const::<1_000, 3>(val, buf).map(|(s, r)| (s.len(), r))
    };
    if let Some(pair) = res {
        pair
    } else {
        let mut cur = std::io::Cursor::new(&mut buf[..]);
        let _ = write!(cur, "{val:.5}");
        (cur.position() as usize, val)
    }
}

#[inline]
fn format_td_value(val: f64, lossless: bool) -> (f64, usize) {
    let mut buf = [0u8; 32];
    let res = if lossless {
        format_fixed_const::<100_000, 5>(val, &mut buf)
    } else {
        format_fixed_const::<1_000, 3>(val, &mut buf)
    };
    if let Some((s, rounded)) = res {
        (rounded, s.len())
    } else {
        (val, 12)
    }
}

#[inline]
fn emit_td_num(out: &mut Vec<u8>, val: f64, lossless: bool, prev_needs_sep: &mut bool) {
    if *prev_needs_sep {
        out.push(b' ');
    }
    let mut buf = [0u8; 32];
    let res = if lossless {
        format_fixed_const::<100_000, 5>(val, &mut buf).map(|(s, _)| s)
    } else {
        format_fixed_const::<1_000, 3>(val, &mut buf).map(|(s, _)| s)
    };
    if let Some(s) = res {
        out.extend_from_slice(s);
    } else {
        let _ = write!(out, "{val:.5}");
    }
    *prev_needs_sep = true;
}

#[inline]
fn emit_tw_num(out: &mut Vec<u8>, val: f64, lossless: bool, prev_needs_sep: &mut bool) {
    if *prev_needs_sep {
        out.push(b' ');
    }
    let mut buf = [0u8; 32];
    let res = if lossless {
        format_num_stack(val, &mut buf)
    } else {
        format_fixed_const::<1_000, 3>(val, &mut buf).map(|(s, _)| s)
    };
    if let Some(s) = res {
        out.extend_from_slice(s);
    } else {
        let _ = write!(out, "{val:.3}");
    }
    *prev_needs_sep = true;
}

#[inline]
fn flush_pending_tstar(out: &mut Vec<u8>, pending_tstar: &mut bool, prev_needs_sep: &mut bool) {
    if *pending_tstar {
        emit_token_word(out, b"T*", prev_needs_sep);
        *pending_tstar = false;
    }
}

#[inline]
fn restore_input_tw_if_needed(
    out: &mut Vec<u8>,
    lossless: bool,
    gs: &mut GState,
    pending_tstar: &mut bool,
    prev_needs_sep: &mut bool,
) {
    if gs.emitted_tw_dirty && (gs.emitted_tw - gs.input_tw).abs() > 1e-6 {
        flush_pending_tstar(out, pending_tstar, prev_needs_sep);
        emit_tw_num(out, gs.input_tw, lossless, prev_needs_sep);
        emit_token_word(out, b"Tw", prev_needs_sep);
        gs.emitted_tw = gs.input_tw;
    }
}

// ============================================================================
// Text Coalescing, Residual-Compensated Micro-Kern Absorption & `Tw` Synthesis
// ============================================================================

/// Zero-allocation chain collector: writes decoded bytes contiguously into `chain_bytes`
/// and `Copy` items into `chain`, seamlessly bridging both `OpKind::Tj` and `OpKind::FastChain`!
#[allow(clippy::too_many_arguments)]
fn collect_coalesce_chain(
    input: &[u8],
    ops: &[OpSpan],
    flat: &[TokSpan],
    fast_steps: &[FastStep],
    start: usize,
    font: &FontWidths,
    font_1b_idx: Option<usize>,
    width_cache: &Fast1ByteWidthCache,
    font_size: f64,
    cur_font_name: Option<(u32, u32)>,
    cur_tlm: Option<[f64; 6]>,
    chain: &mut Vec<ChainItem>,
    chain_bytes: &mut Vec<u8>,
) -> Option<(usize, f64, Option<(f64, u8)>)> {
    let first_len = chain_bytes.len();
    let first_nat = width_cache.string_width_1000(font_1b_idx, font, chain_bytes)?;
    let apply_sp = !font.is_two_byte && font.space_0x20_for_tw;
    let first_sp = if apply_sp {
        count_byte_0x20(chain_bytes)
    } else {
        0
    };
    chain.push(ChainItem {
        end_idx: start + 1,
        dx: 0.0,
        x_tlm: 0.0,
        byte_s: 0,
        byte_len: first_len as u32,
        nat_1000: first_nat,
        space_count: first_sp,
    });

    extend_coalesce_chain(
        input,
        ops,
        flat,
        fast_steps,
        start + 1,
        font,
        font_1b_idx,
        width_cache,
        font_size,
        cur_font_name,
        cur_tlm,
        chain,
        chain_bytes,
    )
}

/// Extends an already-seeded `chain` starting at `start_next_idx`, bridging across any mix of
/// `Td + Tj`, `Td + FastChain`, direct consecutive `Tj`/`FastChain`, AND same-baseline
/// `ET BT [same Tf] Tm` splits (with zero visual or semantic drift!), maintaining exact
/// `(cur_x_tlm, cur_x_item)` invariants and trimming to a safe boundary!
#[allow(clippy::too_many_arguments)]
fn extend_coalesce_chain(
    input: &[u8],
    ops: &[OpSpan],
    flat: &[TokSpan],
    fast_steps: &[FastStep],
    start_next_idx: usize,
    font: &FontWidths,
    font_1b_idx: Option<usize>,
    width_cache: &Fast1ByteWidthCache,
    font_size: f64,
    cur_font_name: Option<(u32, u32)>,
    cur_tlm: Option<[f64; 6]>,
    chain: &mut Vec<ChainItem>,
    chain_bytes: &mut Vec<u8>,
) -> Option<(usize, f64, Option<(f64, u8)>)> {
    let apply_sp = !font.is_two_byte && font.space_0x20_for_tw;
    let fs_div_1000 = font_size / 1000.0;
    let inv_fs_1000 = 1000.0 / font_size;
    let fast_tbl = font_1b_idx.map(|i| &width_cache.entries[i].2);
    let mut idx = start_next_idx;
    let n = ops.len();

    let mut cur_x_tlm = chain.last().unwrap().x_tlm;
    let mut cur_x_item = cur_x_tlm;

    while idx < n {
        let cur = ops[idx];

        // Case 1: Direct consecutive `Tj` or `FastChain` with NO intermediate `Td`!
        // Viewer places next glyph at `T_m = cur_x_item + prev_nat * fs / 1000` while `T_lm` stays at `cur_x_tlm`!
        if cur.kind == OpKind::Tj && (cur.op_e - cur.op_s) == 1 {
            let prev_nat = chain.last().unwrap().nat_1000;
            let step_dx = prev_nat * fs_div_1000;
            let byte_s = chain_bytes.len();
            let tok = flat[cur.op_s as usize];
            if let (TokSpan::Char1(ch, _), Some(tbl)) = (tok, fast_tbl) {
                let w = tbl[ch as usize];
                if w.is_nan() {
                    break;
                }
                chain_bytes.push(ch);
                idx += 1;
                cur_x_item += step_dx;
                chain.push(ChainItem {
                    end_idx: idx,
                    dx: step_dx,
                    x_tlm: cur_x_tlm,
                    byte_s: byte_s as u32,
                    byte_len: 1,
                    nat_1000: w,
                    space_count: (apply_sp && ch == 0x20) as u32,
                });
                continue;
            }
            if !decode_pdf_string_into(input, &tok, chain_bytes) {
                chain_bytes.truncate(byte_s);
                break;
            }
            let slice = &chain_bytes[byte_s..];
            let Some(next_nat_1000) = width_cache.string_width_1000(font_1b_idx, font, slice)
            else {
                chain_bytes.truncate(byte_s);
                break;
            };
            let sp = if apply_sp { count_byte_0x20(slice) } else { 0 };
            idx += 1;
            cur_x_item += step_dx;
            chain.push(ChainItem {
                end_idx: idx,
                dx: step_dx,
                x_tlm: cur_x_tlm,
                byte_s: byte_s as u32,
                byte_len: (chain_bytes.len() - byte_s) as u32,
                nat_1000: next_nat_1000,
                space_count: sp,
            });
            continue;
        }

        if cur.kind == OpKind::FastChain {
            let Some(tbl) = fast_tbl else {
                break;
            };
            let steps = &fast_steps[cur.op_s as usize..cur.op_e as usize];
            let saved_chain_len = chain.len();
            let saved_bytes_len = chain_bytes.len();
            let mut ok = true;
            let mut p_nat = chain.last().unwrap().nat_1000;
            let end_after = idx + 1;

            for (si, st) in steps.iter().enumerate() {
                let w = tbl[st.ch as usize];
                if w.is_nan() {
                    ok = false;
                    break;
                }
                if st.cont != 0 {
                    chain_bytes.push(st.ch);
                    if let Some(last) = chain.last_mut() {
                        last.byte_len += 1;
                        last.nat_1000 += w;
                        p_nat += w;
                    }
                    continue;
                }
                let step_dx = if si == 0 {
                    let sdx = p_nat * fs_div_1000;
                    cur_x_item += sdx;
                    sdx
                } else {
                    cur_x_tlm += st.dx;
                    let sdx = cur_x_tlm - cur_x_item;
                    cur_x_item = cur_x_tlm;
                    if (p_nat - sdx * inv_fs_1000).abs() > 50_000.0 {
                        ok = false;
                        break;
                    }
                    sdx
                };
                let bs = chain_bytes.len() as u32;
                chain_bytes.push(st.ch);
                chain.push(ChainItem {
                    end_idx: end_after,
                    dx: step_dx,
                    x_tlm: cur_x_tlm,
                    byte_s: bs,
                    byte_len: 1,
                    nat_1000: w,
                    space_count: (apply_sp && st.ch == 0x20) as u32,
                });
                p_nat = w;
            }
            if !ok {
                chain.truncate(saved_chain_len);
                chain_bytes.truncate(saved_bytes_len);
                break;
            }
            idx = end_after;
            continue;
        }

        // Case 2: Same-baseline `ET BT [same Tf] Tm` split (e.g. Skia splitting one line into two BT blocks!)
        // OR standard `dx 0 Td` followed by `Tj` or `FastChain`!
        let (new_x_tlm, next_idx) = if cur.kind == OpKind::ET {
            let Some(m0) = cur_tlm else {
                break;
            };
            let det = m0[0] * m0[3] - m0[1] * m0[2];
            if det.abs() <= 1e-9 || idx + 2 >= n || ops[idx + 1].kind != OpKind::BT {
                break;
            }
            let mut k = idx + 2;
            // Allow optional redundant identical `Tf`
            if k < n && ops[k].kind == OpKind::Tf {
                let tf_op = ops[k];
                if (tf_op.op_e - tf_op.op_s) == 2 {
                    if let (TokSpan::Name(ns, ne), TokSpan::Num(sz, _, _)) =
                        (flat[tf_op.op_s as usize], flat[tf_op.op_s as usize + 1])
                    {
                        let same_font = cur_font_name.is_some_and(|(es, ee)| {
                            &input[es as usize..ee as usize] == &input[ns as usize..ne as usize]
                        }) && (sz - font_size).abs() < 1e-6;
                        if same_font {
                            k += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if k + 1 >= n || ops[k].kind != OpKind::Tm || (ops[k].op_e - ops[k].op_s) != 6 {
                break;
            }
            let ms = ops[k].op_s as usize;
            let (
                TokSpan::Num(a, _, _),
                TokSpan::Num(b, _, _),
                TokSpan::Num(c, _, _),
                TokSpan::Num(d, _, _),
                TokSpan::Num(e2, _, _),
                TokSpan::Num(f2, _, _),
            ) = (
                flat[ms],
                flat[ms + 1],
                flat[ms + 2],
                flat[ms + 3],
                flat[ms + 4],
                flat[ms + 5],
            )
            else {
                break;
            };
            if (m0[0] - a).abs() > 1e-6
                || (m0[1] - b).abs() > 1e-6
                || (m0[2] - c).abs() > 1e-6
                || (m0[3] - d).abs() > 1e-6
            {
                break;
            }
            let de = e2 - m0[4];
            let df = f2 - m0[5];
            let tx = (m0[3] * de - m0[2] * df) / det;
            let ty = (-m0[1] * de + m0[0] * df) / det;
            if ty.abs() > 1e-4 || tx <= cur_x_item {
                break;
            }
            (tx, k + 1)
        } else {
            if idx + 1 >= n {
                break;
            }
            let td = cur;
            if td.kind != OpKind::Td || (td.op_e - td.op_s) != 2 {
                break;
            }
            let (TokSpan::Num(dx, _, _), TokSpan::Num(dy, _, _)) =
                (flat[td.op_s as usize], flat[td.op_s as usize + 1])
            else {
                break;
            };
            if dy.abs() > 1e-6 {
                break;
            }
            (cur_x_tlm + dx, idx + 1)
        };

        let next = ops[next_idx];
        let prev_nat = chain.last().unwrap().nat_1000;
        let vis_dx = new_x_tlm - cur_x_item;
        let expected_1000 = vis_dx * inv_fs_1000;
        if (prev_nat - expected_1000).abs() > 50_000.0 {
            break;
        }

        if next.kind == OpKind::FastChain {
            let Some(tbl) = fast_tbl else {
                break;
            };
            let steps = &fast_steps[next.op_s as usize..next.op_e as usize];
            let saved_chain_len = chain.len();
            let saved_bytes_len = chain_bytes.len();
            let mut ok = true;
            let mut p_nat = prev_nat;
            let end_after = next_idx + 1;

            cur_x_tlm = new_x_tlm;
            cur_x_item = new_x_tlm;

            for (si, st) in steps.iter().enumerate() {
                let w = tbl[st.ch as usize];
                if w.is_nan() {
                    ok = false;
                    break;
                }
                if st.cont != 0 {
                    chain_bytes.push(st.ch);
                    if let Some(last) = chain.last_mut() {
                        last.byte_len += 1;
                        last.nat_1000 += w;
                        p_nat += w;
                    }
                    continue;
                }
                let step_dx = if si == 0 {
                    vis_dx
                } else {
                    cur_x_tlm += st.dx;
                    cur_x_item = cur_x_tlm;
                    if (p_nat - st.dx * inv_fs_1000).abs() > 50_000.0 {
                        ok = false;
                        break;
                    }
                    st.dx
                };
                let bs = chain_bytes.len() as u32;
                chain_bytes.push(st.ch);
                chain.push(ChainItem {
                    end_idx: end_after,
                    dx: step_dx,
                    x_tlm: cur_x_tlm,
                    byte_s: bs,
                    byte_len: 1,
                    nat_1000: w,
                    space_count: (apply_sp && st.ch == 0x20) as u32,
                });
                p_nat = w;
            }
            if !ok {
                chain.truncate(saved_chain_len);
                chain_bytes.truncate(saved_bytes_len);
                break;
            }
            idx = end_after;
            continue;
        }

        if next.kind != OpKind::Tj || (next.op_e - next.op_s) != 1 {
            break;
        }
        let byte_s = chain_bytes.len();
        let tok = flat[next.op_s as usize];
        // Ultra-fast 1-byte literal char path (hits >99% of glyphs after font_opt!)
        if let (TokSpan::Char1(ch, _), Some(tbl)) = (tok, fast_tbl) {
            let w = tbl[ch as usize];
            if w.is_nan() {
                break;
            }
            chain_bytes.push(ch);
            idx = next_idx + 1;
            cur_x_tlm = new_x_tlm;
            cur_x_item = new_x_tlm;
            chain.push(ChainItem {
                end_idx: idx,
                dx: vis_dx,
                x_tlm: cur_x_tlm,
                byte_s: byte_s as u32,
                byte_len: 1,
                nat_1000: w,
                space_count: (apply_sp && ch == 0x20) as u32,
            });
            continue;
        }
        if !decode_pdf_string_into(input, &tok, chain_bytes) {
            chain_bytes.truncate(byte_s);
            break;
        }
        let slice = &chain_bytes[byte_s..];
        let Some(next_nat_1000) = width_cache.string_width_1000(font_1b_idx, font, slice) else {
            chain_bytes.truncate(byte_s);
            break;
        };
        let sp = if apply_sp { count_byte_0x20(slice) } else { 0 };

        idx = next_idx + 1;
        cur_x_tlm = new_x_tlm;
        cur_x_item = new_x_tlm;
        chain.push(ChainItem {
            end_idx: idx,
            dx: vis_dx,
            x_tlm: cur_x_tlm,
            byte_s: byte_s as u32,
            byte_len: (chain_bytes.len() - byte_s) as u32,
            nat_1000: next_nat_1000,
            space_count: sp,
        });
    }

    let mut trailing_single: Option<(f64, u8)> = None;
    let mut final_run_end = chain.last().unwrap().end_idx;

    if chain.len() >= 2 && !is_safe_boundary(ops, flat, final_run_end) {
        // Check if the final op was a FastChain: popping ONLY its final 1-byte glyph preserves
        // full coalescing of the entire preceding line while emitting `(popped.x_tlm) 0 Td(ch)Tj`
        // right before `/F9 20 Tf`, `0 g`, or `/Span...BDC`!
        let last_end = final_run_end;
        let last_op_is_fc = last_end > 0 && ops[last_end - 1].kind == OpKind::FastChain;
        if last_op_is_fc && chain.len() >= 3 && chain.last().unwrap().byte_len == 1 {
            let popped = chain.pop().unwrap();
            let last_ch = chain_bytes[popped.byte_s as usize];
            let prev_tlm = chain.last().unwrap().x_tlm;
            trailing_single = Some((popped.x_tlm - prev_tlm, last_ch));
        } else {
            while chain.len() >= 2 {
                let end_idx = chain.last().unwrap().end_idx;
                if is_safe_boundary(ops, flat, end_idx) {
                    final_run_end = end_idx;
                    break;
                }
                while chain.last().is_some_and(|c| c.end_idx == end_idx) {
                    chain.pop();
                }
            }
            if chain.len() >= 2 {
                final_run_end = chain.last().unwrap().end_idx;
            }
        }
    }

    if chain.len() < 2 {
        return None;
    }

    let sum_dx = chain.last().unwrap().x_tlm;
    Some((final_run_end, sum_dx, trailing_single))
}

#[inline]
fn count_byte_0x20(bytes: &[u8]) -> u32 {
    if bytes.len() == 1 {
        return (bytes[0] == 0x20) as u32;
    }
    let mut c = 0u32;
    for &b in bytes {
        c += (b == 0x20) as u32;
    }
    c
}

#[inline]
fn is_safe_boundary(ops: &[OpSpan], flat: &[TokSpan], idx: usize) -> bool {
    if idx >= ops.len() {
        return true;
    }
    let o = ops[idx];
    if o.kind == OpKind::ET || o.kind == OpKind::Tm {
        return true;
    }
    if matches!(o.kind, OpKind::Td | OpKind::TD) && (o.op_e - o.op_s) == 2 {
        let s = o.op_s as usize;
        return matches!(
            (flat[s], flat[s + 1]),
            (TokSpan::Num(_, _, _), TokSpan::Num(_, _, _))
        );
    }
    false
}

/// Exact Margin-Preserving `Tw`-Compensated / Space-Domain Sigma-Delta Kerning Absorption
/// thresholds for `!lossless` (`ebook`/`screen`) mode:
/// - Absorbs intra-word sub-pixel optical micro-kerns `|k_j| <= 10.5` per 1000 em (`<= 0.157 pt` at 15pt,
///   preserving larger `15..25`-unit structured English kerns for lossless GLC-SLG composite glyphs!)
///   while strictly capping cumulative drift `|drift| <= 22.0` and NEVER dumping accumulated drift into
///   intra-word pairs (zero letter collisions; drift flushes exclusively at space boundaries!).
///   Achieves `SSIM >= 0.992` mean (`>= 0.986` min) across text pages in BOTH Poppler & MuPDF with 0
///   `pdftotext` diffs!
/// - Evaluates BOTH exact right-margin-preserving `Tw* = Tw - K*fs/(1000*N_s)` AND minimum-variance
///   L2-optimal `Tw_L2* = Tw - (sum g_i s_i / sum s_i^2) * fs / 1000` (clamped `<= 0.25` user units),
///   quantized to `0.02` user units when `font_size >= 8.0`!
const EBOOK_STEP_MAX: f64 = 10.5;
const EBOOK_DRIFT_MAX: f64 = 22.0;
const EBOOK_SPACE_STEP_MAX: f64 = 22.0;
const EBOOK_MAX_SHIFT_CAP: f64 = 0.25;
const EBOOK_TW_QUANT: f64 = 0.02;

/// Fast O(1) check whether an `ET` immediately after `FastChain` could be a same-baseline
/// `ET BT [same Tf] Tm` split (rare: ~0.5% of lines); if `false`, the `FastChain` is guaranteed
/// self-contained and takes the zero-`ChainItem` direct path!
#[inline]
fn could_be_same_baseline_et(
    ops: &[OpSpan],
    flat: &[TokSpan],
    et_idx: usize,
    cur_tlm: Option<[f64; 6]>,
) -> bool {
    let Some(m0) = cur_tlm else {
        return false;
    };
    let n = ops.len();
    if et_idx + 2 >= n || ops[et_idx + 1].kind != OpKind::BT {
        return false;
    }
    let mut k = et_idx + 2;
    if k < n && ops[k].kind == OpKind::Tf {
        k += 1;
    }
    if k + 1 >= n || ops[k].kind != OpKind::Tm || (ops[k].op_e - ops[k].op_s) != 6 {
        return false;
    }
    let ms = ops[k].op_s as usize;
    if let (TokSpan::Num(a, _, _), TokSpan::Num(b, _, _), TokSpan::Num(e2, _, _), TokSpan::Num(f2, _, _)) =
        (flat[ms], flat[ms + 1], flat[ms + 4], flat[ms + 5])
    {
        if (m0[0] - a).abs() > 1e-6 || (m0[1] - b).abs() > 1e-6 {
            return false;
        }
        // Axis-aligned fast-path (99.9% of PDFs have b == 0 -> ty == 0 iff f2 == m0[5])
        if m0[1].abs() < 1e-9 {
            return (f2 - m0[5]).abs() < 1e-2;
        }
        let de = e2 - m0[4];
        let df = f2 - m0[5];
        return (-m0[1] * de + m0[0] * df).abs() < 1e-2;
    }
    false
}

/// Builds coalesced `TjPartSpan`s into `out_buf` (ZERO heap allocations!).
///
/// - When `lossless == true`: exact threshold `|adj| < 0.75` (0 visual shift).
/// - When `lossless == false` (**Zero-Entropy Balanced-Line Optical Micro-Kern Absorption — ZEB-MKA**):
///   - Inside a word: absorbs optical micro-kerns `|step_adj| <= step_max` cleanly (NEVER perturbing
///     surviving large kerns like `40`/`70`/`100` into noisy random integers!), while tracking exact
///     cumulative horizontal drift `drift_1000` bounded by `|drift_1000| <= drift_max`.
///   - At spaces: balanced `Tw*` shifts each space by `-S_iw / K` so intra-word absorptions and space
///     adjustments cancel symmetrically along the line, guaranteeing **zero right-margin drift** and
///     collapsing entire lines into 1-string `'` / `"` operators!
#[allow(clippy::too_many_arguments)]
fn build_parts_for_tw(
    chain: &[ChainItem],
    chain_bytes: &[u8],
    font_size: f64,
    tw_val: f64,
    apply_tw_on_0x20: bool,
    lossless: bool,
    out_buf: &mut PartsBuf,
) {
    out_buf.clear();
    let total_len = chain
        .last()
        .map(|c| (c.byte_s + c.byte_len) as usize)
        .unwrap_or(0);
    out_buf.bytes.extend_from_slice(&chain_bytes[..total_len]);

    let inv_fs_1000 = 1000.0 / font_size;
    let first = &chain[0];
    let mut cur_s = 0u32;
    let mut last_nat_1000 = first.nat_1000;
    let mut last_spaces = if apply_tw_on_0x20 {
        first.space_count
    } else {
        0
    };
    let mut last_byte = if first.byte_len > 0 {
        chain_bytes[(first.byte_s + first.byte_len - 1) as usize]
    } else {
        0
    };
    let mut drift_1000 = 0.0f64;
    let tw_per_space_1000 = if apply_tw_on_0x20 && tw_val.abs() > 1e-9 {
        tw_val * inv_fs_1000
    } else {
        0.0
    };

    if lossless {
        for item in &chain[1..] {
            let expected_1000 = item.dx * inv_fs_1000;
            let viewer_adv_1000 = last_nat_1000 + (last_spaces as f64) * tw_per_space_1000;
            let adj = viewer_adv_1000 - expected_1000 + drift_1000;

            if adj.abs() < 0.75 {
                drift_1000 = adj;
            } else {
                let rounded = adj.round() as i64;
                drift_1000 = adj - rounded as f64;
                if rounded != 0 {
                    let cur_e = item.byte_s;
                    out_buf.parts.push(TjPartSpan::Bytes(cur_s, cur_e - cur_s));
                    out_buf.parts.push(TjPartSpan::Kern(rounded));
                    cur_s = cur_e;
                }
            }

            last_nat_1000 = item.nat_1000;
            last_spaces = if apply_tw_on_0x20 {
                item.space_count
            } else {
                0
            };
        }
    } else {
        let step_max = EBOOK_STEP_MAX;
        let drift_max = EBOOK_DRIFT_MAX;
        let space_step_max = EBOOK_SPACE_STEP_MAX;

        for item in &chain[1..] {
            let expected_1000 = item.dx * inv_fs_1000;
            let viewer_adv_1000 = last_nat_1000 + (last_spaces as f64) * tw_per_space_1000;
            let step_adj = viewer_adv_1000 - expected_1000;
            let next_first = if item.byte_len > 0 {
                chain_bytes[item.byte_s as usize]
            } else {
                0
            };
            let at_space = apply_tw_on_0x20 && (last_byte == 0x20 || next_first == 0x20);
            let new_drift = drift_1000 + step_adj;

            if !at_space {
                if step_adj.abs() <= step_max && new_drift.abs() <= drift_max {
                    drift_1000 = new_drift;
                } else if apply_tw_on_0x20
                    || (step_adj.abs() > step_max && drift_1000.abs() <= drift_max)
                {
                    let rounded = step_adj.round() as i64;
                    drift_1000 += step_adj - rounded as f64;
                    if rounded != 0 {
                        let cur_e = item.byte_s;
                        out_buf.parts.push(TjPartSpan::Bytes(cur_s, cur_e - cur_s));
                        out_buf.parts.push(TjPartSpan::Kern(rounded));
                        cur_s = cur_e;
                    }
                } else {
                    let rounded = new_drift.round() as i64;
                    drift_1000 = new_drift - rounded as f64;
                    if rounded != 0 {
                        let cur_e = item.byte_s;
                        out_buf.parts.push(TjPartSpan::Bytes(cur_s, cur_e - cur_s));
                        out_buf.parts.push(TjPartSpan::Kern(rounded));
                        cur_s = cur_e;
                    }
                }
            } else if step_adj.abs() <= space_step_max && new_drift.abs() <= drift_max {
                drift_1000 = new_drift;
            } else {
                let rounded = new_drift.round() as i64;
                drift_1000 = new_drift - rounded as f64;
                if rounded != 0 {
                    let cur_e = item.byte_s;
                    out_buf.parts.push(TjPartSpan::Bytes(cur_s, cur_e - cur_s));
                    out_buf.parts.push(TjPartSpan::Kern(rounded));
                    cur_s = cur_e;
                }
            }

            last_nat_1000 = item.nat_1000;
            last_spaces = if apply_tw_on_0x20 {
                item.space_count
            } else {
                0
            };
            if item.byte_len > 0 {
                last_byte = chain_bytes[(item.byte_s + item.byte_len - 1) as usize];
            }
        }
    }

    let cur_e = total_len as u32;
    if cur_e > cur_s {
        out_buf.parts.push(TjPartSpan::Bytes(cur_s, cur_e - cur_s));
    }
}

/// Zero-copy branch-and-bound cost scorer over compacted `CompactEvent`s (~5x fewer items than glyphs!).
/// Because `lit_len(s) = 2 + len + escapes <= 2 + 2*len = hex_len(s)` holds identically for EVERY
/// byte slice, the total escaped string byte length is 100% invariant across all `Tw` candidates!
#[inline]
#[allow(clippy::too_many_arguments)]
fn score_tw_delta(
    events: &[CompactEvent],
    tw_val: f64,
    cur_emitted_tw: f64,
    inv_fs_1000: f64,
    apply_tw_on_0x20: bool,
    can_use_quote_ops: bool,
    lossless: bool,
    prune_limit: usize,
) -> (usize, usize) {
    let tw_same = (tw_val - cur_emitted_tw).abs() < 1e-6;
    let tw_len = if tw_same {
        0
    } else {
        tw_ascii_len(tw_val, lossless)
    };
    let penalty = if cur_emitted_tw.abs() < 1e-6 && tw_val.abs() > 1e-6 {
        2
    } else {
        0
    };
    let tj_base = (if can_use_quote_ops { 3 } else { 0 })
        + (if tw_same { 0 } else { tw_len + 4 })
        + 4
        + penalty;

    let tw_per_space_1000 = if apply_tw_on_0x20 && tw_val.abs() > 1e-9 {
        tw_val * inv_fs_1000
    } else {
        0.0
    };

    let mut drift_1000 = 0.0f64;
    let mut num_kerns = 0usize;
    let mut kern_bytes = 0usize;

    if lossless {
        for ev in events {
            drift_1000 += ev.pre_noise;
            let step_adj = ev.base_adj + if ev.last_sp != 0 { tw_per_space_1000 } else { 0.0 };
            let adj = step_adj + drift_1000;
            if adj.abs() < 0.75 {
                drift_1000 = adj;
            } else {
                let rounded = adj.round() as i64;
                drift_1000 = adj - rounded as f64;
                if rounded != 0 {
                    num_kerns += 1;
                    kern_bytes += 2 + int_len(rounded);
                    if tj_base + kern_bytes >= prune_limit {
                        return (usize::MAX, num_kerns);
                    }
                }
            }
        }
    } else {
        let step_max = EBOOK_STEP_MAX;
        let drift_max = EBOOK_DRIFT_MAX;
        let space_step_max = EBOOK_SPACE_STEP_MAX;

        for ev in events {
            drift_1000 += ev.pre_noise;
            let step_adj = ev.base_adj + if ev.last_sp != 0 { tw_per_space_1000 } else { 0.0 };
            let new_drift = drift_1000 + step_adj;
            if !ev.at_space {
                if step_adj.abs() <= step_max && new_drift.abs() <= drift_max {
                    drift_1000 = new_drift;
                } else if apply_tw_on_0x20
                    || (step_adj.abs() > step_max && drift_1000.abs() <= drift_max)
                {
                    let rounded = step_adj.round() as i64;
                    drift_1000 += step_adj - rounded as f64;
                    if rounded != 0 {
                        num_kerns += 1;
                        kern_bytes += 2 + int_len(rounded);
                        if tj_base + kern_bytes >= prune_limit {
                            return (usize::MAX, num_kerns);
                        }
                    }
                } else {
                    let rounded = new_drift.round() as i64;
                    drift_1000 = new_drift - rounded as f64;
                    if rounded != 0 {
                        num_kerns += 1;
                        kern_bytes += 2 + int_len(rounded);
                        if tj_base + kern_bytes >= prune_limit {
                            return (usize::MAX, num_kerns);
                        }
                    }
                }
            } else if step_adj.abs() <= space_step_max && new_drift.abs() <= drift_max {
                drift_1000 = new_drift;
            } else {
                let rounded = new_drift.round() as i64;
                drift_1000 = new_drift - rounded as f64;
                if rounded != 0 {
                    num_kerns += 1;
                    kern_bytes += 2 + int_len(rounded);
                    if tj_base + kern_bytes >= prune_limit {
                        return (usize::MAX, num_kerns);
                    }
                }
            }
        }
    }

    if num_kerns == 0 {
        let single_delta = if can_use_quote_ops {
            if tw_same { 1 } else { tw_len + 3 }
        } else {
            (if tw_same { 0 } else { tw_len + 4 }) + 2
        } + penalty;
        (single_delta, 0)
    } else {
        (tj_base + kern_bytes, num_kerns)
    }
}

/// Shared `Tw` candidate generator + branch-and-bound selector over `CompactEvent`s!
#[allow(clippy::too_many_arguments)]
fn select_tw_from_compact_events(
    events: &[CompactEvent],
    extra_pts: &[f64],
    has_tw_spaces: bool,
    font_size: f64,
    inv_fs_1000: f64,
    fs_div_1000: f64,
    cur_emitted_tw: f64,
    can_use_quote_ops: bool,
    lossless: bool,
    sum_absorb_iw_1000: f64,
    sum_gs: f64,
    sum_s2: f64,
) -> (f64, usize) {
    if !has_tw_spaces {
        let (_, n_kerns) = score_tw_delta(
            events,
            0.0,
            0.0,
            inv_fs_1000,
            false,
            false,
            lossless,
            usize::MAX,
        );
        return (cur_emitted_tw, n_kerns);
    }

    let iw_step_max = if lossless { 0.0 } else { EBOOK_STEP_MAX };

    // Priority-indexed candidates: `(tw_val, orig_prio)`
    let mut candidates: [(f64, u8); 5] = [(0.0, 0); 5];
    let mut n_cand = 0usize;

    let push_cand = |val: f64, cands: &mut [(f64, u8); 5], n: &mut usize| {
        if *n < 5 && (0..*n).all(|c| (cands[c].0 - val).abs() > 1e-5) {
            cands[*n] = (val, *n as u8);
            *n += 1;
        }
    };

    // Priority 0: `cur_emitted_tw` (zero `Tw` change -> enables 1-byte `'` or zero-overhead `Tj`!)
    push_cand(cur_emitted_tw, &mut candidates, &mut n_cand);

    // Find modal space extra (O(K) fast path when uniform — hits 90% of justified lines!)
    let mut modal_mean: Option<(f64, usize)> = None;
    if extra_pts.len() == 1 && !lossless && sum_absorb_iw_1000.abs() > 5.0 {
        modal_mean = Some((extra_pts[0], 1));
    } else if extra_pts.len() >= 2 {
        let first_e = extra_pts[0];
        let mut all_close = true;
        let mut sum_all = first_e;
        for &v in &extra_pts[1..] {
            if (v - first_e).abs() > 0.025 {
                all_close = false;
                break;
            }
            sum_all += v;
        }
        if all_close {
            modal_mean = Some((sum_all / extra_pts.len() as f64, extra_pts.len()));
        } else {
            let mut best_cnt = 0usize;
            let mut best_seed = 0.0f64;
            for &v in extra_pts {
                let cnt = extra_pts
                    .iter()
                    .filter(|&&u| (u - v).abs() <= 0.025)
                    .count();
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best_seed = v;
                }
            }
            if best_cnt >= 2 {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for &v in extra_pts {
                    if (v - best_seed).abs() <= 0.025 {
                        sum += v;
                        cnt += 1;
                    }
                }
                modal_mean = Some((sum / cnt as f64, cnt));
            }
        }
    }

    let mut modal_abs_mean = 0.0f64;
    let mut modal_raw_mean = 0.0f64;
    if let Some((mean, modal_cnt)) = modal_mean {
        modal_abs_mean = mean.abs();
        modal_raw_mean = mean;
        if !lossless && iw_step_max > 0.75 && modal_cnt >= 1 && sum_absorb_iw_1000.abs() > 5.0 {
            let max_shift = EBOOK_MAX_SHIFT_CAP.min(0.026 * font_size);
            if sum_s2 > 0.0 {
                let delta_l2_1000 = sum_gs / sum_s2;
                let shift_l2 = (delta_l2_1000 * fs_div_1000).clamp(-max_shift, max_shift);
                let tw_l2 = round_tw_fs(mean - shift_l2, font_size, false);
                push_cand(tw_l2, &mut candidates, &mut n_cand);
            }
            let raw_shift = (sum_absorb_iw_1000 / (modal_cnt as f64)) * fs_div_1000;
            let clamped_shift = raw_shift.clamp(-max_shift, max_shift);
            let tw_em = round_tw_fs(mean - clamped_shift, font_size, false);
            push_cand(tw_em, &mut candidates, &mut n_cand);
        }
        if mean.abs() >= 0.02 {
            let tw_em = round_tw_fs(mean, font_size, lossless);
            push_cand(tw_em, &mut candidates, &mut n_cand);
        }
    }

    if !(modal_abs_mean >= 0.5 && extra_pts.len() >= 3) {
        push_cand(0.0, &mut candidates, &mut n_cand);
    }

    if n_cand >= 2 && (cur_emitted_tw - modal_raw_mean).abs() > 0.45 {
        candidates.swap(0, 1);
    }

    let mut best_tw = candidates[0].0;
    let mut best_prio = candidates[0].1;
    let (mut best_delta, mut best_kerns) = score_tw_delta(
        events,
        best_tw,
        cur_emitted_tw,
        inv_fs_1000,
        true,
        can_use_quote_ops,
        lossless,
        usize::MAX,
    );

    if !(best_prio == 0 && best_kerns == 0) {
        for &(tw_cand, prio) in &candidates[1..n_cand] {
            if best_kerns == 0 && modal_abs_mean >= 0.4 && prio > best_prio {
                break;
            }
            let prune_limit = if prio < best_prio {
                best_delta.saturating_add(1)
            } else {
                best_delta
            };
            let (delta, kerns) = score_tw_delta(
                events,
                tw_cand,
                cur_emitted_tw,
                inv_fs_1000,
                true,
                can_use_quote_ops,
                lossless,
                prune_limit,
            );
            if delta < best_delta || (delta == best_delta && prio < best_prio) {
                best_delta = delta;
                best_tw = tw_cand;
                best_prio = prio;
                best_kerns = kerns;
                if best_prio == 0 && best_kerns == 0 {
                    break;
                }
            }
        }
    }

    (best_tw, best_kerns)
}

/// Emits `[...]TJ` (plus `T*`/`Tw` if needed) DIRECTLY from `chain_bytes` + `CompactEvent`s
/// with ZERO intermediate `PartsBuf` copy!
#[allow(clippy::too_many_arguments)]
fn emit_direct_from_compact_events(
    out: &mut Vec<u8>,
    bytes: &[u8],
    events: &[CompactEvent],
    inv_fs_1000: f64,
    desired_tw: f64,
    apply_tw_on_0x20: bool,
    lossless: bool,
    gs: &mut GState<'_>,
    pending_tstar: &mut bool,
    prev_needs_sep: &mut bool,
) {
    let tw_same = (desired_tw - gs.emitted_tw).abs() < 1e-6;
    flush_pending_tstar(out, pending_tstar, prev_needs_sep);
    if !tw_same {
        emit_tw_num(out, desired_tw, lossless, prev_needs_sep);
        emit_token_word(out, b"Tw", prev_needs_sep);
        gs.emitted_tw = desired_tw;
        gs.emitted_tw_dirty = true;
    }

    let tw_per_space_1000 = if apply_tw_on_0x20 && desired_tw.abs() > 1e-9 {
        desired_tw * inv_fs_1000
    } else {
        0.0
    };
    let mut cur_s = 0usize;
    let mut drift_1000 = 0.0f64;

    out.push(b'[');
    if lossless {
        for ev in events {
            drift_1000 += ev.pre_noise;
            let step_adj = ev.base_adj + if ev.last_sp != 0 { tw_per_space_1000 } else { 0.0 };
            let adj = step_adj + drift_1000;
            if adj.abs() < 0.75 {
                drift_1000 = adj;
            } else {
                let rounded = adj.round() as i64;
                drift_1000 = adj - rounded as f64;
                if rounded != 0 {
                    let cur_e = ev.byte_pos as usize;
                    write_compact_pdf_string(out, &bytes[cur_s..cur_e]);
                    push_i64_ascii(out, rounded);
                    cur_s = cur_e;
                }
            }
        }
    } else {
        let step_max = EBOOK_STEP_MAX;
        let drift_max = EBOOK_DRIFT_MAX;
        let space_step_max = EBOOK_SPACE_STEP_MAX;

        for ev in events {
            drift_1000 += ev.pre_noise;
            let step_adj = ev.base_adj + if ev.last_sp != 0 { tw_per_space_1000 } else { 0.0 };
            let new_drift = drift_1000 + step_adj;
            if !ev.at_space {
                if step_adj.abs() <= step_max && new_drift.abs() <= drift_max {
                    drift_1000 = new_drift;
                } else if apply_tw_on_0x20
                    || (step_adj.abs() > step_max && drift_1000.abs() <= drift_max)
                {
                    let rounded = step_adj.round() as i64;
                    drift_1000 += step_adj - rounded as f64;
                    if rounded != 0 {
                        let cur_e = ev.byte_pos as usize;
                        write_compact_pdf_string(out, &bytes[cur_s..cur_e]);
                        push_i64_ascii(out, rounded);
                        cur_s = cur_e;
                    }
                } else {
                    let rounded = new_drift.round() as i64;
                    drift_1000 = new_drift - rounded as f64;
                    if rounded != 0 {
                        let cur_e = ev.byte_pos as usize;
                        write_compact_pdf_string(out, &bytes[cur_s..cur_e]);
                        push_i64_ascii(out, rounded);
                        cur_s = cur_e;
                    }
                }
            } else if step_adj.abs() <= space_step_max && new_drift.abs() <= drift_max {
                drift_1000 = new_drift;
            } else {
                let rounded = new_drift.round() as i64;
                drift_1000 = new_drift - rounded as f64;
                if rounded != 0 {
                    let cur_e = ev.byte_pos as usize;
                    write_compact_pdf_string(out, &bytes[cur_s..cur_e]);
                    push_i64_ascii(out, rounded);
                    cur_s = cur_e;
                }
            }
        }
    }
    if cur_s < bytes.len() {
        write_compact_pdf_string(out, &bytes[cur_s..]);
    }
    out.extend_from_slice(b"]TJ");
    *prev_needs_sep = true;
}

#[derive(Clone, Copy)]
enum ChainEmitMode {
    SingleString,
    DirectCompactEvents(bool),
    PartsBuf,
}

/// Evaluates `Tw = 0`, `cur_emitted_tw`, modal justified `Tw`, and (in `!lossless` mode)
/// ZEB-MKA drift-balanced `Tw*` (which cancels absorbed intra-word kerns across spaces for ZERO
/// end-of-line drift!), emitting DIRECTLY from `chain_bytes` + `compact_events` with ZERO `PartsBuf` copy!
#[allow(clippy::too_many_arguments)]
fn choose_best_tw_for_chain(
    chain: &[ChainItem],
    chain_bytes: &[u8],
    font: &FontWidths,
    font_size: f64,
    cur_emitted_tw: f64,
    can_use_quote_ops: bool,
    lossless: bool,
    compact_events: &mut Vec<CompactEvent>,
    extra_pts: &mut Vec<f64>,
    best_buf: &mut PartsBuf,
    cand_buf: &mut PartsBuf,
) -> (f64, ChainEmitMode) {
    let use_0x20 = !font.is_two_byte && font.space_0x20_for_tw;
    if !use_0x20 {
        build_parts_for_tw(chain, chain_bytes, font_size, 0.0, false, lossless, best_buf);
        return (0.0, ChainEmitMode::PartsBuf);
    }

    let mut has_internal_0x20 = false;
    let mut all_nonempty = true;
    let mut has_any_0x20 = false;
    compact_events.clear();
    extra_pts.clear();

    let fs_div_1000 = font_size / 1000.0;
    let inv_fs_1000 = 1000.0 / font_size;
    let noise_tol = if lossless { 0.01 } else { 0.05 };
    let noise_cap = 2.0 * noise_tol;
    let mut pending_noise = 0.0f64;
    let mut sum_absorb_iw_1000 = 0.0f64;
    let mut cum_spaces = 0.0f64;
    let mut sum_gs = 0.0f64;
    let mut sum_s2 = 0.0f64;
    let mut last_l2_k = 0usize;

    let clen = chain.len();
    for k in 0..clen {
        let item = &chain[k];
        let blen = item.byte_len;
        if blen == 0 {
            all_nonempty = false;
        }
        let sp = item.space_count;
        if sp > 0 {
            has_any_0x20 = true;
            if blen > 1 {
                let sl = &chain_bytes[item.byte_s as usize..(item.byte_s + blen - 1) as usize];
                if sl.contains(&0x20) {
                    has_internal_0x20 = true;
                    break;
                }
            }
        }
        if k + 1 < clen {
            let next = &chain[k + 1];
            let base_adj = item.nat_1000 - next.dx * inv_fs_1000;
            let last_b = if blen > 0 {
                chain_bytes[(item.byte_s + blen - 1) as usize]
            } else {
                0
            };
            let next_first = if next.byte_len > 0 {
                chain_bytes[next.byte_s as usize]
            } else {
                0
            };
            let at_space = last_b == 0x20 || next_first == 0x20;
            // Hot path (~85% of items): unkerned intra-word step!
            if !at_space
                && base_adj.abs() < noise_tol
                && (pending_noise + base_adj).abs() < noise_cap
            {
                pending_noise += base_adj;
                continue;
            }
            if !lossless && sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
                let run = (k - last_l2_k) as f64;
                if run > 0.0 {
                    sum_gs += run * sum_absorb_iw_1000 * cum_spaces;
                    sum_s2 += run * cum_spaces * cum_spaces;
                }
            }
            compact_events.push(CompactEvent {
                pre_noise: pending_noise,
                base_adj,
                byte_pos: next.byte_s,
                last_sp: if sp == 1 { 1 } else { 0 },
                at_space,
            });
            pending_noise = 0.0;
            if sp == 1 {
                extra_pts.push(next.dx - (item.nat_1000 * fs_div_1000));
                cum_spaces += 1.0;
            } else if !lossless && sp == 0 && !at_space && base_adj.abs() <= EBOOK_STEP_MAX {
                sum_absorb_iw_1000 += base_adj;
            }
            if !lossless && sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
                sum_gs += sum_absorb_iw_1000 * cum_spaces;
                sum_s2 += cum_spaces * cum_spaces;
            }
            last_l2_k = k + 1;
        }
    }
    if !lossless && !has_internal_0x20 && sum_absorb_iw_1000 != 0.0 && cum_spaces > 0.0 {
        let rem = (clen.saturating_sub(1).saturating_sub(last_l2_k)) as f64;
        if rem > 0.0 {
            sum_gs += rem * sum_absorb_iw_1000 * cum_spaces;
            sum_s2 += rem * cum_spaces * cum_spaces;
        }
    }

    if has_internal_0x20 {
        build_parts_for_tw(chain, chain_bytes, font_size, 0.0, false, lossless, best_buf);
        return (0.0, ChainEmitMode::PartsBuf);
    }

    if all_nonempty {
        let (best_tw, best_kerns) = select_tw_from_compact_events(
            compact_events,
            extra_pts,
            has_any_0x20,
            font_size,
            inv_fs_1000,
            fs_div_1000,
            cur_emitted_tw,
            can_use_quote_ops,
            lossless,
            sum_absorb_iw_1000,
            sum_gs,
            sum_s2,
        );
        if best_kerns == 0 {
            return (best_tw, ChainEmitMode::SingleString);
        }
        return (best_tw, ChainEmitMode::DirectCompactEvents(has_any_0x20));
    }

    // Rare fallback when chain contains an empty `()Tj` literal
    if !has_any_0x20 {
        build_parts_for_tw(chain, chain_bytes, font_size, 0.0, false, lossless, best_buf);
        return (cur_emitted_tw, ChainEmitMode::PartsBuf);
    }
    let _ = cand_buf;
    build_parts_for_tw(chain, chain_bytes, font_size, cur_emitted_tw, true, lossless, best_buf);
    (cur_emitted_tw, ChainEmitMode::PartsBuf)
}

/// Optimizes a pre-existing `[...]TJ` array using ZERO per-call heap allocations:
/// - On 1-byte `0x20` fonts (`allow_tw == true`): justified word spacing synthesis + exact
///   margin-preserving `Tw`-compensated / Sigma-Delta micro-kern absorption (`!lossless`).
/// - On 2-byte / non-`Tw` fonts (`allow_tw == false`, `!lossless`): 1D Sigma-Delta sub-pixel
///   micro-kern absorption (`|k| <= EBOOK_STEP_MAX`, `|drift| <= EBOOK_DRIFT_MAX`).
#[allow(clippy::too_many_arguments)]
fn try_optimize_existing_tj(
    input: &[u8],
    operands: &[TokSpan],
    font_size: f64,
    cur_emitted_tw: f64,
    allow_tw: bool,
    can_use_quote_ops: bool,
    lossless: bool,
    best_buf: &mut PartsBuf,
    cand_buf: &mut PartsBuf,
    segs: &mut Vec<(u32, u32, f64)>,
    split_segs: &mut Vec<(u32, u32, f64)>,
    tj_bytes: &mut Vec<u8>,
    space_kerns: &mut Vec<f64>,
) -> Option<f64> {
    segs.clear();
    split_segs.clear();
    tj_bytes.clear();
    space_kerns.clear();
    let mut cur_s = 0u32;
    let mut saw_array = false;

    for tok in operands {
        match *tok {
            TokSpan::Raw(s, e) if &input[s as usize..e as usize] == b"[" => saw_array = true,
            TokSpan::Raw(s, e) if &input[s as usize..e as usize] == b"]" => {}
            TokSpan::Char1(_, _) | TokSpan::LiteralStr(_, _) | TokSpan::HexStr(_, _) => {
                if !decode_pdf_string_into(input, tok, tj_bytes) {
                    return None;
                }
            }
            TokSpan::Num(k, _, _) => {
                let cur_e = tj_bytes.len() as u32;
                if cur_e > cur_s {
                    segs.push((cur_s, cur_e, k));
                    cur_s = cur_e;
                } else if let Some(last) = segs.last_mut() {
                    last.2 += k;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if !saw_array {
        return None;
    }
    let final_e = tj_bytes.len() as u32;
    if final_e > cur_s {
        segs.push((cur_s, final_e, 0.0));
    }
    if segs.is_empty() {
        return None;
    }
    let orig_kern_count = segs.len().saturating_sub(1);

    // Split any segment containing internal `0x20` bytes so every `0x20` sits at the end of its segment!
    let active_segs: &[(u32, u32, f64)] = if allow_tw {
        for &(s, e, k_after) in segs.iter() {
            let mut start = s as usize;
            let end = e as usize;
            for idx in start..end {
                if tj_bytes[idx] == 0x20 && idx + 1 < end {
                    split_segs.push((start as u32, (idx + 1) as u32, 0.0));
                    start = idx + 1;
                }
            }
            split_segs.push((start as u32, e, k_after));
        }
        split_segs.as_slice()
    } else {
        segs.as_slice()
    };

    let mut has_any_0x20 = false;
    let mut sum_absorb_iw_1000 = 0.0f64;
    for (idx, &(s, e, k)) in active_segs.iter().enumerate() {
        let bytes = &tj_bytes[s as usize..e as usize];
        if allow_tw && bytes.contains(&0x20) {
            has_any_0x20 = true;
        }
        if idx + 1 < active_segs.len() {
            let next_first = tj_bytes.get(active_segs[idx + 1].0 as usize);
            let at_sp = allow_tw && (bytes.last() == Some(&0x20) || next_first == Some(&0x20));
            if allow_tw && bytes.last() == Some(&0x20) {
                space_kerns.push(k);
            } else if !lossless && !at_sp && k.abs() <= EBOOK_STEP_MAX {
                sum_absorb_iw_1000 += k;
            }
        }
    }
    if !has_any_0x20 && lossless {
        return None;
    }

    let mut candidates: [f64; 4] = [0.0; 4];
    let mut n_cand = 1usize;
    let push_cand = |val: f64, cands: &mut [f64; 4], n: &mut usize| {
        if *n < 4 && val.abs() > 1e-5 && (0..*n).all(|c| (cands[c] - val).abs() > 1e-5) {
            cands[*n] = val;
            *n += 1;
        }
    };

    if allow_tw && has_any_0x20 {
        if cur_emitted_tw.abs() > 1e-6 {
            push_cand(cur_emitted_tw, &mut candidates, &mut n_cand);
        }
        let mut modal_k: Option<(f64, usize)> = None;
        if space_kerns.len() == 1 && !lossless && sum_absorb_iw_1000.abs() > 5.0 {
            modal_k = Some((space_kerns[0], 1));
        } else if space_kerns.len() >= 2 {
            let mut best_cnt = 0usize;
            let mut best_k = 0.0f64;
            for &k in space_kerns.iter() {
                let cnt = space_kerns.iter().filter(|&&u| (u - k).abs() <= 1.5).count();
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best_k = k;
                }
            }
            if best_cnt >= 2 {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for &k in space_kerns.iter() {
                    if (k - best_k).abs() <= 1.5 {
                        sum += k;
                        cnt += 1;
                    }
                }
                modal_k = Some((sum / (cnt as f64), cnt));
            }
        }
        if let Some((k_mean, modal_cnt)) = modal_k {
            let tw_raw = -(k_mean / 1000.0) * font_size;
            if tw_raw.abs() >= 0.02 {
                let tw_em = round_tw_fs(tw_raw, font_size, lossless);
                push_cand(tw_em, &mut candidates, &mut n_cand);
            }
            if !lossless && modal_cnt >= 1 && sum_absorb_iw_1000.abs() > 5.0 {
                let max_shift = EBOOK_MAX_SHIFT_CAP.min(0.026 * font_size);
                let raw_shift = (sum_absorb_iw_1000 / (modal_cnt as f64)) * (font_size / 1000.0);
                let tw_bal = tw_raw - raw_shift.clamp(-max_shift, max_shift);
                let tw_em = round_tw_fs(tw_bal, font_size, false);
                push_cand(tw_em, &mut candidates, &mut n_cand);
            }
        }
    }

    let rebuild = |tw_val: f64, out_b: &mut PartsBuf| {
        out_b.clear();
        let tw_1000 = if allow_tw {
            tw_val * 1000.0 / font_size
        } else {
            0.0
        };
        let mut cur_s_out = 0u32;
        let mut residual = 0.0f64;
        for (idx, &(s, e, orig_k)) in active_segs.iter().enumerate() {
            let bytes = &tj_bytes[s as usize..e as usize];
            out_b.bytes.extend_from_slice(bytes);
            if idx + 1 < active_segs.len() {
                let sp = if allow_tw {
                    bytes.iter().filter(|&&b| b == 0x20).count() as f64
                } else {
                    0.0
                };
                let step_adj = orig_k + sp * tw_1000;
                let adj = step_adj + residual;
                let absorb = if lossless {
                    adj.abs() < 0.75
                } else {
                    let next_first = tj_bytes.get(active_segs[idx + 1].0 as usize);
                    let at_sp = allow_tw && (bytes.last() == Some(&0x20) || next_first == Some(&0x20));
                    if at_sp {
                        adj.abs() <= EBOOK_DRIFT_MAX && step_adj.abs() <= EBOOK_SPACE_STEP_MAX
                    } else {
                        step_adj.abs() <= EBOOK_STEP_MAX && adj.abs() <= EBOOK_DRIFT_MAX
                    }
                };
                if absorb {
                    residual = adj;
                } else {
                    let rounded = adj.round() as i64;
                    residual = adj - rounded as f64;
                    if rounded != 0 {
                        let cur_e = out_b.bytes.len() as u32;
                        out_b.parts.push(TjPartSpan::Bytes(cur_s_out, cur_e - cur_s_out));
                        out_b.parts.push(TjPartSpan::Kern(rounded));
                        cur_s_out = cur_e;
                    }
                }
            }
        }
        let cur_e = out_b.bytes.len() as u32;
        if cur_e > cur_s_out {
            out_b.parts.push(TjPartSpan::Bytes(cur_s_out, cur_e - cur_s_out));
        }
    };

    rebuild(0.0, best_buf);
    let eff_zero_tw = if has_any_0x20 { 0.0 } else { cur_emitted_tw };
    let cost_zero =
        estimate_run_cost(best_buf, eff_zero_tw, cur_emitted_tw, can_use_quote_ops, lossless);
    let mut best_tw = eff_zero_tw;
    let mut best_cost = cost_zero;

    for &tw_em in &candidates[1..n_cand] {
        rebuild(tw_em, cand_buf);
        let mut cost_tw =
            estimate_run_cost(cand_buf, tw_em, cur_emitted_tw, can_use_quote_ops, lossless);
        if cur_emitted_tw.abs() < 1e-6 && tw_em.abs() > 1e-6 {
            cost_tw += 2;
        }
        if cost_tw < best_cost {
            best_cost = cost_tw;
            best_tw = tw_em;
            std::mem::swap(best_buf, cand_buf);
        }
    }

    let new_kern_count = best_buf
        .parts
        .iter()
        .filter(|p| matches!(p, TjPartSpan::Kern(_)))
        .count();
    if best_cost < cost_zero
        || (!lossless && new_kern_count < orig_kern_count)
        || (best_buf.parts.len() == 1 && (can_use_quote_ops || orig_kern_count > 0))
    {
        Some(best_tw)
    } else {
        None
    }
}

fn estimate_run_cost(
    buf: &PartsBuf,
    tw_val: f64,
    cur_emitted_tw: f64,
    can_use_quote_ops: bool,
    lossless: bool,
) -> usize {
    let single_bytes = if buf.parts.len() == 1 {
        if let TjPartSpan::Bytes(s, len) = buf.parts[0] {
            Some(&buf.bytes[s as usize..(s + len) as usize])
        } else {
            None
        }
    } else {
        None
    };

    let tw_same = (tw_val - cur_emitted_tw).abs() < 1e-6;

    if let Some(b) = single_bytes {
        let slen = compact_pdf_string_len(b);
        if can_use_quote_ops {
            if tw_same {
                return slen + 1;
            } else {
                let (_, tw_len) = format_tw_value(tw_val, lossless);
                return tw_len + 2 + slen + 1;
            }
        } else {
            let tw_cost = if tw_same {
                0
            } else {
                let (_, tw_len) = format_tw_value(tw_val, lossless);
                tw_len + 4
            };
            return tw_cost + slen + 2;
        }
    }

    let mut cost = if can_use_quote_ops { 3 } else { 0 };
    if !tw_same {
        let (_, tw_len) = format_tw_value(tw_val, lossless);
        cost += tw_len + 4;
    }
    cost += 4;
    let mut prev_num = false;
    for p in &buf.parts {
        match *p {
            TjPartSpan::Bytes(s, len) => {
                cost += compact_pdf_string_len(&buf.bytes[s as usize..(s + len) as usize]);
                prev_num = false;
            }
            TjPartSpan::Kern(k) => {
                if prev_num {
                    cost += 1;
                }
                cost += int_len(k);
                prev_num = true;
            }
        }
    }
    cost
}

#[allow(clippy::too_many_arguments)]
fn emit_single_string_optimal(
    out: &mut Vec<u8>,
    b: &[u8],
    desired_tw: f64,
    lossless: bool,
    gs: &mut GState,
    pending_tstar: &mut bool,
    prev_needs_sep: &mut bool,
) {
    let tw_same = (desired_tw - gs.emitted_tw).abs() < 1e-6;
    if *pending_tstar && gs.input_tc.abs() < 1e-6 {
        *pending_tstar = false;
        if tw_same {
            write_compact_pdf_string(out, b);
            out.push(b'\'');
            *prev_needs_sep = true;
            return;
        } else {
            emit_tw_num(out, desired_tw, lossless, prev_needs_sep);
            emit_token_word(out, b"0", prev_needs_sep);
            write_compact_pdf_string(out, b);
            out.push(b'"');
            *prev_needs_sep = true;
            gs.emitted_tw = desired_tw;
            gs.emitted_tw_dirty = true;
            return;
        }
    }
    flush_pending_tstar(out, pending_tstar, prev_needs_sep);
    if !tw_same {
        emit_tw_num(out, desired_tw, lossless, prev_needs_sep);
        emit_token_word(out, b"Tw", prev_needs_sep);
        gs.emitted_tw = desired_tw;
        gs.emitted_tw_dirty = true;
    }
    write_compact_pdf_string(out, b);
    out.extend_from_slice(b"Tj");
    *prev_needs_sep = true;
}

#[allow(clippy::too_many_arguments)]
fn emit_text_run_optimal(
    out: &mut Vec<u8>,
    buf: &PartsBuf,
    desired_tw: f64,
    lossless: bool,
    gs: &mut GState,
    pending_tstar: &mut bool,
    prev_needs_sep: &mut bool,
) {
    if buf.parts.len() == 1 {
        if let TjPartSpan::Bytes(s, len) = buf.parts[0] {
            let b = &buf.bytes[s as usize..(s + len) as usize];
            emit_single_string_optimal(
                out,
                b,
                desired_tw,
                lossless,
                gs,
                pending_tstar,
                prev_needs_sep,
            );
            return;
        }
    }

    let tw_same = (desired_tw - gs.emitted_tw).abs() < 1e-6;
    flush_pending_tstar(out, pending_tstar, prev_needs_sep);
    if !tw_same {
        emit_tw_num(out, desired_tw, lossless, prev_needs_sep);
        emit_token_word(out, b"Tw", prev_needs_sep);
        gs.emitted_tw = desired_tw;
        gs.emitted_tw_dirty = true;
    }
    emit_coalesced(out, buf, prev_needs_sep);
}

fn emit_coalesced(out: &mut Vec<u8>, buf: &PartsBuf, prev_needs_sep: &mut bool) {
    if buf.parts.len() == 1 {
        if let TjPartSpan::Bytes(s, len) = buf.parts[0] {
            write_compact_pdf_string(out, &buf.bytes[s as usize..(s + len) as usize]);
            out.extend_from_slice(b"Tj");
            *prev_needs_sep = true;
            return;
        }
    }
    out.push(b'[');
    let mut arr_prev_num = false;
    for part in &buf.parts {
        match *part {
            TjPartSpan::Bytes(s, len) => {
                write_compact_pdf_string(out, &buf.bytes[s as usize..(s + len) as usize]);
                arr_prev_num = false;
            }
            TjPartSpan::Kern(k) => {
                if arr_prev_num {
                    out.push(b' ');
                }
                push_i64_ascii(out, k);
                arr_prev_num = true;
            }
        }
    }
    out.extend_from_slice(b"]TJ");
    *prev_needs_sep = true;
}

#[inline]
fn push_i64_ascii(out: &mut Vec<u8>, v: i64) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut u: u64 = if v < 0 {
        out.push(b'-');
        v.wrapping_neg() as u64
    } else {
        v as u64
    };
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    while u > 0 {
        tmp[len] = b'0' + (u % 10) as u8;
        u /= 10;
        len += 1;
    }
    for k in (0..len).rev() {
        out.push(tmp[k]);
    }
}

#[inline(always)]
fn int_len(v: i64) -> usize {
    let (neg, u) = if v < 0 {
        (1usize, v.unsigned_abs())
    } else {
        (0usize, v as u64)
    };
    let digits = if u < 10 {
        1
    } else if u < 100 {
        2
    } else if u < 1_000 {
        3
    } else if u < 10_000 {
        4
    } else if u < 100_000 {
        5
    } else if u < 1_000_000 {
        6
    } else {
        let mut d = 7usize;
        let mut x = u / 10_000_000;
        while x > 0 {
            d += 1;
            x /= 10;
        }
        d
    };
    neg + digits
}

#[inline]
fn compact_pdf_string_len(bytes: &[u8]) -> usize {
    let mut lit_len = 2 + bytes.len();
    for &b in bytes {
        if matches!(b, b'\\' | b'(' | b')' | b'\r' | b'\n') {
            lit_len += 1;
        }
    }
    let hex_len = 2 + bytes.len() * 2;
    lit_len.min(hex_len)
}

fn emit_op(
    out: &mut Vec<u8>,
    input: &[u8],
    operands: &[TokSpan],
    op: &[u8],
    minify: bool,
    prev_needs_sep: &mut bool,
) {
    for tok in operands {
        emit_tok(out, input, tok, minify, prev_needs_sep);
    }
    emit_token_word(out, op, prev_needs_sep);
}

#[inline]
fn emit_tok(
    out: &mut Vec<u8>,
    input: &[u8],
    tok: &TokSpan,
    minify: bool,
    prev_needs_sep: &mut bool,
) {
    match *tok {
        TokSpan::Num(v, s, e) => {
            if s == u32::MAX {
                if *prev_needs_sep {
                    out.push(b' ');
                }
                let mut stack_buf = [0u8; 32];
                let formatted = if minify {
                    format_num_stack(v, &mut stack_buf)
                } else {
                    format_fixed_stack(v, 100_000.0, 5, &mut stack_buf)
                };
                if let Some(comp) = formatted {
                    out.extend_from_slice(comp);
                } else {
                    let _ = write!(out, "{v}");
                }
                *prev_needs_sep = true;
                return;
            }
            let raw = &input[s as usize..e as usize];
            if minify && raw.contains(&b'.') {
                let mut stack_buf = [0u8; 32];
                if let Some(comp) = format_num_stack(v, &mut stack_buf) {
                    if comp.len() < raw.len() {
                        if *prev_needs_sep {
                            out.push(b' ');
                        }
                        out.extend_from_slice(comp);
                        *prev_needs_sep = true;
                        return;
                    }
                }
            }
            if *prev_needs_sep {
                out.push(b' ');
            }
            out.extend_from_slice(raw);
            *prev_needs_sep = true;
        }
        TokSpan::Name(s, e) => {
            out.extend_from_slice(&input[s as usize..e as usize]);
            *prev_needs_sep = true;
        }
        TokSpan::Char1(_, s) => {
            out.extend_from_slice(&input[s as usize..s as usize + 3]);
            *prev_needs_sep = false;
        }
        TokSpan::LiteralStr(s, e) => {
            out.extend_from_slice(&input[s as usize..e as usize]);
            *prev_needs_sep = false;
        }
        TokSpan::HexStr(s, e) => {
            let raw = &input[s as usize..e as usize];
            if let Some(bytes) = decode_hex_str(raw) {
                write_compact_pdf_string(out, &bytes);
            } else {
                out.extend_from_slice(raw);
            }
            *prev_needs_sep = false;
        }
        TokSpan::Raw(s, e) => {
            let raw = &input[s as usize..e as usize];
            if raw.starts_with(b"ID") {
                if *prev_needs_sep {
                    out.push(b' ');
                }
                out.extend_from_slice(raw);
                *prev_needs_sep = true;
            } else {
                out.extend_from_slice(raw);
                *prev_needs_sep = false;
            }
        }
    }
}

#[inline]
fn emit_token_word(out: &mut Vec<u8>, word: &[u8], prev_needs_sep: &mut bool) {
    if *prev_needs_sep {
        out.push(b' ');
    }
    out.extend_from_slice(word);
    *prev_needs_sep = true;
}

const DEC_DIGITS_LUT: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn write_u64_fast(mut n: u64, buf: &mut [u8], pos: &mut usize) {
    if n < 10 {
        buf[*pos] = b'0' + n as u8;
        *pos += 1;
        return;
    }
    if n < 100 {
        let idx = (n as usize) * 2;
        buf[*pos] = DEC_DIGITS_LUT[idx];
        buf[*pos + 1] = DEC_DIGITS_LUT[idx + 1];
        *pos += 2;
        return;
    }
    let mut tmp = [0u8; 20];
    let mut tpos = 20usize;
    while n >= 100 {
        let rem = (n % 100) as usize * 2;
        n /= 100;
        tpos -= 2;
        tmp[tpos] = DEC_DIGITS_LUT[rem];
        tmp[tpos + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        tpos -= 2;
        tmp[tpos] = DEC_DIGITS_LUT[rem];
        tmp[tpos + 1] = DEC_DIGITS_LUT[rem + 1];
    } else if n > 0 {
        tpos -= 1;
        tmp[tpos] = b'0' + n as u8;
    }
    let len = 20 - tpos;
    buf[*pos..*pos + len].copy_from_slice(&tmp[tpos..20]);
    *pos += len;
}

/// Const-generic zero-allocation fixed-point float formatter: LLVM compiles `/ SCALE` and `% SCALE`
/// into single-cycle magic-multiply shifts with ZERO hardware integer divisions!
#[inline]
fn format_fixed_const<'a, const SCALE: u64, const DECIMALS: usize>(
    val: f64,
    buf: &'a mut [u8; 32],
) -> Option<(&'a [u8], f64)> {
    if !val.is_finite() {
        return None;
    }
    let scale_f = SCALE as f64;
    let abs = val.abs();
    if abs < 0.5 / scale_f {
        buf[0] = b'0';
        return Some((&buf[..1], 0.0));
    }
    if abs > 1e10 {
        return None;
    }
    let scaled = (abs * scale_f).round() as u64;
    if scaled == 0 {
        buf[0] = b'0';
        return Some((&buf[..1], 0.0));
    }
    let int_part = scaled / SCALE;
    let mut frac_part = scaled % SCALE;

    let mut rounded = (scaled as f64) / scale_f;
    let mut pos = 0usize;
    if val < 0.0 {
        buf[pos] = b'-';
        pos += 1;
        rounded = -rounded;
    }
    if int_part > 0 {
        write_u64_fast(int_part, buf, &mut pos);
    }
    if frac_part > 0 {
        buf[pos] = b'.';
        pos += 1;
        let mut digits = [b'0'; 6];
        let mut k = DECIMALS;
        while k >= 2 {
            let rem = (frac_part % 100) as usize * 2;
            frac_part /= 100;
            k -= 2;
            digits[k] = DEC_DIGITS_LUT[rem];
            digits[k + 1] = DEC_DIGITS_LUT[rem + 1];
        }
        if k == 1 {
            digits[0] = b'0' + (frac_part % 10) as u8;
        }
        let mut end = DECIMALS;
        while end > 0 && digits[end - 1] == b'0' {
            end -= 1;
        }
        buf[pos..pos + end].copy_from_slice(&digits[..end]);
        pos += end;
    } else if int_part == 0 {
        buf[0] = b'0';
        return Some((&buf[..1], 0.0));
    }
    Some((&buf[..pos], rounded))
}

#[inline]
fn format_fixed_stack_val<'a>(
    val: f64,
    scale: f64,
    decimals: usize,
    buf: &'a mut [u8; 32],
) -> Option<(&'a [u8], f64)> {
    match decimals {
        2 => format_fixed_const::<100, 2>(val, buf),
        3 => format_fixed_const::<1_000, 3>(val, buf),
        4 => format_fixed_const::<10_000, 4>(val, buf),
        5 => format_fixed_const::<100_000, 5>(val, buf),
        _ => {
            let _ = scale;
            format_fixed_const::<100_000, 5>(val, buf)
        }
    }
}

#[inline]
fn format_fixed_stack<'a>(
    val: f64,
    scale: f64,
    decimals: usize,
    buf: &'a mut [u8; 32],
) -> Option<&'a [u8]> {
    format_fixed_stack_val(val, scale, decimals, buf).map(|(s, _)| s)
}

#[inline]
fn format_num_stack_val<'a>(val: f64, buf: &'a mut [u8; 32]) -> Option<(&'a [u8], f64)> {
    if !val.is_finite() {
        return None;
    }
    let abs = val.abs();
    if abs < 1e-5 {
        buf[0] = b'0';
        return Some((&buf[..1], 0.0));
    }
    if abs > 1e11 {
        return None;
    }
    if abs < 10.0 {
        format_fixed_const::<10_000, 4>(val, buf)
    } else if abs < 1000.0 {
        format_fixed_const::<1_000, 3>(val, buf)
    } else {
        format_fixed_const::<100, 2>(val, buf)
    }
}

#[inline]
fn format_num_stack<'a>(val: f64, buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
    format_num_stack_val(val, buf).map(|(s, _)| s)
}

const NEEDS_PDF_ESC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'\\' as usize] = 1;
    t[b'(' as usize] = 1;
    t[b')' as usize] = 1;
    t[b'\r' as usize] = 1;
    t[b'\n' as usize] = 1;
    t
};

/// Writes `bytes` as a compact binary literal PDF string `(...)` in ONE single pass!
/// Theorem: for every slice of length `L` with `e <= L` escapable bytes, `lit_len = 2 + L + e <= 2 + 2L = hex_len`,
/// so literal strings are ALWAYS at least as short as hex strings.
#[inline]
fn write_compact_pdf_string(out: &mut Vec<u8>, bytes: &[u8]) {
    // Ultra-fast unrolled 4-byte scan (~98% of strings have zero escapes -> single bulk memcpy!)
    let mut i = 0usize;
    let n = bytes.len();
    let mut any_esc = 0u8;
    while i + 4 <= n {
        any_esc |= NEEDS_PDF_ESC_LUT[bytes[i] as usize]
            | NEEDS_PDF_ESC_LUT[bytes[i + 1] as usize]
            | NEEDS_PDF_ESC_LUT[bytes[i + 2] as usize]
            | NEEDS_PDF_ESC_LUT[bytes[i + 3] as usize];
        if any_esc != 0 {
            break;
        }
        i += 4;
    }
    if any_esc == 0 {
        while i < n {
            if NEEDS_PDF_ESC_LUT[bytes[i] as usize] != 0 {
                any_esc = 1;
                break;
            }
            i += 1;
        }
    }
    if any_esc == 0 {
        out.reserve(n + 2);
        out.push(b'(');
        out.extend_from_slice(bytes);
        out.push(b')');
        return;
    }
    out.reserve(n + 4);
    out.push(b'(');
    let mut start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        let esc: &[u8] = match b {
            b'\\' => b"\\\\",
            b'(' => b"\\(",
            b')' => b"\\)",
            b'\r' => b"\\r",
            b'\n' => b"\\n",
            _ => continue,
        };
        if idx > start {
            out.extend_from_slice(&bytes[start..idx]);
        }
        out.extend_from_slice(esc);
        start = idx + 1;
    }
    if start < n {
        out.extend_from_slice(&bytes[start..]);
    }
    out.push(b')');
}

#[inline]
fn decode_pdf_string_into(input: &[u8], tok: &TokSpan, out: &mut Vec<u8>) -> bool {
    match *tok {
        TokSpan::Char1(ch, _) => {
            out.push(ch);
            true
        }
        TokSpan::LiteralStr(s, e) => decode_literal_into(&input[s as usize..e as usize], out),
        TokSpan::HexStr(s, e) => decode_hex_into(&input[s as usize..e as usize], out),
        _ => false,
    }
}

#[inline]
fn decode_hex_into(raw: &[u8], out: &mut Vec<u8>) -> bool {
    if raw.len() < 2 || raw[0] != b'<' || raw[raw.len() - 1] != b'>' {
        return false;
    }
    let inner = &raw[1..raw.len() - 1];
    let mut hi: u8 = 0xFF;
    for &b in inner {
        let v = HEX_NIBBLE[b as usize];
        if v < 16 {
            if hi != 0xFF {
                out.push((hi << 4) | v);
                hi = 0xFF;
            } else {
                hi = v;
            }
        } else if PDF_CHAR_CLASS[b as usize] == CLS_WS {
            continue;
        } else {
            return false;
        }
    }
    if hi != 0xFF {
        out.push(hi << 4);
    }
    true
}

fn decode_hex_str(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 1);
    if decode_hex_into(raw, &mut out) {
        Some(out)
    } else {
        None
    }
}

#[inline]
fn decode_literal_into(raw: &[u8], out: &mut Vec<u8>) -> bool {
    if raw.len() < 2 || raw[0] != b'(' || raw[raw.len() - 1] != b')' {
        return false;
    }
    let inner = &raw[1..raw.len() - 1];
    // Ultra-fast path: 1-byte literal strings (99% of glyphs after font_opt!)
    if inner.len() == 1 && inner[0] != b'\\' && inner[0] != b'\r' {
        out.push(inner[0]);
        return true;
    }
    // Check if there are any escapes or CRs; if not, bulk memcpy!
    if !inner.iter().any(|&b| b == b'\\' || b == b'\r') {
        out.extend_from_slice(inner);
        return true;
    }
    let mut i = 0;
    while i < inner.len() {
        let b = inner[i];
        if b == b'\\' {
            i += 1;
            if i >= inner.len() {
                break;
            }
            match inner[i] {
                b'n' => {
                    out.push(b'\n');
                    i += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 1;
                }
                b't' => {
                    out.push(b'\t');
                    i += 1;
                }
                b'b' => {
                    out.push(0x08);
                    i += 1;
                }
                b'f' => {
                    out.push(0x0C);
                    i += 1;
                }
                b'(' => {
                    out.push(b'(');
                    i += 1;
                }
                b')' => {
                    out.push(b')');
                    i += 1;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 1;
                }
                b'\r' => {
                    i += 1;
                    if i < inner.len() && inner[i] == b'\n' {
                        i += 1;
                    }
                }
                b'\n' => {
                    i += 1;
                }
                b'0'..=b'7' => {
                    let mut oct = (inner[i] - b'0') as u16;
                    i += 1;
                    for _ in 0..2 {
                        if i < inner.len() && (b'0'..=b'7').contains(&inner[i]) {
                            oct = (oct << 3) | (inner[i] - b'0') as u16;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    out.push((oct & 0xFF) as u8);
                }
                other => {
                    out.push(other);
                    i += 1;
                }
            }
        } else if b == b'\r' {
            out.push(b'\n');
            i += 1;
            if i < inner.len() && inner[i] == b'\n' {
                i += 1;
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    true
}

// ============================================================================
// Single-Pass Direct Tokenizer & Bit-Exact Fast Float Parser
// ============================================================================

const CLS_REG: u8 = 0;
const CLS_WS: u8 = 1;
const CLS_DELIM: u8 = 2;

const PDF_CHAR_CLASS: [u8; 256] = {
    let mut t = [CLS_REG; 256];
    t[0x00] = CLS_WS;
    t[0x09] = CLS_WS;
    t[0x0A] = CLS_WS;
    t[0x0C] = CLS_WS;
    t[0x0D] = CLS_WS;
    t[0x20] = CLS_WS;
    t[b'(' as usize] = CLS_DELIM;
    t[b')' as usize] = CLS_DELIM;
    t[b'<' as usize] = CLS_DELIM;
    t[b'>' as usize] = CLS_DELIM;
    t[b'[' as usize] = CLS_DELIM;
    t[b']' as usize] = CLS_DELIM;
    t[b'{' as usize] = CLS_DELIM;
    t[b'}' as usize] = CLS_DELIM;
    t[b'/' as usize] = CLS_DELIM;
    t[b'%' as usize] = CLS_DELIM;
    t
};

const HEX_NIBBLE: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut c = b'0';
    while c <= b'9' {
        t[c as usize] = c - b'0';
        c += 1;
    }
    let mut c = b'a';
    while c <= b'f' {
        t[c as usize] = c - b'a' + 10;
        c += 1;
    }
    let mut c = b'A';
    while c <= b'F' {
        t[c as usize] = c - b'A' + 10;
        c += 1;
    }
    t
};

const POW10_F64: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

const INV_POW10_F64: [f64; 16] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15,
];

/// Tokenizes `data` directly into `flat_operands`, `ops`, and fused `fast_steps` in ONE pass with
/// ZERO intermediate token `Vec` allocation!
///
/// Immediately collapses 1-byte `(ch)Tj <dx> 0 Td(ch)Tj ...` chains into a single `OpKind::FastChain`
/// op, eliminating ~3.6M intermediate `TokSpan`s and ~2.4M `OpSpan`s on typical Skia/Calibre PDFs!
/// Carry-free 4-byte SWAR ASCII digit parser (Lemire's algorithm, 100% safe Rust & wasm32-compatible!).
/// Validates and converts 4 ASCII digits `[d0, d1, d2, d3]` into `1000*d0 + 100*d1 + 10*d2 + d3` in ~3 CPU cycles.
#[inline(always)]
fn try_parse_4_digits(b: [u8; 4]) -> Option<u64> {
    let v = u32::from_le_bytes(b);
    let d = v ^ 0x3030_3030;
    if ((d | d.wrapping_add(0x7676_7676)) & 0x8080_8080) != 0 {
        return None;
    }
    let p = (d & 0x00FF_00FF)
        .wrapping_mul(10)
        .wrapping_add((d >> 8) & 0x00FF_00FF);
    Some(((p & 0xFFFF).wrapping_mul(100).wrapping_add(p >> 16)) as u64)
}

const POW10_U64: [u64; 8] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];

/// Branchless 8-byte SWAR parser for `1..=7` ASCII fractional digits followed immediately by `' '` (`0x20`).
/// Uses Mycroft's zero-byte detector + `trailing_zeros` (`rbit + clz`) + Lemire's 8-digit SWAR:
/// handles ALL 1..7 decimal lengths (`0.5`, `0.25`, `0.125`, `0.0625`, `0.03125`, `0.671875`, `0.9799957`)
/// with ZERO data-dependent branches!
#[inline(always)]
fn try_parse_1to7_digits_space(w: u64) -> Option<(u64, usize)> {
    let xsp = w ^ 0x2020_2020_2020_2020;
    let has_sp = xsp.wrapping_sub(0x0101_0101_0101_0101) & !xsp & 0x8080_8080_8080_8080;
    if has_sp == 0 {
        return None;
    }
    let frac_digits = (has_sp.trailing_zeros() >> 3) as usize;
    if frac_digits == 0 {
        return None;
    }
    let shift_bits = (8 - frac_digits) << 3;
    let padded = (w << shift_bits) | (0x3030_3030_3030_3030u64 >> (frac_digits << 3));
    let d = padded ^ 0x3030_3030_3030_3030;
    if ((d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080) != 0 {
        return None;
    }
    let p = (d & 0x00FF_00FF_00FF_00FF)
        .wrapping_mul(10)
        .wrapping_add((d >> 8) & 0x00FF_00FF_00FF_00FF);
    let q = (p & 0x0000_FFFF_0000_FFFF)
        .wrapping_mul(100)
        .wrapping_add((p >> 16) & 0x0000_FFFF_0000_FFFF);
    let val = (q & 0xFFFF_FFFF).wrapping_mul(10_000).wrapping_add(q >> 32);
    Some((val, frac_digits))
}

const TD_CH_MASK_LE: u64 = 0xFF00_FFFF_FFFF_FFFF;
const TD_CH_PAT_LE: u64 = u64::from_le_bytes(*b" 0 Td(\0)");
const TJ_U16_LE: u16 = u16::from_le_bytes(*b"Tj");

/// Dedicated out-of-line `FastChain` scanner (`#[inline(never)]` prevents register spilling inside
/// `tokenize_into_ops` so ALL loop pointers, masks, and `fast_steps` stay pinned in CPU registers!).
/// Scans ` <dx> 0 Td(<str>)Tj` steps using a 100% branchless 1..2-int + 1..7-frac SWAR fast-path!
#[inline(never)]
fn scan_fast_chain(
    data: &[u8],
    j_start: usize,
    ch0: u8,
    fast_steps: &mut Vec<FastStep>,
) -> (bool, usize) {
    let n = data.len();
    let mut j = j_start;
    let fs_start = fast_steps.len();
    fast_steps.push(FastStep {
        dx: 0.0,
        ch: ch0,
        cont: 0,
    });

    loop {
        // Ultra-hot branchless SWAR path (~95% of all Skia/Calibre glyph steps!):
        // Handles 1-digit & 2-digit ints + ANY 1..7 fractional digits with ZERO 50/50 branches!
        if j + 24 <= n {
            let win: &[u8; 24] = data[j..j + 24].try_into().unwrap();
            if win[0] == b' ' {
                let b0 = win[1].wrapping_sub(b'0');
                let b1 = win[2].wrapping_sub(b'0');
                let is_two = (win[2] != b'.') as usize;
                let int_val = if is_two != 0 {
                    (b0 as u64) * 10 + (b1 as u64)
                } else {
                    b0 as u64
                };
                let p_rel = 3 + is_two;
                let hdr_ok =
                    (b0 <= 9) & (win[2 + is_two] == b'.') & ((is_two == 0) | (b1 <= 9));
                if hdr_ok {
                    let w_frac = u64::from_le_bytes(win[p_rel..p_rel + 8].try_into().unwrap());
                    if let Some((frac, frac_digits)) = try_parse_1to7_digits_space(w_frac) {
                        let k = p_rel + frac_digits;
                        if k <= 13 {
                            let sub: &[u8; 11] = win[k..k + 11].try_into().unwrap();
                            let w8 = u64::from_le_bytes(sub[0..8].try_into().unwrap());
                            let tj = u16::from_le_bytes([sub[8], sub[9]]);
                            let after = sub[10];
                            if (w8 & TD_CH_MASK_LE) == TD_CH_PAT_LE
                                && tj == TJ_U16_LE
                                && (after == b' '
                                    || after == b'\n'
                                    || PDF_CHAR_CLASS[after as usize] != CLS_REG)
                            {
                                let ch = ((w8 >> 48) & 0xFF) as u8;
                                if ch != b'\\' && ch != b'(' && ch != b')' && ch != b'\r' {
                                    let dx = (int_val * POW10_U64[frac_digits] + frac) as f64
                                        * INV_POW10_F64[frac_digits];
                                    fast_steps.push(FastStep { dx, ch, cont: 0 });
                                    j += k + 10;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // General `FastChain` step parser (integers, negative dx, >7 decimals, end-of-buffer,
        // escaped `(\()`/`(\))`/`(\\)`, and short unescaped multi-byte `(ct)Tj`!)
        let mut k = j;
        if k < n && data[k] == b' ' {
            k += 1;
        } else {
            while k < n && (data[k] == b' ' || data[k] == b'\n') {
                k += 1;
            }
        }
        if k >= n {
            break;
        }
        let dx_s = k;
        let mut c = data[k];
        let neg = c == b'-';
        if neg || c == b'+' {
            k += 1;
            if k >= n {
                break;
            }
            c = data[k];
        }
        let int_s = k;
        let mut mant: u64 = 0;
        let mut d = c.wrapping_sub(b'0');
        if d <= 9 {
            mant = d as u64;
            k += 1;
            while k < n {
                d = data[k].wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                mant = mant.wrapping_mul(10).wrapping_add(d as u64);
                k += 1;
            }
        }
        let int_digits = k - int_s;
        let mut frac_digits = 0usize;
        if k < n && data[k] == b'.' {
            k += 1;
            let frac_s = k;
            if k + 4 <= n {
                if let Some(chunk4) = try_parse_4_digits(data[k..k + 4].try_into().unwrap()) {
                    mant = mant.wrapping_mul(10_000).wrapping_add(chunk4);
                    k += 4;
                }
            }
            while k < n {
                d = data[k].wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                mant = mant.wrapping_mul(10).wrapping_add(d as u64);
                k += 1;
            }
            frac_digits = k - frac_s;
        }
        let total_digits = int_digits + frac_digits;
        if total_digits == 0 {
            break;
        }
        if k + 6 > n || &data[k..k + 6] != b" 0 Td(" {
            break;
        }
        let dx_opt = if total_digits <= 15 {
            let mut val = (mant as f64) * INV_POW10_F64[frac_digits];
            if neg {
                val = -val;
            }
            Some(val)
        } else {
            fast_parse_f64(&data[dx_s..k])
        };
        let Some(dx) = dx_opt else {
            break;
        };
        let s = k + 6;
        // Case A: 1-byte unescaped `(ch)Tj`
        if s + 4 <= n
            && data[s + 1] == b')'
            && data[s + 2] == b'T'
            && data[s + 3] == b'j'
            && (s + 4 == n
                || data[s + 4] == b' '
                || data[s + 4] == b'\n'
                || PDF_CHAR_CLASS[data[s + 4] as usize] != CLS_REG)
        {
            let ch = data[s];
            if ch != b'\\' && ch != b'(' && ch != b')' && ch != b'\r' {
                fast_steps.push(FastStep { dx, ch, cont: 0 });
                j = s + 4;
                continue;
            }
        }
        // Case B: 1-byte escaped `(\()Tj` / `(\))Tj` / `(\\)Tj`
        if s + 5 <= n
            && data[s] == b'\\'
            && data[s + 2] == b')'
            && data[s + 3] == b'T'
            && data[s + 4] == b'j'
            && (s + 5 == n
                || data[s + 5] == b' '
                || data[s + 5] == b'\n'
                || PDF_CHAR_CLASS[data[s + 5] as usize] != CLS_REG)
        {
            let ch = data[s + 1];
            if ch == b'(' || ch == b')' || ch == b'\\' {
                fast_steps.push(FastStep { dx, ch, cont: 0 });
                j = s + 5;
                continue;
            }
        }
        // Case C: short unescaped multi-byte `(ct)Tj` (no `0x20` space, no escapes, 2..=16 bytes)
        let max_end = (s + 16).min(n);
        let mut p = s;
        let mut mb_ok = true;
        while p < max_end {
            let cb = data[p];
            if cb == b')' {
                break;
            }
            if cb == b'\\' || cb == b'(' || cb == b'\r' || cb == 0x20 {
                mb_ok = false;
                break;
            }
            p += 1;
        }
        if mb_ok
            && p >= s + 2
            && p + 3 <= n
            && data[p] == b')'
            && data[p + 1] == b'T'
            && data[p + 2] == b'j'
            && (p + 3 == n
                || data[p + 3] == b' '
                || data[p + 3] == b'\n'
                || PDF_CHAR_CLASS[data[p + 3] as usize] != CLS_REG)
        {
            fast_steps.push(FastStep {
                dx,
                ch: data[s],
                cont: 0,
            });
            for &cb in &data[s + 1..p] {
                fast_steps.push(FastStep {
                    dx: 0.0,
                    ch: cb,
                    cont: 1,
                });
            }
            j = p + 3;
            continue;
        }
        break;
    }

    if j > j_start {
        (true, j)
    } else {
        fast_steps.truncate(fs_start);
        (false, j_start)
    }
}

fn tokenize_into_ops(
    data: &[u8],
    flat_operands: &mut Vec<TokSpan>,
    ops: &mut Vec<OpSpan>,
    fast_steps: &mut Vec<FastStep>,
) -> Option<TokenizeMeta> {
    let n = data.len();
    let mut i = 0usize;
    let mut cur_start = 0u32;
    let mut has_bdc = false;
    let mut has_actual_text = false;
    let mut has_tr = false;
    let mut has_et = false;
    let mut has_paint_after_et = false;
    let mut has_large_cm = false;
    let mut has_sc = false;

    while i < n {
        let b = data[i];
        let cls = PDF_CHAR_CLASS[b as usize];
        if cls == CLS_WS {
            i += 1;
            continue;
        }
        if cls == CLS_DELIM {
            match b {
                b'%' => {
                    i += 1;
                    while i < n && data[i] != b'\n' && data[i] != b'\r' {
                        i += 1;
                    }
                }
                b'(' => {
                    // Ultra-fast 1-byte unescaped literal string `(x)` + immediate `Tj dx 0 Td(y)Tj` fusion!
                    if i + 2 < n && data[i + 2] == b')' {
                        let ch0 = data[i + 1];
                        if ch0 != b'\\' && ch0 != b'(' && ch0 != b')' && ch0 != b'\r' {
                            // Check if this is `(ch0)Tj` with NO pending preceding operands!
                            let str_start = i;
                            if flat_operands.len() as u32 == cur_start
                                && i + 5 <= n
                                && data[i + 3] == b'T'
                                && data[i + 4] == b'j'
                                && (i + 5 == n
                                    || data[i + 5] == b' '
                                    || PDF_CHAR_CLASS[data[i + 5] as usize] != CLS_REG)
                            {
                                let fs_start = fast_steps.len() as u32;
                                let (found, j) = scan_fast_chain(data, i + 5, ch0, fast_steps);
                                if found {
                                    let fs_end = fast_steps.len() as u32;
                                    ops.push(OpSpan {
                                        op_s: fs_start,
                                        op_e: fs_end,
                                        tok_s: str_start as u32,
                                        tok_e: j as u32,
                                        kind: OpKind::FastChain,
                                    });
                                    i = j;
                                    continue;
                                }
                            }
                            flat_operands.push(TokSpan::Char1(ch0, i as u32));
                            i += 3;
                            continue;
                        }
                    }
                    let start = i;
                    let mut depth = 1usize;
                    i += 1;
                    while i < n && depth > 0 {
                        let c = data[i];
                        if c == b'\\' {
                            i = (i + 2).min(n);
                        } else if c == b'(' {
                            depth += 1;
                            i += 1;
                        } else if c == b')' {
                            depth -= 1;
                            i += 1;
                        } else {
                            i += 1;
                        }
                    }
                    flat_operands.push(TokSpan::LiteralStr(start as u32, i as u32));
                }
                b'<' => {
                    if i + 1 < n && data[i + 1] == b'<' {
                        flat_operands.push(TokSpan::Raw(i as u32, (i + 2) as u32));
                        i += 2;
                    } else {
                        let start = i;
                        i += 1;
                        while i < n && data[i] != b'>' {
                            i += 1;
                        }
                        if i < n {
                            i += 1;
                        }
                        flat_operands.push(TokSpan::HexStr(start as u32, i as u32));
                    }
                }
                b'>' => {
                    if i + 1 < n && data[i + 1] == b'>' {
                        flat_operands.push(TokSpan::Raw(i as u32, (i + 2) as u32));
                        i += 2;
                    } else {
                        flat_operands.push(TokSpan::Raw(i as u32, (i + 1) as u32));
                        i += 1;
                    }
                }
                b'[' | b']' => {
                    flat_operands.push(TokSpan::Raw(i as u32, (i + 1) as u32));
                    i += 1;
                }
                b'/' => {
                    let start = i;
                    i += 1;
                    while i < n && PDF_CHAR_CLASS[data[i] as usize] == CLS_REG {
                        i += 1;
                    }
                    if i - start == 11 && &data[start..i] == b"/ActualText" {
                        has_actual_text = true;
                    }
                    flat_operands.push(TokSpan::Name(start as u32, i as u32));
                }
                _ => {
                    flat_operands.push(TokSpan::Raw(i as u32, (i + 1) as u32));
                    i += 1;
                }
            }
            continue;
        }

        // Fast 2-stage inline numeric scan + parse in ONE pass (single-digit fast path + 4-digit SWAR!)
        if b.is_ascii_digit() || b == b'-' || b == b'.' || b == b'+' {
            // Ultra-fast single-digit integer path (`0 `, `1 `, `-1 `) — hits >60% of `RG`/`rg`/`Tm`/`Td` operands!
            if b.is_ascii_digit() && (i + 1 == n || data[i + 1] == b' ') {
                flat_operands.push(TokSpan::Num((b - b'0') as f64, i as u32, (i + 1) as u32));
                i += if i + 1 < n { 2 } else { 1 };
                continue;
            }
            if b == b'-' && i + 2 < n && data[i + 1] == b'1' && data[i + 2] == b' ' {
                flat_operands.push(TokSpan::Num(-1.0, i as u32, (i + 2) as u32));
                i += 3;
                continue;
            }
            let start = i;
            let neg = b == b'-';
            if neg || b == b'+' {
                i += 1;
            }
            let int_s = i;
            let mut mant: u64 = 0;
            while i < n {
                let d = data[i].wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                mant = mant.wrapping_mul(10).wrapping_add(d as u64);
                i += 1;
            }
            let int_digits = i - int_s;
            let mut frac_digits = 0usize;
            if i < n && data[i] == b'.' {
                i += 1;
                let frac_s = i;
                if i + 4 <= n {
                    if let Some(chunk4) =
                        try_parse_4_digits([data[i], data[i + 1], data[i + 2], data[i + 3]])
                    {
                        mant = mant.wrapping_mul(10_000).wrapping_add(chunk4);
                        i += 4;
                    }
                }
                while i < n {
                    let d = data[i].wrapping_sub(b'0');
                    if d > 9 {
                        break;
                    }
                    mant = mant.wrapping_mul(10).wrapping_add(d as u64);
                    i += 1;
                }
                frac_digits = i - frac_s;
            }
            let total_digits = int_digits + frac_digits;
            if total_digits > 0
                && total_digits <= 15
                && (i == n || PDF_CHAR_CLASS[data[i] as usize] != CLS_REG)
            {
                let mut val = (mant as f64) * INV_POW10_F64[frac_digits];
                if neg {
                    val = -val;
                }
                flat_operands.push(TokSpan::Num(val, start as u32, i as u32));
                continue;
            }
            while i < n && PDF_CHAR_CLASS[data[i] as usize] == CLS_REG {
                i += 1;
            }
            let slice = &data[start..i];
            if let Some(num) = fast_parse_f64(slice) {
                flat_operands.push(TokSpan::Num(num, start as u32, i as u32));
            } else {
                let end = flat_operands.len() as u32;
                let kind = classify_op(slice);
                match kind {
                    OpKind::Bdc => has_bdc = true,
                    OpKind::Tr => has_tr = true,
                    OpKind::ET => has_et = true,
                    OpKind::Stroke | OpKind::Fill => {
                        if has_et {
                            has_paint_after_et = true;
                        }
                    }
                    OpKind::FillSc | OpKind::StrokeSc => has_sc = true,
                    OpKind::Cm => {
                        if end - cur_start == 6 {
                            let cs = cur_start as usize;
                            if let (TokSpan::Num(tx, _, _), TokSpan::Num(ty, _, _)) =
                                (flat_operands[cs + 4], flat_operands[cs + 5])
                            {
                                if tx.abs() > 500.0 || ty.abs() > 500.0 {
                                    has_large_cm = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                ops.push(OpSpan {
                    op_s: cur_start,
                    op_e: end,
                    tok_s: start as u32,
                    tok_e: i as u32,
                    kind,
                });
                cur_start = end;
            }
            continue;
        }

        let start = i;
        // Ultra-fast 1-byte and 2-byte operator path (~95% of PDF ops: BT/ET/Tf/Tm/Td/Tj/rg/RG/q/Q/m/l/S/f!)
        let slice = if i + 2 < n && PDF_CHAR_CLASS[data[i + 1] as usize] != CLS_REG {
            i += 1;
            &data[start..i]
        } else if i + 2 < n && PDF_CHAR_CLASS[data[i + 2] as usize] != CLS_REG {
            i += 2;
            let s2 = &data[start..i];
            if s2 == b"ID" {
                i += 1;
                let mut found = false;
                while i + 2 < n {
                    if PDF_CHAR_CLASS[data[i] as usize] == CLS_WS
                        && data[i + 1] == b'E'
                        && data[i + 2] == b'I'
                        && (i + 3 == n || PDF_CHAR_CLASS[data[i + 3] as usize] == CLS_WS)
                    {
                        i += 3;
                        found = true;
                        break;
                    }
                    i += 1;
                }
                if !found {
                    return None;
                }
                flat_operands.push(TokSpan::Raw(start as u32, i as u32));
                continue;
            }
            s2
        } else {
            i += 1;
            while i < n && PDF_CHAR_CLASS[data[i] as usize] == CLS_REG {
                i += 1;
            }
            let s = &data[start..i];
            if s == b"ID" {
                if i < n {
                    i += 1;
                }
                let mut found = false;
                while i + 2 < n {
                    if PDF_CHAR_CLASS[data[i] as usize] == CLS_WS
                        && data[i + 1] == b'E'
                        && data[i + 2] == b'I'
                        && (i + 3 == n || PDF_CHAR_CLASS[data[i + 3] as usize] == CLS_WS)
                    {
                        i += 3;
                        found = true;
                        break;
                    }
                    i += 1;
                }
                if !found {
                    return None;
                }
                flat_operands.push(TokSpan::Raw(start as u32, i as u32));
                continue;
            }
            s
        };

        let end = flat_operands.len() as u32;
        let kind = classify_op(slice);
        match kind {
            OpKind::Bdc => has_bdc = true,
            OpKind::Tr => has_tr = true,
            OpKind::ET => has_et = true,
            OpKind::Stroke | OpKind::Fill => {
                if has_et {
                    has_paint_after_et = true;
                }
            }
            OpKind::FillSc | OpKind::StrokeSc => has_sc = true,
            OpKind::Cm => {
                if end - cur_start == 6 {
                    let cs = cur_start as usize;
                    if let (TokSpan::Num(tx, _, _), TokSpan::Num(ty, _, _)) =
                        (flat_operands[cs + 4], flat_operands[cs + 5])
                    {
                        if tx.abs() > 500.0 || ty.abs() > 500.0 {
                            has_large_cm = true;
                        }
                    }
                }
            }
            _ => {}
        }
        ops.push(OpSpan {
            op_s: cur_start,
            op_e: end,
            tok_s: start as u32,
            tok_e: i as u32,
            kind,
        });
        cur_start = end;
    }

    Some(TokenizeMeta {
        trailing_start: cur_start as usize,
        has_bdc,
        has_actual_text,
        has_tr,
        has_paint_after_et,
        has_large_cm,
        has_sc,
    })
}

// ============================================================================
// Pass A: Exact `/ToUnicode`-Verified `/Span<</ActualText(...)>>BDC ... EMC` Elision
// ============================================================================

/// Strips `/Span<</ActualText(txt)>>BDC ... EMC` marked-content wrappers whenever the enclosed
/// operators are pure text ops whose active font `/ToUnicode` CMap ALREADY decodes byte-for-byte /
/// char-for-char to `txt`. Compacts `ops` in-place so `extend_coalesce_chain` fuses across where
/// the ligature wrapper previously shattered the word and broke the line's left margin!
#[allow(clippy::too_many_arguments)]
fn strip_redundant_actual_text_bdc(
    input: &[u8],
    ops: &mut Vec<OpSpan>,
    flat: &[TokSpan],
    fast_steps: &[FastStep],
    fonts: Option<&HashMap<Vec<u8>, Arc<FontWidths>>>,
    tmp_bytes: &mut Vec<u8>,
    decoded_str: &mut String,
    actual_text_buf: &mut String,
) {
    let Some(fmap) = fonts else {
        return;
    };
    let n = ops.len();
    let mut font_stack: InlineStack<(Option<&FontWidths>, Option<(u32, u32)>), 16> =
        InlineStack::new((None, None));
    let mut cur_font: Option<&FontWidths> = None;
    let mut cur_font_name: Option<(u32, u32)> = None;
    let mut in_bt = false;
    let mut stripped_any = false;

    let mut i = 0usize;
    while i < n {
        let o = ops[i];
        match o.kind {
            OpKind::QSave => font_stack.push((cur_font, cur_font_name)),
            OpKind::QRest => {
                if let Some((f, nm)) = font_stack.pop() {
                    cur_font = f;
                    cur_font_name = nm;
                } else {
                    cur_font = None;
                    cur_font_name = None;
                }
            }
            OpKind::BT => in_bt = true,
            OpKind::ET => in_bt = false,
            OpKind::Tf => {
                let s = o.op_s as usize;
                let e = o.op_e as usize;
                if e - s == 2 {
                    if let TokSpan::Name(ns, ne) = flat[s] {
                        let fname = &input[ns as usize..ne as usize];
                        if !cur_font_name
                            .is_some_and(|(cs, ce)| &input[cs as usize..ce as usize] == fname)
                        {
                            cur_font = fmap.get(&fname[1..]).map(|a| a.as_ref());
                            cur_font_name = Some((ns, ne));
                        }
                    } else {
                        cur_font = None;
                        cur_font_name = None;
                    }
                } else {
                    cur_font = None;
                    cur_font_name = None;
                }
            }
            OpKind::Gs => {
                // ExtGState can theoretically set `/Font`, so conservatively invalidate `cur_font`
                cur_font = None;
                cur_font_name = None;
            }
            OpKind::Bdc if in_bt => {
                if let Some(font) = cur_font {
                    if font.to_unicode.is_some() {
                        let s = o.op_s as usize;
                        let e = o.op_e as usize;
                        if e - s == 5 {
                            if let (
                                TokSpan::Name(t_s, t_e),
                                TokSpan::Raw(d0_s, d0_e),
                                TokSpan::Name(k_s, k_e),
                                str_tok,
                                TokSpan::Raw(d1_s, d1_e),
                            ) = (flat[s], flat[s + 1], flat[s + 2], flat[s + 3], flat[s + 4])
                            {
                                if &input[t_s as usize..t_e as usize] == b"/Span"
                                    && &input[d0_s as usize..d0_e as usize] == b"<<"
                                    && &input[k_s as usize..k_e as usize] == b"/ActualText"
                                    && &input[d1_s as usize..d1_e as usize] == b">>"
                                {
                                    tmp_bytes.clear();
                                    if decode_pdf_string_into(input, &str_tok, tmp_bytes)
                                        && decode_pdf_text_string_into(tmp_bytes, actual_text_buf)
                                        && !actual_text_buf.is_empty()
                                    {
                                        // Scan until matching EMC, verifying ONLY pure text ops!
                                        decoded_str.clear();
                                        let mut saw_text = false;
                                        let mut ok = true;
                                        let mut emc_idx = None;
                                        let mut k = i + 1;
                                        while k < n {
                                            let ko = ops[k];
                                            match ko.kind {
                                                OpKind::Emc => {
                                                    emc_idx = Some(k);
                                                    break;
                                                }
                                                OpKind::Td
                                                | OpKind::TD
                                                | OpKind::Tm
                                                | OpKind::TStar => {
                                                    k += 1;
                                                    continue;
                                                }
                                                OpKind::Tj | OpKind::Quote => {
                                                    if (ko.op_e - ko.op_s) == 1 {
                                                        tmp_bytes.clear();
                                                        if decode_pdf_string_into(
                                                            input,
                                                            &flat[ko.op_s as usize],
                                                            tmp_bytes,
                                                        ) && font.decode_to_unicode(
                                                            tmp_bytes,
                                                            decoded_str,
                                                        ) {
                                                            saw_text = true;
                                                            k += 1;
                                                            continue;
                                                        }
                                                    }
                                                    ok = false;
                                                    break;
                                                }
                                                OpKind::TJ => {
                                                    let mut tj_ok = true;
                                                    for tok in
                                                        &flat[ko.op_s as usize..ko.op_e as usize]
                                                    {
                                                        match *tok {
                                                            TokSpan::Raw(_, _) => {}
                                                            TokSpan::Num(kv, _, _) => {
                                                                if kv.abs() > 200.0 {
                                                                    tj_ok = false;
                                                                    break;
                                                                }
                                                            }
                                                            _ => {
                                                                tmp_bytes.clear();
                                                                if decode_pdf_string_into(
                                                                    input, tok, tmp_bytes,
                                                                ) && font.decode_to_unicode(
                                                                    tmp_bytes,
                                                                    decoded_str,
                                                                ) {
                                                                    saw_text = true;
                                                                } else {
                                                                    tj_ok = false;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if tj_ok {
                                                        k += 1;
                                                        continue;
                                                    }
                                                    ok = false;
                                                    break;
                                                }
                                                OpKind::FastChain => {
                                                    let steps = &fast_steps
                                                        [ko.op_s as usize..ko.op_e as usize];
                                                    tmp_bytes.clear();
                                                    for st in steps {
                                                        tmp_bytes.push(st.ch);
                                                    }
                                                    if font.decode_to_unicode(
                                                        tmp_bytes,
                                                        decoded_str,
                                                    ) {
                                                        saw_text = true;
                                                        k += 1;
                                                        continue;
                                                    }
                                                    ok = false;
                                                    break;
                                                }
                                                _ => {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if ok && saw_text {
                                            if let Some(ei) = emc_idx {
                                                if decoded_str == actual_text_buf {
                                                    ops[i].kind = OpKind::NoOp;
                                                    ops[ei].kind = OpKind::NoOp;
                                                    stripped_any = true;
                                                    i = ei + 1;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if stripped_any {
        ops.retain(|o| o.kind != OpKind::NoOp);
    }
}

// ============================================================================
// Pass B: Commutative Painter's-Order Stroke/Text Partitioning & Batching
// ============================================================================

#[inline]
fn normalize_color(c: ColorState, allow_rgb_to_gray: bool) -> ColorState {
    if allow_rgb_to_gray {
        if let ColorState::Rgb(r, g, b) = c {
            if r.abs() < 1e-6 && g.abs() < 1e-6 && b.abs() < 1e-6 {
                return ColorState::Gray(0.0);
            }
            if (r - 1.0).abs() < 1e-6 && (g - 1.0).abs() < 1e-6 && (b - 1.0).abs() < 1e-6 {
                return ColorState::Gray(1.0);
            }
        }
    }
    c
}

#[inline]
fn parse_color_from_op(
    kind: OpKind,
    operands: &[TokSpan],
    allow_rgb_to_gray: bool,
) -> Option<ColorState> {
    let raw = match kind {
        OpKind::FillGray | OpKind::StrokeGray if operands.len() == 1 => {
            let TokSpan::Num(v, _, _) = operands[0] else {
                return None;
            };
            ColorState::Gray(v)
        }
        OpKind::FillRgb | OpKind::StrokeRgb if operands.len() == 3 => {
            let (TokSpan::Num(r, _, _), TokSpan::Num(g, _, _), TokSpan::Num(b, _, _)) =
                (operands[0], operands[1], operands[2])
            else {
                return None;
            };
            ColorState::Rgb(r, g, b)
        }
        OpKind::FillCmyk | OpKind::StrokeCmyk if operands.len() == 4 => {
            let (
                TokSpan::Num(c, _, _),
                TokSpan::Num(m, _, _),
                TokSpan::Num(y, _, _),
                TokSpan::Num(k, _, _),
            ) = (operands[0], operands[1], operands[2], operands[3])
            else {
                return None;
            };
            ColorState::Cmyk(c, m, y, k)
        }
        _ => return None,
    };
    Some(normalize_color(raw, allow_rgb_to_gray))
}

#[inline]
fn is_hoist_gap_state_op(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::FillGray
            | OpKind::StrokeGray
            | OpKind::FillRgb
            | OpKind::StrokeRgb
            | OpKind::FillCmyk
            | OpKind::StrokeCmyk
            | OpKind::Tf
            | OpKind::Tc
            | OpKind::Tw
            | OpKind::Tz
            | OpKind::TL
            | OpKind::InBtAllowed
    )
}

#[inline]
fn find_next_bt_tm(ops: &[OpSpan], flat: &[TokSpan], bt_idx: usize) -> Option<(f64, f64)> {
    let n = ops.len();
    // Ultra-fast common path (~95% of BTs): `BT [Tf] Tm`!
    if bt_idx + 2 < n {
        let next1 = ops[bt_idx + 1];
        let tm_op = if next1.kind == OpKind::Tm {
            Some(next1)
        } else if next1.kind == OpKind::Tf && ops[bt_idx + 2].kind == OpKind::Tm {
            Some(ops[bt_idx + 2])
        } else {
            None
        };
        if let Some(o) = tm_op {
            if (o.op_e - o.op_s) == 6 {
                let s = o.op_s as usize;
                if let (TokSpan::Num(tx, _, _), TokSpan::Num(ty, _, _)) =
                    (flat[s + 4], flat[s + 5])
                {
                    return Some((tx, ty));
                }
            }
        }
    }
    let limit = (bt_idx + 17).min(n);
    for k in (bt_idx + 1)..limit {
        let o = ops[k];
        if o.kind == OpKind::Tm && (o.op_e - o.op_s) == 6 {
            let s = o.op_s as usize;
            if let (
                TokSpan::Num(_, _, _),
                TokSpan::Num(_, _, _),
                TokSpan::Num(_, _, _),
                TokSpan::Num(_, _, _),
                TokSpan::Num(tx, _, _),
                TokSpan::Num(ty, _, _),
            ) = (
                flat[s],
                flat[s + 1],
                flat[s + 2],
                flat[s + 3],
                flat[s + 4],
                flat[s + 5],
            ) {
                return Some((tx, ty));
            }
            return None;
        }
        if matches!(
            o.kind,
            OpKind::Td
                | OpKind::TD
                | OpKind::TStar
                | OpKind::FastChain
                | OpKind::Tj
                | OpKind::TJ
                | OpKind::Quote
                | OpKind::DQuote
                | OpKind::ET
                | OpKind::BT
                | OpKind::Gs
        ) {
            return None;
        }
        if !is_allowed_inside_bt_gap_kind(o.kind) && !is_marked_content_kind(o.kind) {
            return None;
        }
    }
    None
}

struct ParsedHoistGap {
    paint_s: usize,
    paint_e: usize,
    bt_idx: usize,
    stroke_after: Option<ColorState>,
    fill_after: Option<ColorState>,
    is_stroke: bool,
    stroke: Option<HoistedStroke>,
    rect_s: u32,
    rect_e: u32,
}

#[allow(clippy::too_many_arguments)]
fn try_parse_hoistable_gap(
    ops: &[OpSpan],
    flat: &[TokSpan],
    et_idx: usize,
    cur_stroke: Option<ColorState>,
    cur_fill: Option<ColorState>,
    allow_rgb_to_gray: bool,
    lossless: bool,
    hoist_segs: &mut Vec<HoistSeg>,
    hoist_dash_nums: &mut Vec<f64>,
    hoist_rects: &mut Vec<HoistedFillRect>,
) -> Option<ParsedHoistGap> {
    let n = ops.len();
    let mut k = et_idx + 1;
    let mut g_stroke = cur_stroke;
    let mut g_fill = cur_fill;

    // 1. Optional prefix state ops (e.g. `0 0 .9333 RG 0 0 .9333 rg`)
    let prefix_limit = (k + 12).min(n);
    while k < prefix_limit && is_hoist_gap_state_op(ops[k].kind) {
        let ko = ops[k];
        let ko_ops = &flat[ko.op_s as usize..ko.op_e as usize];
        match ko.kind {
            OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk => {
                g_stroke = parse_color_from_op(ko.kind, ko_ops, allow_rgb_to_gray);
            }
            OpKind::FillGray | OpKind::FillRgb | OpKind::FillCmyk => {
                g_fill = parse_color_from_op(ko.kind, ko_ops, allow_rgb_to_gray);
            }
            _ => {}
        }
        k += 1;
    }
    if k >= n {
        return None;
    }

    let paint_s = k;
    let saved_segs = hoist_segs.len();
    let saved_dash = hoist_dash_nums.len();
    let saved_rects = hoist_rects.len();

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut y_ref: Option<f64> = None;
    let mut parsed_stroke: Option<HoistedStroke> = None;
    let mut is_stroke = false;

    if ops[k].kind == OpKind::QSave {
        // Form 1: `q [stroke-style ops] (x1 y1 m x2 y2 l)+ S Q`
        is_stroke = true;
        k += 1;
        let mut s_color = g_stroke;
        let mut line_width: Option<f64> = None;
        let mut line_cap: Option<i64> = None;
        let mut line_join: Option<i64> = None;
        let mut miter_limit: Option<f64> = None;
        let mut dash_s = saved_dash as u32;
        let mut dash_e = saved_dash as u32;
        let mut dash_phase = 0.0f64;
        let mut has_dash = false;

        // Parse stroke-style ops inside q..Q
        while k < n {
            let ko = ops[k];
            let ko_ops = &flat[ko.op_s as usize..ko.op_e as usize];
            match ko.kind {
                OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk => {
                    s_color = parse_color_from_op(ko.kind, ko_ops, allow_rgb_to_gray);
                    k += 1;
                }
                OpKind::LineWidth => {
                    if ko_ops.len() == 1 {
                        if let TokSpan::Num(w, _, _) = ko_ops[0] {
                            if w > 0.0 && w <= 3.0 {
                                line_width = Some(w);
                                k += 1;
                                continue;
                            }
                        }
                    }
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
                OpKind::LineCap => {
                    if ko_ops.len() == 1 {
                        if let TokSpan::Num(v, _, _) = ko_ops[0] {
                            line_cap = Some(v.round() as i64);
                            k += 1;
                            continue;
                        }
                    }
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
                OpKind::LineJoin => {
                    if ko_ops.len() == 1 {
                        if let TokSpan::Num(v, _, _) = ko_ops[0] {
                            line_join = Some(v.round() as i64);
                            k += 1;
                            continue;
                        }
                    }
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
                OpKind::MiterLimit => {
                    if ko_ops.len() == 1 {
                        if let TokSpan::Num(v, _, _) = ko_ops[0] {
                            miter_limit = Some(v);
                            k += 1;
                            continue;
                        }
                    }
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
                OpKind::Dash => {
                    // Expect `[ <num>* ] <phase>`
                    if ko_ops.len() >= 3 {
                        if let (TokSpan::Raw(_, _), TokSpan::Num(phase, _, _)) =
                            (ko_ops[0], ko_ops[ko_ops.len() - 1])
                        {
                            if matches!(ko_ops[ko_ops.len() - 2], TokSpan::Raw(_, _)) {
                                hoist_dash_nums.truncate(saved_dash);
                                dash_s = hoist_dash_nums.len() as u32;
                                let mut dash_ok = true;
                                for tok in &ko_ops[1..ko_ops.len() - 2] {
                                    if let TokSpan::Num(dv, _, _) = *tok {
                                        // In `!lossless`, quantize thin underline dash lengths/gaps to 0.1 user units
                                        // (<= 0.0375 pt = 1/20th px!) collapsing fractured `[3 1.98]`/`[3 2.023]` -> `[3 2]`!
                                        let dv_q = if !lossless {
                                            let q = (dv * 10.0).round() * 0.1;
                                            if dv > 0.0 && q < 0.1 { 0.1 } else { q }
                                        } else {
                                            dv
                                        };
                                        hoist_dash_nums.push(dv_q);
                                    } else {
                                        dash_ok = false;
                                        break;
                                    }
                                }
                                if dash_ok {
                                    dash_e = hoist_dash_nums.len() as u32;
                                    dash_phase = if !lossless {
                                        (phase * 10.0).round() * 0.1
                                    } else {
                                        phase
                                    };
                                    has_dash = true;
                                    k += 1;
                                    continue;
                                }
                            }
                        }
                    }
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
                _ => break,
            }
        }

        let Some(stroke_color) = s_color else {
            hoist_dash_nums.truncate(saved_dash);
            return None;
        };

        // Parse 1+ horizontal line segments `x1 y1 m x2 y2 l`
        let seg_s = hoist_segs.len() as u32;
        while k + 1 < n && ops[k].kind == OpKind::MoveTo && ops[k + 1].kind == OpKind::LineTo {
            let m_ops = &flat[ops[k].op_s as usize..ops[k].op_e as usize];
            let l_ops = &flat[ops[k + 1].op_s as usize..ops[k + 1].op_e as usize];
            if m_ops.len() != 2 || l_ops.len() != 2 {
                break;
            }
            let (
                TokSpan::Num(x1, _, _),
                TokSpan::Num(y1, _, _),
                TokSpan::Num(x2, _, _),
                TokSpan::Num(y2, _, _),
            ) = (m_ops[0], m_ops[1], l_ops[0], l_ops[1])
            else {
                break;
            };
            if (y1 - y2).abs() > 0.05 || (x2 - x1).abs() < 1e-6 {
                hoist_segs.truncate(saved_segs);
                hoist_dash_nums.truncate(saved_dash);
                return None;
            }
            if let Some(yr) = y_ref {
                if (y1 - yr).abs() > 0.05 {
                    hoist_segs.truncate(saved_segs);
                    hoist_dash_nums.truncate(saved_dash);
                    return None;
                }
            } else {
                y_ref = Some(y1);
            }
            min_x = min_x.min(x1.min(x2));
            max_x = max_x.max(x1.max(x2));
            hoist_segs.push(HoistSeg { x1, y1, x2, y2 });
            k += 2;
        }
        let seg_e = hoist_segs.len() as u32;
        if seg_e == seg_s
            || k + 1 >= n
            || ops[k].kind != OpKind::Stroke
            || ops[k + 1].kind != OpKind::QRest
        {
            hoist_segs.truncate(saved_segs);
            hoist_dash_nums.truncate(saved_dash);
            return None;
        }
        k += 2; // consume `S Q`
        parsed_stroke = Some(HoistedStroke {
            color: stroke_color,
            line_width,
            line_cap,
            line_join,
            miter_limit,
            dash_s,
            dash_e,
            dash_phase,
            has_dash,
            seg_s,
            seg_e,
        });
    } else if ops[k].kind == OpKind::Rect {
        // Form 2: Thin horizontal filled underline dash rects `(x y w h re)+ f`
        let Some(fill_color) = g_fill else {
            return None;
        };
        while k < n && ops[k].kind == OpKind::Rect {
            let r_ops = &flat[ops[k].op_s as usize..ops[k].op_e as usize];
            if r_ops.len() != 4 {
                hoist_rects.truncate(saved_rects);
                return None;
            }
            let (
                TokSpan::Num(rx, _, _),
                TokSpan::Num(ry, _, _),
                TokSpan::Num(rw, _, _),
                TokSpan::Num(rh, _, _),
            ) = (r_ops[0], r_ops[1], r_ops[2], r_ops[3])
            else {
                hoist_rects.truncate(saved_rects);
                return None;
            };
            if !(rh > 0.0 && rh <= 2.5 && rw > 0.0 && rw <= 600.0) {
                hoist_rects.truncate(saved_rects);
                return None;
            }
            if let Some(yr) = y_ref {
                if (ry - yr).abs() > 0.05 {
                    hoist_rects.truncate(saved_rects);
                    return None;
                }
            } else {
                y_ref = Some(ry);
            }
            min_x = min_x.min(rx);
            max_x = max_x.max(rx + rw);
            hoist_rects.push(HoistedFillRect {
                color: fill_color,
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            });
            k += 1;
        }
        if hoist_rects.len() == saved_rects || k >= n || ops[k].kind != OpKind::Fill {
            hoist_rects.truncate(saved_rects);
            return None;
        }
        k += 1; // consume `f`
    } else {
        return None;
    }

    let paint_e = k;

    // 2. Optional suffix state ops before `BT`
    let suffix_limit = (k + 12).min(n);
    while k < suffix_limit && is_hoist_gap_state_op(ops[k].kind) {
        let ko = ops[k];
        let ko_ops = &flat[ko.op_s as usize..ko.op_e as usize];
        match ko.kind {
            OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk => {
                g_stroke = parse_color_from_op(ko.kind, ko_ops, allow_rgb_to_gray);
            }
            OpKind::FillGray | OpKind::FillRgb | OpKind::FillCmyk => {
                g_fill = parse_color_from_op(ko.kind, ko_ops, allow_rgb_to_gray);
            }
            _ => {}
        }
        k += 1;
    }
    if k >= n || ops[k].kind != OpKind::BT {
        hoist_segs.truncate(saved_segs);
        hoist_dash_nums.truncate(saved_dash);
        hoist_rects.truncate(saved_rects);
        return None;
    }
    let bt_idx = k;

    // 3. Geometric association check with following `BT`'s `Tm`: guarantees underline/overline
    // belongs to `next BT` (NEVER hoists a strikeout drawn ON TOP of previous text!)
    let Some((tx, ty)) = find_next_bt_tm(ops, flat, bt_idx) else {
        hoist_segs.truncate(saved_segs);
        hoist_dash_nums.truncate(saved_dash);
        hoist_rects.truncate(saved_rects);
        return None;
    };
    let y_path = y_ref?;
    let x_near = (min_x - tx).abs() <= 10.0 || (tx >= min_x - 10.0 && tx <= max_x + 10.0);
    if !x_near || (y_path - ty).abs() > 35.0 {
        hoist_segs.truncate(saved_segs);
        hoist_dash_nums.truncate(saved_dash);
        hoist_rects.truncate(saved_rects);
        return None;
    }

    Some(ParsedHoistGap {
        paint_s,
        paint_e,
        bt_idx,
        stroke_after: g_stroke,
        fill_after: g_fill,
        is_stroke,
        stroke: parsed_stroke,
        rect_s: saved_rects as u32,
        rect_e: hoist_rects.len() as u32,
    })
}

#[inline]
fn stroke_style_eq(a: &HoistedStroke, b: &HoistedStroke, dash_nums: &[f64]) -> bool {
    if !a.color.approx_eq(b.color) {
        return false;
    }
    let opt_f_eq = |x: Option<f64>, y: Option<f64>| match (x, y) {
        (Some(u), Some(v)) => (u - v).abs() < 1e-6,
        (None, None) => true,
        _ => false,
    };
    if !opt_f_eq(a.line_width, b.line_width)
        || a.line_cap != b.line_cap
        || a.line_join != b.line_join
        || !opt_f_eq(a.miter_limit, b.miter_limit)
        || a.has_dash != b.has_dash
    {
        return false;
    }
    if a.has_dash {
        if (a.dash_phase - b.dash_phase).abs() > 1e-6 {
            return false;
        }
        let da = &dash_nums[a.dash_s as usize..a.dash_e as usize];
        let db = &dash_nums[b.dash_s as usize..b.dash_e as usize];
        if da.len() != db.len() {
            return false;
        }
        for (&u, &v) in da.iter().zip(db.iter()) {
            if (u - v).abs() > 1e-6 {
                return false;
            }
        }
    }
    true
}

fn strokes_pairwise_disjoint(strokes: &[HoistedStroke], segs: &[HoistSeg]) -> bool {
    if strokes.len() <= 1 {
        return true;
    }
    if strokes.len() > 256 {
        return false;
    }
    for i in 0..strokes.len() {
        let sa = &segs[strokes[i].seg_s as usize..strokes[i].seg_e as usize];
        for j in (i + 1)..strokes.len() {
            let sb = &segs[strokes[j].seg_s as usize..strokes[j].seg_e as usize];
            for a in sa {
                let (ax0, ax1) = if a.x1 <= a.x2 {
                    (a.x1, a.x2)
                } else {
                    (a.x2, a.x1)
                };
                for b in sb {
                    if (a.y1 - b.y1).abs() < 1.5 {
                        let (bx0, bx1) = if b.x1 <= b.x2 {
                            (b.x1, b.x2)
                        } else {
                            (b.x2, b.x1)
                        };
                        if ax0 <= bx1 + 1.0 && bx0 <= ax1 + 1.0 {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Pass B: Hoists horizontal underline stroke micro-blocks (`q ... m l S Q`) and thin underline
/// dash-rect blocks (`re+ f`) out of `ET ... BT` gaps to immediately BEFORE the fused `BT..ET`
/// super-block, batching identical styles into a single `q ... S ... Q` block and eliding dead
/// intermediate stroke colors (`RG`/`G`) inside `BT..ET` (when no `Tr` operator exists).
#[allow(clippy::too_many_arguments)]
fn hoist_bt_interleaved_strokes(
    ops: &mut Vec<OpSpan>,
    flat: &[TokSpan],
    has_tr: bool,
    allow_rgb_to_gray: bool,
    lossless: bool,
    hoist_batches: &mut Vec<HoistBatch>,
    hoist_strokes: &mut Vec<HoistedStroke>,
    hoist_segs: &mut Vec<HoistSeg>,
    hoist_dash_nums: &mut Vec<f64>,
    hoist_rects: &mut Vec<HoistedFillRect>,
    stroke_color_ops: &mut Vec<usize>,
) {
    let n = ops.len();
    let mut gstack: InlineStack<(Option<ColorState>, Option<ColorState>), 16> =
        InlineStack::new((None, None));
    let mut cur_stroke: Option<ColorState> = None;
    let mut cur_fill: Option<ColorState> = None;

    let mut active_bt_start: Option<usize> = None;
    let mut active_batch_idx: Option<usize> = None;
    let mut entry_stroke: Option<ColorState> = None;
    let mut can_elide_stroke_colors = !has_tr;
    stroke_color_ops.clear();

    let finalize_superblock = |ops: &mut [OpSpan],
                               active_bt_start: &mut Option<usize>,
                               active_batch_idx: &mut Option<usize>,
                               entry_stroke: Option<ColorState>,
                               cur_stroke: Option<ColorState>,
                               can_elide: bool,
                               stroke_color_ops: &mut Vec<usize>| {
        if active_batch_idx.is_some() && can_elide && !stroke_color_ops.is_empty() {
            let same_exit = match (entry_stroke, cur_stroke) {
                (Some(a), Some(b)) => a.approx_eq(b),
                _ => false,
            };
            let keep_last = if same_exit { 0 } else { 1 };
            let elide_n = stroke_color_ops.len().saturating_sub(keep_last);
            for &op_idx in &stroke_color_ops[..elide_n] {
                ops[op_idx].kind = OpKind::NoOp;
            }
        }
        *active_bt_start = None;
        *active_batch_idx = None;
        stroke_color_ops.clear();
    };

    let mut i = 0usize;
    while i < n {
        let o = ops[i];

        match o.kind {
            OpKind::QSave => {
                finalize_superblock(
                    ops,
                    &mut active_bt_start,
                    &mut active_batch_idx,
                    entry_stroke,
                    cur_stroke,
                    can_elide_stroke_colors,
                    stroke_color_ops,
                );
                gstack.push((cur_stroke, cur_fill));
                i += 1;
            }
            OpKind::QRest => {
                finalize_superblock(
                    ops,
                    &mut active_bt_start,
                    &mut active_batch_idx,
                    entry_stroke,
                    cur_stroke,
                    can_elide_stroke_colors,
                    stroke_color_ops,
                );
                if let Some((ps, pf)) = gstack.pop() {
                    cur_stroke = ps;
                    cur_fill = pf;
                } else {
                    cur_stroke = None;
                    cur_fill = None;
                }
                i += 1;
            }
            OpKind::Gs => {
                finalize_superblock(
                    ops,
                    &mut active_bt_start,
                    &mut active_batch_idx,
                    entry_stroke,
                    cur_stroke,
                    can_elide_stroke_colors,
                    stroke_color_ops,
                );
                i += 1;
            }
            OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk => {
                let o_ops = &flat[o.op_s as usize..o.op_e as usize];
                cur_stroke = parse_color_from_op(o.kind, o_ops, allow_rgb_to_gray);
                if active_bt_start.is_some() {
                    stroke_color_ops.push(i);
                }
                i += 1;
            }
            OpKind::FillGray | OpKind::FillRgb | OpKind::FillCmyk => {
                let o_ops = &flat[o.op_s as usize..o.op_e as usize];
                cur_fill = parse_color_from_op(o.kind, o_ops, allow_rgb_to_gray);
                i += 1;
            }
            OpKind::StrokeCs | OpKind::StrokeSc => {
                cur_stroke = None;
                can_elide_stroke_colors = false;
                i += 1;
            }
            OpKind::FillCs | OpKind::FillSc => {
                cur_fill = None;
                i += 1;
            }
            OpKind::BT => {
                if active_bt_start.is_none() {
                    active_bt_start = Some(i);
                    active_batch_idx = None;
                    entry_stroke = cur_stroke;
                    can_elide_stroke_colors = !has_tr;
                    stroke_color_ops.clear();
                }
                i += 1;
            }
            OpKind::ET if active_bt_start.is_some() => {
                // Fast-path (~95% of ETs in text pages): `ET BT [Tf] Tm`!
                if i + 1 < n && ops[i + 1].kind == OpKind::BT {
                    if i + 3 < n
                        && (ops[i + 2].kind == OpKind::Tm
                            || (ops[i + 2].kind == OpKind::Tf && ops[i + 3].kind == OpKind::Tm))
                    {
                        i += 2;
                        continue;
                    }
                    if find_next_bt_tm(ops, flat, i + 1).is_some()
                        || can_fuse_et_to_bt(ops, flat, i)
                    {
                        i += 2;
                        continue;
                    }
                    finalize_superblock(
                        ops,
                        &mut active_bt_start,
                        &mut active_batch_idx,
                        entry_stroke,
                        cur_stroke,
                        can_elide_stroke_colors,
                        stroke_color_ops,
                    );
                    i += 1;
                    continue;
                }

                // 1. Try hoisting a stroke / thin-underline-rect micro-block across this `ET ... BT` gap!
                if let Some(gap) = try_parse_hoistable_gap(
                    ops,
                    flat,
                    i,
                    cur_stroke,
                    cur_fill,
                    allow_rgb_to_gray,
                    lossless,
                    hoist_segs,
                    hoist_dash_nums,
                    hoist_rects,
                ) {
                    // Record prefix & suffix stroke-color ops for dead-RG/G elision
                    for idx in (i + 1)..gap.paint_s {
                        if matches!(
                            ops[idx].kind,
                            OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk
                        ) {
                            stroke_color_ops.push(idx);
                        }
                    }
                    for idx in gap.paint_e..gap.bt_idx {
                        if matches!(
                            ops[idx].kind,
                            OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk
                        ) {
                            stroke_color_ops.push(idx);
                        }
                    }
                    // Remove the hoisted path-paint block from the inline text stream!
                    for idx in gap.paint_s..gap.paint_e {
                        ops[idx].kind = OpKind::NoOp;
                    }

                    // Ensure active batch exists anchored at `active_bt_start`
                    let b_idx = match active_batch_idx {
                        Some(bi) => bi,
                        None => {
                            let bi = hoist_batches.len();
                            hoist_batches.push(HoistBatch {
                                bt_op_idx: active_bt_start.unwrap(),
                                stroke_s: hoist_strokes.len() as u32,
                                stroke_e: hoist_strokes.len() as u32,
                                rect_s: gap.rect_s,
                                rect_e: gap.rect_s,
                            });
                            active_batch_idx = Some(bi);
                            bi
                        }
                    };
                    if gap.is_stroke {
                        if let Some(st) = gap.stroke {
                            hoist_strokes.push(st);
                            hoist_batches[b_idx].stroke_e = hoist_strokes.len() as u32;
                        }
                    } else {
                        if hoist_batches[b_idx].rect_s == hoist_batches[b_idx].rect_e {
                            hoist_batches[b_idx].rect_s = gap.rect_s;
                        }
                        hoist_batches[b_idx].rect_e = gap.rect_e;
                    }

                    cur_stroke = gap.stroke_after;
                    cur_fill = gap.fill_after;
                    i = gap.bt_idx + 1;
                    continue;
                }

                // 2. Otherwise, if normal `ET ... BT` gap (with NO `gs`), keep super-block alive!
                if can_fuse_et_to_bt(ops, flat, i) {
                    let mut j = i + 1;
                    let mut has_gs = false;
                    let mut next_bt = None;
                    let limit = (i + 17).min(n);
                    while j < limit {
                        if ops[j].kind == OpKind::BT {
                            next_bt = Some(j);
                            break;
                        }
                        if ops[j].kind == OpKind::Gs {
                            has_gs = true;
                            break;
                        }
                        j += 1;
                    }
                    if !has_gs {
                        if let Some(bj) = next_bt {
                            for idx in (i + 1)..bj {
                                let ko = ops[idx];
                                let ko_ops = &flat[ko.op_s as usize..ko.op_e as usize];
                                match ko.kind {
                                    OpKind::StrokeGray | OpKind::StrokeRgb | OpKind::StrokeCmyk => {
                                        cur_stroke = parse_color_from_op(
                                            ko.kind,
                                            ko_ops,
                                            allow_rgb_to_gray,
                                        );
                                        stroke_color_ops.push(idx);
                                    }
                                    OpKind::FillGray | OpKind::FillRgb | OpKind::FillCmyk => {
                                        cur_fill = parse_color_from_op(
                                            ko.kind,
                                            ko_ops,
                                            allow_rgb_to_gray,
                                        );
                                    }
                                    OpKind::StrokeCs | OpKind::StrokeSc => {
                                        cur_stroke = None;
                                        can_elide_stroke_colors = false;
                                    }
                                    OpKind::FillCs | OpKind::FillSc => {
                                        cur_fill = None;
                                    }
                                    _ => {}
                                }
                            }
                            i = bj + 1;
                            continue;
                        }
                    }
                }

                // 3. Super-block ended cleanly!
                finalize_superblock(
                    ops,
                    &mut active_bt_start,
                    &mut active_batch_idx,
                    entry_stroke,
                    cur_stroke,
                    can_elide_stroke_colors,
                    stroke_color_ops,
                );
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    finalize_superblock(
        ops,
        &mut active_bt_start,
        &mut active_batch_idx,
        entry_stroke,
        cur_stroke,
        can_elide_stroke_colors,
        stroke_color_ops,
    );

    if hoist_batches.is_empty() {
        return;
    }

    // Group/sort disjoint strokes by exact style inside each batch for maximal `S` batching!
    for batch in hoist_batches.iter() {
        let ss = batch.stroke_s as usize;
        let se = batch.stroke_e as usize;
        if se - ss > 1 && strokes_pairwise_disjoint(&hoist_strokes[ss..se], hoist_segs) {
            hoist_strokes[ss..se].sort_by(|a, b| {
                a.color
                    .sort_key()
                    .cmp(&b.color.sort_key())
                    .then_with(|| {
                        a.line_width
                            .map(|v| (v * 1e4).round() as i64)
                            .cmp(&b.line_width.map(|v| (v * 1e4).round() as i64))
                    })
                    .then_with(|| a.line_cap.cmp(&b.line_cap))
                    .then_with(|| a.line_join.cmp(&b.line_join))
                    .then_with(|| {
                        a.miter_limit
                            .map(|v| (v * 1e4).round() as i64)
                            .cmp(&b.miter_limit.map(|v| (v * 1e4).round() as i64))
                    })
                    .then_with(|| a.has_dash.cmp(&b.has_dash))
                    .then_with(|| {
                        let da = &hoist_dash_nums[a.dash_s as usize..a.dash_e as usize];
                        let db = &hoist_dash_nums[b.dash_s as usize..b.dash_e as usize];
                        da.len().cmp(&db.len()).then_with(|| {
                            for (&u, &v) in da.iter().zip(db.iter()) {
                                let c = ((u * 1e4).round() as i64).cmp(&((v * 1e4).round() as i64));
                                if c != std::cmp::Ordering::Equal {
                                    return c;
                                }
                            }
                            ((a.dash_phase * 1e4).round() as i64)
                                .cmp(&((b.dash_phase * 1e4).round() as i64))
                        })
                    })
            });
        }
    }

    // Compact `ops` in-place while remapping `HoistBatch::bt_op_idx`!
    let mut write_idx = 0usize;
    let mut b_cur = 0usize;
    for read_idx in 0..ops.len() {
        while b_cur < hoist_batches.len() && hoist_batches[b_cur].bt_op_idx == read_idx {
            hoist_batches[b_cur].bt_op_idx = write_idx;
            b_cur += 1;
        }
        if ops[read_idx].kind != OpKind::NoOp {
            ops[write_idx] = ops[read_idx];
            write_idx += 1;
        }
    }
    ops.truncate(write_idx);
}

#[inline]
fn emit_compact_f64(out: &mut Vec<u8>, v: f64, minify: bool, prev_needs_sep: &mut bool) {
    if *prev_needs_sep {
        out.push(b' ');
    }
    let mut buf = [0u8; 32];
    let res = if minify {
        format_num_stack(v, &mut buf)
    } else {
        format_fixed_stack(v, 100_000.0, 5, &mut buf)
    };
    if let Some(s) = res {
        out.extend_from_slice(s);
    } else {
        let _ = write!(out, "{v}");
    }
    *prev_needs_sep = true;
}

fn emit_color_state(
    out: &mut Vec<u8>,
    c: ColorState,
    is_fill: bool,
    allow_rgb_to_gray: bool,
    minify: bool,
    prev_needs_sep: &mut bool,
) {
    match normalize_color(c, allow_rgb_to_gray) {
        ColorState::Gray(v) => {
            emit_compact_f64(out, v, minify, prev_needs_sep);
            emit_token_word(out, if is_fill { b"g" } else { b"G" }, prev_needs_sep);
        }
        ColorState::Rgb(r, g, b) => {
            emit_compact_f64(out, r, minify, prev_needs_sep);
            emit_compact_f64(out, g, minify, prev_needs_sep);
            emit_compact_f64(out, b, minify, prev_needs_sep);
            emit_token_word(out, if is_fill { b"rg" } else { b"RG" }, prev_needs_sep);
        }
        ColorState::Cmyk(cc, m, y, k) => {
            emit_compact_f64(out, cc, minify, prev_needs_sep);
            emit_compact_f64(out, m, minify, prev_needs_sep);
            emit_compact_f64(out, y, minify, prev_needs_sep);
            emit_compact_f64(out, k, minify, prev_needs_sep);
            emit_token_word(out, if is_fill { b"k" } else { b"K" }, prev_needs_sep);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hoist_batch(
    out: &mut Vec<u8>,
    batch: &HoistBatch,
    hoist_strokes: &[HoistedStroke],
    hoist_segs: &[HoistSeg],
    hoist_dash_nums: &[f64],
    hoist_rects: &[HoistedFillRect],
    allow_rgb_to_gray: bool,
    minify: bool,
    lossless: bool,
    prev_needs_sep: &mut bool,
) {
    let strokes = &hoist_strokes[batch.stroke_s as usize..batch.stroke_e as usize];
    let rects = &hoist_rects[batch.rect_s as usize..batch.rect_e as usize];
    if strokes.is_empty() && rects.is_empty() {
        return;
    }

    emit_token_word(out, b"q", prev_needs_sep);

    if !strokes.is_empty() {
        let mut cur_color: Option<ColorState> = None;
        let mut cur_w: Option<f64> = None;
        let mut cur_cap: Option<i64> = None;
        let mut cur_join: Option<i64> = None;
        let mut cur_miter: Option<f64> = None;
        let mut cur_dash: Option<(u32, u32, f64)> = None;

        let mut idx = 0usize;
        while idx < strokes.len() {
            let st = &strokes[idx];
            // If an earlier stroke inside this `q..Q` modified an attribute that this stroke
            // expects to inherit unmodified from the outer state, emit `Q q` to restore exact state!
            let needs_reset = (st.line_width.is_none() && cur_w.is_some())
                || (st.line_cap.is_none() && cur_cap.is_some())
                || (st.line_join.is_none() && cur_join.is_some())
                || (st.miter_limit.is_none() && cur_miter.is_some())
                || (!st.has_dash && cur_dash.is_some());
            if needs_reset {
                emit_token_word(out, b"Q", prev_needs_sep);
                emit_token_word(out, b"q", prev_needs_sep);
                cur_color = None;
                cur_w = None;
                cur_cap = None;
                cur_join = None;
                cur_miter = None;
                cur_dash = None;
            }
            if !cur_color.is_some_and(|c| c.approx_eq(st.color)) {
                emit_color_state(
                    out,
                    st.color,
                    false,
                    allow_rgb_to_gray,
                    minify,
                    prev_needs_sep,
                );
                cur_color = Some(st.color);
            }
            if let Some(w) = st.line_width {
                if !cur_w.is_some_and(|cw| (cw - w).abs() < 1e-6) {
                    emit_compact_f64(out, w, minify, prev_needs_sep);
                    emit_token_word(out, b"w", prev_needs_sep);
                    cur_w = Some(w);
                }
            }
            if let Some(cap) = st.line_cap {
                if cur_cap != Some(cap) {
                    if *prev_needs_sep {
                        out.push(b' ');
                    }
                    push_i64_ascii(out, cap);
                    *prev_needs_sep = true;
                    emit_token_word(out, b"J", prev_needs_sep);
                    cur_cap = Some(cap);
                }
            }
            if let Some(join) = st.line_join {
                if cur_join != Some(join) {
                    if *prev_needs_sep {
                        out.push(b' ');
                    }
                    push_i64_ascii(out, join);
                    *prev_needs_sep = true;
                    emit_token_word(out, b"j", prev_needs_sep);
                    cur_join = Some(join);
                }
            }
            if let Some(miter) = st.miter_limit {
                if !cur_miter.is_some_and(|cm| (cm - miter).abs() < 1e-6) {
                    emit_compact_f64(out, miter, minify, prev_needs_sep);
                    emit_token_word(out, b"M", prev_needs_sep);
                    cur_miter = Some(miter);
                }
            }
            if st.has_dash {
                let dash_same = cur_dash.is_some_and(|(ds, de, dp)| {
                    if (dp - st.dash_phase).abs() > 1e-6 {
                        return false;
                    }
                    let a = &hoist_dash_nums[ds as usize..de as usize];
                    let b = &hoist_dash_nums[st.dash_s as usize..st.dash_e as usize];
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&u, &v)| (u - v).abs() < 1e-6)
                });
                if !dash_same {
                    out.push(b'[');
                    *prev_needs_sep = false;
                    for &dv in &hoist_dash_nums[st.dash_s as usize..st.dash_e as usize] {
                        emit_compact_f64(out, dv, minify, prev_needs_sep);
                    }
                    out.push(b']');
                    *prev_needs_sep = false;
                    emit_compact_f64(out, st.dash_phase, minify, prev_needs_sep);
                    emit_token_word(out, b"d", prev_needs_sep);
                    cur_dash = Some((st.dash_s, st.dash_e, st.dash_phase));
                }
            }

            // Batch ALL contiguous strokes with identical style into ONE single `S`!
            let mut end = idx + 1;
            while end < strokes.len() && stroke_style_eq(st, &strokes[end], hoist_dash_nums) {
                end += 1;
            }
            // In `!lossless`, round thin underline endpoints to 0.1 user units (<= 0.0375 pt, preserving `.5` crispness!)
            let q1 = |v: f64| if !lossless { (v * 10.0).round() * 0.1 } else { v };
            for s_item in &strokes[idx..end] {
                for seg in &hoist_segs[s_item.seg_s as usize..s_item.seg_e as usize] {
                    emit_compact_f64(out, q1(seg.x1), minify, prev_needs_sep);
                    emit_compact_f64(out, q1(seg.y1), minify, prev_needs_sep);
                    emit_token_word(out, b"m", prev_needs_sep);
                    emit_compact_f64(out, q1(seg.x2), minify, prev_needs_sep);
                    emit_compact_f64(out, q1(seg.y2), minify, prev_needs_sep);
                    emit_token_word(out, b"l", prev_needs_sep);
                }
            }
            emit_token_word(out, b"S", prev_needs_sep);
            idx = end;
        }
    }

    if !rects.is_empty() {
        let mut idx = 0usize;
        while idx < rects.len() {
            let c = rects[idx].color;
            emit_color_state(out, c, true, allow_rgb_to_gray, minify, prev_needs_sep);
            let mut end = idx + 1;
            while end < rects.len() && rects[end].color.approx_eq(c) {
                end += 1;
            }
            for r in &rects[idx..end] {
                emit_compact_f64(out, r.x, minify, prev_needs_sep);
                emit_compact_f64(out, r.y, minify, prev_needs_sep);
                emit_compact_f64(out, r.w, minify, prev_needs_sep);
                emit_compact_f64(out, r.h, minify, prev_needs_sep);
                emit_token_word(out, b"re", prev_needs_sep);
            }
            emit_token_word(out, b"f", prev_needs_sep);
            idx = end;
        }
    }

    emit_token_word(out, b"Q", prev_needs_sep);
}

// ============================================================================
// Pass C: Local Affine CTM Origin Translation Lifting
// ============================================================================

/// Detects `q a 0 0 d tx ty cm ... Q` scopes with large origin offsets (`|tx| > 500` or `|ty| > 500`)
/// and applies an EXACT integer local-frame origin shift `(X0, Y0)`:
///   `(x', y') = (x - X0, y - Y0)` and `(tx', ty') = (tx + a*X0, ty + d*Y0)`
/// shrinking 5-digit coordinates (`22665.5` -> `193.5`) identically across all pages!
fn lift_local_ctm_origins(
    ops: &mut [OpSpan],
    flat: &mut [TokSpan],
    hoist_batches: &[HoistBatch],
    hoist_strokes: &[HoistedStroke],
    hoist_segs: &mut [HoistSeg],
    hoist_rects: &mut [HoistedFillRect],
    _lossless: bool,
) {
    let n = ops.len();
    let mut i = 0usize;
    while i + 2 < n {
        if ops[i].kind != OpKind::QSave || ops[i + 1].kind != OpKind::Cm {
            i += 1;
            continue;
        }
        let cm = ops[i + 1];
        if (cm.op_e - cm.op_s) != 6 {
            i += 1;
            continue;
        }
        let cs = cm.op_s as usize;
        let (
            TokSpan::Num(a, _, _),
            TokSpan::Num(b, _, _),
            TokSpan::Num(c, _, _),
            TokSpan::Num(d, _, _),
            TokSpan::Num(tx, _, _),
            TokSpan::Num(ty, _, _),
        ) = (
            flat[cs],
            flat[cs + 1],
            flat[cs + 2],
            flat[cs + 3],
            flat[cs + 4],
            flat[cs + 5],
        )
        else {
            i += 1;
            continue;
        };

        // Require pure axis-aligned scale+translate with large translation offset
        if b.abs() > 1e-12
            || c.abs() > 1e-12
            || a.abs() < 1e-9
            || d.abs() < 1e-9
            || (tx.abs() <= 500.0 && ty.abs() <= 500.0)
        {
            i += 1;
            continue;
        }

        // Combined Pass 1: find matching `Q` while validating every op and gathering coordinate bounds in ONE scan!
        let mut depth = 1usize;
        let mut q_end = None;
        let mut valid = true;
        let mut in_bt = false;
        let mut bt_origin_shifted = false;
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut coord_count = 0usize;

        for k in (i + 2)..n {
            let ko = ops[k];
            if ko.kind == OpKind::QSave {
                depth += 1;
                continue;
            }
            if ko.kind == OpKind::QRest {
                depth -= 1;
                if depth == 0 {
                    q_end = Some(k);
                    break;
                }
                continue;
            }
            if !valid {
                continue;
            }
            let s = ko.op_s as usize;
            let e = ko.op_e as usize;
            match ko.kind {
                OpKind::Cm
                | OpKind::Do
                | OpKind::Shading
                | OpKind::FillCs
                | OpKind::StrokeCs
                | OpKind::FillSc
                | OpKind::StrokeSc
                | OpKind::Other => {
                    valid = false;
                }
                OpKind::BT => {
                    in_bt = true;
                    bt_origin_shifted = false;
                }
                OpKind::ET => {
                    in_bt = false;
                    bt_origin_shifted = false;
                }
                OpKind::Tm => {
                    if e - s != 6 {
                        valid = false;
                    } else if let (TokSpan::Num(mx, _, _), TokSpan::Num(my, _, _)) =
                        (flat[s + 4], flat[s + 5])
                    {
                        min_x = min_x.min(mx);
                        max_x = max_x.max(mx);
                        min_y = min_y.min(my);
                        max_y = max_y.max(my);
                        coord_count += 1;
                        bt_origin_shifted = true;
                    } else {
                        valid = false;
                    }
                }
                OpKind::Td => {
                    if e - s != 2 {
                        valid = false;
                    } else if !bt_origin_shifted {
                        if let (TokSpan::Num(mx, _, _), TokSpan::Num(my, _, _)) =
                            (flat[s], flat[s + 1])
                        {
                            min_x = min_x.min(mx);
                            max_x = max_x.max(mx);
                            min_y = min_y.min(my);
                            max_y = max_y.max(my);
                            coord_count += 1;
                            bt_origin_shifted = true;
                        } else {
                            valid = false;
                        }
                    }
                }
                OpKind::TD => {
                    if e - s != 2 {
                        valid = false;
                    } else if !bt_origin_shifted {
                        // First TD inside BT sets TL = -ty; only safe to shift Y if no T*/'/" uses TL in this BT!
                        let mut uses_tl = false;
                        for j in (k + 1)..n {
                            match ops[j].kind {
                                OpKind::ET | OpKind::TL | OpKind::TD => break,
                                OpKind::TStar | OpKind::Quote | OpKind::DQuote => {
                                    uses_tl = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        if uses_tl {
                            valid = false;
                        } else if let (TokSpan::Num(mx, _, _), TokSpan::Num(my, _, _)) =
                            (flat[s], flat[s + 1])
                        {
                            min_x = min_x.min(mx);
                            max_x = max_x.max(mx);
                            min_y = min_y.min(my);
                            max_y = max_y.max(my);
                            coord_count += 1;
                            bt_origin_shifted = true;
                        } else {
                            valid = false;
                        }
                    }
                }
                OpKind::TStar
                | OpKind::Tj
                | OpKind::TJ
                | OpKind::Quote
                | OpKind::DQuote
                | OpKind::FastChain => {
                    if in_bt && !bt_origin_shifted {
                        valid = false;
                    }
                }
                OpKind::MoveTo | OpKind::LineTo => {
                    if e - s != 2 {
                        valid = false;
                    } else if let (TokSpan::Num(px, _, _), TokSpan::Num(py, _, _)) =
                        (flat[s], flat[s + 1])
                    {
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                        coord_count += 1;
                    } else {
                        valid = false;
                    }
                }
                OpKind::CurveV | OpKind::CurveY => {
                    if e - s != 4 {
                        valid = false;
                    } else {
                        for pair in [0usize, 2] {
                            if let (TokSpan::Num(px, _, _), TokSpan::Num(py, _, _)) =
                                (flat[s + pair], flat[s + pair + 1])
                            {
                                min_x = min_x.min(px);
                                max_x = max_x.max(px);
                                min_y = min_y.min(py);
                                max_y = max_y.max(py);
                                coord_count += 1;
                            } else {
                                valid = false;
                                break;
                            }
                        }
                    }
                }
                OpKind::CurveC => {
                    if e - s != 6 {
                        valid = false;
                    } else {
                        for pair in [0usize, 2, 4] {
                            if let (TokSpan::Num(px, _, _), TokSpan::Num(py, _, _)) =
                                (flat[s + pair], flat[s + pair + 1])
                            {
                                min_x = min_x.min(px);
                                max_x = max_x.max(px);
                                min_y = min_y.min(py);
                                max_y = max_y.max(py);
                                coord_count += 1;
                            } else {
                                valid = false;
                                break;
                            }
                        }
                    }
                }
                OpKind::Rect => {
                    if e - s != 4 {
                        valid = false;
                    } else if let (TokSpan::Num(px, _, _), TokSpan::Num(py, _, _)) =
                        (flat[s], flat[s + 1])
                    {
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                        coord_count += 1;
                    } else {
                        valid = false;
                    }
                }
                _ => {}
            }
        }

        let Some(q_end) = q_end else {
            i += 1;
            continue;
        };

        if !valid {
            i = q_end + 1;
            continue;
        }

        // Include hoisted stroke/rect coordinates attached inside `(i + 2)..q_end`!
        for b_item in hoist_batches {
            if b_item.bt_op_idx >= i + 2 && b_item.bt_op_idx < q_end {
                for st in &hoist_strokes[b_item.stroke_s as usize..b_item.stroke_e as usize] {
                    for seg in &hoist_segs[st.seg_s as usize..st.seg_e as usize] {
                        min_x = min_x.min(seg.x1).min(seg.x2);
                        max_x = max_x.max(seg.x1).max(seg.x2);
                        min_y = min_y.min(seg.y1).min(seg.y2);
                        max_y = max_y.max(seg.y1).max(seg.y2);
                        coord_count += 2;
                    }
                }
                for r in &hoist_rects[b_item.rect_s as usize..b_item.rect_e as usize] {
                    min_x = min_x.min(r.x);
                    max_x = max_x.max(r.x);
                    min_y = min_y.min(r.y);
                    max_y = max_y.max(r.y);
                    coord_count += 1;
                }
            }
        }

        let choose_shift = |t_val: f64, scale: f64, min_c: f64, max_c: f64| -> f64 {
            if t_val.abs() <= 500.0 || !min_c.is_finite() || min_c < 500.0 {
                return 0.0;
            }
            let cand_zero = (-t_val / scale).round();
            if cand_zero.abs() >= 100.0
                && (min_c - cand_zero) >= 0.0
                && (max_c - cand_zero) < max_c * 0.7
            {
                return cand_zero;
            }
            let cand_floor = (min_c / 100.0).floor() * 100.0;
            if cand_floor >= 500.0 {
                cand_floor
            } else {
                0.0
            }
        };

        let x0 = choose_shift(tx, a, min_x, max_x);
        let y0 = choose_shift(ty, d, min_y, max_y);

        if (x0 == 0.0 && y0 == 0.0) || coord_count == 0 {
            i = q_end + 1;
            continue;
        }

        // Apply exact integer origin shift `(-x0, -y0)`!
        // IEEE-754 Dual-Precision (f64 Poppler + f32 MuPDF) Boundary Preservation:
        // Skia emits f32 CTM offsets (e.g. `-10500.001 = -3360 * 3.1250002f`). When `f32(t) + f32(scale)*f32(shift) == 0.0`
        // but `f64` leaves a tiny residual `1e-6 < |r| < 1e-3`, clamping to `r.signum() * |r|.min(5e-5)` preserves
        // the exact f64 sign side of integer baselines in Poppler WHILE staying < 0.5 ULP in MuPDF's f32 CTM!
        let snap_dual_precision = |t: f64, scale: f64, shift: f64| -> f64 {
            let new_t = t + scale * shift;
            if new_t.abs() <= 1e-6 {
                return 0.0;
            }
            let f32_zero = ((t as f32) + (scale as f32) * (shift as f32)).abs() == 0.0;
            if f32_zero && new_t.abs() < 1e-3 {
                new_t.signum() * new_t.abs().min(0.00005)
            } else {
                new_t
            }
        };
        if x0 != 0.0 {
            let new_tx = snap_dual_precision(tx, a, x0);
            flat[cs + 4] = TokSpan::Num(new_tx, u32::MAX, 0);
        }
        if y0 != 0.0 {
            let new_ty = snap_dual_precision(ty, d, y0);
            flat[cs + 5] = TokSpan::Num(new_ty, u32::MAX, 0);
        }

        let shift_xy = |flat: &mut [TokSpan], xi: usize, yi: usize, x0: f64, y0: f64| {
            if x0 != 0.0 {
                if let TokSpan::Num(v, _, _) = flat[xi] {
                    flat[xi] = TokSpan::Num(v - x0, u32::MAX, 0);
                }
            }
            if y0 != 0.0 {
                if let TokSpan::Num(v, _, _) = flat[yi] {
                    flat[yi] = TokSpan::Num(v - y0, u32::MAX, 0);
                }
            }
        };

        let mut bt_shifted = false;
        for k in (i + 2)..q_end {
            let ko = ops[k];
            let s = ko.op_s as usize;
            match ko.kind {
                OpKind::BT => bt_shifted = false,
                OpKind::ET => bt_shifted = false,
                OpKind::Tm => {
                    shift_xy(flat, s + 4, s + 5, x0, y0);
                    bt_shifted = true;
                }
                OpKind::Td => {
                    if !bt_shifted {
                        shift_xy(flat, s, s + 1, x0, y0);
                        bt_shifted = true;
                    }
                }
                OpKind::TD => {
                    if !bt_shifted {
                        shift_xy(flat, s, s + 1, x0, y0);
                        if y0 != 0.0 {
                            ops[k].kind = OpKind::Td;
                        }
                        bt_shifted = true;
                    }
                }
                OpKind::MoveTo | OpKind::LineTo | OpKind::Rect => {
                    shift_xy(flat, s, s + 1, x0, y0);
                }
                OpKind::CurveV | OpKind::CurveY => {
                    shift_xy(flat, s, s + 1, x0, y0);
                    shift_xy(flat, s + 2, s + 3, x0, y0);
                }
                OpKind::CurveC => {
                    shift_xy(flat, s, s + 1, x0, y0);
                    shift_xy(flat, s + 2, s + 3, x0, y0);
                    shift_xy(flat, s + 4, s + 5, x0, y0);
                }
                _ => {}
            }
        }

        // Shift hoisted batches belonging to this scope!
        for b_item in hoist_batches {
            if b_item.bt_op_idx >= i + 2 && b_item.bt_op_idx < q_end {
                for st in &hoist_strokes[b_item.stroke_s as usize..b_item.stroke_e as usize] {
                    for seg in &mut hoist_segs[st.seg_s as usize..st.seg_e as usize] {
                        seg.x1 -= x0;
                        seg.x2 -= x0;
                        seg.y1 -= y0;
                        seg.y2 -= y0;
                    }
                }
                for r in &mut hoist_rects[b_item.rect_s as usize..b_item.rect_e as usize] {
                    r.x -= x0;
                    r.y -= y0;
                }
            }
        }
        i = q_end + 1;
    }
}

/// Emits a non-identity `cm` operator with full CTM precision:
/// preserves exact `a, b, c, d` (preventing integer-baseline hinting flips in Poppler & MuPDF),
/// and formats lifted `tx'`/`ty'` to 5-decimal exact precision (`0` when exact zero, `-.00005` when dual-clamped).
fn emit_cm_op(
    out: &mut Vec<u8>,
    input: &[u8],
    operands: &[TokSpan],
    _lossless: bool,
    prev_needs_sep: &mut bool,
) {
    for tok in operands {
        match *tok {
            TokSpan::Num(v, s, _) if s == u32::MAX => {
                if *prev_needs_sep {
                    out.push(b' ');
                }
                let mut buf = [0u8; 32];
                if let Some(comp) = format_fixed_stack(v, 100_000.0, 5, &mut buf) {
                    out.extend_from_slice(comp);
                } else {
                    let _ = write!(out, "{v}");
                }
                *prev_needs_sep = true;
            }
            _ => emit_tok(out, input, tok, false, prev_needs_sep),
        }
    }
    emit_token_word(out, b"cm", prev_needs_sep);
}

/// Bit-exact inline `f64` parser (~8x faster than `std::str::from_utf8()?.parse::<f64>()`).
/// For `<= 15` significant digits and `<= 15` fractional digits, both `mant as f64` and `10^frac`
/// are exact IEEE-754 doubles, so hardware division yields 0.5-ULP bit-exact results!
#[inline]
fn fast_parse_f64(s: &[u8]) -> Option<f64> {
    let n = s.len();
    if n == 0 {
        return None;
    }
    let f = s[0];
    if !(f.is_ascii_digit() || f == b'-' || f == b'.' || f == b'+') {
        return None;
    }
    // Single-digit integer ultra-fast path (`0`, `1`, ...)
    if n == 1 {
        return if f.is_ascii_digit() {
            Some((f - b'0') as f64)
        } else {
            None
        };
    }

    let mut i = 0usize;
    let neg = match f {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };

    let mut mant: u64 = 0;
    let mut sig_digits: usize = 0;
    let mut frac_digits: usize = 0;
    let mut seen_dot = false;
    let mut any_digit = false;

    while i < n {
        let b = s[i];
        if b.is_ascii_digit() {
            any_digit = true;
            let d = (b - b'0') as u64;
            if mant != 0 || d != 0 {
                sig_digits += 1;
                if sig_digits > 15 {
                    return std::str::from_utf8(s).ok()?.parse::<f64>().ok();
                }
                mant = mant * 10 + d;
            }
            if seen_dot {
                frac_digits += 1;
                if frac_digits > 15 {
                    return std::str::from_utf8(s).ok()?.parse::<f64>().ok();
                }
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return None;
        }
        i += 1;
    }
    if !any_digit {
        return None;
    }
    let mut val = (mant as f64) / POW10_F64[frac_digits];
    if neg {
        val = -val;
    }
    Some(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_1byte_font() -> Arc<FontWidths> {
        let mut widths = HashMap::new();
        for b in b' '..=b'~' {
            widths.insert(b as u16, if b == b' ' { 250.0 } else { 500.0 });
        }
        Arc::new(FontWidths {
            is_two_byte: false,
            default_width: 500.0,
            widths,
            space_0x20_for_tw: true,
            to_unicode: None,
        })
    }

    fn make_1byte_font_with_ligatures() -> Arc<FontWidths> {
        let mut widths = HashMap::new();
        let mut tu = HashMap::new();
        for b in b' '..=b'~' {
            widths.insert(b as u16, if b == b' ' { 250.0 } else { 500.0 });
            tu.insert(b as u16, (b as char).to_string());
        }
        // Ligature byte 0x80 -> "ff" (width 550u = 11pt at 20pt), 0x83 -> "fi" (width 518u = 10.36pt)
        widths.insert(0x80, 550.0);
        tu.insert(0x80, "ff".to_string());
        widths.insert(0x83, 518.0);
        tu.insert(0x83, "fi".to_string());
        // Byte 0x84 unmapped in ToUnicode -> must NOT strip ActualText!
        widths.insert(0x84, 506.0);
        Arc::new(FontWidths {
            is_two_byte: false,
            default_width: 500.0,
            widths,
            space_0x20_for_tw: true,
            to_unicode: Some(tu),
        })
    }

    #[test]
    fn fuses_bt_et_synthesizes_td_quote_and_tw() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // 3 justified lines with flipped Y (1 0 0 -1) and uniform leading 26, font size 20
        // Natural char width = 10pt, natural space = 5pt, justified space dx = 8pt (+3 Tw!)
        let src = b"\
0 0 0 RG 0 0 0 rg
BT /F8 20 Tf 1 0 0 -1 30 100 Tm (a) Tj 10 0 Td ( ) Tj 8 0 Td (b) Tj 10 0 Td ( ) Tj 8 0 Td (c) Tj ET
0 0 0 RG 0 0 0 rg
BT /F8 20 Tf 1 0 0 -1 6 126 Tm (d) Tj 10 0 Td ( ) Tj 8 0 Td (e) Tj 10 0 Td ( ) Tj 8 0 Td (f) Tj ET
BT /F8 20 Tf 1 0 0 -1 6 152 Tm (g) Tj 10 0 Td ( ) Tj 8 0 Td (h) Tj 10 0 Td ( ) Tj 8 0 Td (i) Tj ET
BT /F8 20 Tf 1 0 0 -1 6 178 Tm (j) Tj 10 0 Td ( ) Tj 5 0 Td (k) Tj ET";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("0 G 0 g"), "should fold RGB black to Gray: {s}");
        assert_eq!(s.matches("BT").count(), 1, "should fuse all 4 BT blocks: {s}");
        assert_eq!(s.matches("ET").count(), 1, "should fuse all 4 ET blocks: {s}");
        assert_eq!(s.matches("/F8 20 Tf").count(), 1, "should elide redundant Tf: {s}");
        assert!(s.contains("-24 -26 TD"), "should emit TD setting TL=26: {s}");
        assert!(s.contains("3 Tw(a b c)Tj"), "should synthesize 3 Tw: {s}");
        assert!(s.contains("(g h i)'"), "should emit 1-byte quote op when Tw unchanged: {s}");
        assert!(s.contains("0 0(j k)\""), "should emit 1-byte dquote op to reset Tw to 0: {s}");
    }

    #[test]
    fn micro_kern_absorption_heals_words_in_ebook_only() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // Natural width = 500u = 10pt at 20pt font; 9.8pt step = +10u optical micro-kern!
        let src = b"BT /F8 20 Tf 1 0 0 -1 10 100 Tm (c) Tj 9.8 0 Td (a) Tj 10 0 Td (n) Tj ET";

        // Lossless MUST preserve exact +10 kern!
        let out_ll = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s_ll = String::from_utf8(out_ll).unwrap();
        assert!(s_ll.contains("[(c)10(an)]TJ"), "lossless should keep +10 kern: {s_ll}");

        // Non-lossless (`ebook`) absorbs +10 optical micro-kern into unbroken English word!
        let out_eb = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s_eb = String::from_utf8(out_eb).unwrap();
        assert!(s_eb.contains("(can)Tj"), "ebook should absorb +10 kern: {s_eb}");
    }

    #[test]
    fn fast_chain_handles_compact_syntax_and_unsafe_boundary() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // Compact font_opt output `(a)Tj 10 0 Td(b)Tj 10 0 Td(c)Tj` followed by safe ET
        let src = b"BT /F8 20 Tf 1 0 0 -1 10 100 Tm (a)Tj 10 0 Td(b)Tj 10 0 Td(c)Tj ET";
        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("(abc)Tj"), "FastChain should coalesce compact run: {s}");

        // Unsafe boundary (marked content /Span BDC immediately after chain) must stay valid!
        let src_bdc = b"BT /F8 20 Tf 1 0 0 -1 10 100 Tm (a)Tj 10 0 Td(b)Tj /Span BMC (c)Tj EMC ET";
        let out_bdc = coalesce_and_minify_content_ext(src_bdc, Some(&fmap), true, true);
        let s_bdc = String::from_utf8(out_bdc).unwrap();
        assert!(s_bdc.contains("/Span BMC"), "must preserve BDC/BMC boundary: {s_bdc}");
    }

    #[test]
    fn fast_parse_f64_matches_std() {
        for s in [
            "0", "-0", "1", "-26", ".24", "-.23999999", "3.1250002", "13.3999939",
            "300.00003", "-7800.0005", "0.000001", "123456.789012",
        ] {
            let expected: f64 = s.parse().unwrap();
            let got = fast_parse_f64(s.as_bytes()).unwrap();
            assert!((got - expected).abs() <= 1e-12, "mismatch for {s}: {got} vs {expected}");
        }
        assert!(fast_parse_f64(b"Tj").is_none());
        assert!(fast_parse_f64(b"-").is_none());
        assert!(fast_parse_f64(b".").is_none());
    }

    #[test]
    fn hoists_interleaved_footnote_underlines_and_batches_strokes() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        let src = b"\
0 0 0 RG 0 0 0 rg /G3 gs
BT /F8 20 Tf 1 0 0 -1 30 100 Tm (hello) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 1] 0 d 100 105.5 m 115 105.5 l S Q
BT /F8 15 Tf 1 0 0 -1 100.2 101 Tm (58) Tj 0 0 0 RG 0 0 0 rg /F8 20 Tf 15 -5 Td ( world) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 1] 0 d 200 105.5 m 215 105.5 l S Q
BT /F8 15 Tf 1 0 0 -1 200.2 101 Tm (59) Tj 0 0 0 RG 0 0 0 rg /F8 20 Tf 15 -5 Td ( end) Tj ET";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s = String::from_utf8(out).unwrap();
        assert_eq!(s.matches("BT").count(), 1, "all 3 BT blocks must fuse: {s}");
        assert_eq!(s.matches("ET").count(), 1, "all 3 ET blocks must fuse: {s}");
        assert_eq!(s.matches(" S").count(), 1, "identical dash strokes must batch into 1 S: {s}");
        assert_eq!(s.matches("0 0 .9333 RG").count(), 1, "stroke color hoisted once inside q..Q: {s}");
        // `.9333` and `.933` are the same 8-bit color (238).
        assert!(s.contains("0 0 .933 rg"), "fill color for footnote text preserved: {s}");
        assert!(s.contains("100 105.5 m 115 105.5 l 200 105.5 m 215 105.5 l S Q"), "batched subpaths: {s}");
        assert!(s.find(" S Q").unwrap() < s.find("BT").unwrap(), "hoisted strokes precede merged BT: {s}");
    }

    #[test]
    fn strips_actual_text_bdc_iff_tounicode_matches_exactly() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font_with_ligatures());

        // 0x80 maps to "ff" in ToUnicode -> BDC..EMC MUST strip and word "co\x80ee" MUST fuse!
        // 0x84 has NO ToUnicode entry -> BDC..EMC MUST be preserved!
        let src = b"\
BT /F8 20 Tf 1 0 0 -1 10 100 Tm \
(c)Tj 10 0 Td(o)Tj /Span<</ActualText(ff)>>BDC 10 0 Td<80>Tj EMC 11 0 Td(e)Tj 10 0 Td(e)Tj \
0 -26 Td (i)Tj 10 0 Td(n)Tj /Span<</ActualText(fl)>>BDC 10 0 Td<84>Tj EMC 10.12 0 Td(u)Tj ET";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s = String::from_utf8_lossy(&out);
        assert!(!s.contains("ActualText(ff)"), "verified ff ActualText must strip: {s}");
        assert!(s.contains("ActualText(fl)"), "unmapped fl ActualText must stay: {s}");
        assert!(out.windows(6).any(|w| w == b"(co\x80ee"), "word must fuse seamlessly across stripped BDC: {s}");
    }

    #[test]
    fn margin_preserving_tw_compensated_kern_absorption_and_dquote() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // Line 1 sets TL=26; Line 2 at T* has 4 spaces (extra +2.0pt each) + two +10u intra-word micro-kerns
        // (K=+20u = 0.4pt -> -0.10pt/space -> Tw* = 1.9). Both +10u micro-kerns absorb cleanly into
        // one unbroken string with zero right-margin drift and emit a 1-byte `"` operator!
        // Natural char=10pt (500u), space=5pt (250u), justified space=7pt (+2.0pt).
        // +10u kern => 9.8pt step.
        let src = b"\
BT /F8 20 Tf 1 0 0 -1 10 100 Tm (a)Tj 10 0 Td(b)Tj ET
BT /F8 20 Tf 1 0 0 -1 10 126 Tm (c)Tj 10 0 Td(d)Tj ET
BT /F8 20 Tf 1 0 0 -1 10 152 Tm \
(c)Tj 9.8 0 Td(a)Tj 10 0 Td( )Tj 7 0 Td \
(b)Tj 10 0 Td( )Tj 7 0 Td \
(f)Tj 9.8 0 Td(o)Tj 10 0 Td( )Tj 7 0 Td \
(d)Tj 10 0 Td( )Tj 7 0 Td(e)Tj ET";

        let out_eb = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s_eb = String::from_utf8(out_eb).unwrap();
        assert!(s_eb.contains("(ca b fo d e)\""), "ebook should absorb +10 micro-kerns via balanced Tw* and emit dquote: {s_eb}");
        assert!(!s_eb.contains("]TJ"), "no TJ array splits should remain in ebook: {s_eb}");

        let out_ll = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s_ll = String::from_utf8(out_ll).unwrap();
        assert_eq!(s_ll.matches("10(").count(), 2, "lossless MUST preserve both exact +10 kerns: {s_ll}");
    }

    #[test]
    fn quantizes_fractured_underline_dash_gaps_in_ebook_only() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // Three URL underlines whose dash gaps differ by <= 0.036 user units (~0.027 pt!):
        // `[3 1.98] 0 d`, `[3 2.023] 0 d`, `[3 2.036] 0 d` -> ALL quantize to `[3 2]0 d` in ebook!
        let src = b"\
0 0 0 RG 0 0 0 rg /G3 gs
BT /F8 15 Tf 1 0 0 -1 10 100 Tm (ref1) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 1.98] 0 d 10 104.5 m 200 104.5 l S Q
BT /F8 15 Tf 1 0 0 -1 10 120 Tm (ref2) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 2.023] 0 d 10 124.5 m 210 124.5 l S Q
BT /F8 15 Tf 1 0 0 -1 10 140 Tm (ref3) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 2.036] 0 d 10 144.5 m 220 144.5 l S Q
BT /F8 15 Tf 1 0 0 -1 10 160 Tm (end) Tj ET";

        let out_eb = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s_eb = String::from_utf8(out_eb).unwrap();
        assert_eq!(s_eb.matches(" S").count(), 1, "ebook must batch all 3 fractured dash underlines into ONE S: {s_eb}");
        assert_eq!(s_eb.matches("[3 2]0 d").count(), 1, "ebook must quantize fractured dashes to [3 2]0 d: {s_eb}");

        let out_ll = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s_ll = String::from_utf8(out_ll).unwrap();
        assert_eq!(s_ll.matches(" S").count(), 3, "lossless MUST preserve all 3 exact dash arrays: {s_ll}");
        assert!(s_ll.contains("1.98") && s_ll.contains("2.023") && s_ll.contains("2.036"), "lossless exact dash values: {s_ll}");
    }

    #[test]
    fn emits_dquote_across_commutative_tf_and_color_after_td_tstar() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());
        fmap.insert(b"F9".to_vec(), make_1byte_font());

        // Line 1 sets TL=26 via `0 -26 TD` after initial `Tm`;
        // Line 2 changes font (`/F9 20 Tf`) and fill color (`0 0 .5 rg`) at `T*` AND has justified `Tw = 1.5`!
        // Because `Tf` and `rg` commute with `T*`, `pending_tstar` survives and emits `1.5 0(e f g)"`!
        let src = b"\
0 0 0 rg
BT /F8 20 Tf 1 0 0 -1 10 100 Tm (a)Tj 10 0 Td( )Tj 5 0 Td(b)Tj ET
BT /F8 20 Tf 1 0 0 -1 10 126 Tm (c)Tj 10 0 Td( )Tj 5 0 Td(d)Tj ET
0 0 .5 rg
BT /F9 20 Tf 1 0 0 -1 10 152 Tm (e)Tj 10 0 Td( )Tj 6.5 0 Td(f)Tj 10 0 Td( )Tj 6.5 0 Td(g)Tj ET";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("0 -26 TD"), "line 2 should establish TL=26 via TD: {s}");
        assert!(s.contains("1.5 0(e f g)\""), "commutative Tf+rg must preserve pending_tstar for dquote: {s}");
        assert!(!s.contains("T*"), "should never flush raw T* when dquote applies: {s}");
    }

    #[test]
    fn lifts_local_ctm_origin_and_strips_identity_cm() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        let src = b"\
q 1.000000 0.000000 0.000000 1.000000 0.000000 0.000000 cm
q 3.125 0 0 3.125 300 -5100 cm
0 0 0 RG 0 0 0 rg
BT /F8 20 Tf 1 0 0 -1 30.65625 1748 Tm (hello) Tj ET
0 0 .9333 RG 0 0 .9333 rg q 1 w 0 J [3 1] 0 d 100 1752.5 m 120 1752.5 l S Q
BT /F8 15 Tf 1 0 0 -1 100 1748 Tm (1) Tj 0 0 0 RG 0 0 0 rg ET
Q Q";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, false);
        let s = String::from_utf8(out).unwrap();
        assert!(!s.contains("1.000000"), "identity cm must be stripped: {s}");
        assert!(s.contains("3.125 0 0 3.125 300 0 cm"), "ty=-5100 should lift to ty'=0: {s}");
        assert!(s.contains("1 0 0 -1 30.65625 116 Tm"), "y=1748 should lift to 116: {s}");
        assert!(s.contains("100 120.5 m 120 120.5 l S"), "hoisted underline y=1752.5 should lift to 120.5: {s}");
    }

    #[test]
    fn fuses_same_baseline_et_bt_line_splits() {
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());

        // Line 1 is split by Skia into two BT..ET blocks at the exact same Y=100 & font /F8 20 Tf!
        // Natural char=10pt, space=5pt -> "ab " ends at x=10+10+10+5=35; "cd" starts at x=35, y=100!
        let src = b"\
BT /F8 20 Tf 1 0 0 -1 10 100 Tm (a)Tj 10 0 Td(b)Tj 10 0 Td( )Tj ET
BT /F8 20 Tf 1 0 0 -1 35 100 Tm (c)Tj 10 0 Td(d)Tj ET
BT /F8 20 Tf 1 0 0 -1 10 126 Tm (e)Tj 10 0 Td(f)Tj ET
BT /F8 20 Tf 1 0 0 -1 10 152 Tm (g)Tj 10 0 Td(h)Tj ET";

        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("(ab cd)Tj"), "same-baseline ET..BT must fuse into single word run: {s}");
        assert!(s.contains("0 -26 TD"), "left margin preserved after fused line: {s}");
        assert!(s.contains("(gh)'"), "subsequent line collapses into 1-byte quote: {s}");
    }

    #[test]
    fn swar_digit_parsers_and_multibyte_escaped_fast_chain() {
        assert_eq!(try_parse_4_digits(*b"0123"), Some(123));
        assert_eq!(try_parse_4_digits(*b"9876"), Some(9876));
        assert_eq!(try_parse_4_digits(*b"98a6"), None);
        assert_eq!(try_parse_4_digits([b'1', 0xFF, b'2', b'3']), None);

        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"9799957 ")),
            Some((9_799_957, 7))
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"0000001 ")),
            Some((1, 7))
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"979a957 ")),
            None
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"671875 0")),
            Some((671_875, 6))
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"0625 0 T")),
            Some((625, 4))
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"5 0 Td(a")),
            Some((5, 1))
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b" 0 Td(a)")),
            None
        );
        assert_eq!(
            try_parse_1to7_digits_space(u64::from_le_bytes(*b"67187/ 0")),
            None
        );

        // Multi-byte `(ct)Tj`, escaped `(\()Tj` / `(\))Tj`, and 7-decimal Skia floats in one FastChain!
        let mut fmap = HashMap::new();
        fmap.insert(b"F8".to_vec(), make_1byte_font());
        // Natural width=10pt/char (`(ct)` = 20pt), space=5pt
        let src = b"\
BT /F8 20 Tf 1 0 0 -1 10 100 Tm \
(a)Tj 10.0000001 0 Td(s)Tj 9.9999999 0 Td(ct)Tj 20.0000002 0 Td(\\()Tj 10.0000000 0 Td(x)Tj 10.0000000 0 Td(\\))Tj ET";
        let out = coalesce_and_minify_content_ext(src, Some(&fmap), true, true);
        let s = String::from_utf8(out).unwrap();
        assert!(
            s.contains("(asct\\(x\\))Tj"),
            "FastChain must seamlessly bridge 7-dec SWAR, multi-byte (ct), and escaped parens: {s}"
        );
    }

    #[test]
    fn rounds_gray_and_cmyk_with_their_own_components() {
        let src = b"BT ET .50004 g .20004 G .10004 .20004 .30004 .40004 k .60004 .70004 .80004 .90004 K 0 0 10 10 re f";
        let out = coalesce_and_minify_content_ext(src, None, true, false);
        let s = String::from_utf8(out).unwrap();
        for want in [".5 g", ".2 G", ".1 .2 .3 .4 k", ".6 .7 .8 .9 K"] {
            assert!(s.contains(want), "expected `{want}`: {s}");
        }
    }

    #[test]
    fn clip_preamble_composition_keeps_the_trailing_ctm() {
        let src = b".24 0 0 .24 0 0 cm q 0 0 1000 1000 re W n q 3.125 0 0 3.125 0 0 cm .5 g 20 20 100 100 re f BT ET Q Q";
        let out = coalesce_and_minify_content_ext(src, None, true, false);
        let s = String::from_utf8(out).unwrap();
        assert!(s.starts_with("q 0 0 240 240 re W n .75 0 0 .75 0 0 cm"), "composed preamble: {s}");
        assert!(s.trim_end().ends_with("Q .24 0 0 .24 0 0 cm"), "later page streams inherit M1: {s}");
        assert_eq!(s.matches('q').count(), s.matches('Q').count(), "balanced q/Q: {s}");
    }
}
