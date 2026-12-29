use crate::codecs::flate::decompress_flate;
use crate::config::{CompressConfig, Preset};
use lopdf::{Dictionary, Document, Object, ObjectId};
use std::collections::{BTreeMap, HashMap, HashSet};

const BITMAP_ID_LIMIT: u32 = 500_000;

#[derive(Debug, Default, Clone)]
pub struct StripStats {
    pub stripped_keys: usize,
    pub pruned_objects: usize,
    pub dropped_opaque_smasks: usize,
}

#[derive(Debug, Default, Clone)]
pub struct PageTreeOptStats {
    pub mediabox_hoisted_pages: usize,
    pub resources_inherited_pages: usize,
    pub resources_shared_pages: usize,
    pub annots_inlined: usize,
    pub pruned_objects: usize,
}

/// Strips non-essential PDF bloat (/PieceInfo, /Thumb, /SpiderInfo, /LastModified,
/// /SeparationInfo, /PagePiece, obsolete /ProcSet, empty /StructTreeRoot, orphan
/// /StructParents & /StructParent when no /StructTreeRoot exists, optional /Type on
/// /Link annotations and /Action dicts, redundant /F 4 on invisible links, optional /Metadata)
/// and removes all unreachable/orphan objects via graph reachability from trailer /Root, /Info, /Encrypt.
pub fn strip_bloat_and_prune(doc: &mut Document, cfg: &CompressConfig) -> StripStats {
    strip_bloat_impl(doc, cfg, false)
}

/// Fused single-pass pipeline entry point: strips PDF bloat, drops opaque SMasks,
/// prunes unreachable orphans, and simultaneously tallies exact live reference counts
/// to inline single-ref stateless `/Link` annotations in ONE O(N) linear pass (zero
/// `BTreeMap::remove` rebalancing & zero second full-document traversal!) + clusters
/// pairwise non-overlapping `/Link` arrays once.
pub(crate) fn strip_bloat_prune_and_inline_links(
    doc: &mut Document,
    cfg: &CompressConfig,
) -> StripStats {
    strip_bloat_impl(doc, cfg, cfg.strip_bloat)
}

fn strip_bloat_impl(doc: &mut Document, cfg: &CompressConfig, inline_links: bool) -> StripStats {
    let mut stats = StripStats::default();
    let mut candidate_smasks: HashSet<ObjectId> = HashSet::new();

    if cfg.strip_bloat || cfg.strip_metadata {
        // Check if Catalog points to a genuinely empty /StructTreeRoot (never strip non-empty!)
        if cfg.strip_bloat {
            stats.stripped_keys += strip_empty_struct_tree_root(doc);
        }
        let strip_struct_parents = cfg.strip_bloat && !catalog_has_struct_tree_root(doc);

        // Single direct in-place pass over BTreeMap values: strips dict bloat AND simultaneously
        // discovers any /SMask image references (eliminates a second full-doc scan when none exist!).
        for obj in doc.objects.values_mut() {
            match obj {
                Object::Dictionary(dict) => {
                    stats.stripped_keys += strip_dict_bloat(dict, cfg, strip_struct_parents);
                }
                Object::Stream(stream) => {
                    stats.stripped_keys +=
                        strip_dict_bloat(&mut stream.dict, cfg, strip_struct_parents);
                    if let Ok(Object::Reference(sm_id)) = stream.dict.get(b"SMask") {
                        candidate_smasks.insert(*sm_id);
                    }
                }
                _ => {}
            }
        }

        if cfg.strip_metadata && doc.trailer.remove(b"Info").is_some() {
            stats.stripped_keys += 1;
        }
    } else {
        for obj in doc.objects.values() {
            if let Object::Stream(stream) = obj {
                if let Ok(Object::Reference(sm_id)) = stream.dict.get(b"SMask") {
                    candidate_smasks.insert(*sm_id);
                }
            }
        }
    }

    // Remove fully-opaque /SMask references (alpha == 255 everywhere); O(1) skip when none exist!
    if !candidate_smasks.is_empty() {
        stats.dropped_opaque_smasks = drop_opaque_smasks_candidates(doc, candidate_smasks);
    }

    // Prune unreachable objects (and in pipeline mode, fuse exact ref-counting + O(N) link inlining!)
    if inline_links {
        stats.pruned_objects = prune_unreachable_and_inline_links(doc, cfg);
    } else {
        stats.pruned_objects = prune_unreachable(doc);
    }

    stats
}

fn catalog_has_struct_tree_root(doc: &Document) -> bool {
    let Ok(Object::Reference(root_id)) = doc.trailer.get(b"Root") else {
        return false;
    };
    let Some(Object::Dictionary(cat)) = doc.objects.get(root_id) else {
        return false;
    };
    match cat.get(b"StructTreeRoot") {
        Ok(Object::Null) | Err(_) => false,
        Ok(_) => true,
    }
}

fn strip_empty_struct_tree_root(doc: &mut Document) -> usize {
    let Ok(Object::Reference(root_id)) = doc.trailer.get(b"Root") else {
        return 0;
    };
    let root_id = *root_id;
    let is_empty_str = {
        let Some(Object::Dictionary(cat)) = doc.objects.get(&root_id) else {
            return 0;
        };
        match cat.get(b"StructTreeRoot") {
            Ok(Object::Reference(str_id)) => match doc.objects.get(str_id) {
                Some(Object::Dictionary(st)) => is_struct_tree_empty(st),
                Some(Object::Null) => true,
                _ => false,
            },
            Ok(Object::Dictionary(st)) => is_struct_tree_empty(st),
            Ok(Object::Null) => true,
            _ => false,
        }
    };
    if is_empty_str {
        if let Some(Object::Dictionary(cat)) = doc.objects.get_mut(&root_id) {
            if cat.remove(b"StructTreeRoot").is_some() {
                return 1;
            }
        }
    }
    0
}

#[inline]
fn is_struct_tree_empty(dict: &Dictionary) -> bool {
    match dict.get(b"K") {
        Err(_) | Ok(Object::Null) => true,
        Ok(Object::Array(arr)) => arr.is_empty(),
        _ => false,
    }
}

#[inline]
fn is_zero_num(obj: &Object) -> bool {
    match obj {
        Object::Integer(0) => true,
        Object::Real(f) => f.is_finite() && f.abs() < 1e-6,
        _ => false,
    }
}

#[inline]
fn obj_as_finite_f64(obj: &Object) -> Option<f64> {
    match *obj {
        Object::Integer(i) => Some(i as f64),
        Object::Real(f) if f.is_finite() && f.abs() < 1_000_000.0 => Some(f as f64),
        _ => None,
    }
}

/// True on presets where invisible `/Link` hitbox & destination 1 pt integer quantization
/// and non-overlapping `/Annots` clustering are enabled (never on `Lossless` or `Prepress`).
#[inline]
fn should_quantize_links_1pt(cfg: &CompressConfig) -> bool {
    !cfg.lossless && cfg.preset != Preset::Prepress
}

/// Rounds finite floating-point coordinates to 0.01 pt (2 decimal places), snapping exact
/// integers to `Object::Integer` for compact PDF serialization.
#[inline]
fn round_coord_2dp(obj: &mut Object) {
    if let Object::Real(f) = *obj {
        if f.is_finite() && f.abs() < 1_000_000.0 {
            let q = ((f as f64) * 100.0).round() as i64;
            if q % 100 == 0 {
                *obj = Object::Integer(q / 100);
            } else {
                *obj = Object::Real((q as f64 / 100.0) as f32);
            }
        }
    }
}

/// Rounds a finite coordinate to nearest integer `1 pt` (`Object::Integer`).
#[inline]
fn round_coord_1pt(obj: &mut Object) {
    if let Object::Real(f) = *obj {
        if f.is_finite() && f.abs() < 1_000_000.0 {
            *obj = Object::Integer((f as f64).round() as i64);
        }
    }
}

/// Outward-rounds a `/Link` `/Rect [x0 y0 x1 y1]` to integer `1 pt` (`floor` on min, `ceil` on max)
/// after snapping 0.001 pt `f32` ulp jitter so clickable hitboxes NEVER shrink by even `0.001 pt`
/// while eliminating fractional coordinate entropy across thousands of invisible links.
#[inline]
fn quantize_link_rect_outward_1pt(rect: &mut [Object]) {
    if rect.len() != 4 {
        return;
    }
    let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
        obj_as_finite_f64(&rect[0]),
        obj_as_finite_f64(&rect[1]),
        obj_as_finite_f64(&rect[2]),
        obj_as_finite_f64(&rect[3]),
    ) else {
        return;
    };
    let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    let (min_y, max_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    // Milli-point snap cancels IEEE-754 f32 representation noise (e.g. 435.00003 -> 435.000)
    // before exact integer outward floor/ceil via Euclidean division (exact for negatives too!).
    let nx0 = ((min_x * 1000.0).round() as i64).div_euclid(1000);
    let ny0 = ((min_y * 1000.0).round() as i64).div_euclid(1000);
    let nx1 = (((max_x * 1000.0).round() as i64) + 999).div_euclid(1000);
    let ny1 = (((max_y * 1000.0).round() as i64) + 999).div_euclid(1000);
    rect[0] = Object::Integer(nx0);
    rect[1] = Object::Integer(ny0);
    rect[2] = Object::Integer(nx1);
    rect[3] = Object::Integer(ny1);
}

/// Quantizes explicit destination array coordinates (ISO 32000-1 Table 151) to nearest `1 pt`,
/// preserving `/XYZ` non-zero magnification factors (zoom) at 2dp precision.
#[inline]
fn quantize_dest_array_1pt(dest: &mut [Object]) {
    if dest.len() < 3 {
        return;
    }
    let Some(Object::Name(mode)) = dest.get(1) else {
        return;
    };
    match mode.as_slice() {
        b"XYZ" => {
            if let Some(x) = dest.get_mut(2) {
                round_coord_1pt(x);
            }
            if let Some(y) = dest.get_mut(3) {
                round_coord_1pt(y);
            }
            if let Some(z) = dest.get_mut(4) {
                if is_zero_num(z) {
                    *z = Object::Integer(0);
                } else {
                    round_coord_2dp(z);
                }
            }
        }
        b"FitH" | b"FitV" | b"FitBH" | b"FitBV" => {
            if let Some(c) = dest.get_mut(2) {
                round_coord_1pt(c);
            }
        }
        b"FitR" => {
            for item in dest.iter_mut().skip(2).take(4) {
                round_coord_1pt(item);
            }
        }
        _ => {}
    }
}

/// Converts a pure printable-ASCII UTF-16BE PDF text string (`0xFE 0xFF 0x00 c0 0x00 c1 ...`)
/// to standard PDFDocEncoding ASCII (`c0 c1 ...`) per ISO 32000-1 §7.9.2.2 (100% lossless,
/// halves raw byte length of outline/bookmark titles!).
#[inline]
fn try_compact_utf16be_ascii(obj: &mut Object) -> bool {
    let Object::String(bytes, fmt) = obj else {
        return false;
    };
    if bytes.len() < 4 || (bytes.len() & 1) != 0 || bytes[0] != 0xFE || bytes[1] != 0xFF {
        return false;
    }
    let payload = &bytes[2..];
    for pair in payload.chunks_exact(2) {
        if pair[0] != 0 || pair[1] < 0x20 || pair[1] > 0x7E {
            return false;
        }
    }
    let mut ascii = Vec::with_capacity(payload.len() / 2);
    for pair in payload.chunks_exact(2) {
        ascii.push(pair[1]);
    }
    *bytes = ascii;
    *fmt = lopdf::StringFormat::Literal;
    true
}

fn compact_inline_action_dict(act: &mut Dictionary, quantize_1pt: bool) -> usize {
    let mut removed = 0usize;
    let mut has_s = false;
    let mut is_goto = false;
    let mut has_type_action = false;
    let mut has_dest_arr = false;
    for (k, v) in act.iter() {
        match k.as_slice() {
            b"S" => {
                has_s = true;
                if matches!(v, Object::Name(n) if n == b"GoTo" || n == b"GoToR") {
                    is_goto = true;
                }
            }
            b"Type" if matches!(v, Object::Name(n) if n == b"Action") => {
                has_type_action = true;
            }
            b"D" if quantize_1pt && matches!(v, Object::Array(_)) => {
                has_dest_arr = true;
            }
            _ => {}
        }
    }
    if has_s && has_type_action && act.remove(b"Type").is_some() {
        removed += 1;
    }
    if is_goto && has_dest_arr {
        if let Ok(Object::Array(dest)) = act.get_mut(b"D") {
            quantize_dest_array_1pt(dest);
        }
    }
    removed
}

fn strip_dict_bloat(dict: &mut Dictionary, cfg: &CompressConfig, strip_struct_parents: bool) -> usize {
    // Fast zero-hash key-length pre-scan: rejects untouched PDF dictionaries in a few nanoseconds
    // and records exact bitmasks so removals & in-place value mutations avoid redundant SipHashes!
    const BM_PIECEINFO: u8 = 1 << 0;
    const BM_THUMB: u8 = 1 << 1;
    const BM_SPIDERINFO: u8 = 1 << 2;
    const BM_LASTMOD: u8 = 1 << 3;
    const BM_SEPINFO: u8 = 1 << 4;
    const BM_PAGEPIECE: u8 = 1 << 5;
    const BM_PROCSET: u8 = 1 << 6;

    let quantize_1pt = should_quantize_links_1pt(cfg);
    let mut bloat_mask = 0u8;
    let mut has_struct_parent = false;
    let mut has_struct_parents = false;
    let mut has_resources = false;
    let mut has_metadata = false;
    let mut has_utf16_title = false;
    let mut is_link_annot = false;
    let mut has_type_annot = false;
    let mut has_type_action = false;
    let mut has_s_key = false;
    let mut is_goto_action = false;
    let mut has_d_arr = false;
    let mut has_f4 = false;
    let mut has_ap = false;
    let mut has_invisible_border = false;
    let mut has_inline_action = false;
    let mut has_rect_arr = false;
    let mut has_dest_arr = false;
    let mut has_inline_annot_dicts = false;

    for (k, v) in dict.iter() {
        let kb = k.as_slice();
        match kb.len() {
            1 if cfg.strip_bloat => match kb[0] {
                b'S' => {
                    has_s_key = true;
                    if matches!(v, Object::Name(n) if n == b"GoTo" || n == b"GoToR") {
                        is_goto_action = true;
                    }
                }
                b'D' if quantize_1pt && matches!(v, Object::Array(_)) => has_d_arr = true,
                b'F' if matches!(v, Object::Integer(4)) => has_f4 = true,
                b'A' if matches!(v, Object::Dictionary(_)) => has_inline_action = true,
                _ => {}
            },
            2 if cfg.strip_bloat => match kb {
                b"AP" => has_ap = true,
                b"BS" => {
                    if let Object::Dictionary(bs) = v {
                        if bs.get(b"W").ok().is_some_and(is_zero_num) {
                            has_invisible_border = true;
                        }
                    }
                }
                _ => {}
            },
            4 if cfg.strip_bloat => match kb {
                b"Type" => {
                    if let Object::Name(n) = v {
                        if n == b"Annot" {
                            has_type_annot = true;
                        } else if n == b"Action" {
                            has_type_action = true;
                        }
                    }
                }
                b"Rect" if quantize_1pt && matches!(v, Object::Array(_)) => has_rect_arr = true,
                b"Dest" if quantize_1pt && matches!(v, Object::Array(_)) => has_dest_arr = true,
                _ => {}
            },
            5 if cfg.strip_bloat => {
                if kb == b"Thumb" {
                    bloat_mask |= BM_THUMB;
                } else if kb == b"Title"
                    && matches!(v, Object::String(b, _) if b.len() >= 4 && b[0] == 0xFE && b[1] == 0xFF)
                {
                    has_utf16_title = true;
                }
            }
            6 if cfg.strip_bloat => {
                if kb == b"Border" {
                    if let Object::Array(border) = v {
                        if border.len() >= 3 && is_zero_num(&border[2]) {
                            has_invisible_border = true;
                        }
                    }
                } else if kb == b"Annots" {
                    if let Object::Array(arr) = v {
                        if arr.iter().any(|item| matches!(item, Object::Dictionary(_))) {
                            has_inline_annot_dicts = true;
                        }
                    }
                }
            }
            7 if cfg.strip_bloat => {
                if kb == b"ProcSet" {
                    bloat_mask |= BM_PROCSET;
                } else if kb == b"Subtype" && matches!(v, Object::Name(n) if n == b"Link") {
                    is_link_annot = true;
                }
            }
            8 if cfg.strip_metadata && kb == b"Metadata" => has_metadata = true,
            9 if cfg.strip_bloat => {
                if kb == b"Resources" {
                    has_resources = true;
                } else if kb == b"PieceInfo" {
                    bloat_mask |= BM_PIECEINFO;
                } else if kb == b"PagePiece" {
                    bloat_mask |= BM_PAGEPIECE;
                }
            }
            10 if cfg.strip_bloat && kb == b"SpiderInfo" => bloat_mask |= BM_SPIDERINFO,
            12 if cfg.strip_bloat => {
                if kb == b"LastModified" {
                    bloat_mask |= BM_LASTMOD;
                } else if strip_struct_parents && kb == b"StructParent" {
                    has_struct_parent = true;
                }
            }
            13 if strip_struct_parents && kb == b"StructParents" => has_struct_parents = true,
            14 if cfg.strip_bloat && kb == b"SeparationInfo" => bloat_mask |= BM_SEPINFO,
            _ => {}
        }
    }

    let can_strip_f4 = has_f4 && !has_ap && has_invisible_border;
    let needs_link_opt = is_link_annot
        && (has_type_annot || can_strip_f4 || has_inline_action || has_rect_arr || has_dest_arr);
    let needs_action_opt =
        !is_link_annot && has_s_key && (has_type_action || (is_goto_action && has_d_arr));
    let needs_outline_dest = !is_link_annot && has_dest_arr;

    if bloat_mask == 0
        && !has_struct_parent
        && !has_struct_parents
        && !has_resources
        && !has_metadata
        && !has_utf16_title
        && !needs_link_opt
        && !needs_action_opt
        && !needs_outline_dest
        && !has_inline_annot_dicts
    {
        return 0;
    }

    let mut removed = 0;

    // 1. In-place value mutations in ONE zero-SipHash `iter_mut()` pass!
    let needs_val_mut = (is_link_annot && (has_inline_action || has_rect_arr || has_dest_arr))
        || (needs_action_opt && is_goto_action && has_d_arr)
        || needs_outline_dest
        || has_inline_annot_dicts
        || has_resources
        || has_utf16_title;

    if needs_val_mut {
        for (k, v) in dict.iter_mut() {
            let kb = k.as_slice();
            match kb.len() {
                1 => match kb[0] {
                    b'A' if is_link_annot && has_inline_action => {
                        if let Object::Dictionary(act) = v {
                            removed += compact_inline_action_dict(act, quantize_1pt);
                        }
                    }
                    b'D' if needs_action_opt && is_goto_action && has_d_arr => {
                        if let Object::Array(dest) = v {
                            quantize_dest_array_1pt(dest);
                        }
                    }
                    _ => {}
                },
                4 => match kb {
                    b"Rect" if is_link_annot && has_rect_arr => {
                        if let Object::Array(rect) = v {
                            quantize_link_rect_outward_1pt(rect);
                        }
                    }
                    b"Dest" if has_dest_arr => {
                        if let Object::Array(dest) = v {
                            quantize_dest_array_1pt(dest);
                        }
                    }
                    _ => {}
                },
                5 if has_utf16_title && kb == b"Title" => {
                    let _ = try_compact_utf16be_ascii(v);
                }
                6 if has_inline_annot_dicts && kb == b"Annots" => {
                    if let Object::Array(annots) = v {
                        for item in annots.iter_mut() {
                            if let Object::Dictionary(ad) = item {
                                removed += strip_dict_bloat(ad, cfg, strip_struct_parents);
                            }
                        }
                    }
                }
                9 if has_resources && kb == b"Resources" => {
                    if let Object::Dictionary(res) = v {
                        let mut rmask = 0u8;
                        for (rk, _) in res.iter() {
                            match rk.as_slice() {
                                b"ProcSet" => rmask |= 1,
                                b"PieceInfo" => rmask |= 2,
                                b"LastModified" => rmask |= 4,
                                b"PagePiece" => rmask |= 8,
                                _ => {}
                            }
                        }
                        if rmask != 0 {
                            if (rmask & 1) != 0 && res.remove(b"ProcSet").is_some() {
                                removed += 1;
                            }
                            if (rmask & 2) != 0 && res.remove(b"PieceInfo").is_some() {
                                removed += 1;
                            }
                            if (rmask & 4) != 0 && res.remove(b"LastModified").is_some() {
                                removed += 1;
                            }
                            if (rmask & 8) != 0 && res.remove(b"PagePiece").is_some() {
                                removed += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Exact-mask key removals (zero probes for absent keys!)
    if bloat_mask != 0 {
        if (bloat_mask & BM_PIECEINFO) != 0 && dict.remove(b"PieceInfo").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_THUMB) != 0 && dict.remove(b"Thumb").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_SPIDERINFO) != 0 && dict.remove(b"SpiderInfo").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_LASTMOD) != 0 && dict.remove(b"LastModified").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_SEPINFO) != 0 && dict.remove(b"SeparationInfo").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_PAGEPIECE) != 0 && dict.remove(b"PagePiece").is_some() {
            removed += 1;
        }
        if (bloat_mask & BM_PROCSET) != 0 && dict.remove(b"ProcSet").is_some() {
            removed += 1;
        }
    }

    if has_struct_parents && dict.remove(b"StructParents").is_some() {
        removed += 1;
    }
    if has_struct_parent && dict.remove(b"StructParent").is_some() {
        removed += 1;
    }

    if is_link_annot {
        // ISO 32000-1 Table 164: /Type is optional on annotation dictionaries when /Subtype is present.
        if has_type_annot && dict.remove(b"Type").is_some() {
            removed += 1;
        }
        // Print flag (/F 4) has zero effect on invisible link annotations without /AP.
        if can_strip_f4 && dict.remove(b"F").is_some() {
            removed += 1;
        }
    } else if needs_action_opt && has_type_action && dict.remove(b"Type").is_some() {
        removed += 1;
    }

    if has_metadata && dict.remove(b"Metadata").is_some() {
        removed += 1;
    }

    removed
}

fn drop_opaque_smasks_candidates(
    doc: &mut Document,
    candidate_smasks: HashSet<ObjectId>,
) -> usize {
    if candidate_smasks.is_empty() {
        return 0;
    }

    let mut opaque_smask_ids: HashSet<ObjectId> = HashSet::new();
    for sm_id in candidate_smasks {
        if let Ok(Object::Stream(sm)) = doc.get_object(sm_id) {
            // 255 means opaque only for default 8-bit alpha. In particular,
            // /Decode [1 0] makes a plane of 255s completely transparent.
            if sm.dict.has(b"Decode")
                || !matches!(sm.dict.get(b"BitsPerComponent"), Ok(Object::Integer(8)))
            {
                continue;
            }
            let dimension = |key: &[u8]| {
                usize::try_from(sm.dict.get(key).ok()?.as_i64().ok()?).ok()
            };
            let expected = dimension(b"Width")
                .and_then(|w| w.checked_mul(dimension(b"Height")?));
            if let Some(decoded) = decode_smask_fast(sm) {
                if !decoded.is_empty() && Some(decoded.len()) == expected
                    && decoded.iter().all(|&b| b == 255)
                {
                    opaque_smask_ids.insert(sm_id);
                }
            }
        }
    }

    if opaque_smask_ids.is_empty() {
        return 0;
    }

    let mut dropped = 0;
    for obj in doc.objects.values_mut() {
        if let Object::Stream(stream) = obj {
            let should_remove = matches!(
                stream.dict.get(b"SMask"),
                Ok(Object::Reference(id)) if opaque_smask_ids.contains(id)
            );
            if should_remove {
                stream.dict.remove(b"SMask");
                dropped += 1;
            }
        }
    }
    dropped
}

fn decode_smask_fast(sm: &lopdf::Stream) -> Option<Vec<u8>> {
    let has_dp = sm.dict.get(b"DecodeParms").is_ok();
    if !has_dp {
        match sm.dict.get(b"Filter") {
            Err(_) => return Some(sm.content.clone()),
            Ok(Object::Name(n)) if n == b"FlateDecode" => {
                return decompress_flate(&sm.content, None).ok();
            }
            Ok(Object::Array(a)) if a.is_empty() => return Some(sm.content.clone()),
            Ok(Object::Array(a))
                if a.len() == 1 && matches!(&a[0], Object::Name(n) if n == b"FlateDecode") =>
            {
                return decompress_flate(&sm.content, None).ok();
            }
            _ => {}
        }
    }
    sm.decompressed_content().ok()
}

/// Compact L1-cache bitset for reachability traversal of generation-0 objects,
/// with automatic `HashSet` overflow for object numbers >= 500_000 or non-zero generations.
struct ReachableSet {
    words: Vec<u64>,
    limit: u32,
    overflow: HashSet<ObjectId>,
    total_marked: usize,
}

impl ReachableSet {
    fn new(max_id: u32) -> Self {
        let limit = max_id.saturating_add(1).min(BITMAP_ID_LIMIT);
        let n_words = (limit as usize + 63) / 64;
        Self {
            words: vec![0u64; n_words],
            limit,
            overflow: HashSet::new(),
            total_marked: 0,
        }
    }

    #[inline(always)]
    fn insert(&mut self, id: ObjectId) -> bool {
        if id.1 == 0 && id.0 < self.limit {
            let w = (id.0 >> 6) as usize;
            let mask = 1u64 << (id.0 & 63);
            let prev = self.words[w];
            if (prev & mask) != 0 {
                return false;
            }
            self.words[w] = prev | mask;
            self.total_marked += 1;
            true
        } else if self.overflow.insert(id) {
            self.total_marked += 1;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn contains(&self, id: ObjectId) -> bool {
        if id.1 == 0 && id.0 < self.limit {
            let w = (id.0 >> 6) as usize;
            let mask = 1u64 << (id.0 & 63);
            (self.words[w] & mask) != 0
        } else {
            self.overflow.contains(&id)
        }
    }
}

/// Fast bitmap-accelerated reachability pruning from trailer keys (/Root, /Info, /Encrypt).
pub fn prune_unreachable(doc: &mut Document) -> usize {
    let max_id = doc.objects.keys().next_back().map(|&(id, _)| id).unwrap_or(0);
    let mut reachable = ReachableSet::new(max_id);
    let mut stack: Vec<ObjectId> = Vec::with_capacity(256);

    for key in [b"Root".as_slice(), b"Info".as_slice(), b"Encrypt".as_slice()] {
        if let Ok(obj) = doc.trailer.get(key) {
            collect_refs(obj, &mut stack, &mut reachable);
        }
    }

    if reachable.total_marked == 0 {
        return 0;
    }

    let mut present_reachable = 0usize;
    while let Some(id) = stack.pop() {
        if let Some(obj) = doc.objects.get(&id) {
            present_reachable += 1;
            collect_refs(obj, &mut stack, &mut reachable);
        }
    }

    let before = doc.objects.len();
    if present_reachable == before {
        return 0;
    }
    doc.objects.retain(|&id, _| reachable.contains(id));
    before.saturating_sub(doc.objects.len())
}

/// Fused single-pass reachability pruner + exact live ref-counter + O(N) linear `/Link` inliner!
/// Eliminates the second full-document `RefCountTable::build` scan and all `BTreeMap::remove`
/// rebalancing when inlining thousands of single-ref `/Link` annotations!
fn prune_unreachable_and_inline_links(doc: &mut Document, cfg: &CompressConfig) -> usize {
    let max_id = doc.objects.keys().next_back().map(|&(id, _)| id).unwrap_or(0);
    let all_gen0 = doc.objects.keys().all(|&(_, g)| g == 0);
    let mut reachable = ReachableSet::new(max_id);
    let mut ref_counts = if all_gen0 && max_id < BITMAP_ID_LIMIT {
        RefCountTable::Flat(vec![0u32; max_id as usize + 1])
    } else {
        RefCountTable::Map(HashMap::with_capacity(doc.objects.len()))
    };
    let mut stack: Vec<ObjectId> = Vec::with_capacity(256);

    for key in [b"Root".as_slice(), b"Info".as_slice(), b"Encrypt".as_slice()] {
        if let Ok(obj) = doc.trailer.get(key) {
            collect_refs_and_counts(obj, &mut stack, &mut reachable, &mut ref_counts);
        }
    }

    if reachable.total_marked == 0 {
        return 0;
    }

    let mut present_reachable = 0usize;
    let mut pages_with_annots: Vec<ObjectId> = Vec::new();
    while let Some(id) = stack.pop() {
        if let Some(obj) = doc.objects.get(&id) {
            present_reachable += 1;
            if let Object::Dictionary(d) = obj {
                let mut is_page = false;
                let mut has_annots = false;
                for (k, v) in d.iter() {
                    let kb = k.as_slice();
                    if kb.len() == 4 && kb == b"Type" {
                        if matches!(v, Object::Name(n) if n == b"Page") {
                            is_page = true;
                        }
                    } else if kb.len() == 6 && kb == b"Annots" {
                        has_annots = true;
                    }
                    collect_refs_and_counts(v, &mut stack, &mut reachable, &mut ref_counts);
                }
                if is_page && has_annots {
                    pages_with_annots.push(id);
                }
            } else {
                collect_refs_and_counts(obj, &mut stack, &mut reachable, &mut ref_counts);
            }
        }
    }

    let before = doc.objects.len();
    let do_sort = should_quantize_links_1pt(cfg);

    if pages_with_annots.is_empty() {
        if present_reachable == before {
            return 0;
        }
        doc.objects.retain(|&id, _| reachable.contains(id));
        return before.saturating_sub(doc.objects.len());
    }

    // Inline any single-ref indirect `/Annots` array objects first (rare, <= 1/page)
    for &page_id in &pages_with_annots {
        let indirect_arr_id = doc
            .objects
            .get(&page_id)
            .and_then(|o| o.as_dict().ok())
            .and_then(|d| d.get(b"Annots").ok())
            .and_then(|o| o.as_reference().ok())
            .filter(|&aid| {
                ref_counts.get(aid) == 1
                    && matches!(doc.objects.get(&aid), Some(Object::Array(_)))
            });
        if let Some(arr_id) = indirect_arr_id {
            if let Some(arr_obj) = doc.objects.remove(&arr_id) {
                if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                    pg.set("Annots", arr_obj);
                }
            }
        }
    }

    // Build flat O(1) claim table: single-ref ObjectId -> (page_idx, annot_slot)
    let use_flat = all_gen0 && max_id < BITMAP_ID_LIMIT;
    let mut flat_claim: Vec<(u32, u32)> = if use_flat {
        vec![(u32::MAX, 0); max_id as usize + 1]
    } else {
        Vec::new()
    };
    let mut map_claim: HashMap<ObjectId, (u32, u32)> = HashMap::new();
    let mut any_claimed = false;

    for (pidx, &page_id) in pages_with_annots.iter().enumerate() {
        let Some(Object::Dictionary(pg)) = doc.objects.get(&page_id) else {
            continue;
        };
        let Ok(Object::Array(annots)) = pg.get(b"Annots") else {
            continue;
        };
        for (slot, item) in annots.iter().enumerate() {
            if let Object::Reference(aid) = *item {
                if ref_counts.get(aid) == 1 {
                    any_claimed = true;
                    if use_flat && aid.1 == 0 && (aid.0 as usize) < flat_claim.len() {
                        flat_claim[aid.0 as usize] = (pidx as u32, slot as u32);
                    } else {
                        map_claim.insert(aid, (pidx as u32, slot as u32));
                    }
                }
            }
        }
    }

    // ONE linear pass over doc.objects: drops unreachable orphans AND moves all claimed
    // safe stateless /Link dicts straight out into `claimed_by_page` (zero BTreeMap::remove!).
    let mut claimed_by_page: Vec<Vec<(usize, Object)>> = if any_claimed {
        vec![Vec::new(); pages_with_annots.len()]
    } else {
        Vec::new()
    };

    if any_claimed || present_reachable < before {
        let old_objs = std::mem::take(&mut doc.objects);
        let mut kept: Vec<(ObjectId, Object)> = Vec::with_capacity(present_reachable);
        for (id, obj) in old_objs {
            if !reachable.contains(id) {
                continue;
            }
            if any_claimed {
                let claim = if use_flat && id.1 == 0 && (id.0 as usize) < flat_claim.len() {
                    let c = flat_claim[id.0 as usize];
                    if c.0 != u32::MAX { Some(c) } else { None }
                } else {
                    map_claim.get(&id).copied()
                };
                if let Some((pidx, slot)) = claim {
                    if let Object::Dictionary(ref d) = obj {
                        if is_safe_inlineable_link(d) {
                            claimed_by_page[pidx as usize].push((slot as usize, obj));
                            continue;
                        }
                    }
                }
            }
            kept.push((id, obj));
        }
        // `kept` is strictly ascending by ObjectId -> O(N) bulk BTreeMap construction!
        doc.objects = kept.into_iter().collect();
    }

    // Splice claimed /Link dicts into their owning /Page /Annots arrays & sort non-overlapping once!
    let mut sort_scratch = SortAnnotsScratch::default();
    for (pidx, &page_id) in pages_with_annots.iter().enumerate() {
        let claimed = if any_claimed {
            std::mem::take(&mut claimed_by_page[pidx])
        } else {
            Vec::new()
        };
        if !claimed.is_empty() || do_sort {
            if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                if let Ok(Object::Array(annots)) = pg.get_mut(b"Annots") {
                    for (slot, annot_obj) in claimed {
                        annots[slot] = annot_obj;
                    }
                    if do_sort {
                        sort_non_overlapping_link_annots_with(annots, &mut sort_scratch);
                    }
                }
            }
        }
    }

    before.saturating_sub(doc.objects.len())
}

fn collect_refs_and_counts(
    obj: &Object,
    stack: &mut Vec<ObjectId>,
    seen: &mut ReachableSet,
    ref_counts: &mut RefCountTable,
) {
    match obj {
        Object::Reference(id) => {
            ref_counts.inc(*id);
            if seen.insert(*id) {
                stack.push(*id);
            }
        }
        Object::Array(arr) => {
            for item in arr {
                collect_refs_and_counts(item, stack, seen, ref_counts);
            }
        }
        Object::Dictionary(dict) => {
            for (_, val) in dict.iter() {
                collect_refs_and_counts(val, stack, seen, ref_counts);
            }
        }
        Object::Stream(stream) => {
            for (_, val) in stream.dict.iter() {
                collect_refs_and_counts(val, stack, seen, ref_counts);
            }
        }
        _ => {}
    }
}

fn collect_refs(obj: &Object, stack: &mut Vec<ObjectId>, seen: &mut ReachableSet) {
    match obj {
        Object::Reference(id) => {
            if seen.insert(*id) {
                stack.push(*id);
            }
        }
        Object::Array(arr) => {
            for item in arr {
                collect_refs(item, stack, seen);
            }
        }
        Object::Dictionary(dict) => {
            for (_, val) in dict.iter() {
                collect_refs(val, stack, seen);
            }
        }
        Object::Stream(stream) => {
            for (_, val) in stream.dict.iter() {
                collect_refs(val, stack, seen);
            }
        }
        _ => {}
    }
}

/// Performs Theory V-B lossless structural compaction right before final serialization
/// (after font/vector unification and object deduplication):
/// 1. **Inheritable `/Pages` `/MediaBox` Hoisting** (ISO 32000-1 Table 30): hoists the modal
///    `/MediaBox` onto each `/Pages` node and strips matching `/MediaBox` entries from direct
///    `/Page` kids (pushing down prior inherited boxes whenever needed for 100% exactness).
/// 2. **Chromatic Collision-Free Superset `/Resources` Inheritance & Sharing**:
///    Models resource-name conflicts across direct `/Page` kids as a graph coloring problem.
///    Every color class $C_k$ is an independent set whose union dictionary $U(C_k)$ has zero
///    name collisions and is semantically identical for every page $p \in C_k$:
///    - Largest class $C_0$ is hoisted onto the parent `/Pages /Resources` (deleting `/Resources`
///      completely from all $p \in C_0$ — 0 bytes/page!).
///    - Secondary classes $C_k$ ($|C_k| \ge 2$) share a single compact indirect `/Resources` object.
///    - Exact-duplicate inline `/Resources` dicts (e.g., repeated `/XObject` watermarks/logos)
///      with count $\ge 2$ are promoted to a single shared indirect object.
/// 3. **Single-Reference `/Link` Annotation Direct Inlining**: moves stateless `/Subtype /Link`
///    annotations with exact document-wide reference in-degree `== 1` directly into their owning
///    `/Page /Annots [...]` array, eliminating `ObjStm` header entries, `XRef` rows, and indirect
///    reference strings while preserving 100% link fidelity across qpdf, Poppler, MuPDF, and PDFKit.
pub fn optimize_page_tree_and_annots(doc: &mut Document, cfg: &CompressConfig) -> PageTreeOptStats {
    optimize_page_tree_impl(doc, cfg, true)
}

/// Pipeline Step 6b entry point: hoists inheritable `/MediaBox` & Chromatic Superset `/Resources`
/// (skips redundant `/Annots` re-scan & re-sorting when Step 1 already fused link inlining!).
pub(crate) fn optimize_page_tree_only(
    doc: &mut Document,
    cfg: &CompressConfig,
) -> PageTreeOptStats {
    optimize_page_tree_impl(doc, cfg, false)
}

fn optimize_page_tree_impl(
    doc: &mut Document,
    cfg: &CompressConfig,
    run_inline_annots: bool,
) -> PageTreeOptStats {
    let mut stats = PageTreeOptStats::default();
    if !cfg.strip_bloat {
        return stats;
    }

    let mut replaced_indirect_res = false;
    if let Some(root_pages_id) = get_root_pages_id(doc) {
        let mut visited_mb = HashSet::new();
        hoist_mediabox_tree(doc, root_pages_id, None, &mut visited_mb, &mut stats);

        let mut visited_res = HashSet::new();
        hoist_resources_tree(
            doc,
            root_pages_id,
            None,
            &mut visited_res,
            &mut stats,
            &mut replaced_indirect_res,
        );
    }

    if run_inline_annots {
        inline_single_ref_link_annots(doc, cfg, &mut stats);
    }

    // Only run reachability prune if an indirect /Resources object was actually detached!
    // Deleting inline /Resources dicts onto /Pages never orphans any indirect object.
    if replaced_indirect_res {
        stats.pruned_objects = prune_unreachable(doc);
    }

    stats
}

fn get_root_pages_id(doc: &Document) -> Option<ObjectId> {
    let Object::Reference(root_id) = doc.trailer.get(b"Root").ok()? else {
        return None;
    };
    let Object::Dictionary(cat) = doc.objects.get(root_id)? else {
        return None;
    };
    let Object::Reference(pages_id) = cat.get(b"Pages").ok()? else {
        return None;
    };
    Some(*pages_id)
}

/// Appends a deterministic, collision-free canonical byte representation of `obj`.
/// Dictionary keys are sorted lexicographically so key permutation never alters the key.
/// When `normalize_ints` is true, exact-integer `Real` values match `Integer`.
fn append_canonical_obj_key(obj: &Object, normalize_ints: bool, out: &mut Vec<u8>) {
    match obj {
        Object::Null => out.push(0x01),
        Object::Boolean(b) => {
            out.push(0x02);
            out.push(u8::from(*b));
        }
        Object::Integer(i) => {
            out.push(0x03);
            out.extend_from_slice(&i.to_le_bytes());
        }
        Object::Real(f) => {
            if !f.is_finite() || *f == 0.0 {
                if normalize_ints {
                    out.push(0x03);
                    out.extend_from_slice(&0i64.to_le_bytes());
                } else {
                    out.push(0x04);
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
            } else if normalize_ints && f.fract() == 0.0 && f.abs() < 1e15 {
                out.push(0x03);
                out.extend_from_slice(&(*f as i64).to_le_bytes());
            } else {
                out.push(0x04);
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        Object::Name(n) => {
            out.push(0x05);
            out.extend_from_slice(&(n.len() as u32).to_le_bytes());
            out.extend_from_slice(n);
        }
        Object::String(s, _) => {
            out.push(0x06);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s);
        }
        Object::Reference((id, gen_num)) => {
            out.push(0x07);
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&gen_num.to_le_bytes());
        }
        Object::Array(arr) => {
            out.push(0x08);
            out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for item in arr {
                append_canonical_obj_key(item, normalize_ints, out);
            }
        }
        Object::Dictionary(d) => {
            out.push(0x09);
            out.extend_from_slice(&(d.len() as u32).to_le_bytes());
            let mut entries: Vec<(&[u8], &Object)> =
                d.iter().map(|(k, v)| (k.as_slice(), v)).collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            for (k, v) in entries {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k);
                append_canonical_obj_key(v, normalize_ints, out);
            }
        }
        Object::Stream(_) => {
            out.push(0x0A);
        }
    }
}

fn canonical_obj_key(obj: &Object, normalize_ints: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    append_canonical_obj_key(obj, normalize_ints, &mut out);
    out
}

fn resolve_1hop<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    match obj {
        Object::Reference(id) => doc.objects.get(id),
        other => Some(other),
    }
}

/// Zero-allocation stack key for 4-number `/MediaBox` rectangles (normalizing exact integer `Real`s).
#[inline]
fn mediabox_fast_key(obj: &Object) -> Option<[u64; 4]> {
    let Object::Array(a) = obj else {
        return None;
    };
    if a.len() != 4 {
        return None;
    }
    let mut out = [0u64; 4];
    for (dst, item) in out.iter_mut().zip(a.iter()) {
        match *item {
            Object::Integer(i) => *dst = (i as u64).wrapping_mul(2) | 1,
            Object::Real(f) => {
                if !f.is_finite() || f == 0.0 {
                    *dst = 1; // matches Integer(0)
                } else if f.fract() == 0.0 && f.abs() < 1e15 {
                    *dst = ((f as i64) as u64).wrapping_mul(2) | 1;
                } else {
                    *dst = (f.to_bits() as u64) << 1;
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

fn hoist_mediabox_tree(
    doc: &mut Document,
    pages_id: ObjectId,
    inherited_mb: Option<&Object>,
    visited: &mut HashSet<ObjectId>,
    stats: &mut PageTreeOptStats,
) {
    if !visited.insert(pages_id) {
        return;
    }

    let (kids_refs, explicit_mb) = {
        let Some(Object::Dictionary(pdict)) = doc.objects.get(&pages_id) else {
            return;
        };
        if !matches!(pdict.get(b"Type"), Ok(Object::Name(n)) if n == b"Pages") {
            return;
        }
        let Ok(Object::Array(kids)) = pdict.get(b"Kids") else {
            return;
        };
        let refs: Vec<ObjectId> = kids
            .iter()
            .filter_map(|o| o.as_reference().ok())
            .collect();
        let emb = pdict.get(b"MediaBox").ok().cloned();
        (refs, emb)
    };

    if kids_refs.is_empty() {
        return;
    }

    let cur_eff_mb: Option<Object> = explicit_mb.clone().or_else(|| inherited_mb.cloned());
    let cur_eff_key: Option<[u64; 4]> = cur_eff_mb
        .as_ref()
        .and_then(|o| resolve_1hop(doc, o))
        .and_then(mediabox_fast_key);

    let mut direct_pages: Vec<(ObjectId, Option<Option<[u64; 4]>>)> =
        Vec::with_capacity(kids_refs.len());
    let mut child_pages: Vec<(ObjectId, bool)> = Vec::new();
    let mut mb_counts: HashMap<[u64; 4], (usize, Object)> = HashMap::with_capacity(4);

    for &kid_id in &kids_refs {
        let Some(Object::Dictionary(kd)) = doc.objects.get(&kid_id) else {
            continue;
        };
        match kd.get(b"Type") {
            Ok(Object::Name(n)) if n == b"Page" => {
                if let Ok(mb_obj) = kd.get(b"MediaBox") {
                    if let Some(resolved) = resolve_1hop(doc, mb_obj) {
                        if let Some(key) = mediabox_fast_key(resolved) {
                            let entry = mb_counts
                                .entry(key)
                                .or_insert_with(|| (0, resolved.clone()));
                            entry.0 += 1;
                            direct_pages.push((kid_id, Some(Some(key))));
                            continue;
                        }
                    }
                    direct_pages.push((kid_id, Some(None)));
                } else {
                    direct_pages.push((kid_id, None));
                }
            }
            Ok(Object::Name(n)) if n == b"Pages" => {
                child_pages.push((kid_id, kd.get(b"MediaBox").is_ok()));
            }
            _ => {}
        }
    }

    let modal = mb_counts
        .into_iter()
        .max_by(|(ka, (ca, _)), (kb, (cb, _))| ca.cmp(cb).then_with(|| kb.cmp(ka)));

    let mut new_eff_mb = cur_eff_mb.clone();

    if let Some((modal_key, (modal_cnt, modal_obj))) = modal {
        if cur_eff_key == Some(modal_key) {
            // Current effective /MediaBox already matches modal: strip redundant copies on kids!
            for &(pg_id, pg_key) in &direct_pages {
                if pg_key == Some(Some(modal_key)) {
                    if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&pg_id) {
                        if pg.remove(b"MediaBox").is_some() {
                            stats.mediabox_hoisted_pages += 1;
                        }
                    }
                }
            }
            // Strip explicit /MediaBox on this /Pages node if identical to ancestor's inherited box
            if let (Some(emb), Some(imb)) = (explicit_mb.as_ref(), inherited_mb) {
                let emb_k = resolve_1hop(doc, emb).and_then(mediabox_fast_key);
                let imb_k = resolve_1hop(doc, imb).and_then(mediabox_fast_key);
                if emb_k.is_some() && emb_k == imb_k {
                    if let Some(Object::Dictionary(pdict)) = doc.objects.get_mut(&pages_id) {
                        pdict.remove(b"MediaBox");
                    }
                }
            }
        } else if modal_cnt >= 2 {
            let pushdown_pages: Vec<ObjectId> = direct_pages
                .iter()
                .filter_map(|&(id, k)| if k.is_none() { Some(id) } else { None })
                .collect();
            let pushdown_children: Vec<ObjectId> = child_pages
                .iter()
                .filter_map(|&(id, has)| if !has { Some(id) } else { None })
                .collect();
            let pushdown_needed = pushdown_pages.len() + pushdown_children.len();

            let safe_to_hoist = pushdown_needed == 0
                || (cur_eff_mb.is_some() && modal_cnt > pushdown_needed + 1);
            if safe_to_hoist {
                if pushdown_needed > 0 {
                    if let Some(old_mb) = cur_eff_mb.as_ref() {
                        for id in pushdown_pages.into_iter().chain(pushdown_children) {
                            if let Some(Object::Dictionary(d)) = doc.objects.get_mut(&id) {
                                d.set("MediaBox", old_mb.clone());
                            }
                        }
                    }
                }
                if let Some(Object::Dictionary(pdict)) = doc.objects.get_mut(&pages_id) {
                    pdict.set("MediaBox", modal_obj.clone());
                }
                for &(pg_id, pg_key) in &direct_pages {
                    if pg_key == Some(Some(modal_key)) {
                        if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&pg_id) {
                            if pg.remove(b"MediaBox").is_some() {
                                stats.mediabox_hoisted_pages += 1;
                            }
                        }
                    }
                }
                new_eff_mb = Some(modal_obj);
            }
        }
    }

    for (child_id, _) in child_pages {
        hoist_mediabox_tree(doc, child_id, new_eff_mb.as_ref(), visited, stats);
    }
}

/// Safe inheritable `/Resources` sub-dictionary categories for collision-free superset merging.
/// `/XObject` is intentionally excluded from supersets so images/forms are never associated with
/// pages that do not draw them (exact duplicate `/XObject` `/Resources` dicts are still shared!).
const SAFE_SUPERSET_RESOURCE_CATS: [&[u8]; 6] = [
    b"Font",
    b"ExtGState",
    b"ColorSpace",
    b"Pattern",
    b"Shading",
    b"Properties",
];

#[inline]
fn hash_res_pair(cat: &[u8], name: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in cat {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h = (h ^ 0xFF).wrapping_mul(0x100000001b3);
    for &b in name {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 33)
}

type ResBinding = (u64, Vec<u8>, Vec<u8>, Vec<u8>, Object); // (pair_hash, cat, name, val_canonical_key, val)

fn extract_superset_eligible_resources(
    doc: &Document,
    res_obj: &Object,
) -> Option<(Vec<u8>, Vec<ResBinding>)> {
    let Object::Dictionary(res_dict) = resolve_1hop(doc, res_obj)? else {
        return None;
    };
    if res_dict.is_empty() {
        return None;
    }
    let mut bindings: Vec<ResBinding> = Vec::new();
    for (cat_k, cat_v) in res_dict.iter() {
        let cat_b = cat_k.as_slice();
        if !SAFE_SUPERSET_RESOURCE_CATS.contains(&cat_b) {
            return None;
        }
        let Object::Dictionary(sub_dict) = resolve_1hop(doc, cat_v)? else {
            return None;
        };
        for (name_k, val_obj) in sub_dict.iter() {
            if matches!(val_obj, Object::Stream(_)) {
                return None;
            }
            let vkey = canonical_obj_key(val_obj, false);
            let ph = hash_res_pair(cat_b, name_k.as_slice());
            bindings.push((ph, cat_k.clone(), name_k.clone(), vkey, val_obj.clone()));
        }
    }
    if bindings.is_empty() {
        return None;
    }
    bindings.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
    let mut sig = Vec::with_capacity(bindings.len() * 24);
    for (_, cat, name, vkey, _) in &bindings {
        sig.extend_from_slice(&(cat.len() as u32).to_le_bytes());
        sig.extend_from_slice(cat);
        sig.extend_from_slice(&(name.len() as u32).to_le_bytes());
        sig.extend_from_slice(name);
        sig.extend_from_slice(&(vkey.len() as u32).to_le_bytes());
        sig.extend_from_slice(vkey);
    }
    Some((sig, bindings))
}

struct ColorBindingEntry {
    cat: Vec<u8>,
    name: Vec<u8>,
    vkey: Vec<u8>,
    val: Object,
}

fn build_superset_resource_dict(bindings: &HashMap<u64, Vec<ColorBindingEntry>>) -> Dictionary {
    let mut by_cat: BTreeMap<&[u8], BTreeMap<&[u8], &Object>> = BTreeMap::new();
    for entries in bindings.values() {
        for e in entries {
            by_cat
                .entry(e.cat.as_slice())
                .or_default()
                .insert(e.name.as_slice(), &e.val);
        }
    }
    let mut out = Dictionary::new();
    for (cat, entries) in by_cat {
        let mut sub = Dictionary::new();
        for (name, val) in entries {
            sub.set(name.to_vec(), val.clone());
        }
        out.set(cat.to_vec(), Object::Dictionary(sub));
    }
    out
}

#[inline]
fn fast_obj_hash(obj: &Object) -> u64 {
    match obj {
        Object::Null => 0x101,
        Object::Boolean(b) => 0x200 | (*b as u64),
        Object::Integer(i) => (*i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x300,
        Object::Real(f) => (f.to_bits() as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x400,
        Object::Reference((id, g)) => {
            (((*id as u64) << 16) ^ (*g as u64)).wrapping_mul(0xbf58476d1ce4e5b9) ^ 0x700
        }
        Object::Name(n) => hash_res_pair(b"N", n),
        Object::String(s, _) => hash_res_pair(b"S", s),
        Object::Array(a) => {
            let mut h = (a.len() as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x800;
            for item in a {
                h = h.rotate_left(7) ^ fast_obj_hash(item);
            }
            h
        }
        Object::Dictionary(d) => {
            let mut acc = 0u64;
            for (k, v) in d.iter() {
                acc = acc.wrapping_add(hash_res_pair(k, b"D") ^ fast_obj_hash(v).rotate_left(13));
            }
            acc ^ ((d.len() as u64) << 40) ^ 0x900
        }
        Object::Stream(_) => 0xA00,
    }
}

/// Zero-allocation order-independent 64-bit fingerprint of a superset-eligible `/Resources` dict.
/// Returns `Some((hash, binding_count))` iff eligible, else `None`.
fn fast_superset_resources_hash(doc: &Document, res_obj: &Object) -> Option<(u64, usize)> {
    let Object::Dictionary(res_dict) = resolve_1hop(doc, res_obj)? else {
        return None;
    };
    if res_dict.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    let mut count = 0usize;
    for (cat_k, cat_v) in res_dict.iter() {
        let cat_b = cat_k.as_slice();
        if !SAFE_SUPERSET_RESOURCE_CATS.contains(&cat_b) {
            return None;
        }
        let Object::Dictionary(sub_dict) = resolve_1hop(doc, cat_v)? else {
            return None;
        };
        for (name_k, val_obj) in sub_dict.iter() {
            if matches!(val_obj, Object::Stream(_)) {
                return None;
            }
            let ph = hash_res_pair(cat_b, name_k.as_slice());
            let vh = fast_obj_hash(val_obj);
            acc = acc.wrapping_add(ph ^ vh.rotate_left(19));
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    Some((acc ^ ((count as u64).wrapping_mul(0x9e3779b97f4a7c15)), count))
}

/// Zero-allocation exact verification that `res_obj` has the exact same `(cat, name, val)`
/// bindings as `bindings` (sorted by `(cat, name)`).
fn superset_matches_bindings(
    doc: &Document,
    res_obj: &Object,
    bindings: &[ResBinding],
    expected_count: usize,
) -> bool {
    if bindings.len() != expected_count {
        return false;
    }
    let Some(Object::Dictionary(res_dict)) = resolve_1hop(doc, res_obj) else {
        return false;
    };
    let mut matched = 0usize;
    for (cat_k, cat_v) in res_dict.iter() {
        let Some(Object::Dictionary(sub_dict)) = resolve_1hop(doc, cat_v) else {
            return false;
        };
        let cat_b = cat_k.as_slice();
        for (name_k, val_obj) in sub_dict.iter() {
            let name_b = name_k.as_slice();
            let Ok(pos) = bindings.binary_search_by(|b| {
                b.1.as_slice()
                    .cmp(cat_b)
                    .then_with(|| b.2.as_slice().cmp(name_b))
            }) else {
                return false;
            };
            if bindings[pos].4 != *val_obj {
                return false;
            }
            matched += 1;
        }
    }
    matched == expected_count
}

fn hoist_resources_tree(
    doc: &mut Document,
    pages_id: ObjectId,
    inherited_res: Option<&Object>,
    visited: &mut HashSet<ObjectId>,
    stats: &mut PageTreeOptStats,
    replaced_indirect_res: &mut bool,
) {
    if !visited.insert(pages_id) {
        return;
    }

    let (kids_refs, explicit_res) = {
        let Some(Object::Dictionary(pdict)) = doc.objects.get(&pages_id) else {
            return;
        };
        if !matches!(pdict.get(b"Type"), Ok(Object::Name(n)) if n == b"Pages") {
            return;
        }
        let Ok(Object::Array(kids)) = pdict.get(b"Kids") else {
            return;
        };
        let refs: Vec<ObjectId> = kids
            .iter()
            .filter_map(|o| o.as_reference().ok())
            .collect();
        let eres = pdict.get(b"Resources").ok().cloned();
        (refs, eres)
    };

    if kids_refs.is_empty() {
        return;
    }

    let cur_eff_res: Option<Object> = explicit_res.clone().or_else(|| inherited_res.cloned());
    let mut new_eff_res = cur_eff_res.clone();

    let mut pushdown_pages: Vec<ObjectId> = Vec::new();
    let mut child_pages: Vec<(ObjectId, bool)> = Vec::new();

    // Two-stage zero-allocation deduplication of superset-eligible /Resources dicts:
    // fast 64-bit hash + exact zero-alloc verification avoids cloning bindings on 97%+ of pages!
    let mut unique_list: Vec<(Vec<u8>, Vec<ResBinding>, Vec<(ObjectId, Option<ObjectId>)>)> =
        Vec::new();
    let mut hash_to_idx: HashMap<u64, Vec<usize>> = HashMap::new();
    // Cache by indirect `/Resources` ObjectId -> index in `unique_list` (or `None` if ineligible)
    let mut ref_idx_cache: HashMap<ObjectId, Option<usize>> = HashMap::new();
    // Exact-duplicate inline non-superset resource dicts (e.g. pages with identical /XObject)
    let mut exact_inline_dups: HashMap<Vec<u8>, (Dictionary, Vec<ObjectId>)> = HashMap::new();

    for &kid_id in &kids_refs {
        let Some(Object::Dictionary(kd)) = doc.objects.get(&kid_id) else {
            continue;
        };
        match kd.get(b"Type") {
            Ok(Object::Name(n)) if n == b"Page" => match kd.get(b"Resources") {
                Err(_) => {
                    pushdown_pages.push(kid_id);
                }
                Ok(res_obj) => {
                    let ref_id = res_obj.as_reference().ok();
                    if let Some(rid) = ref_id {
                        if let Some(&cached_idx) = ref_idx_cache.get(&rid) {
                            if let Some(ui) = cached_idx {
                                unique_list[ui].2.push((kid_id, Some(rid)));
                            }
                            continue;
                        }
                    }

                    if let Some((h, cnt)) = fast_superset_resources_hash(doc, res_obj) {
                        let mut found_ui = None;
                        if let Some(bucket) = hash_to_idx.get(&h) {
                            for &ui in bucket {
                                if superset_matches_bindings(doc, res_obj, &unique_list[ui].1, cnt)
                                {
                                    found_ui = Some(ui);
                                    break;
                                }
                            }
                        }
                        if let Some(ui) = found_ui {
                            unique_list[ui].2.push((kid_id, ref_id));
                            if let Some(rid) = ref_id {
                                ref_idx_cache.insert(rid, Some(ui));
                            }
                            continue;
                        }
                        if let Some((sig, bindings)) =
                            extract_superset_eligible_resources(doc, res_obj)
                        {
                            let ui = unique_list.len();
                            unique_list.push((sig, bindings, vec![(kid_id, ref_id)]));
                            hash_to_idx.entry(h).or_default().push(ui);
                            if let Some(rid) = ref_id {
                                ref_idx_cache.insert(rid, Some(ui));
                            }
                            continue;
                        }
                    }

                    if let Some(rid) = ref_id {
                        ref_idx_cache.insert(rid, None);
                    } else if let Object::Dictionary(inline_res) = res_obj {
                        if !inline_res.is_empty() {
                            let key = canonical_obj_key(res_obj, false);
                            exact_inline_dups
                                .entry(key)
                                .or_insert_with(|| (inline_res.clone(), Vec::new()))
                                .1
                                .push(kid_id);
                        }
                    }
                }
            },
            Ok(Object::Name(n)) if n == b"Pages" => {
                child_pages.push((kid_id, kd.get(b"Resources").is_ok()));
            }
            _ => {}
        }
    }

    // Greedy Max-Coverage Graph Coloring over unique superset-eligible resource dictionaries
    if !unique_list.is_empty() {
        let mut sorted_unique = unique_list;
        sorted_unique.sort_unstable_by(|a, b| b.2.len().cmp(&a.2.len()).then_with(|| a.0.cmp(&b.0)));

        struct ColorClass {
            bindings: HashMap<u64, Vec<ColorBindingEntry>>,
            pages: Vec<(ObjectId, Option<ObjectId>)>,
        }

        let mut classes: Vec<ColorClass> = Vec::new();
        for (_, bindings, pages) in sorted_unique {
            let mut best_ci: Option<usize> = None;
            let mut best_len = 0usize;
            for (ci, cls) in classes.iter().enumerate() {
                let mut conflict = false;
                for (ph, cat, name, vkey, _) in &bindings {
                    if let Some(bucket) = cls.bindings.get(ph) {
                        for existing in bucket {
                            if existing.cat == *cat && existing.name == *name {
                                if existing.vkey != *vkey {
                                    conflict = true;
                                }
                                break;
                            }
                        }
                        if conflict {
                            break;
                        }
                    }
                }
                if !conflict && cls.pages.len() > best_len {
                    best_len = cls.pages.len();
                    best_ci = Some(ci);
                }
            }
            if let Some(ci) = best_ci {
                let cls = &mut classes[ci];
                for (ph, cat, name, vkey, val) in bindings {
                    let bucket = cls.bindings.entry(ph).or_default();
                    if !bucket.iter().any(|e| e.cat == cat && e.name == name) {
                        bucket.push(ColorBindingEntry {
                            cat,
                            name,
                            vkey,
                            val,
                        });
                    }
                }
                cls.pages.extend(pages);
            } else {
                let mut map: HashMap<u64, Vec<ColorBindingEntry>> =
                    HashMap::with_capacity(bindings.len());
                for (ph, cat, name, vkey, val) in bindings {
                    map.entry(ph).or_default().push(ColorBindingEntry {
                        cat,
                        name,
                        vkey,
                        val,
                    });
                }
                classes.push(ColorClass {
                    bindings: map,
                    pages,
                });
            }
        }

        classes.sort_unstable_by(|a, b| b.pages.len().cmp(&a.pages.len()));

        let pushdown_children: Vec<ObjectId> = child_pages
            .iter()
            .filter_map(|&(id, has)| if !has { Some(id) } else { None })
            .collect();
        let pushdown_needed = pushdown_pages.len() + pushdown_children.len();

        let mut start_shared_idx = 0usize;
        if let Some(c0) = classes.first() {
            let c0_cnt = c0.pages.len();
            let safe_to_hoist = c0_cnt >= 2
                && (pushdown_needed == 0
                    || (cur_eff_res.is_some() && c0_cnt > pushdown_needed + 1));
            if safe_to_hoist {
                if pushdown_needed > 0 {
                    if let Some(old_res) = cur_eff_res.as_ref() {
                        for id in pushdown_pages.into_iter().chain(pushdown_children) {
                            if let Some(Object::Dictionary(d)) = doc.objects.get_mut(&id) {
                                d.set("Resources", old_res.clone());
                            }
                        }
                    }
                }
                let sup_dict = build_superset_resource_dict(&c0.bindings);
                let sup_obj = Object::Dictionary(sup_dict);
                if matches!(explicit_res.as_ref(), Some(Object::Reference(_))) {
                    *replaced_indirect_res = true;
                }
                if let Some(Object::Dictionary(pdict)) = doc.objects.get_mut(&pages_id) {
                    pdict.set("Resources", sup_obj.clone());
                }
                for &(pg_id, ref_id) in &c0.pages {
                    if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&pg_id) {
                        if pg.remove(b"Resources").is_some() {
                            stats.resources_inherited_pages += 1;
                            if ref_id.is_some() {
                                *replaced_indirect_res = true;
                            }
                        }
                    }
                }
                new_eff_res = Some(sup_obj);
                start_shared_idx = 1;
            }
        }

        // Secondary color classes with >= 2 pages share a single compact indirect /Resources object
        for cls in classes.into_iter().skip(start_shared_idx) {
            if cls.pages.len() < 2 {
                continue;
            }
            // Skip if all pages in this class already share the exact same indirect /Resources ref
            if let Some(first_ref) = cls.pages[0].1 {
                if cls.pages.iter().all(|&(_, r)| r == Some(first_ref)) {
                    continue;
                }
            }
            let sup_dict = build_superset_resource_dict(&cls.bindings);
            let shared_id = doc.add_object(Object::Dictionary(sup_dict));
            for &(pg_id, ref_id) in &cls.pages {
                if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&pg_id) {
                    pg.set("Resources", Object::Reference(shared_id));
                    stats.resources_shared_pages += 1;
                    if ref_id.is_some() {
                        *replaced_indirect_res = true;
                    }
                }
            }
        }
    }

    // Deduplicate exact-matching inline non-superset /Resources dicts (e.g. shared /XObject pages)
    if !exact_inline_dups.is_empty() {
        let mut dup_list: Vec<(Vec<u8>, Dictionary, Vec<ObjectId>)> = exact_inline_dups
            .into_iter()
            .filter(|(_, (_, ps))| ps.len() >= 2)
            .map(|(k, (d, ps))| (k, d, ps))
            .collect();
        dup_list.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (_, res_dict, page_ids) in dup_list {
            let shared_id = doc.add_object(Object::Dictionary(res_dict));
            for pg_id in page_ids {
                if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&pg_id) {
                    pg.set("Resources", Object::Reference(shared_id));
                    stats.resources_shared_pages += 1;
                }
            }
        }
    }

    for (child_id, _) in child_pages {
        hoist_resources_tree(
            doc,
            child_id,
            new_eff_res.as_ref(),
            visited,
            stats,
            replaced_indirect_res,
        );
    }
}

enum RefCountTable {
    Flat(Vec<u32>),
    Map(HashMap<ObjectId, u32>),
}

impl RefCountTable {
    fn build(doc: &Document) -> Self {
        let max_id = doc.objects.keys().next_back().map(|&(n, _)| n).unwrap_or(0);
        let all_gen0 = doc.objects.keys().all(|&(_, g)| g == 0);
        let mut tbl = if all_gen0 && max_id < BITMAP_ID_LIMIT {
            RefCountTable::Flat(vec![0u32; max_id as usize + 1])
        } else {
            RefCountTable::Map(HashMap::with_capacity(doc.objects.len()))
        };
        for obj in doc.objects.values() {
            tbl.tally_obj(obj);
        }
        for (_, v) in doc.trailer.iter() {
            tbl.tally_obj(v);
        }
        tbl
    }

    #[inline(always)]
    fn inc(&mut self, id: ObjectId) {
        match self {
            RefCountTable::Flat(v) => {
                if id.1 == 0 {
                    if let Some(slot) = v.get_mut(id.0 as usize) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
            RefCountTable::Map(m) => {
                *m.entry(id).or_insert(0) += 1;
            }
        }
    }

    #[inline(always)]
    fn get(&self, id: ObjectId) -> u32 {
        match self {
            RefCountTable::Flat(v) => {
                if id.1 == 0 {
                    v.get(id.0 as usize).copied().unwrap_or(0)
                } else {
                    0
                }
            }
            RefCountTable::Map(m) => m.get(&id).copied().unwrap_or(0),
        }
    }

    fn tally_obj(&mut self, obj: &Object) {
        match obj {
            Object::Reference(id) => self.inc(*id),
            Object::Array(arr) => {
                for item in arr {
                    self.tally_obj(item);
                }
            }
            Object::Dictionary(d) => {
                for (_, v) in d.iter() {
                    self.tally_obj(v);
                }
            }
            Object::Stream(s) => {
                for (_, v) in s.dict.iter() {
                    self.tally_obj(v);
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn is_safe_inlineable_link(dict: &Dictionary) -> bool {
    let mut is_link = false;
    for (k, v) in dict.iter() {
        let kb = k.as_slice();
        if kb.len() == 7 && kb == b"Subtype" {
            if matches!(v, Object::Name(n) if n == b"Link") {
                is_link = true;
            } else {
                return false;
            }
        } else if matches!(
            kb,
            b"Popup"
                | b"AP"
                | b"Parent"
                | b"Kids"
                | b"P"
                | b"NM"
                | b"AA"
                | b"StructParent"
                | b"OC"
                | b"IRT"
                | b"State"
                | b"StateModel"
        ) {
            return false;
        }
    }
    is_link
}

#[inline]
fn rects_overlap_strict(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Returns true iff every pair of rectangles in `rects` is strictly non-overlapping.
/// Uses an O(K^2) loop for tiny pages (`<= 32`) and an O(K log K) x-sweep-line otherwise.
fn rects_pairwise_non_overlapping(rects: &[[f64; 4]]) -> bool {
    let n = rects.len();
    if n < 2 {
        return true;
    }
    if n <= 32 {
        for i in 0..n {
            for j in (i + 1)..n {
                if rects_overlap_strict(&rects[i], &rects[j]) {
                    return false;
                }
            }
        }
        return true;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| rects[a][0].total_cmp(&rects[b][0]));
    for ii in 0..n {
        let a = &rects[order[ii]];
        for jj in (ii + 1)..n {
            let b = &rects[order[jj]];
            if b[0] >= a[2] {
                break;
            }
            if a[1] < b[3] && b[1] < a[3] {
                return false;
            }
        }
    }
    true
}

/// Clusters a `/Page /Annots` array for maximal LZ77 locality inside `ObjStm` ONLY when:
/// 1. Every entry is an inline `/Subtype /Link` dictionary with a valid 4-number `/Rect`.
/// 2. All rectangles are strictly pairwise non-overlapping (preserving 100% identical hit-testing
///    at every `(x, y)` point on the page!).
///
/// Strategy:
/// - Always clusters by link kind (`0 = /Dest`, `1 = /A /URI`, `2 = other`), eliminating
///   interleaved `/Dest` + `/URI` schema breaks on mixed reference/notes pages.
/// - Within `/Dest` links, preserves already-monotone reading order (preserving same-line `/Rect`
///   y-correlation & inter-page continuity) and sorts by `(dest_ref_id, -rect_y, rect_x)` ONLY
///   when target pages are genuinely scattered (`transitions > unique_target_pages`).
/// - Within `/URI` links, preserves already-clustered order and sorts by `(uri, -rect_y, rect_x)`
///   ONLY when duplicate URIs are scattered (`transitions > unique_uris`).
struct LinkSortKey {
    orig_idx: usize,
    kind_rank: u8,
    dest_ref_id: u32,
    rect_y_i: i64,
    rect_x_i: i64,
    uri_hash: u64,
}

#[derive(Default)]
struct SortAnnotsScratch {
    rects: Vec<[f64; 4]>,
    keys: Vec<LinkSortKey>,
    seen_dest: Vec<u32>,
    seen_uri: Vec<u64>,
}

#[cfg(test)]
fn sort_non_overlapping_link_annots(annots: &mut Vec<Object>) {
    let mut scratch = SortAnnotsScratch::default();
    sort_non_overlapping_link_annots_with(annots, &mut scratch);
}

fn sort_non_overlapping_link_annots_with(
    annots: &mut Vec<Object>,
    sc: &mut SortAnnotsScratch,
) {
    let n = annots.len();
    if !(2..=512).contains(&n) {
        return;
    }

    sc.rects.clear();
    sc.keys.clear();
    let mut has_dest = false;
    let mut has_uri = false;
    let mut has_other = false;

    for (idx, item) in annots.iter().enumerate() {
        let Object::Dictionary(d) = item else {
            return;
        };
        // Single zero-SipHash linear scan over the small /Link dictionary (4-6 entries)
        let mut is_link = false;
        let mut norm_rect: Option<[f64; 4]> = None;
        let mut kind_rank = 2u8;
        let mut dest_ref_id = 0u32;
        let mut uri_hash = 0u64;

        for (k, v) in d.iter() {
            let kb = k.as_slice();
            match kb.len() {
                1 if kb[0] == b'A' => {
                    if kind_rank == 2 {
                        if let Object::Dictionary(act) = v {
                            let mut is_uri = false;
                            let mut u_bytes: Option<&[u8]> = None;
                            for (ak, av) in act.iter() {
                                match ak.as_slice() {
                                    b"S" if matches!(av, Object::Name(s) if s == b"URI") => {
                                        is_uri = true;
                                    }
                                    b"URI" => {
                                        if let Object::String(u, _) = av {
                                            u_bytes = Some(u.as_slice());
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if is_uri {
                                kind_rank = 1;
                                if let Some(u) = u_bytes {
                                    uri_hash = hash_res_pair(b"URI", u);
                                }
                            }
                        }
                    }
                }
                4 => match kb {
                    b"Rect" => {
                        if let Object::Array(r) = v {
                            if r.len() == 4 {
                                if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                                    obj_as_finite_f64(&r[0]),
                                    obj_as_finite_f64(&r[1]),
                                    obj_as_finite_f64(&r[2]),
                                    obj_as_finite_f64(&r[3]),
                                ) {
                                    norm_rect = Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
                                }
                            }
                        }
                    }
                    b"Dest" => {
                        if let Object::Array(dest) = v {
                            kind_rank = 0;
                            if let Some(Object::Reference((pg_num, _))) = dest.first() {
                                dest_ref_id = *pg_num;
                            }
                        }
                    }
                    _ => {}
                },
                7 if kb == b"Subtype" => {
                    if matches!(v, Object::Name(nm) if nm == b"Link") {
                        is_link = true;
                    }
                }
                _ => {}
            }
        }
        if !is_link {
            return;
        }
        let Some(r) = norm_rect else {
            return;
        };
        sc.rects.push(r);
        match kind_rank {
            0 => has_dest = true,
            1 => has_uri = true,
            _ => has_other = true,
        }

        sc.keys.push(LinkSortKey {
            orig_idx: idx,
            kind_rank,
            dest_ref_id,
            rect_y_i: r[1].round() as i64,
            rect_x_i: r[0].round() as i64,
            uri_hash,
        });
    }

    if !rects_pairwise_non_overlapping(&sc.rects) {
        return;
    }

    // Measure whether /Dest targets or /URI strings are scattered (transitions >= unique_count)
    let mut sort_dests = false;
    if has_dest {
        let mut prev: Option<u32> = None;
        let mut transitions = 0usize;
        sc.seen_dest.clear();
        for k in &sc.keys {
            if k.kind_rank == 0 {
                if let Some(p) = prev {
                    if p != k.dest_ref_id {
                        transitions += 1;
                    }
                }
                prev = Some(k.dest_ref_id);
                sc.seen_dest.push(k.dest_ref_id);
            }
        }
        sc.seen_dest.sort_unstable();
        sc.seen_dest.dedup();
        if sc.seen_dest.len() >= 2 && transitions >= sc.seen_dest.len() {
            sort_dests = true;
        }
    }

    let mut sort_uris = false;
    if has_uri {
        let mut prev: Option<u64> = None;
        let mut transitions = 0usize;
        sc.seen_uri.clear();
        for k in &sc.keys {
            if k.kind_rank == 1 {
                if let Some(p) = prev {
                    if p != k.uri_hash {
                        transitions += 1;
                    }
                }
                prev = Some(k.uri_hash);
                sc.seen_uri.push(k.uri_hash);
            }
        }
        sc.seen_uri.sort_unstable();
        sc.seen_uri.dedup();
        if sc.seen_uri.len() >= 2 && transitions >= sc.seen_uri.len() {
            sort_uris = true;
        }
    }

    let mixed_kinds = (has_dest as u8) + (has_uri as u8) + (has_other as u8) >= 2;
    if !mixed_kinds && !sort_dests && !sort_uris {
        return;
    }

    sc.keys.sort_unstable_by(|a, b| {
        a.kind_rank.cmp(&b.kind_rank).then_with(|| match a.kind_rank {
            0 if sort_dests => a
                .dest_ref_id
                .cmp(&b.dest_ref_id)
                .then_with(|| b.rect_y_i.cmp(&a.rect_y_i))
                .then_with(|| a.rect_x_i.cmp(&b.rect_x_i))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx)),
            1 if sort_uris => {
                let ua = match &annots[a.orig_idx] {
                    Object::Dictionary(d) => d
                        .get(b"A")
                        .ok()
                        .and_then(|o| o.as_dict().ok())
                        .and_then(|ad| ad.get(b"URI").ok())
                        .and_then(|o| o.as_str().ok())
                        .unwrap_or(b""),
                    _ => b"",
                };
                let ub = match &annots[b.orig_idx] {
                    Object::Dictionary(d) => d
                        .get(b"A")
                        .ok()
                        .and_then(|o| o.as_dict().ok())
                        .and_then(|ad| ad.get(b"URI").ok())
                        .and_then(|o| o.as_str().ok())
                        .unwrap_or(b""),
                    _ => b"",
                };
                ua.cmp(ub)
                    .then_with(|| b.rect_y_i.cmp(&a.rect_y_i))
                    .then_with(|| a.rect_x_i.cmp(&b.rect_x_i))
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            }
            _ => a.orig_idx.cmp(&b.orig_idx),
        })
    });

    if sc.keys.iter().enumerate().all(|(i, k)| k.orig_idx == i) {
        return;
    }

    let mut old: Vec<Option<Object>> = annots.drain(..).map(Some).collect();
    for k in &sc.keys {
        if let Some(obj) = old[k.orig_idx].take() {
            annots.push(obj);
        }
    }
}

fn inline_single_ref_link_annots(
    doc: &mut Document,
    cfg: &CompressConfig,
    stats: &mut PageTreeOptStats,
) {
    // Single scan: find /Page objects with /Annots AND check whether any indirect references exist!
    // When all /Link annots are already inline, skips RefCountTable::build completely!
    let mut pages_with_annots: Vec<ObjectId> = Vec::new();
    let mut any_indirect_annot = false;
    for (&id, obj) in &doc.objects {
        if let Object::Dictionary(d) = obj {
            if matches!(d.get(b"Type"), Ok(Object::Name(n)) if n == b"Page") {
                if let Ok(annots_obj) = d.get(b"Annots") {
                    pages_with_annots.push(id);
                    if !any_indirect_annot {
                        match annots_obj {
                            Object::Reference(_) => any_indirect_annot = true,
                            Object::Array(arr) => {
                                if arr.iter().any(|x| matches!(x, Object::Reference(_))) {
                                    any_indirect_annot = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    if pages_with_annots.is_empty() {
        return;
    }

    let do_sort = should_quantize_links_1pt(cfg);
    let mut sort_scratch = SortAnnotsScratch::default();

    if any_indirect_annot {
        let ref_counts = RefCountTable::build(doc);

        for &page_id in &pages_with_annots {
            // If /Annots is a single-ref indirect Array, inline the array into /Page first
            let indirect_arr_id = doc
                .objects
                .get(&page_id)
                .and_then(|o| o.as_dict().ok())
                .and_then(|d| d.get(b"Annots").ok())
                .and_then(|o| o.as_reference().ok())
                .filter(|&aid| {
                    ref_counts.get(aid) == 1
                        && matches!(doc.objects.get(&aid), Some(Object::Array(_)))
                });
            if let Some(arr_id) = indirect_arr_id {
                if let Some(arr_obj) = doc.objects.remove(&arr_id) {
                    if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                        pg.set("Annots", arr_obj);
                    }
                }
            }

            // Identify slots in /Page /Annots pointing to single-ref stateless /Link dicts
            // via O(1) flat RefCountTable lookup (zero 6,000-entry HashSet allocation!).
            let to_inline: Vec<(usize, ObjectId)> = {
                let Some(Object::Dictionary(pg)) = doc.objects.get(&page_id) else {
                    continue;
                };
                let Ok(Object::Array(annots)) = pg.get(b"Annots") else {
                    continue;
                };
                annots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, item)| {
                        let Object::Reference(aid) = *item else {
                            return None;
                        };
                        if ref_counts.get(aid) != 1 {
                            return None;
                        }
                        if let Some(Object::Dictionary(ld)) = doc.objects.get(&aid) {
                            if is_safe_inlineable_link(ld) {
                                return Some((i, aid));
                            }
                        }
                        None
                    })
                    .collect()
            };

            if !to_inline.is_empty() {
                let mut extracted: Vec<(usize, Object)> = Vec::with_capacity(to_inline.len());
                for (slot, aid) in to_inline {
                    if let Some(annot_obj) = doc.objects.remove(&aid) {
                        extracted.push((slot, annot_obj));
                    }
                }
                if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                    if let Ok(Object::Array(annots)) = pg.get_mut(b"Annots") {
                        for (slot, annot_obj) in extracted {
                            annots[slot] = annot_obj;
                            stats.annots_inlined += 1;
                        }
                        if do_sort {
                            sort_non_overlapping_link_annots_with(annots, &mut sort_scratch);
                        }
                    }
                }
            } else if do_sort {
                if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                    if let Ok(Object::Array(annots)) = pg.get_mut(b"Annots") {
                        sort_non_overlapping_link_annots_with(annots, &mut sort_scratch);
                    }
                }
            }
        }
    } else if do_sort {
        for &page_id in &pages_with_annots {
            if let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) {
                if let Ok(Object::Array(annots)) = pg.get_mut(b"Annots") {
                    sort_non_overlapping_link_annots_with(annots, &mut sort_scratch);
                }
            }
        }
    }

    // Hoist repeated inline `/Dest` arrays and `/A` action dicts across multi-page documents into
    // shared indirect objects inside `ObjStm` so duplicates separated by > 32 KiB (beyond DEFLATE's
    // LZ77 sliding window!) collapse to compact `N 0 R` references!
    if pages_with_annots.len() >= 8 {
        hoist_shared_link_targets(doc, &pages_with_annots);
    }
}

fn canonical_link_target_key(obj: &Object, out: &mut Vec<u8>) -> bool {
    match obj {
        Object::Integer(v) => {
            use std::io::Write;
            let _ = write!(out, "i{v};");
            true
        }
        Object::Real(v) => {
            use std::io::Write;
            let _ = write!(out, "r{:08x};", v.to_bits());
            true
        }
        Object::Name(n) => {
            out.push(b'/');
            out.extend_from_slice(n);
            out.push(b';');
            true
        }
        Object::String(s, _) => {
            out.push(b'(');
            out.extend_from_slice(s);
            out.push(b')');
            true
        }
        Object::Reference((num, generation)) => {
            use std::io::Write;
            let _ = write!(out, "R{num}_{generation};");
            true
        }
        Object::Null => {
            out.extend_from_slice(b"null;");
            true
        }
        Object::Boolean(b) => {
            out.push(if *b { b'T' } else { b'F' });
            true
        }
        Object::Array(arr) => {
            out.push(b'[');
            for item in arr {
                if !canonical_link_target_key(item, out) {
                    return false;
                }
            }
            out.push(b']');
            true
        }
        Object::Dictionary(d) => {
            out.push(b'{');
            let mut entries: Vec<(&[u8], &Object)> =
                d.iter().map(|(k, v)| (k.as_slice(), v)).collect();
            entries.sort_unstable_by_key(|&(k, _)| k);
            for (k, v) in entries {
                out.extend_from_slice(k);
                out.push(b':');
                if !canonical_link_target_key(v, out) {
                    return false;
                }
            }
            out.push(b'}');
            true
        }
        _ => false,
    }
}

fn est_link_target_bytes(obj: &Object) -> usize {
    match obj {
        Object::Integer(v) => {
            let mut x = v.unsigned_abs();
            let mut d = if *v < 0 { 1 } else { 0 };
            if x == 0 {
                return 2;
            }
            while x > 0 {
                d += 1;
                x /= 10;
            }
            d + 1
        }
        Object::Real(_) => 6,
        Object::Name(n) => n.len() + 2,
        Object::String(s, _) => s.len() + 2,
        Object::Reference(_) => 8,
        Object::Null => 5,
        Object::Boolean(b) => if *b { 5 } else { 6 },
        Object::Array(arr) => 2 + arr.iter().map(est_link_target_bytes).sum::<usize>(),
        Object::Dictionary(d) => {
            4 + d
                .iter()
                .map(|(k, v)| k.len() + 2 + est_link_target_bytes(v))
                .sum::<usize>()
        }
        _ => 0,
    }
}

fn hoist_shared_link_targets(doc: &mut Document, pages_with_annots: &[ObjectId]) {
    let mut counts: HashMap<Vec<u8>, (u32, usize, Object)> = HashMap::new();
    let mut key_buf: Vec<u8> = Vec::with_capacity(96);

    for &page_id in pages_with_annots {
        let Some(Object::Dictionary(pg)) = doc.objects.get(&page_id) else {
            continue;
        };
        let Ok(Object::Array(annots)) = pg.get(b"Annots") else {
            continue;
        };
        for item in annots {
            let Object::Dictionary(ld) = item else {
                continue;
            };
            if let Ok(dest @ Object::Array(_)) = ld.get(b"Dest") {
                key_buf.clear();
                key_buf.push(b'D');
                if canonical_link_target_key(dest, &mut key_buf) {
                    if let Some(entry) = counts.get_mut(&key_buf) {
                        entry.0 += 1;
                    } else {
                        let est = est_link_target_bytes(dest);
                        if est >= 18 {
                            counts.insert(key_buf.clone(), (1, est, dest.clone()));
                        }
                    }
                }
            }
            if let Ok(act @ Object::Dictionary(_)) = ld.get(b"A") {
                key_buf.clear();
                key_buf.push(b'A');
                if canonical_link_target_key(act, &mut key_buf) {
                    if let Some(entry) = counts.get_mut(&key_buf) {
                        entry.0 += 1;
                    } else {
                        let est = est_link_target_bytes(act);
                        if est >= 24 {
                            counts.insert(key_buf.clone(), (1, est, act.clone()));
                        }
                    }
                }
            }
        }
    }

    // Hoist only targets whose raw byte savings clearly beat the ObjStm + XRef indirect overhead!
    let mut shared_ids: HashMap<Vec<u8>, ObjectId> = HashMap::new();
    let mut candidates: Vec<(Vec<u8>, Object)> = counts
        .into_iter()
        .filter_map(|(k, (cnt, est, obj))| {
            let ref_len = 8usize;
            if cnt >= 2 && est > ref_len && ((cnt as usize - 1) * (est - ref_len)) >= 32 {
                Some((k, obj))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    // Deterministic object allocation order
    candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (k, obj) in candidates {
        let oid = doc.add_object(obj);
        shared_ids.insert(k, oid);
    }

    for &page_id in pages_with_annots {
        let Some(Object::Dictionary(pg)) = doc.objects.get_mut(&page_id) else {
            continue;
        };
        let Ok(Object::Array(annots)) = pg.get_mut(b"Annots") else {
            continue;
        };
        for item in annots {
            let Object::Dictionary(ld) = item else {
                continue;
            };
            if let Ok(dest @ Object::Array(_)) = ld.get(b"Dest") {
                key_buf.clear();
                key_buf.push(b'D');
                if canonical_link_target_key(dest, &mut key_buf) {
                    if let Some(&oid) = shared_ids.get(&key_buf) {
                        ld.set("Dest", Object::Reference(oid));
                    }
                }
            }
            if let Ok(act @ Object::Dictionary(_)) = ld.get(b"A") {
                key_buf.clear();
                key_buf.push(b'A');
                if canonical_link_target_key(act, &mut key_buf) {
                    if let Some(&oid) = shared_ids.get(&key_buf) {
                        ld.set("A", Object::Reference(oid));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Preset;

    #[test]
    fn strips_inline_procset_and_empty_struct_tree_but_keeps_nonempty() {
        let mut doc = Document::with_version("1.5");

        let mut res = Dictionary::new();
        res.set(
            "ProcSet",
            Object::Array(vec![Object::Name(b"PDF".to_vec()), Object::Name(b"Text".to_vec())]),
        );
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);

        let mut empty_str = Dictionary::new();
        empty_str.set("Type", Object::Name(b"StructTreeRoot".to_vec()));
        empty_str.set("K", Object::Array(vec![]));
        let str_id = doc.add_object(empty_str);

        let orphan_id = doc.add_object(Object::Integer(999));

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Pages", Object::Reference(page_id));
        cat.set("StructTreeRoot", Object::Reference(str_id));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Lossless);
        let st = strip_bloat_and_prune(&mut doc, &cfg);
        assert_eq!(st.stripped_keys, 2); // empty StructTreeRoot + inline ProcSet
        assert_eq!(st.pruned_objects, 2); // orphan + unreferenced empty StructTreeRoot
        assert!(!doc.objects.contains_key(&orphan_id));
        assert!(!doc.objects.contains_key(&str_id));

        let p = doc.get_object(page_id).unwrap().as_dict().unwrap();
        let r = p.get(b"Resources").unwrap().as_dict().unwrap();
        assert!(r.get(b"ProcSet").is_err());
    }

    #[test]
    fn strips_orphan_struct_parents_and_compacts_link_annots_but_keeps_tagged_struct_parents() {
        // 1. Untagged PDF (no /StructTreeRoot): /StructParents + /Type/Annot + /F 4 + /Type/Action stripped
        let mut doc = Document::with_version("1.5");
        let mut act = Dictionary::new();
        act.set("Type", Object::Name(b"Action".to_vec()));
        act.set("S", Object::Name(b"URI".to_vec()));
        act.set("URI", Object::String(b"https://example.org".to_vec(), lopdf::StringFormat::Literal));

        let mut link = Dictionary::new();
        link.set("Type", Object::Name(b"Annot".to_vec()));
        link.set("Subtype", Object::Name(b"Link".to_vec()));
        link.set("F", Object::Integer(4));
        link.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
        link.set("Rect", Object::Array(vec![Object::Real(136.49999), Object::Real(177.12345), Object::Real(200.0001), Object::Real(190.5)]));
        link.set("A", Object::Dictionary(act));
        let link_id = doc.add_object(link);

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("StructParents", Object::Integer(0));
        page.set("Annots", Object::Array(vec![Object::Reference(link_id)]));
        let page_id = doc.add_object(page);

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Pages", Object::Reference(page_id));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let st = strip_bloat_and_prune(&mut doc, &cfg);
        assert!(st.stripped_keys >= 4);

        let p = doc.get_object(page_id).unwrap().as_dict().unwrap();
        assert!(p.get(b"StructParents").is_err(), "orphan /StructParents must be stripped");

        let l = doc.get_object(link_id).unwrap().as_dict().unwrap();
        assert!(l.get(b"Type").is_err(), "optional /Type /Annot must be stripped on /Link");
        assert!(l.get(b"F").is_err(), "redundant /F 4 must be stripped on invisible /Link");
        let a = l.get(b"A").unwrap().as_dict().unwrap();
        assert!(a.get(b"Type").is_err(), "optional /Type /Action must be stripped");
        let rect = l.get(b"Rect").unwrap().as_array().unwrap();
        assert_eq!(rect[0], Object::Integer(136));
        assert_eq!(rect[1], Object::Integer(177));
        assert_eq!(rect[2], Object::Integer(200));
        assert_eq!(rect[3], Object::Integer(191));

        // 2. Tagged PDF (non-empty /StructTreeRoot): /StructParents MUST be preserved!
        let mut doc2 = Document::with_version("1.5");
        let mut se = Dictionary::new();
        se.set("Type", Object::Name(b"StructElem".to_vec()));
        se.set("S", Object::Name(b"P".to_vec()));
        let se_id = doc2.add_object(se);
        let mut st_root = Dictionary::new();
        st_root.set("Type", Object::Name(b"StructTreeRoot".to_vec()));
        st_root.set("K", Object::Array(vec![Object::Reference(se_id)]));
        let st_id = doc2.add_object(st_root);
        let mut page2 = Dictionary::new();
        page2.set("Type", Object::Name(b"Page".to_vec()));
        page2.set("StructParents", Object::Integer(7));
        let page2_id = doc2.add_object(page2);
        let mut cat2 = Dictionary::new();
        cat2.set("Type", Object::Name(b"Catalog".to_vec()));
        cat2.set("Pages", Object::Reference(page2_id));
        cat2.set("StructTreeRoot", Object::Reference(st_id));
        let cat2_id = doc2.add_object(cat2);
        doc2.trailer.set("Root", Object::Reference(cat2_id));

        let _ = strip_bloat_and_prune(&mut doc2, &cfg);
        let p2 = doc2.get_object(page2_id).unwrap().as_dict().unwrap();
        assert_eq!(p2.get(b"StructParents").unwrap(), &Object::Integer(7));
    }

    #[test]
    fn hoists_mediabox_chromatic_superset_resources_and_inlines_single_ref_links() {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let f_a = doc.add_object(Dictionary::from_iter(vec![("BaseFont", Object::Name(b"A".to_vec()))]));
        let f_b = doc.add_object(Dictionary::from_iter(vec![("BaseFont", Object::Name(b"B".to_vec()))]));
        let f_c = doc.add_object(Dictionary::from_iter(vec![("BaseFont", Object::Name(b"C".to_vec()))]));
        let g3 = doc.add_object(Dictionary::from_iter(vec![("ca", Object::Real(1.0))]));

        let mb_letter = Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(612),
            Object::Integer(792),
        ]);
        let mb_a4 = Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(595),
            Object::Integer(842),
        ]);

        // Shared link referenced twice (in_deg == 2 -> MUST stay indirect!)
        let mut shared_link = Dictionary::new();
        shared_link.set("Subtype", Object::Name(b"Link".to_vec()));
        shared_link.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
        shared_link.set("Rect", Object::Array(vec![Object::Integer(10), Object::Integer(10), Object::Integer(50), Object::Integer(20)]));
        let shared_link_id = doc.add_object(shared_link);

        let mut kids = Vec::new();
        let mut page_ids = Vec::new();
        // Pages 0, 1, 2: collision-free superset class 0 ({F1->f_a, F2->f_b, G3->g3}) + Letter MediaBox
        // Pages 3, 4: conflicting class 1 ({F1->f_c, G3->g3}) — page 4 has A4 MediaBox!
        for p in 0..5usize {
            let mut single_link = Dictionary::new();
            single_link.set("Subtype", Object::Name(b"Link".to_vec()));
            single_link.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
            single_link.set("Rect", Object::Array(vec![Object::Integer(p as i64 * 10), Object::Integer(20), Object::Integer(90), Object::Integer(35)]));
            let single_id = doc.add_object(single_link);

            let mut fonts = Dictionary::new();
            if p < 3 {
                fonts.set("F1", Object::Reference(f_a));
                if p == 1 || p == 2 {
                    fonts.set("F2", Object::Reference(f_b));
                }
            } else {
                fonts.set("F1", Object::Reference(f_c));
            }
            let mut gs = Dictionary::new();
            gs.set("G3", Object::Reference(g3));
            let mut res = Dictionary::new();
            res.set("Font", Object::Dictionary(fonts));
            res.set("ExtGState", Object::Dictionary(gs));

            let mut annots = vec![Object::Reference(single_id)];
            if p == 0 || p == 1 {
                annots.push(Object::Reference(shared_link_id));
            }

            let mut page = Dictionary::new();
            page.set("Type", Object::Name(b"Page".to_vec()));
            page.set("Parent", Object::Reference(pages_id));
            page.set("MediaBox", if p == 4 { mb_a4.clone() } else { mb_letter.clone() });
            page.set("Resources", Object::Dictionary(res));
            page.set("Annots", Object::Array(annots));
            let pid = doc.add_object(page);
            kids.push(Object::Reference(pid));
            page_ids.push(pid);
        }

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(kids));
        pages.set("Count", Object::Integer(5));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Pages", Object::Reference(pages_id));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let st = optimize_page_tree_and_annots(&mut doc, &cfg);

        assert_eq!(st.mediabox_hoisted_pages, 4);
        assert_eq!(st.resources_inherited_pages, 3);
        assert_eq!(st.resources_shared_pages, 2);
        assert_eq!(st.annots_inlined, 5);

        // /Pages holds hoisted Letter /MediaBox and Class-0 superset /Resources {F1->f_a, F2->f_b, G3->g3}
        let pd = doc.get_object(pages_id).unwrap().as_dict().unwrap();
        assert_eq!(pd.get(b"MediaBox").unwrap(), &mb_letter);
        let pres = pd.get(b"Resources").unwrap().as_dict().unwrap();
        let pfonts = pres.get(b"Font").unwrap().as_dict().unwrap();
        assert_eq!(pfonts.get(b"F1").unwrap(), &Object::Reference(f_a));
        assert_eq!(pfonts.get(b"F2").unwrap(), &Object::Reference(f_b));

        // Pages 0..3 inherit BOTH /MediaBox and /Resources (deleted from page dicts!)
        for &pid in &page_ids[..3] {
            let pg = doc.get_object(pid).unwrap().as_dict().unwrap();
            assert!(pg.get(b"MediaBox").is_err());
            assert!(pg.get(b"Resources").is_err());
        }

        // Pages 3 & 4 share ONE indirect /Resources pointing to {F1->f_c, G3->g3}, and page 4 kept A4 /MediaBox
        let pg3 = doc.get_object(page_ids[3]).unwrap().as_dict().unwrap();
        let pg4 = doc.get_object(page_ids[4]).unwrap().as_dict().unwrap();
        assert!(pg3.get(b"MediaBox").is_err());
        assert_eq!(pg4.get(b"MediaBox").unwrap(), &mb_a4);
        let r3 = pg3.get(b"Resources").unwrap().as_reference().unwrap();
        let r4 = pg4.get(b"Resources").unwrap().as_reference().unwrap();
        assert_eq!(r3, r4);
        let shared_res = doc.get_object(r3).unwrap().as_dict().unwrap();
        assert_eq!(
            shared_res.get(b"Font").unwrap().as_dict().unwrap().get(b"F1").unwrap(),
            &Object::Reference(f_c)
        );

        // Single-ref links were inlined directly into /Annots; 2-ref shared_link_id stayed indirect!
        assert!(doc.objects.contains_key(&shared_link_id));
        let ann0 = doc.get_object(page_ids[0]).unwrap().as_dict().unwrap().get(b"Annots").unwrap().as_array().unwrap();
        assert!(matches!(ann0[0], Object::Dictionary(_)));
        assert_eq!(ann0[1], Object::Reference(shared_link_id));
    }

    #[test]
    fn compacts_utf16be_ascii_titles_and_preserves_non_ascii_unicode() {
        let mut doc = Document::with_version("1.5");
        let mut ascii_outline = Dictionary::new();
        ascii_outline.set(
            "Title",
            Object::String(
                vec![0xFE, 0xFF, 0x00, b'C', 0x00, b'h', 0x00, b' ', 0x00, b'1'],
                lopdf::StringFormat::Literal,
            ),
        );
        let a_id = doc.add_object(ascii_outline);

        let mut unicode_outline = Dictionary::new();
        // UTF-16BE with em-dash U+2014 (non-ASCII -> MUST stay UTF-16BE!)
        let uni_bytes = vec![0xFE, 0xFF, 0x00, b'A', 0x20, 0x14, 0x00, b'B'];
        unicode_outline.set("Title", Object::String(uni_bytes.clone(), lopdf::StringFormat::Literal));
        let u_id = doc.add_object(unicode_outline);

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Outlines", Object::Array(vec![Object::Reference(a_id), Object::Reference(u_id)]));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Lossless);
        let _ = strip_bloat_and_prune(&mut doc, &cfg);

        let a_title = doc.get_object(a_id).unwrap().as_dict().unwrap().get(b"Title").unwrap();
        assert_eq!(a_title, &Object::String(b"Ch 1".to_vec(), lopdf::StringFormat::Literal));

        let u_title = doc.get_object(u_id).unwrap().as_dict().unwrap().get(b"Title").unwrap();
        assert_eq!(u_title, &Object::String(uni_bytes, lopdf::StringFormat::Literal));
    }

    #[test]
    fn outward_1pt_link_rect_and_dest_quantization_respects_lossless_and_prepress() {
        let build_doc = || {
            let mut doc = Document::with_version("1.5");
            let mut link = Dictionary::new();
            link.set("Subtype", Object::Name(b"Link".to_vec()));
            link.set(
                "Border",
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            );
            // Includes fractional coords, f32 ulp jitter (435.00003), and inverted y-order
            link.set(
                "Rect",
                Object::Array(vec![
                    Object::Real(136.25),
                    Object::Real(192.25),
                    Object::Real(435.00003),
                    Object::Real(177.75),
                ]),
            );
            link.set(
                "Dest",
                Object::Array(vec![
                    Object::Reference((9, 0)),
                    Object::Name(b"XYZ".to_vec()),
                    Object::Real(76.5),
                    Object::Real(702.25),
                    Object::Real(1.5), // non-zero zoom MUST NOT be rounded to integer 2!
                ]),
            );
            let link_id = doc.add_object(link);

            let mut page = Dictionary::new();
            page.set("Type", Object::Name(b"Page".to_vec()));
            page.set("Annots", Object::Array(vec![Object::Reference(link_id)]));
            let page_id = doc.add_object(page);

            let mut cat = Dictionary::new();
            cat.set("Type", Object::Name(b"Catalog".to_vec()));
            cat.set("Pages", Object::Reference(page_id));
            let cat_id = doc.add_object(cat);
            doc.trailer.set("Root", Object::Reference(cat_id));
            (doc, link_id)
        };

        // 1. Ebook / Screen / Scan: outward-rounded 1pt Rect & nearest 1pt Dest (zoom preserved!)
        for preset in [Preset::Ebook, Preset::Screen, Preset::Scan] {
            let (mut doc, link_id) = build_doc();
            let cfg = CompressConfig::from_preset(preset);
            let _ = strip_bloat_and_prune(&mut doc, &cfg);
            let l = doc.get_object(link_id).unwrap().as_dict().unwrap();
            let rect = l.get(b"Rect").unwrap().as_array().unwrap();
            assert_eq!(
                rect,
                &vec![
                    Object::Integer(136), // floor(136.25)
                    Object::Integer(177), // floor(177.75)
                    Object::Integer(435), // ulp-snapped ceil(435.00003)
                    Object::Integer(193), // ceil(192.25)
                ]
            );
            let dest = l.get(b"Dest").unwrap().as_array().unwrap();
            assert_eq!(dest[2], Object::Integer(77)); // round(76.5)
            assert_eq!(dest[3], Object::Integer(702)); // round(702.25)
            assert_eq!(dest[4], Object::Real(1.5)); // zoom preserved!
        }

        // 2. Lossless & Prepress: exact coordinates MUST stay untouched!
        for preset in [Preset::Lossless, Preset::Prepress] {
            let (mut doc, link_id) = build_doc();
            let cfg = CompressConfig::from_preset(preset);
            let _ = strip_bloat_and_prune(&mut doc, &cfg);
            let l = doc.get_object(link_id).unwrap().as_dict().unwrap();
            let rect = l.get(b"Rect").unwrap().as_array().unwrap();
            assert_eq!(rect[0], Object::Real(136.25));
            assert_eq!(rect[1], Object::Real(192.25));
            let dest = l.get(b"Dest").unwrap().as_array().unwrap();
            assert_eq!(dest[2], Object::Real(76.5));
            assert_eq!(dest[3], Object::Real(702.25));
        }
    }

    #[test]
    fn sorts_non_overlapping_link_annots_but_never_reorders_overlapping_links() {
        let make_dest_link = |pg: u32, rect: [i64; 4]| -> Object {
            let mut d = Dictionary::new();
            d.set("Subtype", Object::Name(b"Link".to_vec()));
            d.set(
                "Border",
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            );
            d.set(
                "Dest",
                Object::Array(vec![
                    Object::Reference((pg, 0)),
                    Object::Name(b"XYZ".to_vec()),
                    Object::Integer(72),
                    Object::Integer(500),
                    Object::Integer(0),
                ]),
            );
            d.set(
                "Rect",
                Object::Array(rect.iter().map(|&v| Object::Integer(v)).collect()),
            );
            Object::Dictionary(d)
        };
        let make_uri_link = |uri: &[u8], rect: [i64; 4]| -> Object {
            let mut a = Dictionary::new();
            a.set("S", Object::Name(b"URI".to_vec()));
            a.set("URI", Object::String(uri.to_vec(), lopdf::StringFormat::Literal));
            let mut d = Dictionary::new();
            d.set("Subtype", Object::Name(b"Link".to_vec()));
            d.set(
                "Border",
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            );
            d.set("A", Object::Dictionary(a));
            d.set(
                "Rect",
                Object::Array(rect.iter().map(|&v| Object::Integer(v)).collect()),
            );
            Object::Dictionary(d)
        };

        // 1. Non-overlapping mixed & scattered /Dest + /URI links: grouped & clustered!
        let mut non_ov = vec![
            make_uri_link(b"https://b.example/", [10, 700, 100, 712]),
            make_dest_link(50, [10, 680, 100, 692]),
            make_uri_link(b"https://a.example/", [10, 660, 100, 672]),
            make_dest_link(20, [10, 640, 100, 652]),
            make_dest_link(50, [10, 620, 100, 632]),
            make_dest_link(20, [10, 600, 100, 612]),
        ];
        sort_non_overlapping_link_annots(&mut non_ov);
        // First 4 must be /Dest links clustered by target page (20, 20, 50, 50), then 2 /URI links
        let dest_pgs: Vec<u32> = non_ov[..4]
            .iter()
            .map(|o| {
                o.as_dict().unwrap().get(b"Dest").unwrap().as_array().unwrap()[0]
                    .as_reference()
                    .unwrap()
                    .0
            })
            .collect();
        assert_eq!(dest_pgs, vec![20, 20, 50, 50]);
        assert!(non_ov[4].as_dict().unwrap().get(b"A").is_ok());
        assert!(non_ov[5].as_dict().unwrap().get(b"A").is_ok());

        // 2. Overlapping links: MUST preserve exact original z-order!
        let mut ov = vec![
            make_uri_link(b"https://top.example/", [10, 100, 100, 120]),
            make_dest_link(20, [50, 110, 150, 130]), // overlaps [50..100, 110..120]!
        ];
        sort_non_overlapping_link_annots(&mut ov);
        assert!(ov[0].as_dict().unwrap().get(b"A").is_ok(), "overlapping annots must NOT reorder");
        assert!(ov[1].as_dict().unwrap().get(b"Dest").is_ok());
    }
}
