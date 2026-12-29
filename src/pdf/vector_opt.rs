//! Vector Path Optimization Engine (`VectorAlchemy` + `Theory V-A`)
//!
//! Six mathematically sound, blazing-fast single-core PDF vector compression passes:
//! 1. **Axis-Aligned Rectangle Collapse (`m l l l [h]` -> `x y w h re`)** for disjoint singleton
//!    rectangles (preserving winding semantics whenever a rectangle overlaps another subpath).
//! 2. **Arithmetic-Progression Dashed-Line Synthesis (`AP-Dash`)**: replaces congruent horizontal
//!    or vertical runs of `k >= 3` disjoint filled rectangles with a single exact stroked dashed
//!    segment (`q <lw> w 0 J[<w> <gap>]0 d ... m ... l S Q`), guarded by full `q`/`Q` graphics
//!    state + ExtGState `/ca` vs `/CA` alpha equivalence tracking and zero-cumulative-drift pitch.
//! 3. **Background-Layer Commutation (Theorem V-A1)**: commutes pairwise-disjoint opaque underlay
//!    rectangles out of interleaved `q [id_cm] <bg_rect> <fg_text> Q` (and bare) table/row blocks
//!    when foreground text vertical spans are proven disjoint from all later rectangles, collapsing
//!    the batched background layer via AP-Dash + shared Form XObject and unwrapping `q..Q` +
//!    rewriting initial `x y Td` -> `1 0 0 1 x y Tm` so downstream `text_coalesce` fuses all rows
//!    into a single `BT ... ET` with `TD` + `'` operators.
//! 4. **Cross-Page & Intra-Page Form XObject Template Induction**: hoists repeated commuted
//!    background templates and repeated pure-vector `q ... Q` motifs (both exact `/VFk Do` and
//!    translation-invariant `q 1 0 0 1 dx dy cm/VFk Do Q`) into shared Form XObjects with exact
//!    miter-padded `/BBox`.
//! 5. **Curvature-Constrained 1D DP Cubic Bezier Fitting (`!lossless` only)**: splits oversampled
//!    polyline/cubic chains (`>= 6` segments) at sharp corners (`> 25 deg`), and solves a 1D
//!    dynamic program using Schneider's closed-form G1 linear least-squares + Newton refinement
//!    under a CTM-scaled Hausdorff error bound `<= 0.35 pt`.
//! 6. **Translation-Invariant Vector Subpath Dictionary Synthesis (`TIVS-Type3`)**: separates
//!    disjoint compound shapes using Sweep-Line AABB + Exact De Casteljau Bezier Capsule
//!    Separation Union-Find, aligns glyph origins onto a shared baseline via a Maximum-Spanning-Tree
//!    vertical offset solver, computes modal advance widths, and emits compact shared PDF Type 3
//!    vector fonts (`d0`, `FontMatrix [1 0 0 1 0 0]`, `1 Tf`, zero-text `/ToUnicode` CMap).

use crate::codecs::flate::{compress_flate, compress_flate_level};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Default, Clone)]
pub struct VectorOptStats {
    pub rects_collapsed: usize,
    pub dash_runs_synthesized: usize,
    pub dash_rects_eliminated: usize,
    pub type3_fonts_created: usize,
    pub type3_glyphs_defined: usize,
    pub type3_instances_replaced: usize,
    pub raw_bytes_saved: usize,
}

/// Safe unescaped 1-byte glyph codes per Type 3 font (218 codes).
/// Excludes control bytes `0x00..=0x20` (NUL, whitespace, space `0x20` which triggers `Tw`),
/// PDF literal string escapes `(`, `)`, `\`, and `0x7F`, `0xFF`.
const SAFE_GLYPH_CODES: &[u8] = &[
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, // ! " # $ % & '
    0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, // * + , - . /
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F,
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F,
    0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, // P..[
    0x5D, 0x5E, 0x5F, // ] ^ _
    0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F,
    0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F,
    0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F,
    0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF,
    0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF,
    0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF,
    0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF,
    0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF,
    0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE,
];

/// Optimizes vector paths across all page content streams in `doc`
/// (Background-Layer Commutation + Form XObject Induction + AP-Dash + Rect Collapse +
/// Curvature-DP Bezier Fitting + TIVS-Type3).
/// Operates in-place on `decoded_streams` (avoiding double decompression/recompression) and inserts
/// any synthesized Type 3 vector font objects, Form XObjects, and page `/Resources` bindings into `doc`.
pub fn optimize_vectors_document(
    doc: &mut Document,
    decoded_streams: &mut HashMap<ObjectId, Vec<u8>>,
    page_content_map: &[(ObjectId, Vec<ObjectId>)],
    lossless: bool,
    ultra_flate: bool,
) -> VectorOptStats {
    let mut stats = VectorOptStats::default();
    if page_content_map.is_empty() || decoded_streams.is_empty() {
        return stats;
    }

    // 1. Map each unique content stream ObjectId -> referencing page ObjectIds & stream position
    let mut stream_to_pages: HashMap<ObjectId, Vec<ObjectId>> =
        HashMap::with_capacity(decoded_streams.len());
    let mut stream_order: Vec<(ObjectId, ObjectId, bool)> =
        Vec::with_capacity(decoded_streams.len()); // (stream_id, primary_page, is_first_of_page)
    let mut seen_streams: HashSet<ObjectId> = HashSet::with_capacity(decoded_streams.len());
    let mut shared_streams: HashSet<ObjectId> = HashSet::new();

    for (page_id, cids) in page_content_map {
        for (idx, &cid) in cids.iter().enumerate() {
            stream_to_pages.entry(cid).or_default().push(*page_id);
            if seen_streams.insert(cid) {
                stream_order.push((cid, *page_id, idx == 0));
            } else {
                shared_streams.insert(cid);
            }
        }
    }

    // 2. Cache ExtGState alpha/overprint/blend metadata per ExtGState ObjectId across pages
    let mut extgs_obj_cache: HashMap<ObjectId, ExtGStateInfo> = HashMap::new();
    let mut page_extgs_cache: HashMap<ObjectId, HashMap<Vec<u8>, ExtGStateInfo>> = HashMap::new();

    // 3. Pass 1: Single-pass SWAR-accelerated scanner across all content streams:
    //    - Zero-alloc all-rect AP-Dash + `re` collapse
    //    - Background-Layer Commutation (Theorem V-A1) + `q..Q` unwrap
    //    - Pure-vector `q..Q` Form XObject candidate harvesting (exact & translation-invariant)
    //    - Compound vector shape harvesting for TIVS-Type3
    let mut shape_table: HashMap<[u8; 32], ShapeRecord> = HashMap::new();
    let mut form_table: HashMap<[u8; 32], FormTemplateRecord> = HashMap::new();
    // Both glyph solvers accumulate floating-point offsets in stream order.
    let mut stream_plans: BTreeMap<ObjectId, Vec<BlockPlan>> = BTreeMap::new();
    let mut stream_vf_cands: HashMap<ObjectId, Vec<VfCandidate>> = HashMap::new();
    let mut scratch = ScanScratch::new();

    for &(stream_id, page_id, is_first_of_page) in &stream_order {
        let Some(raw) = decoded_streams.get(&stream_id) else {
            continue;
        };
        if raw.len() < 8 {
            continue;
        }
        // Quick byte pre-check: must contain at least one path operator (`m`, `re`)
        if !might_contain_paths(raw) {
            continue;
        }

        let extgs_map = page_extgs_cache
            .entry(page_id)
            .or_insert_with(|| collect_page_extgstates(doc, page_id, &mut extgs_obj_cache));

        let fresh_state = is_first_of_page && !shared_streams.contains(&stream_id);
        let (plans, vf_cands) = scan_stream_vectors(
            raw,
            extgs_map,
            fresh_state,
            lossless,
            &mut shape_table,
            &mut form_table,
            &mut scratch,
        );
        if !plans.is_empty() {
            stream_plans.insert(stream_id, plans);
        }
        if !vf_cands.is_empty() {
            stream_vf_cands.insert(stream_id, vf_cands);
        }
    }

    // 4a. Global Form XObject Template Induction (commuted backgrounds + repeated vector q..Q motifs)
    let form_plan = synthesize_form_xobjects(
        doc,
        &form_table,
        page_content_map,
        ultra_flate,
    );

    // Merge hoisted pure-vector `q..Q` Form XObject call sites into `stream_plans`
    if let Some(ref fp) = form_plan {
        merge_hoisted_vf_plans(&stream_vf_cands, fp, lossless, &mut stream_plans);
    }

    // 4b. Global TIVS-Type3 dictionary selection, baseline alignment, width optimization,
    //     Curvature-DP CharProc simplification (`!lossless`), & font creation
    let t3_plan = synthesize_type3_fonts(
        doc,
        &shape_table,
        &stream_plans,
        page_content_map,
        lossless,
        ultra_flate,
        &mut stats,
    );

    // 5. Pass 2: Rewrite modified content streams in a single linear pass & track used resources per page
    let mut page_used_fonts: HashMap<ObjectId, HashSet<usize>> = HashMap::new();
    let mut page_used_forms: HashMap<ObjectId, HashSet<usize>> = HashMap::new();

    for &(stream_id, _, _) in &stream_order {
        let Some(plans) = stream_plans.get(&stream_id) else {
            continue;
        };
        let Some(raw) = decoded_streams.get(&stream_id) else {
            continue;
        };

        let mut used_fonts = HashSet::new();
        let mut used_forms = HashSet::new();
        let mut block_stats = VectorOptStats::default();
        if let Some(rewritten) = rewrite_stream(
            raw,
            plans,
            t3_plan.as_ref(),
            form_plan.as_ref(),
            lossless,
            &mut used_fonts,
            &mut used_forms,
            &mut block_stats,
        ) {
            if rewritten.len() < raw.len() {
                stats.raw_bytes_saved += raw.len() - rewritten.len();
                stats.rects_collapsed += block_stats.rects_collapsed;
                stats.dash_runs_synthesized += block_stats.dash_runs_synthesized;
                stats.dash_rects_eliminated += block_stats.dash_rects_eliminated;
                stats.type3_instances_replaced += block_stats.type3_instances_replaced;
                decoded_streams.insert(stream_id, rewritten);

                if !used_fonts.is_empty() {
                    if let Some(pages) = stream_to_pages.get(&stream_id) {
                        for &pid in pages {
                            page_used_fonts
                                .entry(pid)
                                .or_default()
                                .extend(used_fonts.iter().copied());
                        }
                    }
                }
                if !used_forms.is_empty() {
                    if let Some(pages) = stream_to_pages.get(&stream_id) {
                        for &pid in pages {
                            page_used_forms
                                .entry(pid)
                                .or_default()
                                .extend(used_forms.iter().copied());
                        }
                    }
                }
            }
        }
    }
    // 6a. Attach synthesized Type 3 font references to each page's /Resources /Font dictionary
    if let Some(ref t3) = t3_plan {
        for (page_id, font_indices) in &page_used_fonts {
            let mut sorted: Vec<usize> = font_indices.iter().copied().collect();
            sorted.sort_unstable();
            let refs: Vec<(&[u8], ObjectId)> = sorted
                .iter()
                .map(|&fi| (t3.fonts[fi].res_name.as_slice(), t3.fonts[fi].font_obj_id))
                .collect();
            attach_resource_entries_to_page(doc, *page_id, b"Font", &refs);
        }
    }

    // 6b. Attach synthesized Form XObject references to each page's /Resources /XObject dictionary
    if let Some(ref fp) = form_plan {
        for (page_id, form_indices) in &page_used_forms {
            let mut sorted: Vec<usize> = form_indices.iter().copied().collect();
            sorted.sort_unstable();
            let refs: Vec<(&[u8], ObjectId)> = sorted
                .iter()
                .map(|&fi| (fp.forms[fi].res_name.as_slice(), fp.forms[fi].form_obj_id))
                .collect();
            attach_resource_entries_to_page(doc, *page_id, b"XObject", &refs);
        }
    }

    stats
}

#[inline]
fn might_contain_paths(raw: &[u8]) -> bool {
    // Fast SWAR-accelerated scan for whitespace + `m` or `re` followed by delim/ws
    let n = raw.len();
    let mut i = 1usize;
    while i + 8 <= n {
        let w = u64::from_le_bytes(raw[i..i + 8].try_into().unwrap());
        let hit = has_byte_u64(w, b'm') | has_byte_u64(w, b'r');
        if hit == 0 {
            i += 8;
            continue;
        }
        let mut mask = hit;
        while mask != 0 {
            let off = (mask.trailing_zeros() >> 3) as usize;
            let p = i + off;
            let b = raw[p];
            if b == b'm'
                && is_ws(raw[p - 1])
                && (p + 1 == n || is_delim_or_ws(raw[p + 1]))
            {
                return true;
            }
            if b == b'r'
                && p + 1 < n
                && raw[p + 1] == b'e'
                && is_ws(raw[p - 1])
                && (p + 2 == n || is_delim_or_ws(raw[p + 2]))
            {
                return true;
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < n {
        let b = raw[i];
        if b == b'm'
            && is_ws(raw[i - 1])
            && (i + 1 == n || is_delim_or_ws(raw[i + 1]))
        {
            return true;
        }
        if b == b'r'
            && i + 1 < n
            && raw[i + 1] == b'e'
            && is_ws(raw[i - 1])
            && (i + 2 == n || is_delim_or_ws(raw[i + 2]))
        {
            return true;
        }
        i += 1;
    }
    false
}

// ============================================================================
// Graphics State & ExtGState Tracking
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
enum Color {
    Gray(f64),
    Rgb(f64, f64, f64),
    Cmyk(f64, f64, f64, f64),
}

impl Color {
    #[inline]
    fn approx_eq(self, other: Self) -> bool {
        match (self, other) {
            (Color::Gray(a), Color::Gray(b)) => (a - b).abs() < 1e-5,
            (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
                (r1 - r2).abs() < 1e-5 && (g1 - g2).abs() < 1e-5 && (b1 - b2).abs() < 1e-5
            }
            (Color::Cmyk(c1, m1, y1, k1), Color::Cmyk(c2, m2, y2, k2)) => {
                (c1 - c2).abs() < 1e-5
                    && (m1 - m2).abs() < 1e-5
                    && (y1 - y2).abs() < 1e-5
                    && (k1 - k2).abs() < 1e-5
            }
            _ => false,
        }
    }

    #[inline]
    fn quant_key(self) -> (u8, i32, i32, i32, i32) {
        match self {
            Color::Gray(g) => (1, (g * 10000.0).round() as i32, 0, 0, 0),
            Color::Rgb(r, g, b) => (
                2,
                (r * 10000.0).round() as i32,
                (g * 10000.0).round() as i32,
                (b * 10000.0).round() as i32,
                0,
            ),
            Color::Cmyk(c, m, y, k) => (
                3,
                (c * 10000.0).round() as i32,
                (m * 10000.0).round() as i32,
                (y * 10000.0).round() as i32,
                (k * 10000.0).round() as i32,
            ),
        }
    }

    fn emit_stroke_op(self, out: &mut Vec<u8>) {
        match self {
            Color::Gray(g) => {
                push_num(out, g, 4);
                out.extend_from_slice(b" G");
            }
            Color::Rgb(r, g, b) => {
                push_num(out, r, 4);
                out.push(b' ');
                push_num(out, g, 4);
                out.push(b' ');
                push_num(out, b, 4);
                out.extend_from_slice(b" RG");
            }
            Color::Cmyk(c, m, y, k) => {
                push_num(out, c, 4);
                out.push(b' ');
                push_num(out, m, 4);
                out.push(b' ');
                push_num(out, y, 4);
                out.push(b' ');
                push_num(out, k, 4);
                out.extend_from_slice(b" K");
            }
        }
    }

    fn emit_fill_op(self, out: &mut Vec<u8>) {
        match self {
            Color::Gray(g) => {
                push_num(out, g, 4);
                out.extend_from_slice(b" g");
            }
            Color::Rgb(r, g, b) => {
                push_num(out, r, 4);
                out.push(b' ');
                push_num(out, g, 4);
                out.push(b' ');
                push_num(out, b, 4);
                out.extend_from_slice(b" rg");
            }
            Color::Cmyk(c, m, y, k) => {
                push_num(out, c, 4);
                out.push(b' ');
                push_num(out, m, 4);
                out.push(b' ');
                push_num(out, y, 4);
                out.push(b' ');
                push_num(out, k, 4);
                out.extend_from_slice(b" k");
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ExtGStateInfo {
    ca: Option<f64>,
    cap_ca: Option<f64>,
    op_fill: Option<bool>,
    op_stroke: Option<bool>,
    bm_normal: bool,
    has_smask: bool,
}

impl ExtGStateInfo {
    fn unknown() -> Self {
        Self {
            ca: None,
            cap_ca: None,
            op_fill: None,
            op_stroke: None,
            bm_normal: false,
            has_smask: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GState {
    fill_color: Option<Color>,
    stroke_color: Option<Color>,
    non_normal_cs: bool,
    ca: Option<f64>,
    cap_ca: Option<f64>,
    op_fill: Option<bool>,
    op_stroke: Option<bool>,
    bm_normal: bool,
    has_smask: bool,
    ctm: [f64; 4],
    ctm_known: bool,
    line_width: Option<f64>,
    miter_limit: f64,
    tc: f64,
    tz: f64,
    tr: i32,
    ts: f64,
    text_state_unknown: bool,
}

impl GState {
    fn initial_page_default() -> Self {
        Self {
            fill_color: Some(Color::Gray(0.0)),
            stroke_color: Some(Color::Gray(0.0)),
            non_normal_cs: false,
            ca: Some(1.0),
            cap_ca: Some(1.0),
            op_fill: Some(false),
            op_stroke: Some(false),
            bm_normal: true,
            has_smask: false,
            ctm: [1.0, 0.0, 0.0, 1.0],
            ctm_known: true,
            line_width: Some(1.0),
            miter_limit: 10.0,
            tc: 0.0,
            tz: 100.0,
            tr: 0,
            ts: 0.0,
            text_state_unknown: false,
        }
    }

    fn unknown_entry() -> Self {
        Self {
            fill_color: None,
            stroke_color: None,
            non_normal_cs: false,
            ca: None,
            cap_ca: None,
            op_fill: None,
            op_stroke: None,
            bm_normal: false,
            has_smask: true,
            ctm: [1.0, 0.0, 0.0, 1.0],
            ctm_known: false,
            line_width: None,
            miter_limit: 10.0,
            tc: 0.0,
            tz: 100.0,
            tr: 0,
            ts: 0.0,
            text_state_unknown: true,
        }
    }

    #[inline]
    fn concat_ctm(&mut self, a: f64, b: f64, c: f64, d: f64) {
        let [m0, m1, m2, m3] = self.ctm;
        self.ctm = [
            a * m0 + b * m2,
            a * m1 + b * m3,
            c * m0 + d * m2,
            c * m1 + d * m3,
        ];
    }

    /// Exact spectral norm (max singular value) of the 2x2 linear part of the CTM.
    #[inline]
    fn ctm_max_scale(&self) -> f64 {
        if !self.ctm_known {
            return 0.0;
        }
        let [a, b, c, d] = self.ctm;
        let s1 = a * a + b * b;
        let s2 = c * c + d * d;
        let p = a * c + b * d;
        let disc = ((s1 - s2) * (s1 - s2) + 4.0 * p * p).sqrt();
        let sc = ((s1 + s2 + disc) * 0.5).sqrt();
        if sc.is_finite() && sc > 1e-6 {
            sc
        } else {
            0.0
        }
    }

    #[inline]
    fn ap_dash_safe(&self) -> bool {
        if self.non_normal_cs || self.fill_color.is_none() {
            return false;
        }
        let (Some(ca), Some(cap_ca)) = (self.ca, self.cap_ca) else {
            return false;
        };
        if (ca - cap_ca).abs() > 1e-4 {
            return false;
        }
        if let (Some(opf), Some(ops)) = (self.op_fill, self.op_stroke) {
            if opf != ops {
                return false;
            }
        } else if self.op_fill.is_some() || self.op_stroke.is_some() {
            return false;
        }
        true
    }

    /// Strict opacity/normal-blend/no-overprint precondition for Background-Layer Commutation.
    #[inline]
    fn bg_commute_safe(&self) -> bool {
        !self.non_normal_cs
            && self.ca.map_or(false, |v| (v - 1.0).abs() <= 1e-4)
            && self.cap_ca.map_or(false, |v| (v - 1.0).abs() <= 1e-4)
            && self.bm_normal
            && !self.has_smask
            && self.op_fill == Some(false)
            && self.op_stroke == Some(false)
    }

    #[inline]
    fn needs_text_state_reset(&self) -> bool {
        self.text_state_unknown
            || self.tc.abs() > 1e-6
            || (self.tz - 100.0).abs() > 1e-6
            || self.tr != 0
            || self.ts.abs() > 1e-6
    }
}

fn collect_page_extgstates(
    doc: &Document,
    page_id: ObjectId,
    cache: &mut HashMap<ObjectId, ExtGStateInfo>,
) -> HashMap<Vec<u8>, ExtGStateInfo> {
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
            let res_dict = resolve_dict(doc, res_obj);
            if let Some(rd) = res_dict {
                if let Ok(gs_obj) = rd.get(b"ExtGState") {
                    if let Some(gs_dict) = resolve_dict(doc, gs_obj) {
                        for (name, val) in gs_dict.iter() {
                            if out.contains_key(name) {
                                continue;
                            }
                            let info = match val {
                                Object::Reference(gid) => {
                                    *cache.entry(*gid).or_insert_with(|| {
                                        doc.get_dictionary(*gid)
                                            .ok()
                                            .map(parse_extgstate_dict)
                                            .unwrap_or_else(ExtGStateInfo::unknown)
                                    })
                                }
                                Object::Dictionary(d) => parse_extgstate_dict(d),
                                _ => ExtGStateInfo::unknown(),
                            };
                            out.insert(name.clone(), info);
                        }
                    }
                }
            }
        }
        cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }
    out
}

fn parse_extgstate_dict(d: &Dictionary) -> ExtGStateInfo {
    let ca = d.get(b"ca").ok().and_then(obj_to_f64);
    let cap_ca = d.get(b"CA").ok().and_then(obj_to_f64);
    let op_fill = d.get(b"op").ok().and_then(|o| o.as_bool().ok());
    let op_stroke = d.get(b"OP").ok().and_then(|o| o.as_bool().ok());
    let bm_normal = match d.get(b"BM") {
        Err(_) => true,
        Ok(Object::Name(n)) => n == b"Normal" || n == b"Compatible",
        Ok(Object::Array(arr)) => arr.first().map_or(true, |first| {
            matches!(first, Object::Name(n) if n == b"Normal" || n == b"Compatible")
        }),
        _ => false,
    };
    let has_smask = match d.get(b"SMask") {
        Err(_) => false,
        Ok(Object::Name(n)) => n != b"None",
        _ => true,
    };
    ExtGStateInfo {
        ca,
        cap_ca,
        op_fill,
        op_stroke,
        bm_normal,
        has_smask,
    }
}

fn resolve_dict<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Dictionary> {
    match obj {
        Object::Dictionary(d) => Some(d),
        Object::Reference(id) => doc.get_dictionary(*id).ok(),
        _ => None,
    }
}

fn obj_to_f64(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(f) => Some(*f as f64),
        _ => None,
    }
}

// ============================================================================
// Path Geometry Types & Exact Bezier Capsule Separation
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PaintKind {
    FillNonZero,
    FillEvenOdd,
    Stroke,
}

impl PaintKind {
    #[inline]
    fn op_bytes(self) -> &'static [u8] {
        match self {
            PaintKind::FillNonZero => b"f",
            PaintKind::FillEvenOdd => b"f*",
            PaintKind::Stroke => b"S",
        }
    }

    #[inline]
    fn is_fill(self) -> bool {
        !matches!(self, PaintKind::Stroke)
    }
}

#[derive(Debug, Clone, Copy)]
enum PathOp {
    M(f64, f64),
    L(f64, f64),
    C(f64, f64, f64, f64, f64, f64),
    H,
    Re(f64, f64, f64, f64),
}

#[derive(Debug, Clone, Copy)]
struct BBox {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl BBox {
    #[inline]
    fn empty() -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
        }
    }

    #[inline]
    fn include_pt(&mut self, x: f64, y: f64) {
        if x < self.min_x {
            self.min_x = x;
        }
        if x > self.max_x {
            self.max_x = x;
        }
        if y < self.min_y {
            self.min_y = y;
        }
        if y > self.max_y {
            self.max_y = y;
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    #[inline]
    fn overlaps_margin(self, other: Self, margin: f64) -> bool {
        self.min_x <= other.max_x + margin
            && other.min_x <= self.max_x + margin
            && self.min_y <= other.max_y + margin
            && other.min_y <= self.max_y + margin
    }

    #[inline]
    fn width(self) -> f64 {
        self.max_x - self.min_x
    }

    #[inline]
    fn height(self) -> f64 {
        self.max_y - self.min_y
    }
}

#[derive(Debug, Clone, Copy)]
struct AxisRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    was_mlll: bool,
}

#[derive(Debug, Clone)]
struct Subpath {
    ops: Vec<PathOp>,
    bbox: BBox,
    axis_rect: Option<AxisRect>,
    has_re: bool,
    has_curve: bool,
    seg_count: usize,
    raw_bytes_est: usize,
}

/// Strictly detects an axis-aligned rectangle from `re`, `m l l l [h]`, or closed `m l l l l [h]`.
/// Verifies alternating H-V-H-V or V-H-V-H edge geometry so bowties/diagonals are never matched.
fn detect_axis_rect(ops: &[PathOp], _subpath_idx: usize) -> Option<AxisRect> {
    if ops.len() == 1 {
        if let PathOp::Re(x, y, w, h) = ops[0] {
            let (rx, rw) = if w >= 0.0 { (x, w) } else { (x + w, -w) };
            let (ry, rh) = if h >= 0.0 { (y, h) } else { (y + h, -h) };
            if rw > 1e-5 && rh > 1e-5 {
                return Some(AxisRect {
                    x: rx,
                    y: ry,
                    w: rw,
                    h: rh,
                    was_mlll: false,
                });
            }
        }
        return None;
    }

    // Strip optional trailing H
    let body = if matches!(ops.last(), Some(PathOp::H)) {
        &ops[..ops.len() - 1]
    } else {
        ops
    };

    let (p0, p1, p2, p3) = match body {
        [PathOp::M(x0, y0), PathOp::L(x1, y1), PathOp::L(x2, y2), PathOp::L(x3, y3)] => {
            ((*x0, *y0), (*x1, *y1), (*x2, *y2), (*x3, *y3))
        }
        [PathOp::M(x0, y0), PathOp::L(x1, y1), PathOp::L(x2, y2), PathOp::L(x3, y3), PathOp::L(x4, y4)]
            if (*x4 - *x0).abs() <= 1e-4 && (*y4 - *y0).abs() <= 1e-4 =>
        {
            ((*x0, *y0), (*x1, *y1), (*x2, *y2), (*x3, *y3))
        }
        _ => return None,
    };

    const EPS: f64 = 1e-4;
    let hv = (p0.1 - p1.1).abs() <= EPS
        && (p1.0 - p2.0).abs() <= EPS
        && (p2.1 - p3.1).abs() <= EPS
        && (p3.0 - p0.0).abs() <= EPS;
    let vh = (p0.0 - p1.0).abs() <= EPS
        && (p1.1 - p2.1).abs() <= EPS
        && (p2.0 - p3.0).abs() <= EPS
        && (p3.1 - p0.1).abs() <= EPS;

    if !hv && !vh {
        return None;
    }

    let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
    let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
    let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
    let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
    let w = max_x - min_x;
    let h = max_y - min_y;
    if w <= 1e-5 || h <= 1e-5 {
        return None;
    }

    Some(AxisRect {
        x: min_x,
        y: min_y,
        w,
        h,
        was_mlll: true,
    })
}

/// De Casteljau midpoint subdivision of a cubic Bezier curve.
#[inline]
#[allow(clippy::type_complexity)]
fn split_cubic(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    x3: f64,
    y3: f64,
) -> (
    (f64, f64, f64, f64, f64, f64, f64, f64),
    (f64, f64, f64, f64, f64, f64, f64, f64),
) {
    let x01 = (x0 + x1) * 0.5;
    let y01 = (y0 + y1) * 0.5;
    let x12 = (x1 + x2) * 0.5;
    let y12 = (y1 + y2) * 0.5;
    let x23 = (x2 + x3) * 0.5;
    let y23 = (y2 + y3) * 0.5;
    let x012 = (x01 + x12) * 0.5;
    let y012 = (y01 + y12) * 0.5;
    let x123 = (x12 + x23) * 0.5;
    let y123 = (y12 + y23) * 0.5;
    let xm = (x012 + x123) * 0.5;
    let ym = (y012 + y123) * 0.5;
    (
        (x0, y0, x01, y01, x012, y012, xm, ym),
        (xm, ym, x123, y123, x23, y23, x3, y3),
    )
}

/// Exact rigorous upper bound on max Euclidean distance from cubic Bezier `B(t)` to its chord `P0..P3`:
/// `max_t ||B(t) - L(t)|| <= 0.75 * max(||P1 - (2*P0 + P3)/3||, ||P2 - (P0 + 2*P3)/3||)`.
#[inline]
fn cubic_flatness_bound(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    x3: f64,
    y3: f64,
) -> f64 {
    let dx1 = x1 - (2.0 * x0 + x3) * (1.0 / 3.0);
    let dy1 = y1 - (2.0 * y0 + y3) * (1.0 / 3.0);
    let dx2 = x2 - (x0 + 2.0 * x3) * (1.0 / 3.0);
    let dy2 = y2 - (y0 + 2.0 * y3) * (1.0 / 3.0);
    let d2 = (dx1 * dx1 + dy1 * dy1).max(dx2 * dx2 + dy2 * dy2);
    0.75 * d2.sqrt()
}

#[derive(Clone, Copy)]
struct Capsule {
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    r: f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl Capsule {
    #[inline]
    fn new(ax: f64, ay: f64, bx: f64, by: f64, r: f64) -> Self {
        Self {
            ax,
            ay,
            bx,
            by,
            r,
            min_x: ax.min(bx) - r,
            min_y: ay.min(by) - r,
            max_x: ax.max(bx) + r,
            max_y: ay.max(by) + r,
        }
    }
}

struct SubpathCapsules {
    caps: Vec<Capsule>,
    chords: Vec<(f64, f64)>,
}

fn build_subpath_capsules(sp: &Subpath) -> SubpathCapsules {
    let mut caps = Vec::with_capacity(sp.ops.len() * 2);
    let mut chords = Vec::with_capacity(sp.ops.len() * 2);
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    const MARGIN: f64 = 0.005;

    for &op in &sp.ops {
        match op {
            PathOp::M(x, y) => {
                cx = x;
                cy = y;
                sx = x;
                sy = y;
                chords.push((x, y));
            }
            PathOp::L(x, y) => {
                caps.push(Capsule::new(cx, cy, x, y, MARGIN));
                cx = x;
                cy = y;
                chords.push((x, y));
            }
            PathOp::C(x1, y1, x2, y2, x3, y3) => {
                // Adaptive exact De Casteljau subdivision: avoid splitting already-flat cubics into 4 capsules!
                let flat0 = cubic_flatness_bound(cx, cy, x1, y1, x2, y2, x3, y3);
                if flat0 <= 0.12 {
                    caps.push(Capsule::new(cx, cy, x3, y3, flat0 + MARGIN));
                    chords.push((x3, y3));
                } else {
                    let (c1, c2) = split_cubic(cx, cy, x1, y1, x2, y2, x3, y3);
                    for c in [c1, c2] {
                        let flat1 = cubic_flatness_bound(c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7);
                        if flat1 <= 0.25 {
                            caps.push(Capsule::new(c.0, c.1, c.6, c.7, flat1 + MARGIN));
                            chords.push((c.6, c.7));
                        } else {
                            let (ca, cb) = split_cubic(c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7);
                            for q in [ca, cb] {
                                let r =
                                    cubic_flatness_bound(q.0, q.1, q.2, q.3, q.4, q.5, q.6, q.7)
                                        + MARGIN;
                                caps.push(Capsule::new(q.0, q.1, q.6, q.7, r));
                                chords.push((q.6, q.7));
                            }
                        }
                    }
                }
                cx = x3;
                cy = y3;
            }
            PathOp::H => {}
            PathOp::Re(x, y, w, h) => {
                let x1 = x + w;
                let y1 = y + h;
                caps.push(Capsule::new(x, y, x1, y, MARGIN));
                caps.push(Capsule::new(x1, y, x1, y1, MARGIN));
                caps.push(Capsule::new(x1, y1, x, y1, MARGIN));
                caps.push(Capsule::new(x, y1, x, y, MARGIN));
                chords.push((x, y));
                chords.push((x1, y));
                chords.push((x1, y1));
                chords.push((x, y1));
                cx = x;
                cy = y;
                sx = x;
                sy = y;
            }
        }
    }
    if !chords.is_empty() && ((cx - sx).abs() > 1e-6 || (cy - sy).abs() > 1e-6) {
        caps.push(Capsule::new(cx, cy, sx, sy, MARGIN));
    }

    SubpathCapsules { caps, chords }
}

#[inline]
fn pt_seg_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let c1 = vx * wx + vy * wy;
    if c1 <= 0.0 {
        return wx * wx + wy * wy;
    }
    let c2 = vx * vx + vy * vy;
    if c2 <= c1 {
        let dx = px - bx;
        let dy = py - by;
        return dx * dx + dy * dy;
    }
    let t = c1 / c2;
    let dx = px - (ax + t * vx);
    let dy = py - (ay + t * vy);
    dx * dx + dy * dy
}

#[inline]
fn segs_intersect_or_within(a: &Capsule, b: &Capsule) -> bool {
    let cross = |x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64| {
        (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
    };
    let d1 = cross(b.ax, b.ay, b.bx, b.by, a.ax, a.ay);
    let d2 = cross(b.ax, b.ay, b.bx, b.by, a.bx, a.by);
    let d3 = cross(a.ax, a.ay, a.bx, a.by, b.ax, b.ay);
    let d4 = cross(a.ax, a.ay, a.bx, a.by, b.bx, b.by);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    let r_sum = a.r + b.r;
    let r2 = r_sum * r_sum;
    pt_seg_dist_sq(a.ax, a.ay, b.ax, b.ay, b.bx, b.by) <= r2
        || pt_seg_dist_sq(a.bx, a.by, b.ax, b.ay, b.bx, b.by) <= r2
        || pt_seg_dist_sq(b.ax, b.ay, a.ax, a.ay, a.bx, a.by) <= r2
        || pt_seg_dist_sq(b.bx, b.by, a.ax, a.ay, a.bx, a.by) <= r2
}

#[inline]
fn pt_in_polygon(x: f64, y: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if (yi > y) != (yj > y) {
            let x_int = (xj - xi) * (y - yi) / (yj - yi) + xi;
            if x < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Exact conservative overlap test with outer BBox pre-filtering (10-50x faster on adjacent italic glyphs!):
/// If all Bezier capsules are disjoint, boundaries are strictly disjoint and the homotopy theorem
/// guarantees winding number wrt exact curves == winding number wrt flattened chord polygon!
fn subpaths_may_overlap(a: &SubpathCapsules, ba: BBox, b: &SubpathCapsules, bb: BBox) -> bool {
    const PAD: f64 = 0.02;
    let b_min_x = bb.min_x - PAD;
    let b_max_x = bb.max_x + PAD;
    let b_min_y = bb.min_y - PAD;
    let b_max_y = bb.max_y + PAD;
    let a_min_x = ba.min_x - PAD;
    let a_max_x = ba.max_x + PAD;
    let a_min_y = ba.min_y - PAD;
    let a_max_y = ba.max_y + PAD;

    for ca in &a.caps {
        // Skip capsules of `a` completely outside `b`'s entire BBox!
        if ca.max_x < b_min_x || ca.min_x > b_max_x || ca.max_y < b_min_y || ca.min_y > b_max_y {
            continue;
        }
        for cb in &b.caps {
            if cb.max_x < a_min_x || cb.min_x > a_max_x || cb.max_y < a_min_y || cb.min_y > a_max_y {
                continue;
            }
            if ca.min_x <= cb.max_x
                && cb.min_x <= ca.max_x
                && ca.min_y <= cb.max_y
                && cb.min_y <= ca.max_y
                && segs_intersect_or_within(ca, cb)
            {
                return true;
            }
        }
    }
    if let (Some(&(ax, ay)), Some(&(bx, by))) = (a.chords.first(), b.chords.first()) {
        (ax >= b_min_x && ax <= b_max_x && ay >= b_min_y && ay <= b_max_y && pt_in_polygon(ax, ay, &b.chords))
            || (bx >= a_min_x && bx <= a_max_x && by >= a_min_y && by <= a_max_y && pt_in_polygon(bx, by, &a.chords))
    } else {
        false
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

// ============================================================================
// Block Plans, Form Templates, & Shape Dictionary Records
// ============================================================================

struct ShapeRecord {
    paint: PaintKind,
    /// Canonical subpaths normalized relative to `(bbox.min_x, bbox.max_y)`
    rel_subpaths: Vec<Vec<PathOp>>,
    freq: usize,
    total_raw_bytes: usize,
    /// Maximum CTM scale observed across all occurrences (`0.0` if any occurrence had unknown CTM)
    max_ctm_scale: f64,
    ctm_all_known: bool,
}

struct CandidateInstance {
    hash: [u8; 32],
    anchor_x: f64,
    anchor_y: f64,
    orig_subpaths: Vec<Vec<PathOp>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FormTemplateKind {
    /// Commuted background layer (identical across >= 2 pages -> `/VFk Do`)
    CommutedBg,
    /// Pure-vector `q ... Q` sub-block (exact `/VFk Do` or translated `q 1 0 0 1 dx dy cm/VFk Do Q`)
    VectorSubBlock,
}

struct FormTemplateRecord {
    kind: FormTemplateKind,
    /// Canonical Form XObject stream bytes (origin-shifted if `allow_translate && !all_same_anchor`, else unshifted)
    shifted_bytes: Vec<u8>,
    /// Unshifted Form XObject stream bytes (used when all occurrences share identical anchor -> `/VFk Do`!)
    exact_bytes: Vec<u8>,
    /// Exact padded BBox in shifted coordinates (relative to `first_anchor`)
    shifted_bbox: BBox,
    /// Exact padded BBox in unshifted coordinates (when all anchors match)
    exact_bbox: BBox,
    first_anchor: (f64, f64),
    all_same_anchor: bool,
    freq: usize,
    total_raw_bytes: usize,
}

struct VfCandidate {
    start: usize,
    end: usize,
    hash: [u8; 32],
    anchor_x: f64,
    anchor_y: f64,
}

enum BlockPlan {
    /// Pre-resolved replacement (all-rect AP-Dash / `re` collapse / Curvature-DP)
    PreResolved {
        start: usize,
        end: usize,
        replacement: Vec<u8>,
        rects_collapsed: usize,
        dash_runs: usize,
        dash_rects: usize,
    },
    /// Background-Layer Commutation (Theorem V-A1): commuted bg layer (inline or hoisted `/VFk Do`) + unwrapped fg
    CommutedBg {
        start: usize,
        end: usize,
        bg_hash: [u8; 32],
        bg_inline: Vec<u8>,
        fg_payload: Vec<u8>,
        rects_collapsed: usize,
        dash_runs: usize,
        dash_rects: usize,
    },
    /// Hoisted Form XObject invocation (`/VFk Do` or `q 1 0 0 1 dx dy cm/VFk Do Q`)
    FormCall {
        start: usize,
        end: usize,
        form_idx: usize,
        replacement: Vec<u8>,
    },
    /// General fill or stroke block containing potential Type 3 compound shapes (and optional rects/raw leftovers)
    General {
        start: usize,
        end: usize,
        paint: PaintKind,
        needs_text_reset: bool,
        ctm_scale: f64,
        dash_prefix: Vec<u8>,
        dash_runs: usize,
        dash_rects: usize,
        extra_rects_collapsed: usize,
        candidates: Vec<CandidateInstance>,
        leftover_rects: Vec<AxisRect>,
        leftover_raw: Vec<Vec<PathOp>>,
    },
}

impl BlockPlan {
    #[inline]
    fn start(&self) -> usize {
        match self {
            BlockPlan::PreResolved { start, .. }
            | BlockPlan::CommutedBg { start, .. }
            | BlockPlan::FormCall { start, .. }
            | BlockPlan::General { start, .. } => *start,
        }
    }

    #[inline]
    fn end(&self) -> usize {
        match self {
            BlockPlan::PreResolved { end, .. }
            | BlockPlan::CommutedBg { end, .. }
            | BlockPlan::FormCall { end, .. }
            | BlockPlan::General { end, .. } => *end,
        }
    }
}

// ============================================================================
// Reusable Zero-Alloc Scratch Buffers & Fast SWAR Content Stream Scanner
// ============================================================================

#[derive(Clone, Copy)]
enum Opnd {
    Num(f64, usize),
    Name(usize, usize, usize), // (name_start_after_slash, name_end, slash_pos)
    Other(usize),
}

impl Opnd {
    #[inline]
    fn start_pos(self) -> usize {
        match self {
            Opnd::Num(_, p) | Opnd::Name(_, _, p) | Opnd::Other(p) => p,
        }
    }

    #[inline]
    fn as_num(self) -> Option<f64> {
        match self {
            Opnd::Num(v, _) => Some(v),
            _ => None,
        }
    }

    #[inline]
    fn as_name(self, input: &[u8]) -> Option<&[u8]> {
        match self {
            Opnd::Name(s, e, _) => Some(&input[s..e]),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BgPhase {
    Prefix,
    InFg,
}

struct QFrame {
    start: usize,
    entry_gstate: GState,
    plan_count_at_entry: usize,
    // Background-Layer Commutation state
    bg_eligible: bool,
    bg_phase: BgPhase,
    prefix_after_cm: usize,
    seen_fill_color_in_prefix: bool,
    bg_color: Option<Color>,
    bg_rects: Vec<AxisRect>,
    fg_start: usize,
    fg_can_unwrap: bool,
    fg_sets_fill_before_paint: bool,
    fg_has_paint_or_text: bool,
    fg_min_y: f64,
    fg_max_y: f64,
    // Pure-Vector Form XObject harvesting state
    vf_eligible: bool,
    vf_has_paint: bool,
    vf_has_non_id_cm: bool,
    vf_has_color_set: bool,
    vf_has_stroke_or_clip: bool,
    vf_paint_count: usize,
    vf_local_ctm: [f64; 6],
    vf_bbox: BBox,
    vf_max_lw: f64,
}

impl QFrame {
    fn new(start: usize, entry_gstate: GState, plan_count_at_entry: usize) -> Self {
        Self {
            start,
            entry_gstate,
            plan_count_at_entry,
            bg_eligible: entry_gstate.bg_commute_safe(),
            bg_phase: BgPhase::Prefix,
            prefix_after_cm: start + 1,
            seen_fill_color_in_prefix: false,
            bg_color: None,
            bg_rects: Vec::new(),
            fg_start: start + 1,
            fg_can_unwrap: true,
            fg_sets_fill_before_paint: false,
            fg_has_paint_or_text: false,
            fg_min_y: f64::INFINITY,
            fg_max_y: f64::NEG_INFINITY,
            vf_eligible: !entry_gstate.non_normal_cs,
            vf_has_paint: false,
            vf_has_non_id_cm: false,
            vf_has_color_set: false,
            vf_has_stroke_or_clip: false,
            vf_paint_count: 0,
            vf_local_ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            vf_bbox: BBox::empty(),
            vf_max_lw: entry_gstate.line_width.unwrap_or(1.0),
        }
    }

    #[inline]
    fn concat_local_ctm(&mut self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        let [m0, m1, m2, m3, m4, m5] = self.vf_local_ctm;
        self.vf_local_ctm = [
            a * m0 + b * m2,
            a * m1 + b * m3,
            c * m0 + d * m2,
            c * m1 + d * m3,
            e * m0 + f * m2 + m4,
            e * m1 + f * m3 + m5,
        ];
    }

    #[inline]
    fn include_local_pt(&mut self, x: f64, y: f64) {
        let [m0, m1, m2, m3, m4, m5] = self.vf_local_ctm;
        let tx = x * m0 + y * m2 + m4;
        let ty = x * m1 + y * m3 + m5;
        self.vf_bbox.include_pt(tx, ty);
    }
}

struct CommutableRowBlock {
    start: usize,
    end: usize,
    plan_count_at_entry: usize,
    wrapped_in_q: bool,
    entry_gstate: GState,
    bg_color: Option<Color>,
    bg_rects: Vec<AxisRect>,
    fg_start: usize,
    fg_end: usize,
    fg_can_unwrap: bool,
    fg_sets_fill_before_paint: bool,
    fg_min_y: f64,
    fg_max_y: f64,
}

struct BarePendingRow {
    start: usize,
    plan_count_at_entry: usize,
    entry_gstate: GState,
    bg_color: Color,
    bg_rects: Vec<AxisRect>,
    fg_start: usize,
    fg_sets_fill: bool,
}

struct ScanScratch {
    gstack: Vec<GState>,
    q_frames: Vec<QFrame>,
    operands: Vec<Opnd>,
    path_ops: Vec<(PathOp, usize)>,
    rects: Vec<AxisRect>,
    rect_spans: Vec<(usize, usize)>,
    disjoint: Vec<bool>,
    order: Vec<usize>,
    used: Vec<bool>,
    indices: Vec<usize>,
    dash_out: Vec<u8>,
    cmd_buf: Vec<u8>,
    re_buf: Vec<u8>,
    hash_buf: Vec<u8>,
    vf_norm_buf: Vec<u8>,
    vf_exact_buf: Vec<u8>,
}

impl ScanScratch {
    fn new() -> Self {
        Self {
            gstack: Vec::with_capacity(16),
            q_frames: Vec::with_capacity(16),
            operands: Vec::with_capacity(16),
            path_ops: Vec::with_capacity(256),
            rects: Vec::with_capacity(64),
            rect_spans: Vec::with_capacity(64),
            disjoint: Vec::with_capacity(64),
            order: Vec::with_capacity(64),
            used: Vec::with_capacity(64),
            indices: Vec::with_capacity(64),
            dash_out: Vec::with_capacity(256),
            cmd_buf: Vec::with_capacity(128),
            re_buf: Vec::with_capacity(128),
            hash_buf: Vec::with_capacity(512),
            vf_norm_buf: Vec::with_capacity(512),
            vf_exact_buf: Vec::with_capacity(512),
        }
    }
}

/// Pure-Rust 64-bit SWAR helper: returns a byte-mask with bit `0x80` set in each byte of `w` equal to `b`.
#[inline(always)]
fn has_byte_u64(w: u64, b: u8) -> u64 {
    let x = w ^ (0x0101_0101_0101_0101u64.wrapping_mul(b as u64));
    x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64
}

/// SWAR-accelerated PDF literal string `(...)` skipper. Expects `input[*i] == b'('`.
#[inline]
fn skip_literal_string_swar(input: &[u8], i: &mut usize) {
    let n = input.len();
    let mut pos = *i + 1;
    let mut depth = 1usize;
    while pos < n && depth > 0 {
        while pos + 8 <= n {
            let w = u64::from_le_bytes(input[pos..pos + 8].try_into().unwrap());
            let hit = has_byte_u64(w, b')') | has_byte_u64(w, b'\\') | has_byte_u64(w, b'(');
            if hit == 0 {
                pos += 8;
                continue;
            }
            pos += (hit.trailing_zeros() >> 3) as usize;
            break;
        }
        if pos >= n {
            break;
        }
        match input[pos] {
            b'\\' => pos = (pos + 2).min(n),
            b'(' => {
                depth += 1;
                pos += 1;
            }
            b')' => {
                depth -= 1;
                pos += 1;
            }
            _ => pos += 1,
        }
    }
    *i = pos;
}

/// Parses the immediately preceding numeric token before `op_pos` (used only when `Tc/Tz/Tr/Ts` is hit!).
#[inline]
fn parse_prev_number_backwards(input: &[u8], op_pos: usize) -> Option<f64> {
    let mut end = op_pos;
    while end > 0 && is_ws(input[end - 1]) {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && !is_delim_or_ws(input[start - 1]) {
        start -= 1;
    }
    if start < end {
        fast_parse_f64(&input[start..end])
    } else {
        None
    }
}

/// Ultra-fast 64-byte cache-line portable SIMD-vectorizable scanner for `BT ... ET` blocks.
/// Accumulates lane triggers across 4x16 = 64 bytes per single horizontal reduction/branch!
fn skip_bt_block_swar(input: &[u8], i: &mut usize, gstate: &mut GState) {
    let n = input.len();
    let mut pos = *i;

    #[inline(always)]
    fn chunk16_or(a: &[u8; 16], b: &[u8; 16], acc: &mut [u8; 16]) {
        for k in 0..16 {
            let x = a[k];
            let y = b[k];
            // `(y | 1) == b's'` matches BOTH `b'r'` (0x72) and `b's'` (0x73) in 1 compare!
            let is_t_state = (y == b'c') | (y == b'z') | ((y | 1) == b's');
            let hit = (x == b'(') | (x == b'%') | ((x == b'E') & (y == b'T')) | ((x == b'T') & is_t_state);
            acc[k] |= hit as u8;
        }
    }

    #[inline(always)]
    fn chunk16_has_trigger(a: &[u8; 16], b: &[u8; 16]) -> bool {
        let mut any = 0u8;
        for k in 0..16 {
            let x = a[k];
            let y = b[k];
            let is_t_state = (y == b'c') | (y == b'z') | ((y | 1) == b's');
            let hit = (x == b'(') | (x == b'%') | ((x == b'E') & (y == b'T')) | ((x == b'T') & is_t_state);
            any |= hit as u8;
        }
        any != 0
    }

    while pos < n {
        // 64-byte cache-line SIMD fast path: single reduction per 64 bytes (~18-22 GB/s on ARM64 NEON!)
        while pos + 65 <= n {
            let mut acc = [0u8; 16];
            chunk16_or(
                input[pos..pos + 16].try_into().unwrap(),
                input[pos + 1..pos + 17].try_into().unwrap(),
                &mut acc,
            );
            chunk16_or(
                input[pos + 16..pos + 32].try_into().unwrap(),
                input[pos + 17..pos + 33].try_into().unwrap(),
                &mut acc,
            );
            chunk16_or(
                input[pos + 32..pos + 48].try_into().unwrap(),
                input[pos + 33..pos + 49].try_into().unwrap(),
                &mut acc,
            );
            chunk16_or(
                input[pos + 48..pos + 64].try_into().unwrap(),
                input[pos + 49..pos + 65].try_into().unwrap(),
                &mut acc,
            );
            let mut any = 0u8;
            for k in 0..16 {
                any |= acc[k];
            }
            if any != 0 {
                break;
            }
            pos += 64;
        }
        while pos + 17 <= n {
            let a0: &[u8; 16] = input[pos..pos + 16].try_into().unwrap();
            let b0: &[u8; 16] = input[pos + 1..pos + 17].try_into().unwrap();
            if chunk16_has_trigger(a0, b0) {
                for k in 0..16 {
                    let x = a0[k];
                    let y = b0[k];
                    if x == b'('
                        || x == b'%'
                        || (x == b'E' && y == b'T')
                        || (x == b'T' && matches!(y, b'c' | b'z' | b'r' | b's'))
                    {
                        pos += k;
                        break;
                    }
                }
                break;
            }
            pos += 16;
        }

        if pos >= n {
            break;
        }

        let b = input[pos];
        if b == b'(' {
            skip_literal_string_swar(input, &mut pos);
            continue;
        }
        if b == b'%' {
            pos += 1;
            while pos < n && input[pos] != b'\n' && input[pos] != b'\r' {
                pos += 1;
            }
            continue;
        }
        if b == b'E' && pos + 1 < n && input[pos + 1] == b'T' {
            let left_ok = pos == 0 || (is_delim_or_ws(input[pos - 1]) && input[pos - 1] != b'/');
            let right_ok = pos + 2 == n || is_delim_or_ws(input[pos + 2]);
            if left_ok && right_ok {
                *i = pos + 2;
                return;
            }
        } else if b == b'T' && pos + 1 < n {
            let b1 = input[pos + 1];
            if matches!(b1, b'c' | b'z' | b'r' | b's') {
                let left_ok =
                    pos == 0 || (is_delim_or_ws(input[pos - 1]) && input[pos - 1] != b'/');
                let right_ok = pos + 2 == n || is_delim_or_ws(input[pos + 2]);
                if left_ok && right_ok {
                    if let Some(v) = parse_prev_number_backwards(input, pos) {
                        match b1 {
                            b'c' => gstate.tc = v,
                            b'z' => gstate.tz = v,
                            b'r' => gstate.tr = v.round() as i32,
                            b's' => gstate.ts = v,
                            _ => {}
                        }
                    }
                    pos += 2;
                    continue;
                }
            }
        }
        pos += 1;
    }

    *i = pos;
}

/// Tight register-resident fast path for scanning consecutive path construction operators
/// (`l`, `m`, `c`, `v`, `y`, `h`, `re`) with zero stack-array zeroing on the 2-float `l`/`m` hot path!
#[inline]
fn consume_fast_path_body(
    input: &[u8],
    i: &mut usize,
    path_ops: &mut Vec<(PathOp, usize)>,
    cur_pt: &mut (f64, f64),
    sub_start_pt: &mut (f64, f64),
) {
    let n = input.len();
    let mut pos = *i;

    #[inline(always)]
    fn skip_ws_fast(input: &[u8], pos: &mut usize, n: usize) {
        if *pos < n && (input[*pos] == b' ' || input[*pos] == b'\n') {
            *pos += 1;
        }
        while *pos < n && is_ws(input[*pos]) {
            *pos += 1;
        }
    }

    while pos < n {
        skip_ws_fast(input, &mut pos, n);
        if pos >= n {
            break;
        }
        let op_start = pos;
        let b0 = input[pos];

        // 0-operand `h` fast path
        if b0 == b'h' && (pos + 1 == n || is_delim_or_ws(input[pos + 1])) {
            path_ops.push((PathOp::H, 2));
            *cur_pt = *sub_start_pt;
            pos += 1;
            continue;
        }

        if !is_number_start(b0) {
            break;
        }

        // Parse first 2 floats directly into registers (handles 85%+ of all ops: `l` and `m`!)
        let Some(x0) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos >= n || !is_number_start(input[pos]) {
            pos = op_start;
            break;
        }
        let Some(y0) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos >= n {
            pos = op_start;
            break;
        }

        let b2 = input[pos];
        if (b2 == b'l' || b2 == b'm') && (pos + 1 == n || is_delim_or_ws(input[pos + 1])) {
            if b2 == b'l' {
                path_ops.push((PathOp::L(x0, y0), pos + 2 - op_start));
                *cur_pt = (x0, y0);
            } else {
                path_ops.push((PathOp::M(x0, y0), pos + 2 - op_start));
                *cur_pt = (x0, y0);
                *sub_start_pt = (x0, y0);
            }
            pos += 1;
            continue;
        }

        // Not `l`/`m` -> parse 2 more floats for `v` / `y` / `re` / `c`
        if !is_number_start(b2) {
            pos = op_start;
            break;
        }
        let Some(x1) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos >= n || !is_number_start(input[pos]) {
            pos = op_start;
            break;
        }
        let Some(y1) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos >= n {
            pos = op_start;
            break;
        }

        let b4 = input[pos];
        if (b4 == b'v' || b4 == b'y') && (pos + 1 == n || is_delim_or_ws(input[pos + 1])) {
            if b4 == b'v' {
                path_ops.push((PathOp::C(cur_pt.0, cur_pt.1, x0, y0, x1, y1), pos + 2 - op_start));
            } else {
                path_ops.push((PathOp::C(x0, y0, x1, y1, x1, y1), pos + 2 - op_start));
            }
            *cur_pt = (x1, y1);
            pos += 1;
            continue;
        }
        if b4 == b'r'
            && pos + 1 < n
            && input[pos + 1] == b'e'
            && (pos + 2 == n || is_delim_or_ws(input[pos + 2]))
        {
            path_ops.push((PathOp::Re(x0, y0, x1, y1), pos + 3 - op_start));
            *cur_pt = (x0, y0);
            *sub_start_pt = (x0, y0);
            pos += 2;
            continue;
        }

        // Parse final 2 floats for cubic `c`
        if !is_number_start(b4) {
            pos = op_start;
            break;
        }
        let Some(x2) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos >= n || !is_number_start(input[pos]) {
            pos = op_start;
            break;
        }
        let Some(y2) = fast_parse_f64_advance(input, &mut pos) else {
            pos = op_start;
            break;
        };
        skip_ws_fast(input, &mut pos, n);
        if pos < n && input[pos] == b'c' && (pos + 1 == n || is_delim_or_ws(input[pos + 1])) {
            path_ops.push((PathOp::C(x0, y0, x1, y1, x2, y2), pos + 2 - op_start));
            *cur_pt = (x2, y2);
            pos += 1;
            continue;
        }

        pos = op_start;
        break;
    }

    *i = pos;
}

struct BtBgInfo {
    valid: bool,
    can_unwrap: bool,
    has_text_paint: bool,
    min_y: f64,
    max_y: f64,
}

/// Inspects a `BT ... ET` block ONLY when active inside a `bg_eligible` commutable row candidate.
/// Extracts exact conservative vertical ink bounds `[min_y, max_y]` and state-leak checks.
fn inspect_bt_block_for_bg(input: &[u8], i: &mut usize, gstate: &mut GState) -> BtBgInfo {
    let n = input.len();
    let mut pos = *i;
    let mut valid = true;
    let mut can_unwrap = true;
    let mut has_text_paint = false;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut cur_fs: Option<f64> = None;
    let mut cur_tlm = [1.0f64, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut cur_tl: f64 = 0.0;
    let mut nums: [f64; 8] = [0.0; 8];
    let mut n_nums: usize = 0;

    while pos < n {
        let b = input[pos];
        if is_ws(b) {
            pos += 1;
            continue;
        }
        if b == b'%' {
            while pos < n && input[pos] != b'\n' && input[pos] != b'\r' {
                pos += 1;
            }
            continue;
        }
        if b == b'(' {
            skip_literal_string_swar(input, &mut pos);
            continue;
        }
        if b == b'<' {
            if pos + 1 < n && input[pos + 1] == b'<' {
                let mut depth = 1usize;
                pos += 2;
                while pos < n && depth > 0 {
                    if input[pos] == b'<' && pos + 1 < n && input[pos + 1] == b'<' {
                        depth += 1;
                        pos += 2;
                    } else if input[pos] == b'>' && pos + 1 < n && input[pos + 1] == b'>' {
                        depth -= 1;
                        pos += 2;
                    } else if input[pos] == b'(' {
                        skip_literal_string_swar(input, &mut pos);
                    } else {
                        pos += 1;
                    }
                }
            } else {
                pos += 1;
                while pos < n && input[pos] != b'>' {
                    pos += 1;
                }
                if pos < n {
                    pos += 1;
                }
            }
            continue;
        }
        if b == b'[' {
            let mut depth = 1usize;
            pos += 1;
            while pos < n && depth > 0 {
                match input[pos] {
                    b'[' => {
                        depth += 1;
                        pos += 1;
                    }
                    b']' => {
                        depth -= 1;
                        pos += 1;
                    }
                    b'(' => skip_literal_string_swar(input, &mut pos),
                    b'<' => {
                        pos += 1;
                        while pos < n && input[pos] != b'>' {
                            pos += 1;
                        }
                        if pos < n {
                            pos += 1;
                        }
                    }
                    _ => pos += 1,
                }
            }
            continue;
        }
        if b == b'/' {
            pos += 1;
            while pos < n && !is_delim_or_ws(input[pos]) {
                pos += 1;
            }
            continue;
        }
        if matches!(b, b']' | b'>' | b')' | b'{' | b'}') {
            pos += 1;
            continue;
        }

        if is_number_start(b) {
            let save = pos;
            if let Some(v) = fast_parse_f64_advance(input, &mut pos) {
                if n_nums < 8 {
                    nums[n_nums] = v;
                    n_nums += 1;
                }
                continue;
            }
            pos = save;
        }

        let start = pos;
        while pos < n && !is_delim_or_ws(input[pos]) {
            pos += 1;
        }
        let tok = &input[start..pos];

        match tok {
            b"ET" => {
                *i = pos;
                return BtBgInfo {
                    valid,
                    can_unwrap,
                    has_text_paint,
                    min_y,
                    max_y,
                };
            }
            b"Tf" => {
                if n_nums >= 1 {
                    let fs = nums[n_nums - 1].abs();
                    if fs.is_finite() && fs > 0.0 && fs < 200.0 {
                        cur_fs = Some(fs);
                    } else {
                        valid = false;
                    }
                } else {
                    valid = false;
                }
            }
            b"Td" if n_nums == 2 => {
                let tx = nums[0];
                let ty = nums[1];
                cur_tlm[4] += tx * cur_tlm[0] + ty * cur_tlm[2];
                cur_tlm[5] += tx * cur_tlm[1] + ty * cur_tlm[3];
            }
            b"TD" if n_nums == 2 => {
                let tx = nums[0];
                let ty = nums[1];
                cur_tlm[4] += tx * cur_tlm[0] + ty * cur_tlm[2];
                cur_tlm[5] += tx * cur_tlm[1] + ty * cur_tlm[3];
                cur_tl = -ty;
                can_unwrap = false;
            }
            b"Tm" if n_nums == 6 => {
                if nums[1].abs() > 1e-4 || nums[2].abs() > 1e-4 {
                    // Rotated/skewed text matrix — conservative bail
                    valid = false;
                }
                cur_tlm = [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]];
            }
            b"T*" => {
                cur_tlm[4] -= cur_tl * cur_tlm[2];
                cur_tlm[5] -= cur_tl * cur_tlm[3];
            }
            b"TL" if n_nums == 1 => {
                cur_tl = nums[0];
                can_unwrap = false;
            }
            b"Tj" | b"TJ" | b"'" | b"\"" => {
                if tok == b"'" || tok == b"\"" {
                    cur_tlm[4] -= cur_tl * cur_tlm[2];
                    cur_tlm[5] -= cur_tl * cur_tlm[3];
                    if tok == b"\"" {
                        can_unwrap = false;
                    }
                }
                if let Some(fs) = cur_fs {
                    let eff_fs = fs * cur_tlm[3].abs();
                    let y = cur_tlm[5];
                    if cur_tlm[3] >= 0.0 {
                        min_y = min_y.min(y - 0.30 * eff_fs);
                        max_y = max_y.max(y + 1.05 * eff_fs);
                    } else {
                        min_y = min_y.min(y - 1.05 * eff_fs);
                        max_y = max_y.max(y + 0.30 * eff_fs);
                    }
                    has_text_paint = true;
                } else {
                    valid = false;
                }
            }
            b"Tc" => {
                if n_nums >= 1 {
                    gstate.tc = nums[n_nums - 1];
                }
                can_unwrap = false;
            }
            b"Tw" => {
                can_unwrap = false;
            }
            b"Tz" => {
                if n_nums >= 1 {
                    gstate.tz = nums[n_nums - 1];
                }
                can_unwrap = false;
            }
            b"Tr" => {
                if n_nums >= 1 {
                    let tr = nums[n_nums - 1].round() as i32;
                    gstate.tr = tr;
                    if tr != 0 {
                        valid = false; // clipping / stroke / invisible text mode
                    }
                } else {
                    valid = false;
                }
                can_unwrap = false;
            }
            b"Ts" => {
                if n_nums >= 1 {
                    gstate.ts = nums[n_nums - 1];
                }
                can_unwrap = false;
            }
            b"rg" | b"RG" | b"g" | b"G" | b"k" | b"K" | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {}
            _ => {
                valid = false;
                can_unwrap = false;
            }
        }
        n_nums = 0;
    }

    *i = pos;
    BtBgInfo {
        valid: false,
        can_unwrap: false,
        has_text_paint: false,
        min_y,
        max_y,
    }
}

#[inline]
fn gap_is_ws_or_comment(slice: &[u8]) -> bool {
    let mut i = 0;
    let n = slice.len();
    while i < n {
        let b = slice[i];
        if is_ws(b) {
            i += 1;
        } else if b == b'%' {
            while i < n && slice[i] != b'\n' && slice[i] != b'\r' {
                i += 1;
            }
        } else {
            return false;
        }
    }
    true
}

fn scan_stream_vectors(
    input: &[u8],
    extgs_map: &HashMap<Vec<u8>, ExtGStateInfo>,
    fresh_page_state: bool,
    lossless: bool,
    shape_table: &mut HashMap<[u8; 32], ShapeRecord>,
    form_table: &mut HashMap<[u8; 32], FormTemplateRecord>,
    scratch: &mut ScanScratch,
) -> (Vec<BlockPlan>, Vec<VfCandidate>) {
    let mut plans = Vec::new();
    let mut vf_cands = Vec::new();
    let n = input.len();
    let mut i = 0usize;

    let mut gstate = if fresh_page_state {
        GState::initial_page_default()
    } else {
        GState::unknown_entry()
    };
    scratch.gstack.clear();
    scratch.q_frames.clear();
    scratch.operands.clear();
    scratch.path_ops.clear();

    // Active path block accumulator
    let mut in_path = false;
    let mut path_start = 0usize;
    let mut path_has_clip = false;
    let mut cur_pt = (0.0f64, 0.0f64);
    let mut sub_start_pt = (0.0f64, 0.0f64);

    // Background-Layer Commutation run accumulator
    let mut pending_bg_run: Vec<CommutableRowBlock> = Vec::new();
    let mut pending_bg_depth: usize = 0;
    let mut bare_pending: Option<BarePendingRow> = None;
    let mut last_fill_color_op_start: Option<usize> = None;

    while i < n {
        let b = input[i];

        // Fast whitespace skip via LUT
        if is_ws(b) {
            i += 1;
            continue;
        }

        // Skip comment
        if b == b'%' {
            while i < n && input[i] != b'\n' && input[i] != b'\r' {
                i += 1;
            }
            continue;
        }

        // Fast single-pass number parsing (avoids scanning every float twice!)
        if is_number_start(b) {
            let start = i;
            if let Some(v) = fast_parse_f64_advance(input, &mut i) {
                scratch.operands.push(Opnd::Num(v, start));
                continue;
            }
            i = start;
        }

        // Literal string (...)
        if b == b'(' {
            let start = i;
            skip_literal_string_swar(input, &mut i);
            scratch.operands.push(Opnd::Other(start));
            continue;
        }

        // Hex string <...> or dict << ... >>
        if b == b'<' {
            let start = i;
            if i + 1 < n && input[i + 1] == b'<' {
                let mut depth = 1usize;
                i += 2;
                while i < n && depth > 0 {
                    if input[i] == b'<' && i + 1 < n && input[i + 1] == b'<' {
                        depth += 1;
                        i += 2;
                    } else if input[i] == b'>' && i + 1 < n && input[i + 1] == b'>' {
                        depth -= 1;
                        i += 2;
                    } else if input[i] == b'(' {
                        skip_literal_string_swar(input, &mut i);
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < n && input[i] != b'>' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            }
            scratch.operands.push(Opnd::Other(start));
            continue;
        }

        // Array [...]
        if b == b'[' {
            let start = i;
            let mut depth = 1usize;
            i += 1;
            while i < n && depth > 0 {
                match input[i] {
                    b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b']' => {
                        depth -= 1;
                        i += 1;
                    }
                    b'(' => skip_literal_string_swar(input, &mut i),
                    b'<' => {
                        i += 1;
                        while i < n && input[i] != b'>' {
                            i += 1;
                        }
                        if i < n {
                            i += 1;
                        }
                    }
                    b'%' => {
                        while i < n && input[i] != b'\n' && input[i] != b'\r' {
                            i += 1;
                        }
                    }
                    _ => i += 1,
                }
            }
            scratch.operands.push(Opnd::Other(start));
            continue;
        }

        // Stray delimiter
        if matches!(b, b']' | b'>' | b')' | b'{' | b'}') {
            i += 1;
            continue;
        }

        // Name /Foo
        if b == b'/' {
            let start = i;
            i += 1;
            while i < n && !is_delim_or_ws(input[i]) {
                i += 1;
            }
            scratch.operands.push(Opnd::Name(start + 1, i, start));
            continue;
        }

        // Operator token
        let start = i;
        while i < n && !is_delim_or_ws(input[i]) {
            i += 1;
        }
        let tok = &input[start..i];

        // Inline image: skip `ID <binary> EI` verbatim!
        if tok == b"ID" {
            in_path = false;
            scratch.path_ops.clear();
            scratch.operands.clear();
            bare_pending = None;
            last_fill_color_op_start = None;
            for f in &mut scratch.q_frames {
                f.bg_eligible = false;
                f.vf_eligible = false;
            }
            flush_bg_commutation_run(
                input,
                &mut pending_bg_run,
                lossless,
                form_table,
                &mut plans,
                scratch,
            );
            if i < n {
                i += 1; // single whitespace after ID
            }
            let mut found = false;
            while i + 2 < n {
                if is_ws(input[i])
                    && input[i + 1] == b'E'
                    && input[i + 2] == b'I'
                    && (i + 3 == n || is_delim_or_ws(input[i + 3]))
                {
                    i += 3;
                    found = true;
                    break;
                }
                i += 1;
            }
            if !found {
                return (plans, vf_cands); // malformed inline image, stop scanning safely
            }
            continue;
        }

        // Fast operator dispatch
        let op_len = scratch.operands.len();
        match tok {
            b"m" if op_len == 2 => {
                if let (Some(x), Some(y)) =
                    (scratch.operands[0].as_num(), scratch.operands[1].as_num())
                {
                    let op_start = scratch.operands[0].start_pos();
                    if !in_path {
                        in_path = true;
                        path_start = op_start;
                        path_has_clip = false;
                        scratch.path_ops.clear();
                        bare_pending = None;
                    }
                    scratch.path_ops.push((PathOp::M(x, y), i - op_start + 1));
                    cur_pt = (x, y);
                    sub_start_pt = (x, y);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x, y);
                        } else {
                            consume_fast_path_body(
                                input,
                                &mut i,
                                &mut scratch.path_ops,
                                &mut cur_pt,
                                &mut sub_start_pt,
                            );
                        }
                    } else {
                        consume_fast_path_body(
                            input,
                            &mut i,
                            &mut scratch.path_ops,
                            &mut cur_pt,
                            &mut sub_start_pt,
                        );
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"l" if in_path && op_len == 2 => {
                if let (Some(x), Some(y)) =
                    (scratch.operands[0].as_num(), scratch.operands[1].as_num())
                {
                    let op_start = scratch.operands[0].start_pos();
                    scratch.path_ops.push((PathOp::L(x, y), i - op_start + 1));
                    cur_pt = (x, y);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x, y);
                        }
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"c" if in_path && op_len == 6 => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                    scratch.operands[4].as_num(),
                    scratch.operands[5].as_num(),
                ) {
                    let op_start = scratch.operands[0].start_pos();
                    scratch
                        .path_ops
                        .push((PathOp::C(x1, y1, x2, y2, x3, y3), i - op_start + 1));
                    cur_pt = (x3, y3);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x1, y1);
                            f.include_local_pt(x2, y2);
                            f.include_local_pt(x3, y3);
                        }
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"v" if in_path && op_len == 4 => {
                if let (Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                ) {
                    let op_start = scratch.operands[0].start_pos();
                    scratch.path_ops.push((
                        PathOp::C(cur_pt.0, cur_pt.1, x2, y2, x3, y3),
                        i - op_start + 1,
                    ));
                    cur_pt = (x3, y3);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x2, y2);
                            f.include_local_pt(x3, y3);
                        }
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"y" if in_path && op_len == 4 => {
                if let (Some(x1), Some(y1), Some(x3), Some(y3)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                ) {
                    let op_start = scratch.operands[0].start_pos();
                    scratch
                        .path_ops
                        .push((PathOp::C(x1, y1, x3, y3, x3, y3), i - op_start + 1));
                    cur_pt = (x3, y3);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x1, y1);
                            f.include_local_pt(x3, y3);
                        }
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"h" if in_path && op_len == 0 => {
                scratch.path_ops.push((PathOp::H, 2));
                cur_pt = sub_start_pt;
            }
            b"re" if op_len == 4 => {
                if let (Some(x), Some(y), Some(w), Some(h)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                ) {
                    let op_start = scratch.operands[0].start_pos();
                    if !in_path {
                        in_path = true;
                        path_start = op_start;
                        path_has_clip = false;
                        scratch.path_ops.clear();
                        bare_pending = None;
                    }
                    scratch
                        .path_ops
                        .push((PathOp::Re(x, y, w, h), i - op_start + 1));
                    cur_pt = (x, y);
                    sub_start_pt = (x, y);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.include_local_pt(x, y);
                            f.include_local_pt(x + w, y);
                            f.include_local_pt(x, y + h);
                            f.include_local_pt(x + w, y + h);
                        } else {
                            consume_fast_path_body(
                                input,
                                &mut i,
                                &mut scratch.path_ops,
                                &mut cur_pt,
                                &mut sub_start_pt,
                            );
                        }
                    } else {
                        consume_fast_path_body(
                            input,
                            &mut i,
                            &mut scratch.path_ops,
                            &mut cur_pt,
                            &mut sub_start_pt,
                        );
                    }
                } else {
                    in_path = false;
                    scratch.path_ops.clear();
                }
            }
            b"W" | b"W*" if in_path => {
                path_has_clip = true;
                if let Some(f) = scratch.q_frames.last_mut() {
                    f.bg_eligible = false;
                    f.vf_has_stroke_or_clip = true;
                }
            }
            b"f" | b"F" | b"f*" | b"S" | b"s" if in_path && op_len == 0 => {
                if !scratch.path_ops.is_empty() {
                    let paint = match tok {
                        b"f*" => PaintKind::FillEvenOdd,
                        b"S" | b"s" => PaintKind::Stroke,
                        _ => PaintKind::FillNonZero,
                    };
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.vf_eligible {
                            f.vf_has_paint = true;
                            f.vf_paint_count += 1;
                            if paint == PaintKind::Stroke {
                                f.vf_has_stroke_or_clip = true;
                                if let Some(lw) = gstate.line_width {
                                    f.vf_max_lw = f.vf_max_lw.max(lw);
                                }
                            }
                        }
                    }
                    if !path_has_clip {
                        // Check if this fill block is the background rect layer of a `bg_eligible` QFrame!
                        let mut handled_in_qframe_bg = false;
                        if paint.is_fill() {
                            if let Some(f) = scratch.q_frames.last_mut() {
                                if f.bg_eligible {
                                    if f.bg_phase == BgPhase::Prefix && gstate.fill_color.is_some()
                                    {
                                        if try_extract_all_rects(
                                            &scratch.path_ops,
                                            &mut scratch.rects,
                                            &mut scratch.rect_spans,
                                        ) && !scratch.rects.is_empty()
                                        {
                                            f.bg_color = gstate.fill_color;
                                            f.bg_rects.extend_from_slice(&scratch.rects);
                                            f.bg_phase = BgPhase::InFg;
                                            f.fg_start = i;
                                            handled_in_qframe_bg = true;
                                        } else {
                                            f.bg_eligible = false;
                                        }
                                    } else {
                                        f.bg_eligible = false;
                                    }
                                }
                            } else if gstate.bg_commute_safe() && gstate.fill_color.is_some() {
                                // Potential bare (non-q-wrapped) row background rectangle!
                                if scratch.path_ops.len() <= 12
                                    && try_extract_all_rects(
                                        &scratch.path_ops,
                                        &mut scratch.rects,
                                        &mut scratch.rect_spans,
                                    )
                                    && (1..=2).contains(&scratch.rects.len())
                                    && scratch.rects.iter().any(|r| r.w >= 10.0 && r.h >= 5.0)
                                {
                                    let row_start =
                                        last_fill_color_op_start.unwrap_or(path_start);
                                    if !pending_bg_run.is_empty()
                                        && (pending_bg_depth != scratch.gstack.len()
                                            || !gap_is_ws_or_comment(
                                                &input[pending_bg_run.last().unwrap().end
                                                    ..row_start],
                                            ))
                                    {
                                        flush_bg_commutation_run(
                                            input,
                                            &mut pending_bg_run,
                                            lossless,
                                            form_table,
                                            &mut plans,
                                            scratch,
                                        );
                                    }
                                    bare_pending = Some(BarePendingRow {
                                        start: row_start,
                                        plan_count_at_entry: plans.len(),
                                        entry_gstate: gstate,
                                        bg_color: gstate.fill_color.unwrap(),
                                        bg_rects: scratch.rects.clone(),
                                        fg_start: i,
                                        fg_sets_fill: false,
                                    });
                                } else {
                                    bare_pending = None;
                                    flush_bg_commutation_run(
                                        input,
                                        &mut pending_bg_run,
                                        lossless,
                                        form_table,
                                        &mut plans,
                                        scratch,
                                    );
                                }
                            }
                        } else {
                            if let Some(f) = scratch.q_frames.last_mut() {
                                f.bg_eligible = false;
                            }
                            bare_pending = None;
                            flush_bg_commutation_run(
                                input,
                                &mut pending_bg_run,
                                lossless,
                                form_table,
                                &mut plans,
                                scratch,
                            );
                        }

                        if tok == b"s" {
                            scratch.path_ops.push((PathOp::H, 1));
                        }
                        if !handled_in_qframe_bg {
                            if let Some(plan) = analyze_path_block(
                                path_start,
                                i,
                                paint,
                                &gstate,
                                lossless,
                                shape_table,
                                scratch,
                            ) {
                                plans.push(plan);
                            }
                        }
                    }
                }
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                last_fill_color_op_start = None;
            }
            b"B" | b"B*" | b"b" | b"b*" => {
                if let Some(f) = scratch.q_frames.last_mut() {
                    f.bg_eligible = false;
                    if f.vf_eligible {
                        f.vf_has_paint = true;
                        f.vf_paint_count += 1;
                        f.vf_has_stroke_or_clip = true;
                        if let Some(lw) = gstate.line_width {
                            f.vf_max_lw = f.vf_max_lw.max(lw);
                        }
                    }
                }
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
            }
            b"n" => {
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                last_fill_color_op_start = None;
                if let Some(f) = scratch.q_frames.last_mut() {
                    f.bg_eligible = false;
                }
            }
            b"BT" => {
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                last_fill_color_op_start = None;
                // Any text disqualifies enclosing `q..Q` frames from being pure-vector Form XObjects!
                for f in &mut scratch.q_frames {
                    f.vf_eligible = false;
                }

                let q_bg_active = scratch.q_frames.last().map_or(false, |f| f.bg_eligible);
                if q_bg_active {
                    let info = inspect_bt_block_for_bg(input, &mut i, &mut gstate);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        if f.bg_phase == BgPhase::Prefix {
                            // Zebra white row (no bg rect)
                            f.bg_phase = BgPhase::InFg;
                            f.fg_start = f.prefix_after_cm;
                            f.fg_sets_fill_before_paint = f.seen_fill_color_in_prefix;
                        }
                        if info.valid && info.has_text_paint && info.min_y.is_finite() {
                            f.fg_has_paint_or_text = true;
                            f.fg_min_y = f.fg_min_y.min(info.min_y);
                            f.fg_max_y = f.fg_max_y.max(info.max_y);
                            if !info.can_unwrap {
                                f.fg_can_unwrap = false;
                            }
                        } else {
                            f.bg_eligible = false;
                        }
                    }
                } else if let Some(bp) = bare_pending.take() {
                    let info = inspect_bt_block_for_bg(input, &mut i, &mut gstate);
                    if info.valid && info.has_text_paint && info.min_y.is_finite() {
                        if pending_bg_run.is_empty() {
                            pending_bg_depth = scratch.gstack.len();
                        }
                        pending_bg_run.push(CommutableRowBlock {
                            start: bp.start,
                            end: i,
                            plan_count_at_entry: bp.plan_count_at_entry,
                            wrapped_in_q: false,
                            entry_gstate: bp.entry_gstate,
                            bg_color: Some(bp.bg_color),
                            bg_rects: bp.bg_rects,
                            fg_start: bp.fg_start,
                            fg_end: i,
                            fg_can_unwrap: info.can_unwrap,
                            fg_sets_fill_before_paint: bp.fg_sets_fill,
                            fg_min_y: info.min_y,
                            fg_max_y: info.max_y,
                        });
                    } else {
                        flush_bg_commutation_run(
                            input,
                            &mut pending_bg_run,
                            lossless,
                            form_table,
                            &mut plans,
                            scratch,
                        );
                    }
                } else {
                    flush_bg_commutation_run(
                        input,
                        &mut pending_bg_run,
                        lossless,
                        form_table,
                        &mut plans,
                        scratch,
                    );
                    // Ultra-fast 64-bit SWAR skipper (3-5 GB/s on text-heavy PDFs!)
                    skip_bt_block_swar(input, &mut i, &mut gstate);
                }
            }
            b"q" => {
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;

                // Flush pending bg run if this `q` is not seamlessly contiguous with it
                if !pending_bg_run.is_empty()
                    && (pending_bg_depth != scratch.gstack.len()
                        || !pending_bg_run.last().unwrap().wrapped_in_q
                        || !gap_is_ws_or_comment(&input[pending_bg_run.last().unwrap().end..start]))
                {
                    flush_bg_commutation_run(
                        input,
                        &mut pending_bg_run,
                        lossless,
                        form_table,
                        &mut plans,
                        scratch,
                    );
                }

                if let Some(parent) = scratch.q_frames.last_mut() {
                    parent.bg_eligible = false;
                }
                if scratch.gstack.len() < 128 {
                    scratch.gstack.push(gstate);
                    scratch
                        .q_frames
                        .push(QFrame::new(start, gstate, plans.len()));
                }
            }
            b"Q" => {
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;

                if let Some(prev) = scratch.gstack.pop() {
                    gstate = prev;
                }
                if let Some(frame) = scratch.q_frames.pop() {
                    if frame.bg_eligible
                        && frame.fg_has_paint_or_text
                        && frame.fg_min_y.is_finite()
                        && frame.entry_gstate.bg_commute_safe()
                    {
                        if pending_bg_run.is_empty() {
                            pending_bg_depth = scratch.gstack.len();
                        }
                        pending_bg_run.push(CommutableRowBlock {
                            start: frame.start,
                            end: i,
                            plan_count_at_entry: frame.plan_count_at_entry,
                            wrapped_in_q: true,
                            entry_gstate: frame.entry_gstate,
                            bg_color: frame.bg_color,
                            bg_rects: frame.bg_rects,
                            fg_start: frame.fg_start,
                            fg_end: start,
                            fg_can_unwrap: frame.fg_can_unwrap,
                            fg_sets_fill_before_paint: frame.fg_sets_fill_before_paint,
                            fg_min_y: frame.fg_min_y,
                            fg_max_y: frame.fg_max_y,
                        });
                    } else {
                        flush_bg_commutation_run(
                            input,
                            &mut pending_bg_run,
                            lossless,
                            form_table,
                            &mut plans,
                            scratch,
                        );
                        // Check if this pure-vector `q ... Q` sub-block is a Form XObject candidate!
                        let raw_len = i - frame.start;
                        if frame.vf_eligible
                            && frame.vf_has_paint
                            && raw_len >= 48
                            && frame.vf_bbox.min_x.is_finite()
                            && (frame.vf_paint_count >= 2
                                || frame.vf_has_color_set
                                || frame.vf_has_stroke_or_clip
                                || raw_len >= 100)
                        {
                            let body = &input[frame.start + 1..start];
                            if let Some(cand) = register_vf_candidate(
                                frame.start,
                                i,
                                body,
                                frame.vf_bbox,
                                frame.vf_max_lw,
                                frame.vf_has_stroke_or_clip,
                                frame.vf_has_non_id_cm,
                                frame.entry_gstate.miter_limit,
                                lossless,
                                form_table,
                                &mut scratch.vf_norm_buf,
                                &mut scratch.vf_exact_buf,
                            ) {
                                vf_cands.push(cand);
                            }
                        }

                        // Propagate child's vector properties into parent QFrame (for nested vector icons)
                        if let Some(parent) = scratch.q_frames.last_mut() {
                            if !frame.vf_eligible {
                                parent.vf_eligible = false;
                            } else if parent.vf_eligible {
                                parent.vf_has_paint |= frame.vf_has_paint;
                                parent.vf_has_non_id_cm |= frame.vf_has_non_id_cm;
                                parent.vf_has_color_set |= frame.vf_has_color_set;
                                parent.vf_has_stroke_or_clip |= frame.vf_has_stroke_or_clip;
                                parent.vf_paint_count += frame.vf_paint_count;
                                parent.vf_max_lw = parent.vf_max_lw.max(frame.vf_max_lw);
                                if frame.vf_bbox.min_x.is_finite() {
                                    parent.include_local_pt(frame.vf_bbox.min_x, frame.vf_bbox.min_y);
                                    parent.include_local_pt(frame.vf_bbox.max_x, frame.vf_bbox.min_y);
                                    parent.include_local_pt(frame.vf_bbox.min_x, frame.vf_bbox.max_y);
                                    parent.include_local_pt(frame.vf_bbox.max_x, frame.vf_bbox.max_y);
                                }
                            }
                        }
                    }
                }
            }
            b"cm" if op_len == 6 => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                if let (Some(a), Some(b_m), Some(c), Some(d), Some(e), Some(f_m)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                    scratch.operands[4].as_num(),
                    scratch.operands[5].as_num(),
                ) {
                    gstate.concat_ctm(a, b_m, c, d);
                    let is_id = (a - 1.0).abs() <= 1e-5
                        && b_m.abs() <= 1e-5
                        && c.abs() <= 1e-5
                        && (d - 1.0).abs() <= 1e-5
                        && e.abs() <= 1e-5
                        && f_m.abs() <= 1e-5;
                    if let Some(frame) = scratch.q_frames.last_mut() {
                        if !is_id {
                            frame.bg_eligible = false;
                            frame.vf_has_non_id_cm = true;
                            frame.concat_local_ctm(a, b_m, c, d, e, f_m);
                        } else if frame.bg_eligible
                            && frame.bg_phase == BgPhase::Prefix
                            && !frame.seen_fill_color_in_prefix
                        {
                            frame.prefix_after_cm = i;
                        }
                    }
                } else {
                    gstate.ctm_known = false;
                    for frame in &mut scratch.q_frames {
                        frame.bg_eligible = false;
                        frame.vf_eligible = false;
                    }
                }
            }
            b"rg" if op_len == 3 => {
                in_path = false;
                scratch.path_ops.clear();
                let op_start = scratch.operands[0].start_pos();
                if let (Some(r), Some(g), Some(b_c)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                ) {
                    gstate.fill_color = Some(Color::Rgb(r, g, b_c));
                    gstate.non_normal_cs = false;
                    last_fill_color_op_start = Some(op_start);
                    if let Some(ref mut bp) = bare_pending {
                        bp.fg_sets_fill = true;
                    }
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                        if f.bg_eligible {
                            if f.bg_phase == BgPhase::Prefix {
                                f.seen_fill_color_in_prefix = true;
                            } else if !f.fg_has_paint_or_text {
                                f.fg_sets_fill_before_paint = true;
                            }
                        }
                    }
                }
            }
            b"RG" if op_len == 3 => {
                in_path = false;
                scratch.path_ops.clear();
                if let (Some(r), Some(g), Some(b_c)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                ) {
                    gstate.stroke_color = Some(Color::Rgb(r, g, b_c));
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                    }
                }
            }
            b"g" if op_len == 1 => {
                in_path = false;
                scratch.path_ops.clear();
                let op_start = scratch.operands[0].start_pos();
                if let Some(v) = scratch.operands[0].as_num() {
                    gstate.fill_color = Some(Color::Gray(v));
                    gstate.non_normal_cs = false;
                    last_fill_color_op_start = Some(op_start);
                    if let Some(ref mut bp) = bare_pending {
                        bp.fg_sets_fill = true;
                    }
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                        if f.bg_eligible {
                            if f.bg_phase == BgPhase::Prefix {
                                f.seen_fill_color_in_prefix = true;
                            } else if !f.fg_has_paint_or_text {
                                f.fg_sets_fill_before_paint = true;
                            }
                        }
                    }
                }
            }
            b"G" if op_len == 1 => {
                in_path = false;
                scratch.path_ops.clear();
                if let Some(v) = scratch.operands[0].as_num() {
                    gstate.stroke_color = Some(Color::Gray(v));
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                    }
                }
            }
            b"k" if op_len == 4 => {
                in_path = false;
                scratch.path_ops.clear();
                let op_start = scratch.operands[0].start_pos();
                if let (Some(c), Some(m), Some(y), Some(k)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                ) {
                    gstate.fill_color = Some(Color::Cmyk(c, m, y, k));
                    gstate.non_normal_cs = false;
                    last_fill_color_op_start = Some(op_start);
                    if let Some(ref mut bp) = bare_pending {
                        bp.fg_sets_fill = true;
                    }
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                        if f.bg_eligible {
                            if f.bg_phase == BgPhase::Prefix {
                                f.seen_fill_color_in_prefix = true;
                            } else if !f.fg_has_paint_or_text {
                                f.fg_sets_fill_before_paint = true;
                            }
                        }
                    }
                }
            }
            b"K" if op_len == 4 => {
                in_path = false;
                scratch.path_ops.clear();
                if let (Some(c), Some(m), Some(y), Some(k)) = (
                    scratch.operands[0].as_num(),
                    scratch.operands[1].as_num(),
                    scratch.operands[2].as_num(),
                    scratch.operands[3].as_num(),
                ) {
                    gstate.stroke_color = Some(Color::Cmyk(c, m, y, k));
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.vf_has_color_set = true;
                    }
                }
            }
            b"w" if op_len == 1 => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                if let Some(v) = scratch.operands[0].as_num() {
                    let lw = v.abs();
                    gstate.line_width = Some(lw);
                    if let Some(f) = scratch.q_frames.last_mut() {
                        f.bg_eligible = false;
                        f.vf_max_lw = f.vf_max_lw.max(lw);
                    }
                }
            }
            b"M" if op_len == 1 => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                if let Some(v) = scratch.operands[0].as_num() {
                    gstate.miter_limit = v.abs().max(1.0);
                }
                if let Some(f) = scratch.q_frames.last_mut() {
                    f.bg_eligible = false;
                }
            }
            b"J" | b"j" | b"d" | b"i" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                if let Some(f) = scratch.q_frames.last_mut() {
                    f.bg_eligible = false;
                }
            }
            b"cs" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                gstate.fill_color = None;
                match scratch.operands.last().and_then(|o| o.as_name(input)) {
                    Some(name)
                        if name == b"DeviceRGB"
                            || name == b"DeviceGray"
                            || name == b"DeviceCMYK" =>
                    {
                        gstate.non_normal_cs = false;
                    }
                    _ => {
                        gstate.non_normal_cs = true;
                        for f in &mut scratch.q_frames {
                            f.bg_eligible = false;
                            f.vf_eligible = false;
                        }
                    }
                }
            }
            b"CS" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                gstate.stroke_color = None;
                match scratch.operands.last().and_then(|o| o.as_name(input)) {
                    Some(name)
                        if name == b"DeviceRGB"
                            || name == b"DeviceGray"
                            || name == b"DeviceCMYK" => {}
                    _ => {
                        for f in &mut scratch.q_frames {
                            f.vf_eligible = false;
                        }
                    }
                }
            }
            b"sc" | b"scn" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
                if !gstate.non_normal_cs && scratch.operands.iter().all(|o| o.as_num().is_some()) {
                    match op_len {
                        1 => {
                            gstate.fill_color =
                                Some(Color::Gray(scratch.operands[0].as_num().unwrap()))
                        }
                        3 => {
                            gstate.fill_color = Some(Color::Rgb(
                                scratch.operands[0].as_num().unwrap(),
                                scratch.operands[1].as_num().unwrap(),
                                scratch.operands[2].as_num().unwrap(),
                            ))
                        }
                        4 => {
                            gstate.fill_color = Some(Color::Cmyk(
                                scratch.operands[0].as_num().unwrap(),
                                scratch.operands[1].as_num().unwrap(),
                                scratch.operands[2].as_num().unwrap(),
                                scratch.operands[3].as_num().unwrap(),
                            ))
                        }
                        _ => {
                            gstate.fill_color = None;
                            gstate.non_normal_cs = true;
                        }
                    }
                } else {
                    gstate.fill_color = None;
                    gstate.non_normal_cs = true;
                }
            }
            b"SC" | b"SCN" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                gstate.stroke_color = None;
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
            }
            b"gs" => {
                in_path = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
                if let Some(name) = scratch.operands.last().and_then(|o| o.as_name(input)) {
                    if let Some(info) = extgs_map.get(name) {
                        if let Some(v) = info.ca {
                            gstate.ca = Some(v);
                        }
                        if let Some(v) = info.cap_ca {
                            gstate.cap_ca = Some(v);
                        }
                        if let Some(v) = info.op_fill {
                            gstate.op_fill = Some(v);
                        }
                        if let Some(v) = info.op_stroke {
                            gstate.op_stroke = Some(v);
                        }
                        if !info.bm_normal {
                            gstate.bm_normal = false;
                        }
                        if info.has_smask {
                            gstate.has_smask = true;
                        }
                    } else {
                        gstate.ca = None;
                        gstate.cap_ca = None;
                        gstate.bm_normal = false;
                        gstate.has_smask = true;
                    }
                } else {
                    gstate.ca = None;
                    gstate.cap_ca = None;
                    gstate.bm_normal = false;
                    gstate.has_smask = true;
                }
            }
            b"Tc" => {
                in_path = false;
                scratch.path_ops.clear();
                if let Some(v) = scratch.operands.last().and_then(|o| o.as_num()) {
                    gstate.tc = v;
                }
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
            }
            b"Tz" => {
                in_path = false;
                scratch.path_ops.clear();
                if let Some(v) = scratch.operands.last().and_then(|o| o.as_num()) {
                    gstate.tz = v;
                }
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
            }
            b"Tr" => {
                in_path = false;
                scratch.path_ops.clear();
                if let Some(v) = scratch.operands.last().and_then(|o| o.as_num()) {
                    gstate.tr = v.round() as i32;
                }
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
            }
            b"Ts" => {
                in_path = false;
                scratch.path_ops.clear();
                if let Some(v) = scratch.operands.last().and_then(|o| o.as_num()) {
                    gstate.ts = v;
                }
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
            }
            b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {
                // Marked content: don't break bg_eligible inside `q..Q`, but disqualify pure-vector Form XObject
                for f in &mut scratch.q_frames {
                    f.vf_eligible = false;
                }
            }
            _ => {
                in_path = false;
                path_has_clip = false;
                scratch.path_ops.clear();
                bare_pending = None;
                last_fill_color_op_start = None;
                for f in &mut scratch.q_frames {
                    f.bg_eligible = false;
                    f.vf_eligible = false;
                }
                flush_bg_commutation_run(
                    input,
                    &mut pending_bg_run,
                    lossless,
                    form_table,
                    &mut plans,
                    scratch,
                );
            }
        }

        scratch.operands.clear();
    }

    // Flush any trailing commutable background run at EOF
    flush_bg_commutation_run(
        input,
        &mut pending_bg_run,
        lossless,
        form_table,
        &mut plans,
        scratch,
    );

    (plans, vf_cands)
}

// ============================================================================
// Theory V-A1: Background-Layer Commutation + AP-Dash + BT/ET Unwrapping
// ============================================================================

fn flush_bg_commutation_run(
    input: &[u8],
    run: &mut Vec<CommutableRowBlock>,
    lossless: bool,
    form_table: &mut HashMap<[u8; 32], FormTemplateRecord>,
    plans: &mut Vec<BlockPlan>,
    scratch: &mut ScanScratch,
) {
    if run.len() < 3 {
        run.clear();
        return;
    }

    let total_bg_rects: usize = run.iter().map(|b| b.bg_rects.len()).sum();
    if total_bg_rects < 3 {
        run.clear();
        return;
    }

    // 1. Collect all background rects across the run and prove PAIRWISE DISJOINTNESS (O(N log N))
    let mut all_rects: Vec<AxisRect> = Vec::with_capacity(total_bg_rects);
    for b in run.iter() {
        all_rects.extend_from_slice(&b.bg_rects);
    }
    find_disjoint_rects_buf(&all_rects, &mut scratch.disjoint, &mut scratch.order);
    if !scratch.disjoint.iter().all(|&d| d) {
        run.clear();
        return;
    }

    // 2. Prove FOREGROUND-vs-LATER-BACKGROUND DISJOINTNESS (Theorem V-A1):
    //    For every block i and every later block j > i, fg_y_span(i) must be disjoint from every rect in block j!
    let m = run.len();
    let mut suffix_min_y = vec![f64::INFINITY; m + 1];
    let mut suffix_max_y = vec![f64::NEG_INFINITY; m + 1];
    for idx in (0..m).rev() {
        let mut lo = suffix_min_y[idx + 1];
        let mut hi = suffix_max_y[idx + 1];
        for r in &run[idx].bg_rects {
            lo = lo.min(r.y);
            hi = hi.max(r.y + r.h);
        }
        suffix_min_y[idx] = lo;
        suffix_max_y[idx] = hi;
    }

    for i in 0..(m - 1) {
        if !suffix_min_y[i + 1].is_finite() {
            continue; // no later background rects
        }
        let fg_lo = run[i].fg_min_y;
        let fg_hi = run[i].fg_max_y;
        // O(1) fast proof when rows are vertically ordered (e.g. top-down or bottom-up tables!)
        if fg_lo >= suffix_max_y[i + 1] - 0.01 || fg_hi <= suffix_min_y[i + 1] + 0.01 {
            continue;
        }
        // Fallback exact pairwise check for non-monotonic layouts (capped to stay O(m) fast)
        if m > 256 {
            run.clear();
            return;
        }
        let mut overlap = false;
        'outer: for j in (i + 1)..m {
            for r in &run[j].bg_rects {
                let r_lo = r.y;
                let r_hi = r.y + r.h;
                if fg_lo < r_hi - 0.01 && fg_hi > r_lo + 0.01 {
                    overlap = true;
                    break 'outer;
                }
            }
        }
        if overlap {
            run.clear();
            return;
        }
    }

    // 3. Group background rects by color (preserving first-appearance order; handles zebra stripes too!)
    let mut color_groups: Vec<(Color, Vec<AxisRect>)> = Vec::new();
    for b in run.iter() {
        let Some(col) = b.bg_color else {
            continue;
        };
        if b.bg_rects.is_empty() {
            continue;
        }
        let key = col.quant_key();
        if let Some((_, list)) = color_groups.iter_mut().find(|(c, _)| c.quant_key() == key) {
            list.extend_from_slice(&b.bg_rects);
        } else {
            color_groups.push((col, b.bg_rects.clone()));
        }
    }
    if color_groups.is_empty() {
        run.clear();
        return;
    }

    // 4. Synthesize compact self-contained background layer (AP-Dash per color group + leftover `re f`)
    let entry_gs = run[0].entry_gstate;
    let prec = if lossless { 3 } else { 2 };
    let mut bg_inline = Vec::with_capacity(256);
    let mut bg_form_stream = Vec::with_capacity(256);
    let mut bg_bbox = BBox::empty();
    let mut total_dash_runs = 0usize;
    let mut total_dash_rects = 0usize;
    let mut total_rects_collapsed = 0usize;

    for r in &all_rects {
        bg_bbox.include_pt(r.x, r.y);
        bg_bbox.include_pt(r.x + r.w, r.y + r.h);
    }

    let mut form_only_single_dash = color_groups.len() == 1;
    for (col, rects) in &color_groups {
        let mut synth_gs = entry_gs;
        synth_gs.fill_color = Some(*col);
        synth_gs.stroke_color = None; // Force explicit stroke color inside AP-Dash so Form XObject is self-contained!

        scratch.dash_out.clear();
        let mut d_runs = 0usize;
        let mut d_rects = 0usize;
        let leftover = if synth_gs.ap_dash_safe() && rects.len() >= 3 {
            synthesize_ap_dashes_buf(
                rects,
                &synth_gs,
                lossless,
                &mut scratch.dash_out,
                &mut d_runs,
                &mut d_rects,
                &mut scratch.used,
                &mut scratch.indices,
                &mut scratch.re_buf,
                &mut scratch.cmd_buf,
            )
        } else {
            rects.clone()
        };

        total_dash_runs += d_runs;
        total_dash_rects += d_rects;
        total_rects_collapsed += leftover.iter().filter(|r| r.was_mlll).count();

        if !leftover.is_empty() || d_runs != 1 {
            form_only_single_dash = false;
        }

        if !scratch.dash_out.is_empty() {
            if !bg_inline.is_empty() {
                bg_inline.push(b' ');
            }
            bg_inline.extend_from_slice(&scratch.dash_out);

            if !bg_form_stream.is_empty() {
                bg_form_stream.push(b' ');
            }
            bg_form_stream.extend_from_slice(&scratch.dash_out);
        }

        if !leftover.is_empty() {
            if !bg_inline.is_empty() {
                bg_inline.push(b' ');
            }
            if !bg_form_stream.is_empty() {
                bg_form_stream.push(b' ');
            }
            let mut fill_chunk = Vec::with_capacity(leftover.len() * 22 + 24);
            col.emit_fill_op(&mut fill_chunk);
            for r in &leftover {
                fill_chunk.push(b' ');
                emit_rect_re(&mut fill_chunk, r.x, r.y, r.w, r.h, prec);
            }
            fill_chunk.extend_from_slice(b" f");

            // Inline needs `q ... Q` around bare fill rects if we aren't already inside a `q..Q` that resets color
            bg_inline.extend_from_slice(b"q ");
            bg_inline.extend_from_slice(&fill_chunk);
            bg_inline.extend_from_slice(b" Q");

            // Inside Form XObject, graphics state is already saved/restored by `Do`!
            bg_form_stream.extend_from_slice(&fill_chunk);
        }
    }

    // If Form XObject consists of exactly ONE `q <ap-dash> Q`, strip the redundant outer `q ` and ` Q`!
    if form_only_single_dash
        && bg_form_stream.starts_with(b"q ")
        && bg_form_stream.ends_with(b" Q")
    {
        let inner = bg_form_stream[2..bg_form_stream.len() - 2].to_vec();
        bg_form_stream = inner;
    }

    // 5. Build unwrapped foreground payload (`q <fg_0> <fg_1> ... <fg_{m-1}> Q` for wrapped runs),
    //    rewriting initial `x y Td` -> `1 0 0 1 x y Tm` on blocks 1..m so `text_coalesce` fuses ALL `BT..ET`!
    let all_wrapped = run.iter().all(|b| b.wrapped_in_q);
    let can_unwrap_all = run.iter().all(|b| b.fg_can_unwrap);

    let mut fg_payload = Vec::with_capacity(
        run.iter()
            .map(|b| b.fg_end.saturating_sub(b.fg_start) + 12)
            .sum(),
    );
    if all_wrapped && can_unwrap_all {
        fg_payload.extend_from_slice(b"q ");
    }

    for (idx, b) in run.iter().enumerate() {
        let fg_slice = trim_ascii_ws(&input[b.fg_start..b.fg_end]);
        if idx > 0 && !fg_payload.is_empty() && !fg_payload.ends_with(b" ") {
            fg_payload.push(b' ');
        }
        if all_wrapped && !can_unwrap_all {
            fg_payload.extend_from_slice(b"q ");
            fg_payload.extend_from_slice(fg_slice);
            fg_payload.extend_from_slice(b" Q");
        } else {
            // If this row didn't explicitly set its own fill color before text (e.g. inherited entry color),
            // emit entry fill color so previous rows never leak into it!
            if !b.fg_sets_fill_before_paint {
                if let Some(fc) = b.entry_gstate.fill_color {
                    fc.emit_fill_op(&mut fg_payload);
                    fg_payload.push(b' ');
                }
            }
            // Rewrite initial `x y Td` -> `1 0 0 1 x y Tm` on blocks >= 1 (and also block 0 in lossless mode
            // so `text_coalesce` preserves exact 6-decimal row-0 coords and emits clean `0 -15 TD`!)
            rewrite_fg_td_to_tm(fg_slice, idx == 0 && !lossless, &mut fg_payload);
        }
    }

    if all_wrapped && can_unwrap_all {
        fg_payload.extend_from_slice(b" Q");
    }

    let run_start = run[0].start;
    let run_end = run[m - 1].end;
    let orig_len = run_end - run_start;
    let inline_total_len = bg_inline.len() + 1 + fg_payload.len();

    // Only commit if we save bytes (either inline or via AP-Dash / unwrapping)
    if inline_total_len >= orig_len && total_dash_runs == 0 && !can_unwrap_all {
        run.clear();
        return;
    }

    // 6. Register background layer into `form_table` for Cross-Page Form XObject Template Induction!
    let mut padded_bbox = bg_bbox;
    padded_bbox.min_x -= 2.0;
    padded_bbox.min_y -= 2.0;
    padded_bbox.max_x += 2.0;
    padded_bbox.max_y += 2.0;

    let mut hash_in = Vec::with_capacity(bg_form_stream.len() + 20);
    hash_in.extend_from_slice(b"BG_FORM:");
    hash_in.extend_from_slice(&bg_form_stream);
    let bg_hash = *blake3::hash(&hash_in).as_bytes();

    form_table
        .entry(bg_hash)
        .and_modify(|rec| {
            rec.freq += 1;
            rec.total_raw_bytes += bg_inline.len();
        })
        .or_insert_with(|| FormTemplateRecord {
            kind: FormTemplateKind::CommutedBg,
            shifted_bytes: bg_form_stream.clone(),
            exact_bytes: bg_form_stream,
            shifted_bbox: padded_bbox,
            exact_bbox: padded_bbox,
            first_anchor: (0.0, 0.0),
            all_same_anchor: true,
            freq: 1,
            total_raw_bytes: bg_inline.len(),
        });

    // Truncate any inner plans inside this commuted run so there are ZERO overlapping spans!
    plans.truncate(run[0].plan_count_at_entry);
    plans.push(BlockPlan::CommutedBg {
        start: run_start,
        end: run_end,
        bg_hash,
        bg_inline,
        fg_payload,
        rects_collapsed: total_rects_collapsed,
        dash_runs: total_dash_runs,
        dash_rects: total_dash_rects,
    });

    run.clear();
}

#[inline]
fn trim_ascii_ws(mut s: &[u8]) -> &[u8] {
    while !s.is_empty() && is_ws(s[0]) {
        s = &s[1..];
    }
    while !s.is_empty() && is_ws(s[s.len() - 1]) {
        s = &s[..s.len() - 1];
    }
    s
}

/// Rewrites the FIRST `x y Td` inside each `BT ... ET` block (skipping the very first `BT` when
/// `keep_first_bt_td == true`) into exact `1 0 0 1 x y Tm` preserving exact original ASCII bytes.
/// Because `BT` resets `Tm = Tlm = I`, `x y Td` as the first positioning op is 100% identical to
/// `1 0 0 1 x y Tm`, and enables downstream `text_coalesce` to fuse all consecutive `BT..ET` blocks!
fn rewrite_fg_td_to_tm(fg: &[u8], keep_first_bt_td: bool, out: &mut Vec<u8>) {
    let n = fg.len();
    let mut i = 0usize;
    let mut copy_from = 0usize;
    let mut bt_count = 0usize;
    let mut in_bt = false;
    let mut waiting_first_pos = false;

    // Last 2 token spans inside active BT while waiting for initial `Td`
    let mut tok0 = (0usize, 0usize);
    let mut tok1 = (0usize, 0usize);
    let mut tok_cnt = 0usize;

    while i < n {
        let b = fg[i];
        if is_ws(b) {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < n && fg[i] != b'\n' && fg[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            skip_literal_string_swar(fg, &mut i);
            tok_cnt = 0;
            continue;
        }
        if b == b'<' {
            if i + 1 < n && fg[i + 1] == b'<' {
                let mut d = 1usize;
                i += 2;
                while i < n && d > 0 {
                    if fg[i] == b'<' && i + 1 < n && fg[i + 1] == b'<' {
                        d += 1;
                        i += 2;
                    } else if fg[i] == b'>' && i + 1 < n && fg[i + 1] == b'>' {
                        d -= 1;
                        i += 2;
                    } else if fg[i] == b'(' {
                        skip_literal_string_swar(fg, &mut i);
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < n && fg[i] != b'>' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
            }
            tok_cnt = 0;
            continue;
        }
        if b == b'[' {
            let mut d = 1usize;
            i += 1;
            while i < n && d > 0 {
                match fg[i] {
                    b'[' => {
                        d += 1;
                        i += 1;
                    }
                    b']' => {
                        d -= 1;
                        i += 1;
                    }
                    b'(' => skip_literal_string_swar(fg, &mut i),
                    _ => i += 1,
                }
            }
            tok_cnt = 0;
            continue;
        }
        if b == b'/' {
            i += 1;
            while i < n && !is_delim_or_ws(fg[i]) {
                i += 1;
            }
            tok_cnt = 0;
            continue;
        }
        if matches!(b, b']' | b'>' | b')' | b'{' | b'}') {
            i += 1;
            tok_cnt = 0;
            continue;
        }

        let start = i;
        while i < n && !is_delim_or_ws(fg[i]) {
            i += 1;
        }
        let tok = &fg[start..i];

        if tok == b"BT" {
            in_bt = true;
            waiting_first_pos = !(keep_first_bt_td && bt_count == 0);
            bt_count += 1;
            tok_cnt = 0;
            continue;
        }
        if tok == b"ET" {
            in_bt = false;
            waiting_first_pos = false;
            tok_cnt = 0;
            continue;
        }

        if in_bt && waiting_first_pos {
            if tok == b"Td" && tok_cnt >= 2 {
                let x_bytes = &fg[tok0.0..tok0.1];
                let y_bytes = &fg[tok1.0..tok1.1];
                if fast_parse_f64(x_bytes).is_some() && fast_parse_f64(y_bytes).is_some() {
                    out.extend_from_slice(&fg[copy_from..tok0.0]);
                    out.extend_from_slice(b"1 0 0 1 ");
                    out.extend_from_slice(x_bytes);
                    out.push(b' ');
                    out.extend_from_slice(y_bytes);
                    out.extend_from_slice(b" Tm");
                    copy_from = i;
                }
                waiting_first_pos = false;
                tok_cnt = 0;
                continue;
            }
            if matches!(tok, b"Tm" | b"TD" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"") {
                waiting_first_pos = false;
                tok_cnt = 0;
                continue;
            }
            if is_number_start(tok[0]) && fast_parse_f64(tok).is_some() {
                tok0 = tok1;
                tok1 = (start, i);
                tok_cnt += 1;
            } else {
                tok_cnt = 0;
            }
        }
    }

    out.extend_from_slice(&fg[copy_from..]);
}

// ============================================================================
// Pure-Vector `q ... Q` Form XObject Candidate Normalization & Registration
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn register_vf_candidate(
    start: usize,
    end: usize,
    body: &[u8],
    bbox: BBox,
    max_lw: f64,
    has_stroke_or_clip: bool,
    has_non_id_cm: bool,
    miter_limit: f64,
    lossless: bool,
    form_table: &mut HashMap<[u8; 32], FormTemplateRecord>,
    norm_buf: &mut Vec<u8>,
    exact_buf: &mut Vec<u8>,
) -> Option<VfCandidate> {
    if !bbox.min_x.is_finite() || !bbox.max_x.is_finite() {
        return None;
    }

    let dec = if lossless { 3 } else { 2 };
    let (ax, ay) = if has_non_id_cm {
        (0.0, 0.0)
    } else {
        (round_dec(bbox.min_x, dec), round_dec(bbox.min_y, dec))
    };

    norm_buf.clear();
    if !normalize_vector_q_body(body, ax, ay, has_non_id_cm, dec, norm_buf) {
        return None;
    }
    if norm_buf.len() < 32 {
        return None;
    }

    let pad = if has_stroke_or_clip {
        (max_lw * miter_limit.clamp(1.0, 10.0) * 0.5 + 4.0).max(4.0)
    } else {
        2.0
    };
    let exact_bbox = BBox {
        min_x: bbox.min_x - pad,
        min_y: bbox.min_y - pad,
        max_x: bbox.max_x + pad,
        max_y: bbox.max_y + pad,
    };
    let shifted_bbox = BBox {
        min_x: bbox.min_x - ax - pad,
        min_y: bbox.min_y - ay - pad,
        max_x: bbox.max_x - ax + pad,
        max_y: bbox.max_y - ay + pad,
    };

    let mut hash_in = Vec::with_capacity(norm_buf.len() + 10);
    hash_in.extend_from_slice(if has_non_id_cm { b"VFE:" } else { b"VFT:" });
    hash_in.extend_from_slice(norm_buf);
    let hash = *blake3::hash(&hash_in).as_bytes();
    let raw_len = end - start;

    let entry = form_table.entry(hash);
    match entry {
        std::collections::hash_map::Entry::Occupied(mut o) => {
            let rec = o.get_mut();
            rec.freq += 1;
            rec.total_raw_bytes += raw_len;
            if (ax - rec.first_anchor.0).abs() > 1e-3 || (ay - rec.first_anchor.1).abs() > 1e-3 {
                rec.all_same_anchor = false;
            }
            rec.shifted_bbox = rec.shifted_bbox.union(shifted_bbox);
            rec.exact_bbox = rec.exact_bbox.union(exact_bbox);
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            let exact_bytes = if ax.abs() <= 1e-6 && ay.abs() <= 1e-6 {
                norm_buf.clone()
            } else {
                exact_buf.clear();
                if normalize_vector_q_body(body, 0.0, 0.0, has_non_id_cm, dec, exact_buf) {
                    exact_buf.clone()
                } else {
                    norm_buf.clone()
                }
            };
            v.insert(FormTemplateRecord {
                kind: FormTemplateKind::VectorSubBlock,
                shifted_bytes: norm_buf.clone(),
                exact_bytes,
                shifted_bbox,
                exact_bbox,
                first_anchor: (ax, ay),
                all_same_anchor: true,
                freq: 1,
                total_raw_bytes: raw_len,
            });
        }
    }

    Some(VfCandidate {
        start,
        end,
        hash,
        anchor_x: ax,
        anchor_y: ay,
    })
}

/// Normalizes a pure-vector `q ... Q` body, optionally shifting path coordinates by `(-sx, -sy)`.
/// Returns `false` if any unsupported/non-pure-vector operator or operand is encountered.
fn normalize_vector_q_body(
    body: &[u8],
    sx: f64,
    sy: f64,
    has_non_id_cm: bool,
    dec: u32,
    out: &mut Vec<u8>,
) -> bool {
    let n = body.len();
    let mut i = 0usize;
    let mut nums: [f64; 8] = [0.0; 8];
    let mut n_nums = 0usize;
    let mut arr_slice: Option<&[u8]> = None;

    let push_sep = |out: &mut Vec<u8>| {
        if !out.is_empty() && !matches!(out.last(), Some(b' ' | b']')) {
            out.push(b' ');
        }
    };

    while i < n {
        let b = body[i];
        if is_ws(b) {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < n && body[i] != b'\n' && body[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'[' {
            let start = i;
            let mut d = 1usize;
            i += 1;
            while i < n && d > 0 {
                if body[i] == b'[' {
                    d += 1;
                } else if body[i] == b']' {
                    d -= 1;
                }
                i += 1;
            }
            arr_slice = Some(&body[start..i]);
            continue;
        }
        if is_number_start(b) {
            let save = i;
            if let Some(v) = fast_parse_f64_advance(body, &mut i) {
                if n_nums < 8 {
                    nums[n_nums] = v;
                    n_nums += 1;
                } else {
                    return false;
                }
                continue;
            }
            i = save;
        }

        let start = i;
        while i < n && !is_delim_or_ws(body[i]) {
            i += 1;
        }
        if start == i {
            return false;
        }
        let tok = &body[start..i];

        match tok {
            b"m" | b"l" if n_nums == 2 => {
                push_sep(out);
                push_num(out, nums[0] - sx, dec);
                out.push(b' ');
                push_num(out, nums[1] - sy, dec);
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"c" if n_nums == 6 => {
                push_sep(out);
                for k in 0..3 {
                    if k > 0 {
                        out.push(b' ');
                    }
                    push_num(out, nums[2 * k] - sx, dec);
                    out.push(b' ');
                    push_num(out, nums[2 * k + 1] - sy, dec);
                }
                out.extend_from_slice(b" c");
            }
            b"v" | b"y" if n_nums == 4 => {
                push_sep(out);
                push_num(out, nums[0] - sx, dec);
                out.push(b' ');
                push_num(out, nums[1] - sy, dec);
                out.push(b' ');
                push_num(out, nums[2] - sx, dec);
                out.push(b' ');
                push_num(out, nums[3] - sy, dec);
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"re" if n_nums == 4 => {
                push_sep(out);
                emit_rect_re(out, nums[0] - sx, nums[1] - sy, nums[2], nums[3], dec);
            }
            b"h" | b"f" | b"F" | b"f*" | b"S" | b"s" | b"B" | b"B*" | b"b" | b"b*" | b"n"
            | b"W" | b"W*" | b"q" | b"Q"
                if n_nums == 0 =>
            {
                push_sep(out);
                out.extend_from_slice(tok);
            }
            b"g" | b"G" if n_nums == 1 => {
                push_sep(out);
                push_num(out, nums[0], 4);
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"rg" | b"RG" if n_nums == 3 => {
                push_sep(out);
                push_num(out, nums[0], 4);
                out.push(b' ');
                push_num(out, nums[1], 4);
                out.push(b' ');
                push_num(out, nums[2], 4);
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"k" | b"K" if n_nums == 4 => {
                push_sep(out);
                for k in 0..4 {
                    if k > 0 {
                        out.push(b' ');
                    }
                    push_num(out, nums[k], 4);
                }
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"w" | b"J" | b"j" | b"M" | b"i" if n_nums == 1 => {
                push_sep(out);
                push_num(out, nums[0], 3);
                out.push(b' ');
                out.extend_from_slice(tok);
            }
            b"d" if n_nums == 1 && arr_slice.is_some() => {
                push_sep(out);
                out.extend_from_slice(arr_slice.unwrap());
                out.push(b' ');
                push_num(out, nums[0], 3);
                out.extend_from_slice(b" d");
            }
            b"cm" if n_nums == 6 => {
                let is_id = (nums[0] - 1.0).abs() <= 1e-5
                    && nums[1].abs() <= 1e-5
                    && nums[2].abs() <= 1e-5
                    && (nums[3] - 1.0).abs() <= 1e-5
                    && nums[4].abs() <= 1e-5
                    && nums[5].abs() <= 1e-5;
                if !is_id {
                    if !has_non_id_cm {
                        return false;
                    }
                    push_sep(out);
                    for k in 0..6 {
                        if k > 0 {
                            out.push(b' ');
                        }
                        push_num(out, nums[k], 4);
                    }
                    out.extend_from_slice(b" cm");
                }
            }
            _ => return false,
        }

        n_nums = 0;
        arr_slice = None;
    }

    !out.is_empty()
}

// ============================================================================
// Block Analysis: Zero-Alloc All-Rect Fast Path, Stroke TIVS/DP, & Capsule Union-Find
// ============================================================================

/// Zero-allocation fast detector: returns `true` iff EVERY subpath in `path_ops` is an
/// axis-aligned rectangle (`re`, `m l l l [h]`, or closed `m l l l l [h]`), populating
/// `rects` and `rect_spans` directly without allocating any `Vec<Subpath>` or `Vec<PathOp>`.
fn try_extract_all_rects(
    path_ops: &[(PathOp, usize)],
    rects: &mut Vec<AxisRect>,
    rect_spans: &mut Vec<(usize, usize)>,
) -> bool {
    rects.clear();
    rect_spans.clear();
    let n = path_ops.len();
    if n == 0 {
        return false;
    }

    let mut i = 0usize;
    while i < n {
        match path_ops[i].0 {
            PathOp::Re(x, y, w, h) => {
                let (rx, rw) = if w >= 0.0 { (x, w) } else { (x + w, -w) };
                let (ry, rh) = if h >= 0.0 { (y, h) } else { (y + h, -h) };
                if rw <= 1e-5 || rh <= 1e-5 {
                    return false;
                }
                rects.push(AxisRect {
                    x: rx,
                    y: ry,
                    w: rw,
                    h: rh,
                    was_mlll: false,
                });
                rect_spans.push((i, i + 1));
                i += 1;
            }
            PathOp::M(x0, y0) => {
                let sp_start = i;
                i += 1;
                // Must have 3 or 4 `L` ops, optionally followed by `H`, ending at next `M`/`Re`/end
                let mut pts = [(x0, y0); 5];
                let mut l_cnt = 0usize;
                while i < n {
                    match path_ops[i].0 {
                        PathOp::L(lx, ly) => {
                            if l_cnt >= 4 {
                                return false;
                            }
                            l_cnt += 1;
                            pts[l_cnt] = (lx, ly);
                            i += 1;
                        }
                        PathOp::H => {
                            i += 1;
                            break;
                        }
                        PathOp::M(_, _) | PathOp::Re(_, _, _, _) => break,
                        PathOp::C(_, _, _, _, _, _) => return false,
                    }
                }
                // Trailing extra ops before next M/Re? Reject!
                if i < n && !matches!(path_ops[i].0, PathOp::M(_, _) | PathOp::Re(_, _, _, _)) {
                    return false;
                }
                if l_cnt == 4 {
                    if (pts[4].0 - pts[0].0).abs() > 1e-4 || (pts[4].1 - pts[0].1).abs() > 1e-4 {
                        return false;
                    }
                } else if l_cnt != 3 {
                    return false;
                }

                const EPS: f64 = 1e-4;
                let (p0, p1, p2, p3) = (pts[0], pts[1], pts[2], pts[3]);
                let hv = (p0.1 - p1.1).abs() <= EPS
                    && (p1.0 - p2.0).abs() <= EPS
                    && (p2.1 - p3.1).abs() <= EPS
                    && (p3.0 - p0.0).abs() <= EPS;
                let vh = (p0.0 - p1.0).abs() <= EPS
                    && (p1.1 - p2.1).abs() <= EPS
                    && (p2.0 - p3.0).abs() <= EPS
                    && (p3.1 - p0.1).abs() <= EPS;
                if !hv && !vh {
                    return false;
                }
                let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0);
                let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0);
                let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1);
                let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1);
                let rw = max_x - min_x;
                let rh = max_y - min_y;
                if rw <= 1e-5 || rh <= 1e-5 {
                    return false;
                }
                rects.push(AxisRect {
                    x: min_x,
                    y: min_y,
                    w: rw,
                    h: rh,
                    was_mlll: true,
                });
                rect_spans.push((sp_start, i));
            }
            _ => return false,
        }
    }

    !rects.is_empty()
}

fn parse_subpaths(path_ops: &[(PathOp, usize)]) -> Vec<Subpath> {
    let mut subs = Vec::new();
    let mut cur_ops: Vec<PathOp> = Vec::new();
    let mut cur_bbox = BBox::empty();
    let mut cur_has_curve = false;
    let mut cur_segs = 0usize;
    let mut cur_raw = 0usize;

    let flush = |subs: &mut Vec<Subpath>,
                 cur_ops: &mut Vec<PathOp>,
                 cur_bbox: &mut BBox,
                 cur_has_curve: &mut bool,
                 cur_segs: &mut usize,
                 cur_raw: &mut usize| {
        if !cur_ops.is_empty() {
            let idx = subs.len();
            let axis_rect = detect_axis_rect(cur_ops, idx);
            subs.push(Subpath {
                ops: std::mem::take(cur_ops),
                bbox: *cur_bbox,
                axis_rect,
                has_re: false,
                has_curve: *cur_has_curve,
                seg_count: *cur_segs,
                raw_bytes_est: *cur_raw,
            });
            *cur_bbox = BBox::empty();
            *cur_has_curve = false;
            *cur_segs = 0;
            *cur_raw = 0;
        }
    };

    for &(op, rlen) in path_ops {
        match op {
            PathOp::Re(x, y, w, h) => {
                flush(
                    &mut subs,
                    &mut cur_ops,
                    &mut cur_bbox,
                    &mut cur_has_curve,
                    &mut cur_segs,
                    &mut cur_raw,
                );
                let mut bb = BBox::empty();
                bb.include_pt(x, y);
                bb.include_pt(x + w, y + h);
                let idx = subs.len();
                let ops_v = vec![op];
                let axis_rect = detect_axis_rect(&ops_v, idx);
                subs.push(Subpath {
                    ops: ops_v,
                    bbox: bb,
                    axis_rect,
                    has_re: true,
                    has_curve: false,
                    seg_count: 4,
                    raw_bytes_est: rlen,
                });
            }
            PathOp::M(x, y) => {
                flush(
                    &mut subs,
                    &mut cur_ops,
                    &mut cur_bbox,
                    &mut cur_has_curve,
                    &mut cur_segs,
                    &mut cur_raw,
                );
                cur_ops.push(op);
                cur_bbox.include_pt(x, y);
                cur_raw = rlen;
            }
            PathOp::L(x, y) => {
                if cur_ops.is_empty() {
                    continue;
                }
                cur_ops.push(op);
                cur_bbox.include_pt(x, y);
                cur_segs += 1;
                cur_raw += rlen;
            }
            PathOp::C(x1, y1, x2, y2, x3, y3) => {
                if cur_ops.is_empty() {
                    continue;
                }
                cur_ops.push(op);
                cur_bbox.include_pt(x1, y1);
                cur_bbox.include_pt(x2, y2);
                cur_bbox.include_pt(x3, y3);
                cur_has_curve = true;
                cur_segs += 1;
                cur_raw += rlen;
            }
            PathOp::H => {
                if cur_ops.is_empty() {
                    continue;
                }
                cur_ops.push(op);
                cur_raw += rlen;
            }
        }
    }
    flush(
        &mut subs,
        &mut cur_ops,
        &mut cur_bbox,
        &mut cur_has_curve,
        &mut cur_segs,
        &mut cur_raw,
    );

    subs
}

fn analyze_path_block(
    start: usize,
    end: usize,
    paint: PaintKind,
    gstate: &GState,
    lossless: bool,
    shape_table: &mut HashMap<[u8; 32], ShapeRecord>,
    scratch: &mut ScanScratch,
) -> Option<BlockPlan> {
    if scratch.path_ops.is_empty() {
        return None;
    }

    let ctm_scale = gstate.ctm_max_scale();

    // Case 0: ULTRA-FAST ZERO-ALLOC All-Rect Fill Path!
    // Handles 111,492+ dashed-underline rectangles on one text-heavy PDF with ZERO per-subpath heap allocs!
    if paint.is_fill()
        && try_extract_all_rects(&scratch.path_ops, &mut scratch.rects, &mut scratch.rect_spans)
    {
        return {
            find_disjoint_rects_buf(&scratch.rects, &mut scratch.disjoint, &mut scratch.order);

            let all_disjoint = scratch.disjoint.iter().all(|&d| d);
            let mut disjoint_rects: Vec<AxisRect> = Vec::new();
            let mut overlapping_spans: Vec<(usize, usize)> = Vec::new();
            let disjoint_slice: &[AxisRect] = if all_disjoint {
                &scratch.rects
            } else {
                disjoint_rects.reserve(scratch.rects.len());
                for (idx, &r) in scratch.rects.iter().enumerate() {
                    if scratch.disjoint[idx] {
                        disjoint_rects.push(r);
                    } else {
                        overlapping_spans.push(scratch.rect_spans[idx]);
                    }
                }
                &disjoint_rects
            };

            scratch.dash_out.clear();
            let mut dash_runs = 0usize;
            let mut dash_rects = 0usize;
            let leftover_rects = if gstate.ap_dash_safe() && disjoint_slice.len() >= 3 {
                synthesize_ap_dashes_buf(
                    disjoint_slice,
                    gstate,
                    lossless,
                    &mut scratch.dash_out,
                    &mut dash_runs,
                    &mut dash_rects,
                    &mut scratch.used,
                    &mut scratch.indices,
                    &mut scratch.re_buf,
                    &mut scratch.cmd_buf,
                )
            } else {
                disjoint_slice.to_vec()
            };

            let collapsed_count = leftover_rects.iter().filter(|r| r.was_mlll).count();
            if dash_runs == 0 && collapsed_count == 0 {
                None
            } else {
                let prec = if lossless { 3 } else { 2 };
                let mut replacement =
                    Vec::with_capacity(scratch.dash_out.len() + leftover_rects.len() * 20 + 16);
                replacement.extend_from_slice(&scratch.dash_out);
                if !leftover_rects.is_empty() || !overlapping_spans.is_empty() {
                    if !replacement.is_empty() {
                        replacement.push(b' ');
                    }
                    let mut first = true;
                    for r in &leftover_rects {
                        if !first {
                            replacement.push(b' ');
                        }
                        first = false;
                        emit_rect_re(&mut replacement, r.x, r.y, r.w, r.h, prec);
                    }
                    let mut tmp_ops = Vec::with_capacity(8);
                    for (sp_s, sp_e) in overlapping_spans {
                        if !first {
                            replacement.push(b' ');
                        }
                        first = false;
                        tmp_ops.clear();
                        for &(op, _) in &scratch.path_ops[sp_s..sp_e] {
                            tmp_ops.push(op);
                        }
                        emit_raw_subpath(&mut replacement, &tmp_ops, true, prec);
                    }
                    replacement.push(b' ');
                    replacement.extend_from_slice(paint.op_bytes());
                }

                if replacement.len() < end - start {
                    Some(BlockPlan::PreResolved {
                        start,
                        end,
                        replacement,
                        rects_collapsed: collapsed_count,
                        dash_runs,
                        dash_rects,
                    })
                } else {
                    None
                }
            }
        };
    }

    let mut subpaths = parse_subpaths(&scratch.path_ops);
    if subpaths.is_empty() {
        return None;
    }

    // Case 1: Stroked path block (`S` / `s`) — TIVS-Type3 candidate OR Curvature-DP on long chains
    if paint == PaintKind::Stroke {
        let total_ops: usize = subpaths.iter().map(|s| s.ops.len()).sum();
        let has_re = subpaths.iter().any(|s| s.has_re);
        let has_curve = subpaths.iter().any(|s| s.has_curve);
        let segs: usize = subpaths.iter().map(|s| s.seg_count).sum();

        let mut bbox = BBox::empty();
        for sp in &subpaths {
            bbox = bbox.union(sp.bbox);
        }

        // Check TIVS-Type3 eligibility first for compact stroked motifs
        if !gstate.non_normal_cs
            && !has_re
            && (3..=300).contains(&total_ops)
            && (has_curve || segs >= 3)
            && bbox.min_x.is_finite()
            && bbox.width() <= 500.0
            && bbox.height() <= 500.0
        {
            let orig_subpaths: Vec<Vec<PathOp>> = subpaths.into_iter().map(|s| s.ops).collect();
            let raw_bytes = end - start;
            let cand = register_shape_candidate(
                paint,
                orig_subpaths,
                bbox,
                raw_bytes,
                ctm_scale,
                lossless,
                shape_table,
                &mut scratch.hash_buf,
            );
            return Some(BlockPlan::General {
                start,
                end,
                paint,
                needs_text_reset: gstate.needs_text_state_reset(),
                ctm_scale,
                dash_prefix: Vec::new(),
                dash_runs: 0,
                dash_rects: 0,
                extra_rects_collapsed: 0,
                candidates: vec![cand],
                leftover_rects: Vec::new(),
                leftover_raw: Vec::new(),
            });
        }

        // Direct Curvature-DP simplification for large/long stroked chains (`!lossless` only!)
        if !lossless && ctm_scale > 0.0 && subpaths.iter().any(|s| s.seg_count >= 6 && !s.has_re) {
            let mut any_simp = false;
            for sp in &mut subpaths {
                if sp.seg_count >= 6 && !sp.has_re && sp.axis_rect.is_none() {
                    let eps_user = compute_curvature_eps(sp.bbox, ctm_scale);
                    if let Some(simp) = simplify_subpath_curvature_dp(&sp.ops, eps_user, false, 2) {
                        sp.ops = simp;
                        any_simp = true;
                    }
                }
            }
            if any_simp {
                let mut replacement = Vec::with_capacity(end - start);
                for (idx, sp) in subpaths.iter().enumerate() {
                    if idx > 0 {
                        replacement.push(b' ');
                    }
                    emit_raw_subpath(&mut replacement, &sp.ops, false, 2);
                }
                replacement.push(b' ');
                replacement.extend_from_slice(paint.op_bytes());
                if replacement.len() < end - start {
                    return Some(BlockPlan::PreResolved {
                        start,
                        end,
                        replacement,
                        rects_collapsed: 0,
                        dash_runs: 0,
                        dash_rects: 0,
                    });
                }
            }
        }
        return None;
    }

    // Case 3: General Fill Block (contains curves / polygons / mixed rects)
    // Run Sweep-Line AABB + Exact De Casteljau Bezier Capsule Separation Union-Find across ALL subpaths!
    let m = subpaths.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        subpaths[a]
            .bbox
            .min_x
            .partial_cmp(&subpaths[b].bbox.min_x)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut uf = UnionFind::new(m);
    let mut caps_cache: Vec<Option<SubpathCapsules>> = (0..m).map(|_| None).collect();

    for idx_a in 0..m {
        let a = order[idx_a];
        let ba = subpaths[a].bbox;
        for &b in &order[idx_a + 1..] {
            let bb = subpaths[b].bbox;
            if bb.min_x > ba.max_x + 0.01 {
                break; // Sweep-line early exit!
            }
            if !ba.overlaps_margin(bb, 0.01) {
                continue;
            }
            if uf.find(a) == uf.find(b) {
                continue;
            }
            if caps_cache[a].is_none() {
                caps_cache[a] = Some(build_subpath_capsules(&subpaths[a]));
            }
            if caps_cache[b].is_none() {
                caps_cache[b] = Some(build_subpath_capsules(&subpaths[b]));
            }
            if subpaths_may_overlap(
                caps_cache[a].as_ref().unwrap(),
                ba,
                caps_cache[b].as_ref().unwrap(),
                bb,
            ) {
                uf.union(a, b);
            }
        }
    }

    // Collect connected components preserving original order of first subpath (flat array, zero HashMap!)
    let mut comp_buckets: Vec<Vec<usize>> = vec![Vec::new(); m];
    for idx in 0..m {
        comp_buckets[uf.find(idx)].push(idx);
    }
    let comps: Vec<Vec<usize>> = comp_buckets
        .into_iter()
        .filter(|c| !c.is_empty())
        .collect();

    let mut singleton_rects: Vec<AxisRect> = Vec::new();
    let mut candidates: Vec<CandidateInstance> = Vec::new();
    let mut leftover_raw: Vec<Vec<PathOp>> = Vec::new();

    for comp in comps {
        // Singleton disjoint axis-aligned rectangle -> AP-Dash / `re` path
        if comp.len() == 1 {
            if let Some(ar) = subpaths[comp[0]].axis_rect {
                singleton_rects.push(ar);
                continue;
            }
        }

        // Check eligibility for TIVS-Type3
        let has_re = comp.iter().any(|&idx| subpaths[idx].has_re);
        let total_ops: usize = comp.iter().map(|&idx| subpaths[idx].ops.len()).sum();
        let has_curve = comp.iter().any(|&idx| subpaths[idx].has_curve);
        let total_segs: usize = comp.iter().map(|&idx| subpaths[idx].seg_count).sum();
        let raw_est: usize = comp.iter().map(|&idx| subpaths[idx].raw_bytes_est).sum();

        let mut bbox = BBox::empty();
        for &idx in &comp {
            bbox = bbox.union(subpaths[idx].bbox);
        }

        let eligible = !gstate.non_normal_cs
            && !has_re
            && (2..=300).contains(&total_ops)
            && (has_curve || total_segs >= 2)
            && bbox.min_x.is_finite()
            && bbox.width() <= 500.0
            && bbox.height() <= 500.0;

        if eligible {
            let orig_subpaths: Vec<Vec<PathOp>> = comp
                .iter()
                .map(|&idx| std::mem::take(&mut subpaths[idx].ops))
                .collect();
            let cand = register_shape_candidate(
                paint,
                orig_subpaths,
                bbox,
                raw_est,
                ctm_scale,
                lossless,
                shape_table,
                &mut scratch.hash_buf,
            );
            candidates.push(cand);
        } else {
            for &idx in &comp {
                leftover_raw.push(std::mem::take(&mut subpaths[idx].ops));
            }
        }
    }

    // Resolve AP-Dash on singleton rects inside this general fill block
    let mut dash_prefix = Vec::new();
    let mut dash_runs = 0usize;
    let mut dash_rects = 0usize;
    let leftover_rects = if gstate.ap_dash_safe() && singleton_rects.len() >= 3 {
        synthesize_ap_dashes_buf(
            &singleton_rects,
            gstate,
            lossless,
            &mut dash_prefix,
            &mut dash_runs,
            &mut dash_rects,
            &mut scratch.used,
            &mut scratch.indices,
            &mut scratch.re_buf,
            &mut scratch.cmd_buf,
        )
    } else {
        singleton_rects
    };
    let extra_rects_collapsed = leftover_rects.iter().filter(|r| r.was_mlll).count();

    let has_dp_leftover = !lossless
        && ctm_scale > 0.0
        && leftover_raw.iter().any(|sp| count_segs(sp) >= 6);

    if candidates.is_empty() && dash_runs == 0 && extra_rects_collapsed == 0 && !has_dp_leftover {
        return None;
    }

    Some(BlockPlan::General {
        start,
        end,
        paint,
        needs_text_reset: gstate.needs_text_state_reset(),
        ctm_scale,
        dash_prefix,
        dash_runs,
        dash_rects,
        extra_rects_collapsed,
        candidates,
        leftover_rects,
        leftover_raw,
    })
}

/// Zero-alloc sweep-line check setting `disjoint[i] == true` iff rectangle `i` does not overlap any other rectangle.
/// Includes O(N) fast-path when rects are already strictly separated left-to-right (common for horizontal AP-Dashes!).
fn find_disjoint_rects_buf(rects: &[AxisRect], disjoint: &mut Vec<bool>, order: &mut Vec<usize>) {
    let n = rects.len();
    disjoint.clear();
    disjoint.resize(n, true);
    if n <= 1 {
        return;
    }

    // O(N) zero-sort fast-path: strictly increasing x-disjoint sequence (99% of dashed underlines!)
    let mut strictly_x_sep = true;
    for k in 0..(n - 1) {
        if rects[k].x + rects[k].w + 0.01 >= rects[k + 1].x {
            strictly_x_sep = false;
            break;
        }
    }
    if strictly_x_sep {
        return;
    }

    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| {
        rects[a]
            .x
            .partial_cmp(&rects[b].x)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for idx_a in 0..n {
        let a = order[idx_a];
        let ra = &rects[a];
        let ax1 = ra.x + ra.w;
        let ay1 = ra.y + ra.h;
        for &b in &order[idx_a + 1..] {
            let rb = &rects[b];
            if rb.x > ax1 + 0.01 {
                break;
            }
            let by1 = rb.y + rb.h;
            if ra.y <= by1 + 0.01 && rb.y <= ay1 + 0.01 {
                disjoint[a] = false;
                disjoint[b] = false;
            }
        }
    }
}

// ============================================================================
// Algorithm 2: Arithmetic-Progression Dashed-Line Synthesis (AP-Dash)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn synthesize_ap_dashes_buf(
    rects: &[AxisRect],
    gstate: &GState,
    lossless: bool,
    out: &mut Vec<u8>,
    runs_out: &mut usize,
    rects_elim_out: &mut usize,
    used: &mut Vec<bool>,
    indices: &mut Vec<usize>,
    re_buf: &mut Vec<u8>,
    cmd_buf: &mut Vec<u8>,
) -> Vec<AxisRect> {
    let tol = if lossless { 0.005 } else { 0.05 };
    used.clear();
    used.resize(rects.len(), false);
    let elim_before = *rects_elim_out;

    // 1. Horizontal runs (constant y, h, w; arithmetic progression in x)
    extract_directional_dashes_buf(
        rects,
        true,
        tol,
        lossless,
        gstate,
        used,
        indices,
        re_buf,
        cmd_buf,
        out,
        runs_out,
        rects_elim_out,
    );

    let remaining = rects.len() - (*rects_elim_out - elim_before);
    if remaining == 0 {
        return Vec::new();
    }

    // 2. Vertical runs (constant x, w, h; arithmetic progression in y) — skip if < 3 remain!
    if remaining >= 3 {
        extract_directional_dashes_buf(
            rects,
            false,
            tol,
            lossless,
            gstate,
            used,
            indices,
            re_buf,
            cmd_buf,
            out,
            runs_out,
            rects_elim_out,
        );
    }

    let remaining_after = rects.len() - (*rects_elim_out - elim_before);
    if remaining_after == 0 {
        return Vec::new();
    }
    let mut leftover = Vec::with_capacity(remaining_after);
    for (idx, &r) in rects.iter().enumerate() {
        if !used[idx] {
            leftover.push(r);
        }
    }
    leftover
}

#[allow(clippy::too_many_arguments)]
fn extract_directional_dashes_buf(
    rects: &[AxisRect],
    horizontal: bool,
    tol: f64,
    lossless: bool,
    gstate: &GState,
    used: &mut [bool],
    indices: &mut Vec<usize>,
    re_buf: &mut Vec<u8>,
    cmd_buf: &mut Vec<u8>,
    out: &mut Vec<u8>,
    runs_out: &mut usize,
    rects_elim_out: &mut usize,
) {
    indices.clear();
    for (i, &u) in used.iter().enumerate() {
        if !u {
            indices.push(i);
        }
    }
    if indices.len() < 3 {
        return;
    }

    // Sort by primary cross-axis coordinate only if not already non-decreasing (O(N) fast check!)
    let mut cross_sorted = true;
    for w in indices.windows(2) {
        let ca = if horizontal { rects[w[0]].y } else { rects[w[0]].x };
        let cb = if horizontal { rects[w[1]].y } else { rects[w[1]].x };
        if ca > cb {
            cross_sorted = false;
            break;
        }
    }
    if !cross_sorted {
        indices.sort_unstable_by(|&a, &b| {
            let ca = if horizontal { rects[a].y } else { rects[a].x };
            let cb = if horizontal { rects[b].y } else { rects[b].x };
            ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    // Partition into contiguous cross-axis clusters within `tol`, then sort each cluster along main axis
    let mut c_start = 0usize;
    while c_start < indices.len() {
        let base_cross = if horizontal {
            rects[indices[c_start]].y
        } else {
            rects[indices[c_start]].x
        };
        let mut c_end = c_start + 1;
        while c_end < indices.len() {
            let cur_cross = if horizontal {
                rects[indices[c_end]].y
            } else {
                rects[indices[c_end]].x
            };
            if (cur_cross - base_cross).abs() > tol {
                break;
            }
            c_end += 1;
        }

        if c_end - c_start >= 3 {
            let cluster = &mut indices[c_start..c_end];
            let mut main_sorted = true;
            for w in cluster.windows(2) {
                let pa = if horizontal { rects[w[0]].x } else { rects[w[0]].y };
                let pb = if horizontal { rects[w[1]].x } else { rects[w[1]].y };
                if pa > pb {
                    main_sorted = false;
                    break;
                }
            }
            if !main_sorted {
                cluster.sort_unstable_by(|&a, &b| {
                    let pa = if horizontal { rects[a].x } else { rects[a].y };
                    let pb = if horizontal { rects[b].x } else { rects[b].y };
                    pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
                });
            }

            // Greedily extract maximal AP runs of length >= 3 inside this sorted cluster
            let mut s = 0usize;
            while s + 2 < cluster.len() {
                if used[cluster[s]] {
                    s += 1;
                    continue;
                }
                let r0 = rects[cluster[s]];
                let (p0, c0, d0, lw0) = if horizontal {
                    (r0.x, r0.y, r0.w, r0.h)
                } else {
                    (r0.y, r0.x, r0.h, r0.w)
                };

                // Collect consecutive compatible rects starting at `s`
                let mut e = s + 1;
                let r1 = rects[cluster[e]];
                let (p1, c1, d1, lw1) = if horizontal {
                    (r1.x, r1.y, r1.w, r1.h)
                } else {
                    (r1.y, r1.x, r1.h, r1.w)
                };
                if used[cluster[e]]
                    || (c1 - c0).abs() > tol
                    || (d1 - d0).abs() > tol
                    || (lw1 - lw0).abs() > tol
                    || p1 - p0 <= d0 + 0.01
                {
                    s += 1;
                    continue;
                }

                let init_pitch = p1 - p0;
                while e + 1 < cluster.len() {
                    let next_idx = cluster[e + 1];
                    if used[next_idx] {
                        break;
                    }
                    let rn = rects[next_idx];
                    let (pn, cn, dn, lwn) = if horizontal {
                        (rn.x, rn.y, rn.w, rn.h)
                    } else {
                        (rn.y, rn.x, rn.h, rn.w)
                    };
                    if (cn - c0).abs() > tol || (dn - d0).abs() > tol || (lwn - lw0).abs() > tol {
                        break;
                    }
                    let step = pn
                        - if horizontal {
                            rects[cluster[e]].x
                        } else {
                            rects[cluster[e]].y
                        };
                    if (step - init_pitch).abs() > 2.0 * tol {
                        break;
                    }
                    e += 1;
                }

                // Shrink `e` if needed until zero-cumulative-drift condition holds across ALL `0..k`
                while e >= s + 2 {
                    let k = e - s + 1;
                    let pe = if horizontal {
                        rects[cluster[e]].x
                    } else {
                        rects[cluster[e]].y
                    };
                    let avg_pitch = (pe - p0) / ((k - 1) as f64);

                    let mut sum_c = 0.0;
                    let mut sum_d = 0.0;
                    let mut sum_lw = 0.0;
                    for &ri in &cluster[s..=e] {
                        let r = rects[ri];
                        if horizontal {
                            sum_c += r.y;
                            sum_d += r.w;
                            sum_lw += r.h;
                        } else {
                            sum_c += r.x;
                            sum_d += r.h;
                            sum_lw += r.w;
                        }
                    }
                    let kf = k as f64;
                    let mean_c = sum_c / kf;
                    let mean_d = sum_d / kf;
                    let mean_lw = sum_lw / kf;

                    let valid = avg_pitch > mean_d + 0.01
                        && cluster[s..=e].iter().enumerate().all(|(j, &ri)| {
                            let r = rects[ri];
                            let (pj, cj, dj, lwj) = if horizontal {
                                (r.x, r.y, r.w, r.h)
                            } else {
                                (r.y, r.x, r.h, r.w)
                            };
                            (pj - (p0 + (j as f64) * avg_pitch)).abs() <= tol
                                && (cj - mean_c).abs() <= tol
                                && (dj - mean_d).abs() <= tol
                                && (lwj - mean_lw).abs() <= tol
                        });

                    if valid {
                        cmd_buf.clear();
                        if build_ap_dash_cmd_into(
                            horizontal,
                            p0,
                            pe,
                            mean_c,
                            mean_d,
                            mean_lw,
                            k,
                            tol,
                            lossless,
                            gstate,
                            cmd_buf,
                        ) {
                            let profitable = if k >= 5 {
                                true
                            } else {
                                let re_dec = if lossless { 3 } else { 2 };
                                re_buf.clear();
                                for (idx_r, &ri) in cluster[s..=e].iter().enumerate() {
                                    if idx_r > 0 {
                                        re_buf.push(b' ');
                                    }
                                    let r = rects[ri];
                                    emit_rect_re(re_buf, r.x, r.y, r.w, r.h, re_dec);
                                }
                                let re_bytes = re_buf.len() + 2; // + " f"
                                cmd_buf.len() <= re_bytes + 6
                            };
                            if profitable {
                                if !out.is_empty() {
                                    out.push(b' ');
                                }
                                out.extend_from_slice(cmd_buf);
                                for &ri in &cluster[s..=e] {
                                    used[ri] = true;
                                }
                                *runs_out += 1;
                                *rects_elim_out += k;
                                s = e + 1;
                                break;
                            }
                        }
                    }
                    e -= 1;
                }

                if e < s + 2 {
                    s += 1;
                }
            }
        }

        c_start = c_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ap_dash_cmd_into(
    horizontal: bool,
    p0: f64,
    p_last: f64,
    mean_cross: f64,
    dash_len: f64,
    line_width: f64,
    k: usize,
    tol: f64,
    lossless: bool,
    gstate: &GState,
    buf: &mut Vec<u8>,
) -> bool {
    let Some(fill_color) = gstate.fill_color else {
        return false;
    };
    let pitch = (p_last - p0) / ((k - 1) as f64);
    let raw_gap = pitch - dash_len;
    if raw_gap <= 0.005 || dash_len <= 1e-4 || line_width <= 1e-4 {
        return false;
    }

    // Choose decimal precision for `dash_len` and `gap` so `(k-1)*(w_fmt + gap_fmt)` stays within `tol`!
    let base_dec = if lossless { 4 } else { 3 };
    let mut chosen = None;
    for dec in base_dec..=6 {
        let w_fmt = round_dec(dash_len, dec);
        let g_fmt = round_dec(raw_gap, dec);
        if w_fmt <= 0.0 || g_fmt <= 0.0 {
            continue;
        }
        let drift = ((k - 1) as f64 * (w_fmt + g_fmt) - (p_last - p0)).abs();
        if drift <= tol * 0.5 {
            chosen = Some((w_fmt, g_fmt, dec));
            break;
        }
    }
    let Some((w_fmt, g_fmt, dec)) = chosen else {
        return false;
    };

    // Guarantee final k-th dash is never clipped by float32 rounding and (k+1)-th dash never starts!
    let p_end_exact = p0 + (k - 1) as f64 * (w_fmt + g_fmt) + w_fmt;
    let coord_dec = if lossless { 4 } else { 3 };
    let p_end_rounded = round_dec(p_end_exact, coord_dec);
    let len_f32 = (p_end_rounded as f32) - (p0 as f32);
    let need_f32 = ((k - 1) as f32) * ((w_fmt as f32) + (g_fmt as f32)) + (w_fmt as f32);
    let p_end = if len_f32 >= need_f32 {
        p_end_rounded
    } else {
        let pad = 0.001_f64.min(g_fmt * 0.25);
        p_end_exact + pad
    };
    let cross_mid = mean_cross + 0.5 * line_width;

    buf.extend_from_slice(b"q ");
    push_num(buf, line_width, coord_dec);
    buf.extend_from_slice(b" w 0 J[");
    push_num(buf, w_fmt, dec);
    buf.push(b' ');
    push_num(buf, g_fmt, dec);
    buf.extend_from_slice(b"]0 d");

    // Elide stroke color if it ALREADY equals fill color!
    let need_color = match gstate.stroke_color {
        Some(sc) => !sc.approx_eq(fill_color),
        None => true,
    };
    if need_color {
        buf.push(b' ');
        fill_color.emit_stroke_op(buf);
    }

    buf.push(b' ');
    if horizontal {
        push_num(buf, p0, coord_dec);
        buf.push(b' ');
        push_num(buf, cross_mid, coord_dec);
        buf.extend_from_slice(b" m ");
        push_num(buf, p_end, coord_dec);
        buf.push(b' ');
        push_num(buf, cross_mid, coord_dec);
    } else {
        push_num(buf, cross_mid, coord_dec);
        buf.push(b' ');
        push_num(buf, p0, coord_dec);
        buf.extend_from_slice(b" m ");
        push_num(buf, cross_mid, coord_dec);
        buf.push(b' ');
        push_num(buf, p_end, coord_dec);
    }
    buf.extend_from_slice(b" l S Q");
    true
}

// ============================================================================
// Algorithm 3A: Cross-Page & Intra-Page Form XObject Template Induction
// ============================================================================

struct FormXObjectBuilt {
    res_name: Vec<u8>,
    form_obj_id: ObjectId,
    use_exact: bool,
}

struct FormXObjectPlan {
    forms: Vec<FormXObjectBuilt>,
    hash_to_idx: HashMap<[u8; 32], usize>,
}

fn synthesize_form_xobjects(
    doc: &mut Document,
    form_table: &HashMap<[u8; 32], FormTemplateRecord>,
    page_content_map: &[(ObjectId, Vec<ObjectId>)],
    ultra_flate: bool,
) -> Option<FormXObjectPlan> {
    if form_table.is_empty() {
        return None;
    }

    // Select strictly profitable Form XObject templates!
    let mut selected: Vec<([u8; 32], usize)> = Vec::new();
    for (&hash, rec) in form_table {
        match rec.kind {
            FormTemplateKind::CommutedBg => {
                // Commuted background template repeating across >= 2 pages:
                // Call site is `/VF0 Do` (~8 B); Form stream + indirect obj overhead ~ 105 B.
                if rec.freq < 2 {
                    continue;
                }
                let form_cost = rec.exact_bytes.len().min(90) + 100 + rec.freq * 8;
                if rec.total_raw_bytes > form_cost + 40 {
                    selected.push((hash, rec.total_raw_bytes - form_cost));
                }
            }
            FormTemplateKind::VectorSubBlock => {
                // Pure-vector `q ... Q` motif:
                // Exact zero-shift across >= 2 occurrences (call site `/VFk Do` = 8 B), OR
                // translation-invariant across >= 3 occurrences (call site `q 1 0 0 1 dx dy cm/VFk Do Q` ~ 26 B).
                let use_exact = rec.all_same_anchor;
                let min_freq = if use_exact { 2 } else { 3 };
                if rec.freq < min_freq || rec.total_raw_bytes < 120 {
                    continue;
                }
                let body_len = if use_exact {
                    rec.exact_bytes.len()
                } else {
                    rec.shifted_bytes.len()
                };
                let call_cost = if use_exact { 8 } else { 26 };
                let form_cost = body_len + 100 + rec.freq * call_cost;
                if rec.total_raw_bytes > form_cost + 60 {
                    selected.push((hash, rec.total_raw_bytes - form_cost));
                }
            }
        }
    }

    if selected.is_empty() {
        return None;
    }

    selected.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let existing_xobj_names =
        collect_all_existing_resource_names(doc, page_content_map, b"XObject");

    let max_existing = doc.objects.keys().map(|&(id, _)| id).max().unwrap_or(0);
    if doc.max_id < max_existing {
        doc.max_id = max_existing;
    }

    let mut forms = Vec::with_capacity(selected.len());
    let mut hash_to_idx = HashMap::with_capacity(selected.len());
    let mut next_idx = 0usize;

    for (hash, _) in selected {
        let rec = &form_table[&hash];
        let use_exact = rec.all_same_anchor;
        let (stream_raw, bbox) = if use_exact {
            (rec.exact_bytes.clone(), rec.exact_bbox)
        } else {
            (rec.shifted_bytes.clone(), rec.shifted_bbox)
        };

        let llx = if bbox.min_x.is_finite() {
            bbox.min_x.floor() as i64
        } else {
            0
        };
        let lly = if bbox.min_y.is_finite() {
            bbox.min_y.floor() as i64
        } else {
            0
        };
        let urx = if bbox.max_x.is_finite() {
            bbox.max_x.ceil() as i64
        } else {
            1000
        };
        let ury = if bbox.max_y.is_finite() {
            bbox.max_y.ceil() as i64
        } else {
            1000
        };

        let mut dict = Dictionary::new();
        dict.set("Type", Object::Name(b"XObject".to_vec()));
        dict.set("Subtype", Object::Name(b"Form".to_vec()));
        dict.set(
            "BBox",
            Object::Array(vec![
                Object::Integer(llx),
                Object::Integer(lly),
                Object::Integer(urx),
                Object::Integer(ury),
            ]),
        );

        let content = if stream_raw.len() > 24 {
            match compress_flate(&stream_raw, ultra_flate) {
                Ok(comp) if comp.len() + 20 < stream_raw.len() => {
                    dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
                    comp
                }
                _ => stream_raw,
            }
        } else {
            stream_raw
        };
        dict.set("Length", Object::Integer(content.len() as i64));
        let form_obj_id = doc.add_object(Object::Stream(Stream::new(dict, content)));

        let res_name = pick_unique_res_name(b"VF", &existing_xobj_names, &mut next_idx);
        let form_idx = forms.len();
        forms.push(FormXObjectBuilt {
            res_name,
            form_obj_id,
            use_exact,
        });
        hash_to_idx.insert(hash, form_idx);
    }

    Some(FormXObjectPlan { forms, hash_to_idx })
}

fn merge_hoisted_vf_plans(
    stream_vf_cands: &HashMap<ObjectId, Vec<VfCandidate>>,
    form_plan: &FormXObjectPlan,
    lossless: bool,
    stream_plans: &mut BTreeMap<ObjectId, Vec<BlockPlan>>,
) {
    let dec = if lossless { 3 } else { 2 };

    for (&stream_id, cands) in stream_vf_cands {
        let mut active: Vec<(&VfCandidate, usize)> = cands
            .iter()
            .filter_map(|c| form_plan.hash_to_idx.get(&c.hash).map(|&fi| (c, fi)))
            .collect();
        if active.is_empty() {
            continue;
        }
        // Sort outer-first (start ascending, end descending) to greedily pick non-overlapping outer motifs
        active.sort_unstable_by(|a, b| {
            a.0.start
                .cmp(&b.0.start)
                .then_with(|| b.0.end.cmp(&a.0.end))
        });

        let mut chosen: Vec<BlockPlan> = Vec::new();
        let mut last_end = 0usize;
        for (cand, form_idx) in active {
            if cand.start < last_end {
                continue;
            }
            let form = &form_plan.forms[form_idx];
            let mut rep = Vec::with_capacity(32);
            if form.use_exact || (cand.anchor_x.abs() <= 1e-4 && cand.anchor_y.abs() <= 1e-4) {
                rep.push(b'/');
                rep.extend_from_slice(&form.res_name);
                rep.extend_from_slice(b" Do");
            } else {
                rep.extend_from_slice(b"q 1 0 0 1 ");
                push_num(&mut rep, cand.anchor_x, dec);
                rep.push(b' ');
                push_num(&mut rep, cand.anchor_y, dec);
                rep.extend_from_slice(b" cm/");
                rep.extend_from_slice(&form.res_name);
                rep.extend_from_slice(b" Do Q");
            }
            if rep.len() < cand.end - cand.start {
                chosen.push(BlockPlan::FormCall {
                    start: cand.start,
                    end: cand.end,
                    form_idx,
                    replacement: rep,
                });
                last_end = cand.end;
            }
        }

        if chosen.is_empty() {
            continue;
        }

        let entry = stream_plans.entry(stream_id).or_default();
        // Drop any inner plans subsumed by a hoisted FormCall (never drop a CommutedBg that encompasses a FormCall)
        entry.retain(|p| {
            let ps = p.start();
            let pe = p.end();
            !chosen.iter().any(|c| ps >= c.start() && pe <= c.end())
        });
        // Also drop any FormCall that overlaps an existing CommutedBg
        let existing_ranges: Vec<(usize, usize)> = entry
            .iter()
            .filter(|p| matches!(p, BlockPlan::CommutedBg { .. }))
            .map(|p| (p.start(), p.end()))
            .collect();
        for c in chosen {
            let cs = c.start();
            let ce = c.end();
            if !existing_ranges.iter().any(|&(es, ee)| cs < ee && ce > es) {
                entry.push(c);
            }
        }
        entry.sort_unstable_by_key(|p| p.start());
    }
}

// ============================================================================
// Algorithm 3B: Curvature-Constrained Optimal 1D DP Cubic Bezier Fitting
// (`!lossless` ONLY — CTM-scaled Hausdorff error <= 0.35 pt, razor-sharp corners > 25 deg)
// ============================================================================

#[inline]
fn count_segs(ops: &[PathOp]) -> usize {
    ops.iter()
        .filter(|op| matches!(op, PathOp::L(_, _) | PathOp::C(_, _, _, _, _, _)))
        .count()
}

/// Computes CTM-scaled user-space tolerance guaranteeing page-space deviation is strictly `<= 0.35 pt`,
/// while keeping small shapes sharp (`<= 1.8%` of diagonal, floored at `0.08 pt`).
#[inline]
fn compute_curvature_eps(bbox: BBox, ctm_scale: f64) -> f64 {
    let diag_pt = bbox.width().hypot(bbox.height()) * ctm_scale;
    let eps_pt = 0.35_f64.min((0.018 * diag_pt).max(0.08));
    eps_pt / ctm_scale.max(1e-6)
}

#[inline]
fn subpath_bbox(ops: &[PathOp]) -> BBox {
    let mut bb = BBox::empty();
    for &op in ops {
        match op {
            PathOp::M(x, y) | PathOp::L(x, y) => bb.include_pt(x, y),
            PathOp::C(x1, y1, x2, y2, x3, y3) => {
                bb.include_pt(x1, y1);
                bb.include_pt(x2, y2);
                bb.include_pt(x3, y3);
            }
            PathOp::Re(x, y, w, h) => {
                bb.include_pt(x, y);
                bb.include_pt(x + w, y + h);
            }
            PathOp::H => {}
        }
    }
    bb
}

#[derive(Clone, Copy)]
struct SegGeom {
    op: PathOp,
    p0: (f64, f64),
    t_in: (f64, f64),
    t_out: (f64, f64),
    len: f64,
    is_cubic: bool,
}

#[inline]
fn norm_vec(dx: f64, dy: f64) -> Option<((f64, f64), f64)> {
    let len = dx.hypot(dy);
    if len > 1e-9 && len.is_finite() {
        Some(((dx / len, dy / len), len))
    } else {
        None
    }
}

#[inline]
fn eval_cubic(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    t: f64,
) -> (f64, f64) {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    let b0 = mt2 * mt;
    let b1 = 3.0 * mt2 * t;
    let b2 = 3.0 * mt * t2;
    let b3 = t2 * t;
    (
        b0 * p0.0 + b1 * p1.0 + b2 * p2.0 + b3 * p3.0,
        b0 * p0.1 + b1 * p1.1 + b2 * p2.1 + b3 * p3.1,
    )
}

#[inline]
fn eval_cubic_d1(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    t: f64,
) -> (f64, f64) {
    let mt = 1.0 - t;
    let a = 3.0 * mt * mt;
    let b = 6.0 * mt * t;
    let c = 3.0 * t * t;
    (
        a * (p1.0 - p0.0) + b * (p2.0 - p1.0) + c * (p3.0 - p2.0),
        a * (p1.1 - p0.1) + b * (p2.1 - p1.1) + c * (p3.1 - p2.1),
    )
}

#[inline]
fn eval_cubic_d2(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    t: f64,
) -> (f64, f64) {
    let mt = 1.0 - t;
    let a = 6.0 * mt;
    let b = 6.0 * t;
    (
        a * (p2.0 - 2.0 * p1.0 + p0.0) + b * (p3.0 - 2.0 * p2.0 + p1.0),
        a * (p2.1 - 2.0 * p1.1 + p0.1) + b * (p3.1 - 2.0 * p2.1 + p1.1),
    )
}

#[inline]
fn newton_project_cubic(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    pt: (f64, f64),
    u: f64,
) -> f64 {
    let q = eval_cubic(p0, p1, p2, p3, u);
    let q1 = eval_cubic_d1(p0, p1, p2, p3, u);
    let q2 = eval_cubic_d2(p0, p1, p2, p3, u);
    let dx = q.0 - pt.0;
    let dy = q.1 - pt.1;
    let num = dx * q1.0 + dy * q1.1;
    let den = q1.0 * q1.0 + q1.1 * q1.1 + dx * q2.0 + dy * q2.1;
    if den.abs() > 1e-12 {
        (u - num / den).clamp(0.0, 1.0)
    } else {
        u
    }
}

/// Schneider's closed-form G1 linear least-squares cubic Bezier fitter with 2 Newton
/// reparameterization passes and exact quantized error verification `<= eps`.
fn fit_cubic_g1(
    pts: &[(f64, f64)],
    t_start: (f64, f64),
    t_end: (f64, f64),
    eps: f64,
    dec: u32,
    u_buf: &mut Vec<f64>,
) -> Option<((f64, f64), (f64, f64))> {
    let k_len = pts.len();
    if k_len < 3 {
        return None;
    }
    let p0 = pts[0];
    let p3 = pts[k_len - 1];
    let chord_len = (p3.0 - p0.0).hypot(p3.1 - p0.1);
    if chord_len < 1e-6 {
        return None;
    }

    // Chord-length parameterization
    u_buf.clear();
    u_buf.push(0.0);
    let mut arc_len = 0.0;
    for k in 1..k_len {
        arc_len += (pts[k].0 - pts[k - 1].0).hypot(pts[k].1 - pts[k - 1].1);
        u_buf.push(arc_len);
    }
    if arc_len < 1e-6 {
        return None;
    }
    let inv_arc = 1.0 / arc_len;
    for u in u_buf.iter_mut() {
        *u *= inv_arc;
    }
    u_buf[k_len - 1] = 1.0;

    // Right tangent points inward from P3 toward P2
    let t1 = t_start;
    let t2 = (-t_end.0, -t_end.1);

    let solve_handles = |us: &[f64]| -> Option<((f64, f64), (f64, f64))> {
        let mut c00 = 0.0;
        let mut c01 = 0.0;
        let mut c11 = 0.0;
        let mut x0 = 0.0;
        let mut x1 = 0.0;

        for k in 1..(k_len - 1) {
            let u = us[k];
            let mt = 1.0 - u;
            let b0 = mt * mt * mt;
            let b1 = 3.0 * mt * mt * u;
            let b2 = 3.0 * mt * u * u;
            let b3 = u * u * u;

            let a1x = b1 * t1.0;
            let a1y = b1 * t1.1;
            let a2x = b2 * t2.0;
            let a2y = b2 * t2.1;

            c00 += a1x * a1x + a1y * a1y;
            c01 += a1x * a2x + a1y * a2y;
            c11 += a2x * a2x + a2y * a2y;

            let rx = pts[k].0 - (b0 + b1) * p0.0 - (b2 + b3) * p3.0;
            let ry = pts[k].1 - (b0 + b1) * p0.1 - (b2 + b3) * p3.1;
            x0 += rx * a1x + ry * a1y;
            x1 += rx * a2x + ry * a2y;
        }

        let det = c00 * c11 - c01 * c01;
        let (mut alpha1, mut alpha2) = if det.abs() > 1e-12 {
            ((c11 * x0 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det)
        } else {
            (chord_len / 3.0, chord_len / 3.0)
        };

        // Fallback to Wu/Barsky heuristic if degenerate; reject loops / negative handles
        if alpha1 <= 1e-6 || alpha2 <= 1e-6 {
            let d = chord_len / 3.0;
            alpha1 = d;
            alpha2 = d;
        }
        let max_alpha = 1.25 * arc_len;
        if alpha1 > max_alpha || alpha2 > max_alpha || !alpha1.is_finite() || !alpha2.is_finite() {
            return None;
        }
        Some((
            (p0.0 + alpha1 * t1.0, p0.1 + alpha1 * t1.1),
            (p3.0 + alpha2 * t2.0, p3.1 + alpha2 * t2.1),
        ))
    };

    let mut handles = solve_handles(u_buf)?;
    let eps2 = eps * eps;

    // Fast-fail midpoint check BEFORE running expensive Newton iterations!
    {
        let mid = k_len / 2;
        let qm = eval_cubic(p0, handles.0, handles.1, p3, u_buf[mid]);
        let dx = qm.0 - pts[mid].0;
        let dy = qm.1 - pts[mid].1;
        if dx * dx + dy * dy > 25.0 * eps2 {
            return None;
        }
    }

    // Up to 2 Newton-Raphson reparameterization passes (early exit after 1 pass when already well within `eps`!)
    for pass in 0..2 {
        let (p1, p2) = handles;
        let mut max_d2 = 0.0f64;
        for k in 1..(k_len - 1) {
            let u = newton_project_cubic(p0, p1, p2, p3, pts[k], u_buf[k]);
            u_buf[k] = u;
            if pass == 0 {
                let q = eval_cubic(p0, p1, p2, p3, u);
                let dx = q.0 - pts[k].0;
                let dy = q.1 - pts[k].1;
                max_d2 = max_d2.max(dx * dx + dy * dy);
            }
        }
        if pass == 0 && max_d2 > 16.0 * eps2 {
            return None;
        }
        handles = solve_handles(u_buf)?;
        if pass == 0 && max_d2 <= 0.64 * eps2 {
            break;
        }
    }

    // Quantize control points to serialized decimal precision BEFORE final Hausdorff verification!
    let p1 = (round_dec(handles.0.0, dec), round_dec(handles.0.1, dec));
    let p2 = (round_dec(handles.1.0, dec), round_dec(handles.1.1, dec));
    let p0_q = (round_dec(p0.0, dec), round_dec(p0.1, dec));
    let p3_q = (round_dec(p3.0, dec), round_dec(p3.1, dec));

    let mut prev_u = 0.0;
    for k in 1..(k_len - 1) {
        let u = newton_project_cubic(p0_q, p1, p2, p3_q, pts[k], u_buf[k]);
        if u < prev_u - 0.08 {
            return None; // Reject self-folding / non-monotonic parameterization
        }
        prev_u = u;
        let q = eval_cubic(p0_q, p1, p2, p3_q, u);
        let dx = q.0 - pts[k].0;
        let dy = q.1 - pts[k].1;
        if dx * dx + dy * dy > eps2 {
            return None;
        }
    }

    // Reverse check only when handles are large enough to potentially bow outside the control polygon
    let h1 = (p1.0 - p0_q.0).hypot(p1.1 - p0_q.1);
    let h2 = (p2.0 - p3_q.0).hypot(p2.1 - p3_q.1);
    if h1 > 0.6 * arc_len || h2 > 0.6 * arc_len {
        for &t in &[0.25, 0.5, 0.75] {
            let q = eval_cubic(p0_q, p1, p2, p3_q, t);
            let mut min_d2 = f64::INFINITY;
            for w in pts.windows(2) {
                let d2 = pt_seg_dist_sq(q.0, q.1, w[0].0, w[0].1, w[1].0, w[1].1);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 > eps2 {
                return None;
            }
        }
    }

    Some((p1, p2))
}

/// Curvature-Constrained Optimal 1D Dynamic-Programming Cubic Bezier Fitter.
/// Splits at sharp corners (`> 25 deg`), solves minimum byte-weighted cost (`L` = 1, `C` = 3)
/// over each smooth span under strict error `<= eps`, and returns `Some(new_ops)` ONLY when
/// strictly shorter in serialized PDF bytes!
fn simplify_subpath_curvature_dp(
    ops: &[PathOp],
    eps: f64,
    is_fill: bool,
    dec: u32,
) -> Option<Vec<PathOp>> {
    if ops.len() < 7 || eps <= 1e-6 || !eps.is_finite() {
        return None;
    }
    let Some(&PathOp::M(sx, sy)) = ops.first() else {
        return None;
    };

    let had_h = matches!(ops.last(), Some(PathOp::H));
    let body_end = if had_h { ops.len() - 1 } else { ops.len() };
    let body = &ops[1..body_end];
    if body.len() < 6 {
        return None;
    }

    // 1. Extract segment geometry (exact analytical derivatives for `C`, chord directions for `L`)
    let mut segs: Vec<SegGeom> = Vec::with_capacity(body.len());
    let mut cur = (sx, sy);
    for &op in body {
        match op {
            PathOp::L(x, y) => {
                let Some((t, len)) = norm_vec(x - cur.0, y - cur.1) else {
                    continue; // drop zero-length degenerate segment
                };
                segs.push(SegGeom {
                    op,
                    p0: cur,
                    t_in: t,
                    t_out: t,
                    len,
                    is_cubic: false,
                });
                cur = (x, y);
            }
            PathOp::C(x1, y1, x2, y2, x3, y3) => {
                let t_in = norm_vec(x1 - cur.0, y1 - cur.1)
                    .or_else(|| norm_vec(x2 - cur.0, y2 - cur.1))
                    .or_else(|| norm_vec(x3 - cur.0, y3 - cur.1));
                let t_out = norm_vec(x3 - x2, y3 - y2)
                    .or_else(|| norm_vec(x3 - x1, y3 - y1))
                    .or_else(|| norm_vec(x3 - cur.0, y3 - cur.1));
                let (Some((ti, _)), Some((to, _))) = (t_in, t_out) else {
                    continue;
                };
                let c_len = (x1 - cur.0).hypot(y1 - cur.1)
                    + (x2 - x1).hypot(y2 - y1)
                    + (x3 - x2).hypot(y3 - y2);
                segs.push(SegGeom {
                    op,
                    p0: cur,
                    t_in: ti,
                    t_out: to,
                    len: c_len,
                    is_cubic: true,
                });
                cur = (x3, y3);
            }
            _ => return None,
        }
    }

    let m = segs.len();
    if m < 6 {
        return None;
    }

    // 2. Partition into maximal smooth spans split at sharp corners (> 25 deg, cos(25 deg) = 0.9063078)
    //    and preserve long straight `L` edges (> 8*eps) adjacent to curves!
    const COS_CORNER: f64 = 0.906_307_787;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut sp_start = 0usize;
    for k in 1..m {
        let prev = segs[k - 1];
        let next = segs[k];
        let dot = prev.t_out.0 * next.t_in.0 + prev.t_out.1 * next.t_in.1;
        let sharp_corner = dot < COS_CORNER;
        let long_straight_join = (prev.is_cubic != next.is_cubic)
            && ((!prev.is_cubic && prev.len > 8.0 * eps)
                || (!next.is_cubic && next.len > 8.0 * eps));
        if sharp_corner || long_straight_join {
            spans.push((sp_start, k));
            sp_start = k;
        }
    }
    spans.push((sp_start, m));

    let mut out_ops: Vec<PathOp> = Vec::with_capacity(m + 2);
    out_ops.push(PathOp::M(sx, sy));
    let mut simplified_any = false;

    let mut sample_pts: Vec<(f64, f64)> = Vec::with_capacity(128);
    let mut u_buf: Vec<f64> = Vec::with_capacity(128);

    for (a, b) in spans {
        let len = b - a;
        if len < 2 {
            for s in &segs[a..b] {
                out_ops.push(s.op);
            }
            continue;
        }

        // Build per-node exact/smooth unit tangents `tangents[0..=len]` and dense sample offsets
        let mut tangents: Vec<(f64, f64)> = Vec::with_capacity(len + 1);
        for k in 0..=len {
            if k == 0 {
                // Start tangent: exact for cubic, 3-point quadratic parabola estimate for polyline
                let t = if segs[a].is_cubic || len < 2 {
                    segs[a].t_in
                } else {
                    let s0 = segs[a];
                    let s1 = segs[a + 1];
                    let d1 = s0.len;
                    let d2 = s1.len;
                    let tx = ((2.0 * d1 + d2) * s0.t_in.0 - d1 * s1.t_in.0) / (d1 + d2);
                    let ty = ((2.0 * d1 + d2) * s0.t_in.1 - d1 * s1.t_in.1) / (d1 + d2);
                    match norm_vec(tx, ty) {
                        Some((u, _)) if u.0 * s0.t_in.0 + u.1 * s0.t_in.1 > 0.866 => u,
                        _ => s0.t_in,
                    }
                };
                tangents.push(t);
            } else if k == len {
                let s_last = segs[b - 1];
                let t = if s_last.is_cubic || len < 2 {
                    s_last.t_out
                } else {
                    let s_prev = segs[b - 2];
                    let d1 = s_prev.len;
                    let d2 = s_last.len;
                    let tx = ((2.0 * d2 + d1) * s_last.t_out.0 - d2 * s_prev.t_out.0) / (d1 + d2);
                    let ty = ((2.0 * d2 + d1) * s_last.t_out.1 - d2 * s_prev.t_out.1) / (d1 + d2);
                    match norm_vec(tx, ty) {
                        Some((u, _)) if u.0 * s_last.t_out.0 + u.1 * s_last.t_out.1 > 0.866 => u,
                        _ => s_last.t_out,
                    }
                };
                tangents.push(t);
            } else {
                let prev = segs[a + k - 1];
                let next = segs[a + k];
                let tx = prev.t_out.0 + next.t_in.0;
                let ty = prev.t_out.1 + next.t_in.1;
                let t = norm_vec(tx, ty).map(|(u, _)| u).unwrap_or(next.t_in);
                tangents.push(t);
            }
        }

        // Pre-sample the entire smooth span into a flat array with node-to-sample-index mapping!
        let mut span_samples: Vec<(f64, f64)> = Vec::with_capacity(len * 4 + 1);
        let mut node_sample_idx: Vec<usize> = Vec::with_capacity(len + 1);
        span_samples.push(segs[a].p0);
        node_sample_idx.push(0);

        for s in &segs[a..b] {
            match s.op {
                PathOp::C(x1, y1, x2, y2, x3, y3) => {
                    span_samples.push(eval_cubic(s.p0, (x1, y1), (x2, y2), (x3, y3), 0.25));
                    span_samples.push(eval_cubic(s.p0, (x1, y1), (x2, y2), (x3, y3), 0.50));
                    span_samples.push(eval_cubic(s.p0, (x1, y1), (x2, y2), (x3, y3), 0.75));
                    span_samples.push((x3, y3));
                }
                PathOp::L(x, y) => {
                    if s.len > 2.0 * eps {
                        span_samples.push(((s.p0.0 + x) * 0.5, (s.p0.1 + y) * 0.5));
                    }
                    span_samples.push((x, y));
                }
                _ => {}
            }
            node_sample_idx.push(span_samples.len() - 1);
        }

        // Precompute per-segment turning angle for fast DP early exit (> 150 deg = 2.62 rad)
        let mut seg_turn: Vec<f64> = Vec::with_capacity(len);
        for k in 0..len {
            let t0 = tangents[k];
            let t1 = tangents[k + 1];
            let dot = (t0.0 * t1.0 + t0.1 * t1.1).clamp(-1.0, 1.0);
            seg_turn.push(dot.acos());
        }

        // 3. Solve 1D Dynamic Program minimizing byte-weighted cost (`L` = 1, `C` = 3)
        const MAX_JUMP: usize = 48;
        const INF_COST: u32 = u32::MAX / 4;
        let mut dp_cost = vec![INF_COST; len + 1];
        let mut dp_prev: Vec<(usize, PathOp)> = vec![(0, PathOp::H); len + 1];
        dp_cost[0] = 0;

        let eps2 = eps * eps;
        for i in 0..len {
            let base_cost = dp_cost[i];
            if base_cost >= INF_COST {
                continue;
            }
            // Baseline single-step transition (original op, zero error)
            let orig_seg = segs[a + i];
            let step_cost = if orig_seg.is_cubic { 3 } else { 1 };
            if base_cost + step_cost < dp_cost[i + 1] {
                dp_cost[i + 1] = base_cost + step_cost;
                dp_prev[i + 1] = (i, orig_seg.op);
            }

            // Multi-segment jumps i -> j (j >= i + 2)
            let s_start = node_sample_idx[i];
            let p_start = span_samples[s_start];
            let mut cum_turn = seg_turn[i];
            let max_j = (i + MAX_JUMP).min(len);

            for j in (i + 2)..=max_j {
                cum_turn += seg_turn[j - 1];
                if cum_turn > 2.62 {
                    break; // > 150 deg cumulative turn — single cubic cannot fit accurately
                }

                // Skip if neither a line (cost 1) nor a cubic (cost 3) can beat existing dp_cost[j]
                if base_cost + 1 >= dp_cost[j] {
                    continue;
                }

                let s_end = node_sample_idx[j];
                let p_end = span_samples[s_end];

                // Option A: Single straight line `L(p_end)` (cost = 1)
                let mut line_ok = true;
                for &pt in &span_samples[(s_start + 1)..s_end] {
                    if pt_seg_dist_sq(pt.0, pt.1, p_start.0, p_start.1, p_end.0, p_end.1) > eps2 {
                        line_ok = false;
                        break;
                    }
                }
                if line_ok {
                    dp_cost[j] = base_cost + 1;
                    dp_prev[j] = (i, PathOp::L(p_end.0, p_end.1));
                    continue;
                }

                // Option B: Single G1 cubic Bezier `C(c1, c2, p_end)` (cost = 3)
                if base_cost + 3 < dp_cost[j] {
                    sample_pts.clear();
                    sample_pts.extend_from_slice(&span_samples[s_start..=s_end]);
                    if let Some((c1, c2)) = fit_cubic_g1(
                        &sample_pts,
                        tangents[i],
                        tangents[j],
                        eps,
                        dec,
                        &mut u_buf,
                    ) {
                        dp_cost[j] = base_cost + 3;
                        dp_prev[j] = (i, PathOp::C(c1.0, c1.1, c2.0, c2.1, p_end.0, p_end.1));
                    }
                }
            }
        }

        // Reconstruct optimal path for span [a..b]
        let mut rev_ops: Vec<PathOp> = Vec::new();
        let mut cur_node = len;
        while cur_node > 0 {
            let (prev_node, op) = dp_prev[cur_node];
            rev_ops.push(op);
            cur_node = prev_node;
        }
        rev_ops.reverse();
        if rev_ops.len() < len {
            simplified_any = true;
        }
        out_ops.extend(rev_ops);
    }

    if !simplified_any {
        return None;
    }

    if had_h {
        out_ops.push(PathOp::H);
    }

    // Strict serialized-byte guard: ONLY accept if strictly shorter than original subpath!
    let mut orig_buf = Vec::with_capacity(ops.len() * 24);
    emit_raw_subpath(&mut orig_buf, ops, is_fill, dec);
    let mut new_buf = Vec::with_capacity(out_ops.len() * 24);
    emit_raw_subpath(&mut new_buf, &out_ops, is_fill, dec);

    if new_buf.len() < orig_buf.len() {
        Some(out_ops)
    } else {
        None
    }
}

// ============================================================================
// Algorithm 4: TIVS-Type3 Canonicalization, Baseline Alignment & Font Synthesis
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn register_shape_candidate(
    paint: PaintKind,
    orig_subpaths: Vec<Vec<PathOp>>,
    bbox: BBox,
    raw_bytes: usize,
    ctm_scale: f64,
    lossless: bool,
    shape_table: &mut HashMap<[u8; 32], ShapeRecord>,
    hash_buf: &mut Vec<u8>,
) -> CandidateInstance {
    // Anchor at `(bbox.min_x, bbox.max_y)` so glyphs on the same horizontal baseline already share ~equal y!
    let ax = bbox.min_x;
    let ay = bbox.max_y;
    let q_step = if lossless { 0.002 } else { 0.02 };
    let inv_q = 1.0 / q_step;

    // Canonical subpath order WITHOUT allocating `Vec<Vec<PathOp>>` on 97% cache hits!
    let mut sub_order: Vec<((i64, i64, usize), usize)> = Vec::with_capacity(orig_subpaths.len());
    for (sidx, sp) in orig_subpaths.iter().enumerate() {
        let mut s_min_x = f64::INFINITY;
        let mut s_min_y = f64::INFINITY;
        for &op in sp {
            match op {
                PathOp::M(x, y) | PathOp::L(x, y) | PathOp::Re(x, y, _, _) => {
                    s_min_x = s_min_x.min(x - ax);
                    s_min_y = s_min_y.min(y - ay);
                }
                PathOp::C(x1, y1, x2, y2, x3, y3) => {
                    s_min_x = s_min_x.min(x1 - ax).min(x2 - ax).min(x3 - ax);
                    s_min_y = s_min_y.min(y1 - ay).min(y2 - ay).min(y3 - ay);
                }
                PathOp::H => {}
            }
        }
        let sort_key = (
            (s_min_x * inv_q).round() as i64,
            (s_min_y * inv_q).round() as i64,
            sp.len(),
        );
        sub_order.push((sort_key, sidx));
    }

    if paint.is_fill() && sub_order.len() > 1 {
        sub_order.sort_by_key(|(k, _)| *k);
    }

    // Single-slice BLAKE3 hash directly from shifted `orig_subpaths` (ZERO intermediate Vec<PathOp> allocs!)
    hash_buf.clear();
    let p_tag: u8 = match paint {
        PaintKind::FillNonZero => 1,
        PaintKind::FillEvenOdd => 2,
        PaintKind::Stroke => 3,
    };
    hash_buf.push(p_tag);
    hash_buf.extend_from_slice(&(sub_order.len() as u32).to_le_bytes());

    for &(_, sidx) in &sub_order {
        let sp = &orig_subpaths[sidx];
        hash_buf.extend_from_slice(&(sp.len() as u32).to_le_bytes());
        for &op in sp {
            match op {
                PathOp::M(x, y) => {
                    hash_buf.push(b'm');
                    hash_buf.extend_from_slice(&(((x - ax) * inv_q).round() as i32).to_le_bytes());
                    hash_buf.extend_from_slice(&(((y - ay) * inv_q).round() as i32).to_le_bytes());
                }
                PathOp::L(x, y) => {
                    hash_buf.push(b'l');
                    hash_buf.extend_from_slice(&(((x - ax) * inv_q).round() as i32).to_le_bytes());
                    hash_buf.extend_from_slice(&(((y - ay) * inv_q).round() as i32).to_le_bytes());
                }
                PathOp::C(x1, y1, x2, y2, x3, y3) => {
                    hash_buf.push(b'c');
                    for (vx, vy) in [(x1 - ax, y1 - ay), (x2 - ax, y2 - ay), (x3 - ax, y3 - ay)] {
                        hash_buf.extend_from_slice(&((vx * inv_q).round() as i32).to_le_bytes());
                        hash_buf.extend_from_slice(&((vy * inv_q).round() as i32).to_le_bytes());
                    }
                }
                PathOp::H => {
                    hash_buf.push(b'h');
                }
                PathOp::Re(x, y, w, h) => {
                    hash_buf.push(b'r');
                    for v in [x - ax, y - ay, w, h] {
                        hash_buf.extend_from_slice(&((v * inv_q).round() as i32).to_le_bytes());
                    }
                }
            }
        }
    }

    // Fast 4-lane 256-bit deterministic avalanche hash (~15 ns vs 250 ns for blake3 on 4,697 glyphs!)
    let hash = fast_hash_256(hash_buf);
    if let Some(rec) = shape_table.get_mut(&hash) {
        rec.freq += 1;
        rec.total_raw_bytes += raw_bytes;
        if ctm_scale > 0.0 {
            rec.max_ctm_scale = rec.max_ctm_scale.max(ctm_scale);
        } else {
            rec.ctm_all_known = false;
        }
    } else {
        // Only materialize canonical shifted subpaths on cache miss (~3% of calls!)
        let mut canonical_subs = Vec::with_capacity(sub_order.len());
        for &(_, sidx) in &sub_order {
            let sp = &orig_subpaths[sidx];
            let mut rel = Vec::with_capacity(sp.len());
            for &op in sp {
                match op {
                    PathOp::M(x, y) => rel.push(PathOp::M(x - ax, y - ay)),
                    PathOp::L(x, y) => rel.push(PathOp::L(x - ax, y - ay)),
                    PathOp::C(x1, y1, x2, y2, x3, y3) => rel.push(PathOp::C(
                        x1 - ax,
                        y1 - ay,
                        x2 - ax,
                        y2 - ay,
                        x3 - ax,
                        y3 - ay,
                    )),
                    PathOp::H => rel.push(PathOp::H),
                    PathOp::Re(x, y, w, h) => rel.push(PathOp::Re(x - ax, y - ay, w, h)),
                }
            }
            canonical_subs.push(rel);
        }
        shape_table.insert(
            hash,
            ShapeRecord {
                paint,
                rel_subpaths: canonical_subs,
                freq: 1,
                total_raw_bytes: raw_bytes,
                max_ctm_scale: ctm_scale,
                ctm_all_known: ctm_scale > 0.0,
            },
        );
    }

    CandidateInstance {
        hash,
        anchor_x: ax,
        anchor_y: ay,
        orig_subpaths,
    }
}

struct Type3FontBuilt {
    res_name: Vec<u8>,
    font_obj_id: ObjectId,
}

#[derive(Clone, Copy)]
struct GlyphPlacementSpec {
    font_idx: usize,
    code: u8,
    width: f64,
    shift_x: f64,
    shift_y: f64,
}

struct Type3Plan {
    fonts: Vec<Type3FontBuilt>,
    glyph_map: HashMap<[u8; 32], GlyphPlacementSpec>,
}

fn synthesize_type3_fonts(
    doc: &mut Document,
    shape_table: &HashMap<[u8; 32], ShapeRecord>,
    stream_plans: &BTreeMap<ObjectId, Vec<BlockPlan>>,
    page_content_map: &[(ObjectId, Vec<ObjectId>)],
    lossless: bool,
    ultra_flate: bool,
    stats: &mut VectorOptStats,
) -> Option<Type3Plan> {
    if shape_table.is_empty() {
        return None;
    }

    let cp_dec = if lossless { 3 } else { 2 };

    // 1. Select strictly profitable shapes: freq >= 2 AND freq * raw > charproc + freq * 14 + 50
    let mut selected: Vec<([u8; 32], usize, usize)> = Vec::new(); // (hash, est_saved, freq)
    let mut total_est_saved = 0usize;
    let mut scratch = Vec::with_capacity(512);

    for (&hash, rec) in shape_table {
        if rec.freq < 2 {
            continue;
        }
        scratch.clear();
        format_charproc_bytes(&mut scratch, &rec.rel_subpaths, rec.paint, 0.0, 0.0, 0.0, cp_dec);
        let cp_len = scratch.len();
        let cost = cp_len + rec.freq * 14 + 50;
        if rec.total_raw_bytes > cost {
            let saved = rec.total_raw_bytes - cost;
            selected.push((hash, saved, rec.freq));
            total_est_saved += saved;
        }
    }

    // Require enough total document-level savings to pay for Type 3 Font dict + Encoding + ToUnicode
    if selected.is_empty() || total_est_saved < 500 {
        return None;
    }

    // Sort by bytes saved descending (tie-break by hash for deterministic output)
    selected.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let num_glyphs = selected.len();
    let mut hash_to_gid: HashMap<[u8; 32], usize> = HashMap::with_capacity(num_glyphs);
    for (gid, &(h, _, _)) in selected.iter().enumerate() {
        hash_to_gid.insert(h, gid);
    }

    // 2. Maximum-Spanning-Tree Baseline Alignment Solver (`shift_y[gid]`)
    let shift_y = solve_baseline_alignment(num_glyphs, &hash_to_gid, stream_plans);

    // 3. Bilinear Horizontal Metric Factorization: recover true typographic left sidebearings
    //    `shift_x[gid]` AND advance widths `widths[gid]` from `dx(u, v) = A_u + L_v - L_u`!
    let (shift_x, widths) =
        solve_horizontal_metrics(num_glyphs, &hash_to_gid, &shift_y, stream_plans, lossless);

    // 4. Collect existing font names across all pages to guarantee globally collision-free `/FV0`, `/FV1`, ...
    let existing_font_names = collect_all_existing_resource_names(doc, page_content_map, b"Font");

    // Ensure `doc.max_id` is strictly >= max existing object id before adding new objects
    let max_existing = doc.objects.keys().map(|&(id, _)| id).max().unwrap_or(0);
    if doc.max_id < max_existing {
        doc.max_id = max_existing;
    }

    // 5. Partition selected glyphs into Type 3 fonts (up to 218 glyphs per font)
    let per_font = SAFE_GLYPH_CODES.len();
    let mut fonts = Vec::new();
    let mut glyph_map: HashMap<[u8; 32], GlyphPlacementSpec> = HashMap::with_capacity(num_glyphs);
    let mut next_name_idx = 0usize;

    for chunk in selected.chunks(per_font) {
        let font_idx = fonts.len();
        let res_name = pick_unique_res_name(b"FV", &existing_font_names, &mut next_name_idx);

        let mut charprocs_dict = Dictionary::new();
        let mut differences: Vec<Object> = Vec::new();
        let mut used_codes: Vec<u8> = Vec::with_capacity(chunk.len());
        let mut code_to_width: HashMap<u8, f64> = HashMap::with_capacity(chunk.len());
        let mut font_bbox = BBox::empty();

        let mut prev_code: Option<u8> = None;

        for (slot, &(hash, _, _)) in chunk.iter().enumerate() {
            let gid = hash_to_gid[&hash];
            let code = SAFE_GLYPH_CODES[slot];
            let sx = shift_x[gid];
            let sy = shift_y[gid];
            let w_f64 = widths[gid];
            // Quantize width through f32 so emitted `/Widths` matches our f64 cursor exactly!
            let w_exact = (w_f64 as f32) as f64;

            let rec = &shape_table[&hash];

            // Optional Curvature-DP simplification ONCE per unique Type 3 glyph (`!lossless` only!)
            let simp_subs_owned: Option<Vec<Vec<PathOp>>> =
                if !lossless && rec.ctm_all_known && rec.max_ctm_scale > 0.0 {
                    let any_long = rec.rel_subpaths.iter().any(|sp| count_segs(sp) >= 6);
                    if any_long {
                        let mut changed = false;
                        let mut out_subs = Vec::with_capacity(rec.rel_subpaths.len());
                        for sp in &rec.rel_subpaths {
                            if count_segs(sp) >= 6 {
                                let eps = compute_curvature_eps(subpath_bbox(sp), rec.max_ctm_scale);
                                if let Some(simp) =
                                    simplify_subpath_curvature_dp(sp, eps, rec.paint.is_fill(), cp_dec)
                                {
                                    out_subs.push(simp);
                                    changed = true;
                                    continue;
                                }
                            }
                            out_subs.push(sp.clone());
                        }
                        if changed { Some(out_subs) } else { None }
                    } else {
                        None
                    }
                } else {
                    None
                };
            let subs_to_emit: &[Vec<PathOp>] = simp_subs_owned
                .as_deref()
                .unwrap_or(&rec.rel_subpaths);

            // Update font union bbox with shifted coordinates
            for sp in subs_to_emit {
                for &op in sp {
                    match op {
                        PathOp::M(x, y) | PathOp::L(x, y) => font_bbox.include_pt(x + sx, y + sy),
                        PathOp::C(x1, y1, x2, y2, x3, y3) => {
                            font_bbox.include_pt(x1 + sx, y1 + sy);
                            font_bbox.include_pt(x2 + sx, y2 + sy);
                            font_bbox.include_pt(x3 + sx, y3 + sy);
                        }
                        PathOp::Re(x, y, w, h) => {
                            font_bbox.include_pt(x + sx, y + sy);
                            font_bbox.include_pt(x + w + sx, y + h + sy);
                        }
                        PathOp::H => {}
                    }
                }
            }

            // Format and optionally Flate-compress CharProc stream
            let mut cp_raw = Vec::with_capacity(256);
            format_charproc_bytes(
                &mut cp_raw,
                subs_to_emit,
                rec.paint,
                w_exact,
                sx,
                sy,
                cp_dec,
            );
            let cp_id = add_compact_stream(doc, cp_raw, ultra_flate);

            let gname = format!("g{slot}").into_bytes();
            charprocs_dict.set(gname.clone(), Object::Reference(cp_id));

            if prev_code.map_or(true, |pc| pc.wrapping_add(1) != code) {
                differences.push(Object::Integer(code as i64));
            }
            differences.push(Object::Name(gname));
            prev_code = Some(code);

            used_codes.push(code);
            code_to_width.insert(code, w_exact);

            glyph_map.insert(
                hash,
                GlyphPlacementSpec {
                    font_idx,
                    code,
                    width: w_exact,
                    shift_x: sx,
                    shift_y: sy,
                },
            );
        }

        let first_char = *used_codes.first().unwrap();
        let last_char = *used_codes.last().unwrap();

        let mut widths_arr = Vec::with_capacity((last_char - first_char) as usize + 1);
        for c in first_char..=last_char {
            let w = code_to_width.get(&c).copied().unwrap_or(0.0);
            if (w - w.round()).abs() < 1e-6 {
                widths_arr.push(Object::Integer(w.round() as i64));
            } else {
                widths_arr.push(Object::Real(w as f32));
            }
        }

        // Build zero-character `/ToUnicode` CMap (chunked <= 100 entries per beginbfchar per ISO 32000-1)
        let tu_raw = build_empty_tounicode_cmap(&used_codes);
        let tu_id = add_compact_stream(doc, tu_raw, ultra_flate);

        let mut enc_dict = Dictionary::new();
        enc_dict.set("Type", Object::Name(b"Encoding".to_vec()));
        enc_dict.set("Differences", Object::Array(differences));

        let fb_llx = if font_bbox.min_x.is_finite() {
            font_bbox.min_x.floor() as i64 - 1
        } else {
            0
        };
        let fb_lly = if font_bbox.min_y.is_finite() {
            font_bbox.min_y.floor() as i64 - 1
        } else {
            0
        };
        let fb_urx = if font_bbox.max_x.is_finite() {
            font_bbox.max_x.ceil() as i64 + 1
        } else {
            0
        };
        let fb_ury = if font_bbox.max_y.is_finite() {
            font_bbox.max_y.ceil() as i64 + 1
        } else {
            0
        };

        let mut font_dict = Dictionary::new();
        font_dict.set("Type", Object::Name(b"Font".to_vec()));
        font_dict.set("Subtype", Object::Name(b"Type3".to_vec()));
        font_dict.set(
            "FontBBox",
            Object::Array(vec![
                Object::Integer(fb_llx),
                Object::Integer(fb_lly),
                Object::Integer(fb_urx),
                Object::Integer(fb_ury),
            ]),
        );
        font_dict.set(
            "FontMatrix",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(0),
            ]),
        );
        font_dict.set("CharProcs", Object::Dictionary(charprocs_dict));
        font_dict.set("Encoding", Object::Dictionary(enc_dict));
        font_dict.set("FirstChar", Object::Integer(first_char as i64));
        font_dict.set("LastChar", Object::Integer(last_char as i64));
        font_dict.set("Widths", Object::Array(widths_arr));
        font_dict.set("ToUnicode", Object::Reference(tu_id));

        let font_obj_id = doc.add_object(Object::Dictionary(font_dict));
        fonts.push(Type3FontBuilt {
            res_name,
            font_obj_id,
        });

        stats.type3_fonts_created += 1;
        stats.type3_glyphs_defined += chunk.len();
    }

    Some(Type3Plan { fonts, glyph_map })
}

// Prefer the smallest displacement on a tie. A tied bin can move every
// glyph downstream of a spanning-tree edge, changing both the text and font.
fn modal_offset(bins: HashMap<i64, (usize, f64)>) -> Option<(usize, f64)> {
    use std::cmp::Reverse;
    bins.into_iter()
        .max_by_key(|&(bin, (count, _))| (count, Reverse(bin.unsigned_abs()), Reverse(bin)))
        .map(|(_, value)| value)
}

/// Solves for per-glyph vertical CharProc origin shifts `shift_y[g]` so horizontally adjacent
/// glyphs (including descenders `p, g, y`, round overshoots `a, o, e`, and dots of `i`/`j`)
/// sit on the EXACT same `y` baseline (`y' = anchor_y - shift_y[g]`), maximizing single-line `TJ` runs.
fn solve_baseline_alignment(
    num_glyphs: usize,
    hash_to_gid: &HashMap<[u8; 32], usize>,
    stream_plans: &BTreeMap<ObjectId, Vec<BlockPlan>>,
) -> Vec<f64> {
    // Pairwise dy observations: (u < v) -> map of quantized_dy_001 -> (count, sum_dy)
    let mut pair_obs: HashMap<(usize, usize), HashMap<i64, (usize, f64)>> = HashMap::new();

    for plans in stream_plans.values() {
        for plan in plans {
            let BlockPlan::General { candidates, .. } = plan else {
                continue;
            };
            if candidates.len() < 2 {
                continue;
            }
            for win in candidates.windows(2) {
                let (a, b) = (&win[0], &win[1]);
                let (Some(&ga), Some(&gb)) = (hash_to_gid.get(&a.hash), hash_to_gid.get(&b.hash))
                else {
                    continue;
                };
                if ga == gb {
                    continue;
                }
                let dx = b.anchor_x - a.anchor_x;
                let dy = b.anchor_y - a.anchor_y;
                if dx > -5.0 && dx < 45.0 && dy.abs() < 25.0 {
                    let (u, v, signed_dy) = if ga < gb {
                        (ga, gb, dy)
                    } else {
                        (gb, ga, -dy)
                    };
                    let bin = (signed_dy * 100.0).round() as i64;
                    let entry = pair_obs
                        .entry((u, v))
                        .or_default()
                        .entry(bin)
                        .or_insert((0, 0.0));
                    entry.0 += 1;
                    entry.1 += signed_dy;
                }
            }
        }
    }

    // Extract best modal edge per pair (u, v): (weight, u, v, dy_v_minus_u)
    let mut edges: Vec<(usize, usize, usize, f64)> = Vec::new();
    for ((u, v), bins) in pair_obs {
        let total: usize = bins.values().map(|v| v.0).sum();
        let Some((best_cnt, best_sum)) = modal_offset(bins) else { continue };
        // Accept edge if modal offset dominates (>= 50% of pair occurrences)
        if best_cnt * 2 >= total {
            edges.push((best_cnt, u, v, best_sum / (best_cnt as f64)));
        }
    }

    // Sort highest-weight edges first -> Maximum Spanning Forest
    edges.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    // Weighted Union-Find tracking `diff_to_parent[x] = shift[x] - shift[parent[x]]`
    let mut parent: Vec<usize> = (0..num_glyphs).collect();
    let mut diff: Vec<f64> = vec![0.0; num_glyphs];

    fn find_w(x: usize, parent: &mut [usize], diff: &mut [f64]) -> (usize, f64) {
        if parent[x] == x {
            return (x, 0.0);
        }
        let (root, p_off) = find_w(parent[x], parent, diff);
        parent[x] = root;
        diff[x] += p_off;
        (root, diff[x])
    }

    for (_, u, v, dy_v_minus_u) in edges {
        let (ru, off_u) = find_w(u, &mut parent, &mut diff);
        let (rv, off_v) = find_w(v, &mut parent, &mut diff);
        if ru != rv {
            // We want shift[v] - shift[u] = dy_v_minus_u
            // Since shift[u] = shift[ru] + off_u and shift[v] = shift[rv] + off_v:
            // shift[rv] - shift[ru] = off_u + dy_v_minus_u - off_v
            if ru < rv {
                // Keep lower gid (higher bytes saved!) as root
                parent[rv] = ru;
                diff[rv] = off_u + dy_v_minus_u - off_v;
            } else {
                parent[ru] = rv;
                diff[ru] = off_v - dy_v_minus_u - off_u;
            }
        }
    }

    let mut shift_y = vec![0.0f64; num_glyphs];
    for g in 0..num_glyphs {
        let (_, off) = find_w(g, &mut parent, &mut diff);
        // Clean tiny floating noise
        shift_y[g] = if off.abs() < 1e-4 { 0.0 } else { off };
    }
    shift_y
}

/// Recovers each glyph's original typographic left sidebearing `shift_x[g]` (`L_g`) AND advance
/// width `widths[g]` (`A_g`) by robust modal alternating coordinate descent on the bilinear model:
///   `dx(u -> v) = A_u + L_v - L_u`
/// Eliminates intra-word kerns caused by italic overhang / varying left sidebearings so entire
/// words coalesce into unbroken `(Word)` literal strings with kerns ONLY at word spaces!
/// Note: Shifting CharProc x by `+L_g` and invoking glyph at `x_u - L_g` is 100% mathematically exact!
fn solve_horizontal_metrics(
    num_glyphs: usize,
    hash_to_gid: &HashMap<[u8; 32], usize>,
    shift_y: &[f64],
    stream_plans: &BTreeMap<ObjectId, Vec<BlockPlan>>,
    lossless: bool,
) -> (Vec<f64>, Vec<f64>) {
    // Collect same-baseline consecutive pairs `(u, v, dx)`
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut out_dx: Vec<Vec<f64>> = vec![Vec::new(); num_glyphs];

    for plans in stream_plans.values() {
        for plan in plans {
            let BlockPlan::General { candidates, .. } = plan else {
                continue;
            };
            if candidates.len() < 2 {
                continue;
            }
            for win in candidates.windows(2) {
                let (a, b) = (&win[0], &win[1]);
                let (Some(&ga), Some(&gb)) = (hash_to_gid.get(&a.hash), hash_to_gid.get(&b.hash))
                else {
                    continue;
                };
                let ya = a.anchor_y - shift_y[ga];
                let yb = b.anchor_y - shift_y[gb];
                let dx = b.anchor_x - a.anchor_x;
                if (yb - ya).abs() <= 0.05 && dx > -5.0 && dx < 50.0 {
                    pairs.push((ga, gb, dx));
                    out_dx[ga].push(dx);
                }
            }
        }
    }

    // Initialize `widths[u]` to the modal in-word dx (clustering near the lower quartile to exclude word spaces)
    let mut widths = vec![0.0f64; num_glyphs];
    let mut lsb = vec![0.0f64; num_glyphs];
    for (u, dxs) in out_dx.iter_mut().enumerate() {
        if dxs.is_empty() {
            continue;
        }
        dxs.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p15 = dxs[dxs.len() / 7];
        // Pick modal 0.05u bin within [p15 - 1.5, p15 + 2.5] (filters out word-space tail)
        let mut bins: HashMap<i64, (usize, f64)> = HashMap::new();
        for &d in dxs.iter() {
            if d >= p15 - 1.5 && d <= p15 + 2.5 {
                let b = (d * 20.0).round() as i64;
                let e = bins.entry(b).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += d;
            }
        }
        if let Some((cnt, sum)) = modal_offset(bins) {
            widths[u] = sum / (cnt as f64);
        }
    }

    // Pre-index outgoing and incoming pair lists for fast coordinate descent
    let mut out_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_glyphs];
    let mut in_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_glyphs];
    for &(u, v, dx) in &pairs {
        out_edges[u].push((v, dx));
        in_edges[v].push((u, dx));
    }

    // 14 rounds of robust modal coordinate descent (0.02u bins, inlier rejection |err| <= 1.2u rejects word spaces!)
    // Direct-indexed 129-slot stack histogram (zero HashMap hashing in hot inner loop!)
    let mut hist_cnt = [0u32; 129];
    let mut hist_sum = [0.0f64; 129];
    for _iter in 0..14 {
        // Update A[u] = mode_inliers(dx - L[v] + L[u])
        for u in 0..num_glyphs {
            if out_edges[u].is_empty() {
                continue;
            }
            let a_cur = widths[u];
            let l_u = lsb[u];
            let base_bin = (a_cur * 50.0).round() as i64 - 64;
            hist_cnt.fill(0);
            hist_sum.fill(0.0);
            let mut best_c = 0u32;
            let mut best_s = 0.0f64;
            for &(v, dx) in &out_edges[u] {
                let target = dx - lsb[v] + l_u;
                if (target - a_cur).abs() <= 1.2 {
                    let b = (target * 50.0).round() as i64;
                    let idx = (b - base_bin) as usize;
                    if idx < 129 {
                        hist_cnt[idx] += 1;
                        hist_sum[idx] += target;
                        if hist_cnt[idx] > best_c {
                            best_c = hist_cnt[idx];
                            best_s = hist_sum[idx];
                        }
                    }
                }
            }
            if best_c > 0 {
                widths[u] = best_s / (best_c as f64);
            }
        }

        // Update L[v] = mode_inliers(dx - A[u] + L[u])
        for v in 0..num_glyphs {
            if in_edges[v].is_empty() {
                continue;
            }
            let l_cur = lsb[v];
            let base_bin = (l_cur * 50.0).round() as i64 - 64;
            hist_cnt.fill(0);
            hist_sum.fill(0.0);
            let mut best_c = 0u32;
            let mut best_s = 0.0f64;
            for &(u, dx) in &in_edges[v] {
                let target = dx - widths[u] + lsb[u];
                if (target - l_cur).abs() <= 1.2 {
                    let b = (target * 50.0).round() as i64;
                    let idx = (b - base_bin) as usize;
                    if idx < 129 {
                        hist_cnt[idx] += 1;
                        hist_sum[idx] += target;
                        if hist_cnt[idx] > best_c {
                            best_c = hist_cnt[idx];
                            best_s = hist_sum[idx];
                        }
                    }
                }
            }
            if best_c > 0 {
                lsb[v] = best_s / (best_c as f64);
            }
        }

        // Pin gauge freedom (`L[0] = 0`) and clamp extreme drift on disconnected glyphs
        let base = lsb[0];
        for v in 0..num_glyphs {
            lsb[v] = (lsb[v] - base).clamp(-15.0, 15.0);
        }
    }

    let dec = if lossless { 3 } else { 2 };
    for g in 0..num_glyphs {
        widths[g] = round_dec(widths[g], dec);
        lsb[g] = if lsb[g].abs() < 1e-4 {
            0.0
        } else {
            round_dec(lsb[g], dec)
        };
    }

    (lsb, widths)
}

fn format_charproc_bytes(
    out: &mut Vec<u8>,
    rel_subpaths: &[Vec<PathOp>],
    paint: PaintKind,
    wx: f64,
    shift_x: f64,
    shift_y: f64,
    dec: u32,
) {
    // `<wx> 0 d0` — zero-caching vector glyph inheriting exact fill/stroke color & subpixel rasterization!
    push_num(out, wx, dec);
    out.extend_from_slice(b" 0 d0\n");

    let is_fill = paint.is_fill();
    for (sidx, sp) in rel_subpaths.iter().enumerate() {
        if sidx > 0 {
            out.push(b' ');
        }
        emit_shifted_subpath(out, sp, shift_x, shift_y, is_fill, dec);
    }
    out.push(b' ');
    out.extend_from_slice(paint.op_bytes());
}

fn emit_shifted_subpath(
    out: &mut Vec<u8>,
    ops: &[PathOp],
    shift_x: f64,
    shift_y: f64,
    is_fill: bool,
    dec: u32,
) {
    let mut start_pt = (0.0f64, 0.0f64);
    let mut cur_pt = (0.0f64, 0.0f64);
    let mut first_op = true;

    // Strip trailing `h` for fill ops (`f`/`f*` implicitly close every open subpath!),
    // AND strip redundant final `l` returning to the start point right before close!
    let mut effective_len = ops.len();
    let had_h = matches!(ops.last(), Some(PathOp::H));
    if had_h && is_fill {
        effective_len -= 1;
    }

    if let Some(&PathOp::M(mx, my)) = ops.first() {
        start_pt = (mx + shift_x, my + shift_y);
        let check_idx = if had_h && !is_fill {
            effective_len.saturating_sub(2)
        } else {
            effective_len.saturating_sub(1)
        };
        if check_idx > 0 {
            if let PathOp::L(lx, ly) = ops[check_idx] {
                if (lx - mx).abs() <= 1e-4 && (ly - my).abs() <= 1e-4 && is_fill {
                    effective_len = check_idx;
                }
            }
        }
    }

    let skip_redundant_l_idx = if !is_fill && had_h && ops.len() >= 3 {
        if let (PathOp::M(mx, my), PathOp::L(lx, ly)) = (ops[0], ops[ops.len() - 2]) {
            if (lx - mx).abs() <= 1e-4 && (ly - my).abs() <= 1e-4 {
                Some(ops.len() - 2)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    for (idx, &op) in ops[..effective_len].iter().enumerate() {
        if skip_redundant_l_idx == Some(idx) {
            continue;
        }
        if !first_op {
            out.push(b' ');
        }
        first_op = false;

        match op {
            PathOp::M(x, y) => {
                let sx = x + shift_x;
                let sy = y + shift_y;
                push_num(out, sx, dec);
                out.push(b' ');
                push_num(out, sy, dec);
                out.extend_from_slice(b" m");
                cur_pt = (sx, sy);
                start_pt = cur_pt;
            }
            PathOp::L(x, y) => {
                let sx = x + shift_x;
                let sy = y + shift_y;
                push_num(out, sx, dec);
                out.push(b' ');
                push_num(out, sy, dec);
                out.extend_from_slice(b" l");
                cur_pt = (sx, sy);
            }
            PathOp::C(x1, y1, x2, y2, x3, y3) => {
                let (sx1, sy1) = (x1 + shift_x, y1 + shift_y);
                let (sx2, sy2) = (x2 + shift_x, y2 + shift_y);
                let (sx3, sy3) = (x3 + shift_x, y3 + shift_y);
                // Use compact `v` or `y` cubic Bezier shorthand when control point coincides with endpoint
                if (sx1 - cur_pt.0).abs() <= 1e-4 && (sy1 - cur_pt.1).abs() <= 1e-4 {
                    push_num(out, sx2, dec);
                    out.push(b' ');
                    push_num(out, sy2, dec);
                    out.push(b' ');
                    push_num(out, sx3, dec);
                    out.push(b' ');
                    push_num(out, sy3, dec);
                    out.extend_from_slice(b" v");
                } else if (sx2 - sx3).abs() <= 1e-4 && (sy2 - sy3).abs() <= 1e-4 {
                    push_num(out, sx1, dec);
                    out.push(b' ');
                    push_num(out, sy1, dec);
                    out.push(b' ');
                    push_num(out, sx3, dec);
                    out.push(b' ');
                    push_num(out, sy3, dec);
                    out.extend_from_slice(b" y");
                } else {
                    push_num(out, sx1, dec);
                    out.push(b' ');
                    push_num(out, sy1, dec);
                    out.push(b' ');
                    push_num(out, sx2, dec);
                    out.push(b' ');
                    push_num(out, sy2, dec);
                    out.push(b' ');
                    push_num(out, sx3, dec);
                    out.push(b' ');
                    push_num(out, sy3, dec);
                    out.extend_from_slice(b" c");
                }
                cur_pt = (sx3, sy3);
            }
            PathOp::H => {
                out.push(b'h');
                cur_pt = start_pt;
            }
            PathOp::Re(x, y, w, h) => {
                emit_rect_re(out, x + shift_x, y + shift_y, w, h, dec);
                cur_pt = (x + shift_x, y + shift_y);
                start_pt = cur_pt;
            }
        }
    }
}

fn emit_raw_subpath(out: &mut Vec<u8>, ops: &[PathOp], is_fill: bool, dec: u32) {
    emit_shifted_subpath(out, ops, 0.0, 0.0, is_fill, dec);
}

#[inline]
fn emit_rect_re(out: &mut Vec<u8>, x: f64, y: f64, w: f64, h: f64, dec: u32) {
    push_num(out, x, dec);
    out.push(b' ');
    push_num(out, y, dec);
    out.push(b' ');
    push_num(out, w, dec);
    out.push(b' ');
    push_num(out, h, dec);
    out.extend_from_slice(b" re");
}

fn build_empty_tounicode_cmap(used_codes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 + used_codes.len() * 8);
    out.extend_from_slice(
        b"/CIDInit /ProcSet findresource begin\n\
12 dict begin\n\
begincmap\n\
/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n\
/CMapName /Adobe-Identity-UCS def\n\
/CMapType 2 def\n\
1 begincodespacerange\n\
<00><FF>\n\
endcodespacerange\n",
    );

    // ISO 32000-1 / TN 5014 requires <= 100 entries per beginbfchar block
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for chunk in used_codes.chunks(100) {
        push_i64(&mut out, chunk.len() as i64);
        out.extend_from_slice(b" beginbfchar\n");
        for &c in chunk {
            out.push(b'<');
            out.push(HEX[(c >> 4) as usize]);
            out.push(HEX[(c & 0x0F) as usize]);
            out.extend_from_slice(b"><>\n");
        }
        out.extend_from_slice(b"endbfchar\n");
    }

    out.extend_from_slice(
        b"endcmap\n\
CMapName currentdict /CMap defineresource pop\n\
end\n\
end",
    );
    out
}

fn add_compact_stream(doc: &mut Document, raw: Vec<u8>, ultra_flate: bool) -> ObjectId {
    let mut dict = Dictionary::new();
    let content = if raw.len() > 24 {
        // Use fast warm libdeflate L8 for hundreds of tiny Type3 CharProcs (10x faster than Ferragina DP
        // on 150-byte glyph streams while staying within ~1-2 bytes per stream; full Zopfli when `ultra_flate`!)
        match compress_flate_level(&raw, 6, ultra_flate) {
            Ok(comp) if comp.len() + 20 < raw.len() => {
                dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
                comp
            }
            _ => raw,
        }
    } else {
        raw
    };
    dict.set("Length", Object::Integer(content.len() as i64));
    doc.add_object(Object::Stream(Stream::new(dict, content)))
}

// ============================================================================
// Pass 2: Single-Pass Content Stream Rewriter (with adjacent Type 3 merging)
// ============================================================================

struct ActiveType3Run {
    cur_font_idx: usize,
    needs_text_reset: bool,
    line_x: f64,
    line_y: f64,
    cur_x: f64,
    /// Buffered items for the current horizontal line: `Either` string bytes or integer `TJ` shift
    line_items: Vec<TjItem>,
}

enum TjItem {
    Bytes(Vec<u8>),
    Kern(i64),
}

impl ActiveType3Run {
    fn flush_line(&mut self, out: &mut Vec<u8>) {
        if self.line_items.is_empty() {
            return;
        }
        if self.line_items.len() == 1 {
            if let TjItem::Bytes(ref bs) = self.line_items[0] {
                out.push(b'(');
                out.extend_from_slice(bs);
                out.extend_from_slice(b")Tj");
                self.line_items.clear();
                return;
            }
        }
        out.push(b'[');
        let mut prev_was_num = false;
        for item in &self.line_items {
            match item {
                TjItem::Bytes(bs) => {
                    out.push(b'(');
                    out.extend_from_slice(bs);
                    out.push(b')');
                    prev_was_num = false;
                }
                TjItem::Kern(k) => {
                    if prev_was_num {
                        out.push(b' ');
                    }
                    push_i64(out, *k);
                    prev_was_num = true;
                }
            }
        }
        out.extend_from_slice(b"]TJ");
        self.line_items.clear();
    }

    fn push_glyph(
        &mut self,
        out: &mut Vec<u8>,
        t3: &Type3Plan,
        spec: GlyphPlacementSpec,
        target_x: f64,
        target_y: f64,
        pos_tol: f64,
        dec: u32,
        used_fonts: &mut HashSet<usize>,
    ) {
        used_fonts.insert(spec.font_idx);

        // Switch font if needed (preserves Tm/Tlm!)
        if spec.font_idx != self.cur_font_idx {
            self.flush_line(out);
            out.push(b'/');
            out.extend_from_slice(&t3.fonts[spec.font_idx].res_name);
            out.extend_from_slice(b" 1 Tf");
            self.cur_font_idx = spec.font_idx;
        }

        let dy = target_y - self.line_y;
        if dy.abs() > pos_tol {
            // New baseline -> emit relative `dx dy Td`
            self.flush_line(out);
            let dx_emit = round_dec(target_x - self.line_x, dec);
            let dy_emit = round_dec(dy, dec);
            if !out.is_empty() && !matches!(out.last(), Some(b')' | b']')) {
                out.push(b' ');
            }
            push_num(out, dx_emit, dec);
            out.push(b' ');
            push_num(out, dy_emit, dec);
            out.extend_from_slice(b" Td");
            self.line_x += dx_emit;
            self.line_y += dy_emit;
            self.cur_x = self.line_x;
        }

        let dx = target_x - self.cur_x;
        if dx.abs() > pos_tol {
            let tj = (-dx * 1000.0).round() as i64;
            if tj.abs() > 999_999 {
                // Very large horizontal jump: use `Td` instead of huge `TJ` number
                self.flush_line(out);
                let dx_emit = round_dec(target_x - self.line_x, dec);
                if !out.is_empty() && !matches!(out.last(), Some(b')' | b']')) {
                    out.push(b' ');
                }
                push_num(out, dx_emit, dec);
                out.extend_from_slice(b" 0 Td");
                self.line_x += dx_emit;
                self.cur_x = self.line_x;
            } else if tj != 0 {
                self.line_items.push(TjItem::Kern(tj));
                self.cur_x += -(tj as f64) / 1000.0;
            }
        }

        if let Some(TjItem::Bytes(bs)) = self.line_items.last_mut() {
            bs.push(spec.code);
        } else {
            self.line_items.push(TjItem::Bytes(vec![spec.code]));
        }
        self.cur_x += spec.width;
    }

    fn close(mut self, out: &mut Vec<u8>) {
        self.flush_line(out);
        out.extend_from_slice(b" ET Q");
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_stream(
    input: &[u8],
    plans: &[BlockPlan],
    t3_plan: Option<&Type3Plan>,
    form_plan: Option<&FormXObjectPlan>,
    lossless: bool,
    used_fonts: &mut HashSet<usize>,
    used_forms: &mut HashSet<usize>,
    stats: &mut VectorOptStats,
) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len());
    let mut cursor = 0usize;
    let mut any_changed = false;
    let mut active_t3: Option<ActiveType3Run> = None;

    let dec = if lossless { 3 } else { 2 };
    let pos_tol = if lossless { 0.002 } else { 0.02 };

    for plan in plans {
        let blk_start = plan.start();
        if blk_start < cursor {
            continue;
        }

        // Check if we can merge this block into an already-open Type 3 `q BT ... ET Q` run!
        let gap = &input[cursor..blk_start];
        let gap_is_ws = gap.iter().all(|&b| is_ws(b));

        match plan {
            BlockPlan::PreResolved {
                start,
                end,
                replacement,
                rects_collapsed,
                dash_runs,
                dash_rects,
            } => {
                if let Some(run) = active_t3.take() {
                    run.close(&mut out);
                }
                out.extend_from_slice(&input[cursor..*start]);
                out.extend_from_slice(replacement);
                cursor = *end;
                any_changed = true;
                stats.rects_collapsed += *rects_collapsed;
                stats.dash_runs_synthesized += *dash_runs;
                stats.dash_rects_eliminated += *dash_rects;
            }
            BlockPlan::FormCall {
                start,
                end,
                form_idx,
                replacement,
            } => {
                if let Some(run) = active_t3.take() {
                    run.close(&mut out);
                }
                out.extend_from_slice(&input[cursor..*start]);
                out.extend_from_slice(replacement);
                used_forms.insert(*form_idx);
                cursor = *end;
                any_changed = true;
            }
            BlockPlan::CommutedBg {
                start,
                end,
                bg_hash,
                bg_inline,
                fg_payload,
                rects_collapsed,
                dash_runs,
                dash_rects,
            } => {
                if let Some(run) = active_t3.take() {
                    run.close(&mut out);
                }
                out.extend_from_slice(&input[cursor..*start]);
                if let Some(fp) = form_plan {
                    if let Some(&form_idx) = fp.hash_to_idx.get(bg_hash) {
                        out.push(b'/');
                        out.extend_from_slice(&fp.forms[form_idx].res_name);
                        out.extend_from_slice(b" Do ");
                        used_forms.insert(form_idx);
                    } else {
                        out.extend_from_slice(bg_inline);
                        out.push(b' ');
                    }
                } else {
                    out.extend_from_slice(bg_inline);
                    out.push(b' ');
                }
                out.extend_from_slice(fg_payload);
                cursor = *end;
                any_changed = true;
                stats.rects_collapsed += *rects_collapsed;
                stats.dash_runs_synthesized += *dash_runs;
                stats.dash_rects_eliminated += *dash_rects;
            }
            BlockPlan::General {
                start,
                end,
                paint,
                needs_text_reset,
                ctm_scale,
                dash_prefix,
                dash_runs,
                dash_rects,
                extra_rects_collapsed,
                candidates,
                leftover_rects,
                leftover_raw,
            } => {
                // Partition candidates into matched Type 3 instances vs unmatched fallback subpaths
                let mut matched: Vec<(GlyphPlacementSpec, f64, f64)> = Vec::new();
                let mut unmatched_subs: Vec<&[Vec<PathOp>]> = Vec::new();

                if let Some(t3) = t3_plan {
                    for cand in candidates {
                        if let Some(&spec) = t3.glyph_map.get(&cand.hash) {
                            let ax = cand.anchor_x - spec.shift_x;
                            let ay = cand.anchor_y - spec.shift_y;
                            matched.push((spec, ax, ay));
                        } else {
                            unmatched_subs.push(&cand.orig_subpaths);
                        }
                    }
                } else {
                    for cand in candidates {
                        unmatched_subs.push(&cand.orig_subpaths);
                    }
                }

                // Curvature-DP simplification on standalone / unmatched subpaths (`!lossless` only!)
                let mut dp_simplified_raw: Option<Vec<Vec<PathOp>>> = None;
                let mut dp_simplified_unmatched: Option<Vec<Vec<PathOp>>> = None;
                let mut any_dp_changed = false;

                if !lossless && *ctm_scale > 0.0 {
                    let has_long_raw = leftover_raw.iter().any(|sp| count_segs(sp) >= 6);
                    if has_long_raw {
                        let mut out_v = Vec::with_capacity(leftover_raw.len());
                        let mut chg = false;
                        for sp in leftover_raw {
                            if count_segs(sp) >= 6 {
                                let eps = compute_curvature_eps(subpath_bbox(sp), *ctm_scale);
                                if let Some(simp) =
                                    simplify_subpath_curvature_dp(sp, eps, paint.is_fill(), dec)
                                {
                                    out_v.push(simp);
                                    chg = true;
                                    continue;
                                }
                            }
                            out_v.push(sp.clone());
                        }
                        if chg {
                            dp_simplified_raw = Some(out_v);
                            any_dp_changed = true;
                        }
                    }

                    let has_long_unm = unmatched_subs
                        .iter()
                        .any(|subs| subs.iter().any(|sp| count_segs(sp) >= 6));
                    if has_long_unm {
                        let mut out_v = Vec::new();
                        let mut chg = false;
                        for subs in &unmatched_subs {
                            for sp in *subs {
                                if count_segs(sp) >= 6 {
                                    let eps = compute_curvature_eps(subpath_bbox(sp), *ctm_scale);
                                    if let Some(simp) = simplify_subpath_curvature_dp(
                                        sp,
                                        eps,
                                        paint.is_fill(),
                                        dec,
                                    ) {
                                        out_v.push(simp);
                                        chg = true;
                                        continue;
                                    }
                                }
                                out_v.push(sp.clone());
                            }
                        }
                        if chg {
                            dp_simplified_unmatched = Some(out_v);
                            any_dp_changed = true;
                        }
                    }
                }

                if matched.is_empty()
                    && *dash_runs == 0
                    && *extra_rects_collapsed == 0
                    && !any_dp_changed
                {
                    // Nothing in this block changed — leave verbatim!
                    continue;
                }

                // If ONLY Curvature-DP triggered (no TIVS/AP-Dash), verify block strictly shrinks before emitting!
                if matched.is_empty() && *dash_runs == 0 && *extra_rects_collapsed == 0 && any_dp_changed {
                    let mut tmp = Vec::with_capacity(*end - *start);
                    let mut first = true;
                    for r in leftover_rects {
                        if !first {
                            tmp.push(b' ');
                        }
                        first = false;
                        emit_rect_re(&mut tmp, r.x, r.y, r.w, r.h, dec);
                    }
                    let raw_iter: &[Vec<PathOp>] =
                        dp_simplified_raw.as_deref().unwrap_or(leftover_raw);
                    for sp in raw_iter {
                        if !first {
                            tmp.push(b' ');
                        }
                        first = false;
                        emit_raw_subpath(&mut tmp, sp, paint.is_fill(), dec);
                    }
                    if let Some(ref unm_flat) = dp_simplified_unmatched {
                        for sp in unm_flat {
                            if !first {
                                tmp.push(b' ');
                            }
                            first = false;
                            emit_raw_subpath(&mut tmp, sp, paint.is_fill(), dec);
                        }
                    } else {
                        for subs in &unmatched_subs {
                            for sp in *subs {
                                if !first {
                                    tmp.push(b' ');
                                }
                                first = false;
                                emit_raw_subpath(&mut tmp, sp, paint.is_fill(), dec);
                            }
                        }
                    }
                    tmp.push(b' ');
                    tmp.extend_from_slice(paint.op_bytes());
                    if tmp.len() < *end - *start {
                        if let Some(run) = active_t3.take() {
                            run.close(&mut out);
                        }
                        out.extend_from_slice(&input[cursor..*start]);
                        out.extend_from_slice(&tmp);
                        cursor = *end;
                        any_changed = true;
                    }
                    continue;
                }

                // Order matched instances into clean horizontal lines (same y within 0.05u, left-to-right by x)
                // Because all matched components in a fill block are strictly interior-disjoint,
                // reordering them is 100% mathematically exact!
                if matched.len() > 1 && paint.is_fill() {
                    order_into_horizontal_lines(&mut matched, 0.05);
                }

                let has_prefix = !dash_prefix.is_empty();
                let has_suffix = !leftover_rects.is_empty()
                    || !leftover_raw.is_empty()
                    || !unmatched_subs.is_empty();

                // Can we seamlessly continue `active_t3`?
                let can_merge = active_t3.as_ref().map_or(false, |r| {
                    gap_is_ws
                        && !has_prefix
                        && !matched.is_empty()
                        && r.needs_text_reset == *needs_text_reset
                });

                if !can_merge {
                    if let Some(run) = active_t3.take() {
                        run.close(&mut out);
                    }
                    out.extend_from_slice(&input[cursor..*start]);
                }

                // 1. Emit AP-Dash prefix (if any)
                if has_prefix {
                    out.extend_from_slice(dash_prefix);
                }

                // 2. Emit matched Type 3 glyphs
                if !matched.is_empty() {
                    let t3 = t3_plan.unwrap();
                    if !can_merge && has_prefix {
                        out.push(b' ');
                    }

                    let run = match active_t3.as_mut() {
                        Some(r) if can_merge => r,
                        _ => {
                            let (first_spec, fx, fy) = matched[0];
                            let x0 = round_dec(fx, dec);
                            let y0 = round_dec(fy, dec);
                            out.extend_from_slice(b"q BT");
                            if *needs_text_reset {
                                out.extend_from_slice(b" 0 Tc 100 Tz 0 Tr 0 Ts");
                            }
                            out.push(b'/');
                            out.extend_from_slice(&t3.fonts[first_spec.font_idx].res_name);
                            out.extend_from_slice(b" 1 Tf 1 0 0 1 ");
                            push_num(&mut out, x0, dec);
                            out.push(b' ');
                            push_num(&mut out, y0, dec);
                            out.extend_from_slice(b" Tm");
                            used_fonts.insert(first_spec.font_idx);

                            active_t3 = Some(ActiveType3Run {
                                cur_font_idx: first_spec.font_idx,
                                needs_text_reset: *needs_text_reset,
                                line_x: x0,
                                line_y: y0,
                                cur_x: x0,
                                line_items: Vec::with_capacity(matched.len()),
                            });
                            active_t3.as_mut().unwrap()
                        }
                    };

                    for &(spec, x, y) in &matched {
                        run.push_glyph(&mut out, t3, spec, x, y, pos_tol, dec, used_fonts);
                    }
                    stats.type3_instances_replaced += matched.len();
                }

                // 3. Emit leftover rects / raw unmatched subpaths (if any)
                if has_suffix {
                    if let Some(run) = active_t3.take() {
                        run.close(&mut out);
                        out.push(b' ');
                    } else if has_prefix {
                        out.push(b' ');
                    }
                    let mut first = true;
                    for r in leftover_rects {
                        if !first {
                            out.push(b' ');
                        }
                        first = false;
                        emit_rect_re(&mut out, r.x, r.y, r.w, r.h, dec);
                    }
                    let raw_iter: &[Vec<PathOp>] =
                        dp_simplified_raw.as_deref().unwrap_or(leftover_raw);
                    for sp in raw_iter {
                        if !first {
                            out.push(b' ');
                        }
                        first = false;
                        emit_raw_subpath(&mut out, sp, paint.is_fill(), dec);
                    }
                    if let Some(ref unm_flat) = dp_simplified_unmatched {
                        for sp in unm_flat {
                            if !first {
                                out.push(b' ');
                            }
                            first = false;
                            emit_raw_subpath(&mut out, sp, paint.is_fill(), dec);
                        }
                    } else {
                        for subs in unmatched_subs {
                            for sp in subs {
                                if !first {
                                    out.push(b' ');
                                }
                                first = false;
                                emit_raw_subpath(&mut out, sp, paint.is_fill(), dec);
                            }
                        }
                    }
                    out.push(b' ');
                    out.extend_from_slice(paint.op_bytes());
                }

                cursor = *end;
                any_changed = true;
                stats.rects_collapsed += *extra_rects_collapsed;
                stats.dash_runs_synthesized += *dash_runs;
                stats.dash_rects_eliminated += *dash_rects;
            }
        }
    }

    if let Some(run) = active_t3.take() {
        run.close(&mut out);
    }

    if !any_changed {
        return None;
    }

    out.extend_from_slice(&input[cursor..]);
    Some(out)
}

/// Groups matched glyphs into same-baseline bands (`|y - band_y| <= y_tol`) and sorts each band by `x` ascending.
fn order_into_horizontal_lines(items: &mut Vec<(GlyphPlacementSpec, f64, f64)>, y_tol: f64) {
    // Stable check: if already grouped into horizontal lines sorted by x, avoid work
    let mut bands: Vec<(f64, Vec<(GlyphPlacementSpec, f64, f64)>)> = Vec::new();
    for item in items.drain(..) {
        if let Some(band) = bands.iter_mut().find(|(by, _)| (item.2 - *by).abs() <= y_tol) {
            band.1.push(item);
        } else {
            bands.push((item.2, vec![item]));
        }
    }
    for (_, mut band) in bands {
        band.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        items.extend(band);
    }
}

// ============================================================================
// Page Resource Binding & Collision-Free Resource Naming (`/Font`, `/XObject`)
// ============================================================================

fn collect_all_existing_resource_names(
    doc: &Document,
    page_content_map: &[(ObjectId, Vec<ObjectId>)],
    res_subdict_key: &[u8],
) -> HashSet<Vec<u8>> {
    let mut names = HashSet::new();
    let mut visited_dicts = HashSet::new();

    for &(page_id, _) in page_content_map {
        let mut cur = Some(page_id);
        let mut depth = 0;
        while let Some(id) = cur {
            if depth > 16 || !visited_dicts.insert(id) {
                break;
            }
            depth += 1;
            let Ok(dict) = doc.get_dictionary(id) else {
                break;
            };
            if let Ok(res_obj) = dict.get(b"Resources") {
                if let Some(rd) = resolve_dict(doc, res_obj) {
                    if let Ok(sub_obj) = rd.get(res_subdict_key) {
                        if let Some(sd) = resolve_dict(doc, sub_obj) {
                            for (k, _) in sd.iter() {
                                if !names.contains(k.as_slice()) {
                                    names.insert(k.clone());
                                }
                            }
                        }
                    }
                }
            }
            cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
        }
    }
    names
}

fn pick_unique_res_name(
    prefix: &[u8],
    existing: &HashSet<Vec<u8>>,
    counter: &mut usize,
) -> Vec<u8> {
    loop {
        let mut candidate = Vec::with_capacity(prefix.len() + 4);
        candidate.extend_from_slice(prefix);
        push_u64(&mut candidate, *counter as u64);
        *counter += 1;
        if !existing.contains(&candidate) {
            return candidate;
        }
    }
}

/// Safely binds `(res_name, obj_id)` entries into `page_id`'s `/Resources /<subdict_key>` dictionary
/// (handling direct dicts, indirect `/Resources`, indirect subdict, and `/Parent`-inherited `/Resources`).
fn attach_resource_entries_to_page(
    doc: &mut Document,
    page_id: ObjectId,
    subdict_key: &[u8],
    refs: &[(&[u8], ObjectId)],
) {
    if refs.is_empty() {
        return;
    }

    // Locate the target object owning `/Resources` (page itself or nearest `/Parent` ancestor)
    let mut target_owner = page_id;
    let mut res_ref_id: Option<ObjectId> = None;
    let mut found_resources = false;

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
            target_owner = id;
            found_resources = true;
            if let Ok(rid) = res_obj.as_reference() {
                res_ref_id = Some(rid);
            }
            break;
        }
        cur = dict.get(b"Parent").ok().and_then(|o| o.as_reference().ok());
    }

    if !found_resources {
        // Page & ancestors have no `/Resources` at all — create directly on `page_id`
        let mut sub_dict = Dictionary::new();
        for &(name, oid) in refs {
            sub_dict.set(name.to_vec(), Object::Reference(oid));
        }
        let mut res_dict = Dictionary::new();
        res_dict.set(subdict_key.to_vec(), Object::Dictionary(sub_dict));
        if let Some(Object::Dictionary(page_dict)) = doc.objects.get_mut(&page_id) {
            page_dict.set("Resources", Object::Dictionary(res_dict));
        }
        return;
    }

    // Check if `/Resources` has an indirect `/<subdict_key>` reference
    let sub_ref_id: Option<ObjectId> = if let Some(rid) = res_ref_id {
        doc.get_dictionary(rid)
            .ok()
            .and_then(|rd| rd.get(subdict_key).ok())
            .and_then(|f| f.as_reference().ok())
    } else {
        doc.get_dictionary(target_owner)
            .ok()
            .and_then(|od| od.get(b"Resources").ok())
            .and_then(|r| r.as_dict().ok())
            .and_then(|rd| rd.get(subdict_key).ok())
            .and_then(|f| f.as_reference().ok())
    };

    if let Some(sid) = sub_ref_id {
        if let Some(Object::Dictionary(sd)) = doc.objects.get_mut(&sid) {
            for &(name, obj_id) in refs {
                sd.set(name.to_vec(), Object::Reference(obj_id));
            }
            return;
        }
    }

    // Mutate direct `/<subdict_key>` inside `/Resources` (indirect or direct)
    let insert_into_res = |rd: &mut Dictionary| {
        if let Ok(Object::Dictionary(sd)) = rd.get_mut(subdict_key) {
            for &(name, obj_id) in refs {
                sd.set(name.to_vec(), Object::Reference(obj_id));
            }
        } else {
            let mut sd = Dictionary::new();
            for &(name, obj_id) in refs {
                sd.set(name.to_vec(), Object::Reference(obj_id));
            }
            rd.set(subdict_key.to_vec(), Object::Dictionary(sd));
        }
    };

    if let Some(rid) = res_ref_id {
        if let Some(Object::Dictionary(rd)) = doc.objects.get_mut(&rid) {
            insert_into_res(rd);
        }
    } else if let Some(Object::Dictionary(od)) = doc.objects.get_mut(&target_owner) {
        if let Ok(Object::Dictionary(rd)) = od.get_mut(b"Resources") {
            insert_into_res(rd);
        }
    }
}

// ============================================================================
// Blazing-Fast 256-Byte LUT + Zero-Allocation Number Parsing & Formatting
// ============================================================================

const CC_WS: u8 = 1;
const CC_DELIM: u8 = 2;
const CC_NUM: u8 = 4;

const CHAR_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    // PDF whitespace: NUL(0), HT(9), LF(10), FF(12), CR(13), SP(32)
    t[0] = CC_WS | CC_DELIM;
    t[9] = CC_WS | CC_DELIM;
    t[10] = CC_WS | CC_DELIM;
    t[11] = CC_WS | CC_DELIM;
    t[12] = CC_WS | CC_DELIM;
    t[13] = CC_WS | CC_DELIM;
    t[32] = CC_WS | CC_DELIM;
    // PDF delimiters: ( ) < > [ ] { } / %
    t[b'(' as usize] = CC_DELIM;
    t[b')' as usize] = CC_DELIM;
    t[b'<' as usize] = CC_DELIM;
    t[b'>' as usize] = CC_DELIM;
    t[b'[' as usize] = CC_DELIM;
    t[b']' as usize] = CC_DELIM;
    t[b'{' as usize] = CC_DELIM;
    t[b'}' as usize] = CC_DELIM;
    t[b'/' as usize] = CC_DELIM;
    t[b'%' as usize] = CC_DELIM;
    // Number start bytes: 0-9, +, -, .
    t[b'+' as usize] = CC_NUM;
    t[b'-' as usize] = CC_NUM;
    t[b'.' as usize] = CC_NUM;
    let mut d = b'0';
    while d <= b'9' {
        t[d as usize] = CC_NUM;
        d += 1;
    }
    t
};

#[inline(always)]
fn is_ws(b: u8) -> bool {
    (CHAR_CLASS[b as usize] & CC_WS) != 0
}

#[inline(always)]
fn is_delim_or_ws(b: u8) -> bool {
    (CHAR_CLASS[b as usize] & CC_DELIM) != 0
}

#[inline(always)]
fn is_number_start(b: u8) -> bool {
    (CHAR_CLASS[b as usize] & CC_NUM) != 0
}

const INV_POW10_F64: [f64; 16] = [
    1.0,
    1e-1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-11,
    1e-12,
    1e-13,
    1e-14,
    1e-15,
];

/// Fast 4-lane 256-bit SplitMix64/WyHash-style deterministic hash (~15 ns for 200-byte shape buffers).
#[inline]
fn fast_hash_256(bytes: &[u8]) -> [u8; 32] {
    let mut h0: u64 = 0x243F_6A88_85A3_08D3 ^ (bytes.len() as u64);
    let mut h1: u64 = 0x1319_8A2E_0370_7344 ^ (bytes.len() as u64).rotate_left(17);
    let mut h2: u64 = 0xA409_3822_299F_31D0 ^ (bytes.len() as u64).rotate_left(33);
    let mut h3: u64 = 0x082E_FA98_EC4E_6C89 ^ (bytes.len() as u64).rotate_left(49);

    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h0 = (h0 ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27);
        h1 = (h1.wrapping_add(w)).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(31);
        h2 = (h2 ^ w.rotate_left(13)).wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(29);
        h3 = (h3.wrapping_add(w ^ h0)).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(23);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (idx, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (idx * 8);
        }
        h0 = (h0 ^ tail).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h1 = (h1.wrapping_add(tail)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h2 = (h2 ^ tail.rotate_left(19)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h3 = (h3.wrapping_add(tail ^ h0)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    }

    // Final cross-lane avalanche
    let mix = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    h0 = mix(h0 ^ h2);
    h1 = mix(h1 ^ h3);
    h2 = mix(h2 ^ h0);
    h3 = mix(h3 ^ h1);

    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&h0.to_le_bytes());
    out[8..16].copy_from_slice(&h1.to_le_bytes());
    out[16..24].copy_from_slice(&h2.to_le_bytes());
    out[24..32].copy_from_slice(&h3.to_le_bytes());
    out
}

/// Split-loop single-mantissa inline PDF float parser (1 ucvtf + 1 fmul instead of 2 ucvtf + fdiv + fadd!).
#[inline(always)]
fn fast_parse_f64_advance(input: &[u8], pos: &mut usize) -> Option<f64> {
    let n = input.len();
    let start = *pos;
    if start >= n {
        return None;
    }
    let mut i = start;
    let b0 = input[i];
    let neg = if b0 == b'-' {
        i += 1;
        true
    } else if b0 == b'+' {
        i += 1;
        false
    } else {
        false
    };

    // Tight Loop 1: integer digits into single mantissa
    let int_start = i;
    let mut mantissa: u64 = 0;
    while i < n {
        let d = input[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        mantissa = mantissa.wrapping_mul(10).wrapping_add(d as u64);
        i += 1;
    }
    let int_digits = i - int_start;

    // Optional decimal point + Tight Loop 2: fractional digits into same mantissa
    let mut frac_digits = 0usize;
    if i < n && input[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < n {
            let d = input[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            mantissa = mantissa.wrapping_mul(10).wrapping_add(d as u64);
            i += 1;
        }
        frac_digits = i - frac_start;
    }

    let total_digits = int_digits + frac_digits;
    if total_digits == 0 {
        return None;
    }

    // Single-conversion `fmul` fast path (bit-exact mantissa for <= 15 digits!)
    if (i == n || is_delim_or_ws(input[i])) && total_digits <= 15 {
        *pos = i;
        let val = if frac_digits == 0 {
            mantissa as f64
        } else {
            (mantissa as f64) * INV_POW10_F64[frac_digits]
        };
        return Some(if neg { -val } else { val });
    }

    // Rare fallback: > 15 digits or scientific notation `1e-5`
    if i < n && !is_delim_or_ws(input[i]) && input[i] != b'e' && input[i] != b'E' {
        return None;
    }
    while i < n && !is_delim_or_ws(input[i]) {
        i += 1;
    }
    let s = std::str::from_utf8(&input[start..i]).ok()?;
    let v: f64 = s.parse().ok()?;
    if v.is_finite() {
        *pos = i;
        Some(v)
    } else {
        None
    }
}

/// Fast inline PDF ASCII float parser (5-10x faster than `std::str::parse::<f64>` on coordinates).
#[inline]
fn fast_parse_f64(bytes: &[u8]) -> Option<f64> {
    let mut pos = 0usize;
    let v = fast_parse_f64_advance(bytes, &mut pos)?;
    if pos == bytes.len() { Some(v) } else { None }
}

#[inline]
fn round_dec(v: f64, dec: u32) -> f64 {
    const POW10: [f64; 7] = [1.0, 10.0, 100.0, 1000.0, 10_000.0, 100_000.0, 1_000_000.0];
    let scale = POW10[(dec as usize).min(6)];
    let r = (v * scale).round() / scale;
    if r == 0.0 { 0.0 } else { r }
}

/// Zero-allocation compact PDF float formatter:
/// rounds to `dec` decimal places, strips trailing zeros and leading zero (`0.25` -> `.25`, `-0.0` -> `0`).
fn push_num(out: &mut Vec<u8>, val: f64, dec: u32) {
    const POW10: [i64; 7] = [1, 10, 100, 1000, 10_000, 100_000, 1_000_000];
    let d = (dec as usize).min(6);
    let scale = POW10[d] as f64;
    let scaled_f = (val * scale).round();
    if !scaled_f.is_finite() || scaled_f.abs() > 9e15 {
        out.push(b'0');
        return;
    }
    let scaled = scaled_f as i64;
    if scaled == 0 {
        out.push(b'0');
        return;
    }
    let neg = scaled < 0;
    let abs_scaled = scaled.unsigned_abs();
    let div = POW10[d] as u64;
    let int_part = abs_scaled / div;
    let mut frac_part = abs_scaled % div;

    if neg {
        out.push(b'-');
    }
    if frac_part == 0 {
        push_u64(out, int_part);
        return;
    }

    if int_part > 0 {
        push_u64(out, int_part);
    }
    out.push(b'.');

    // Emit fixed-width fractional digits, trimming trailing zeros
    let mut frac_buf = [b'0'; 6];
    let mut len = d;
    for k in (0..d).rev() {
        frac_buf[k] = b'0' + (frac_part % 10) as u8;
        frac_part /= 10;
    }
    while len > 0 && frac_buf[len - 1] == b'0' {
        len -= 1;
    }
    out.extend_from_slice(&frac_buf[..len]);
}

#[inline]
fn push_i64(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
        push_u64(out, v.unsigned_abs());
    } else {
        push_u64(out, v as u64);
    }
}

#[inline]
fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20;
    while v > 0 {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&buf[pos..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_glyph_offsets_are_independent_of_hash_order() {
        let entries = [(3, (4, 0.12)), (-3, (4, -0.12)), (7, (4, 0.28)), (0, (3, 0.0))];
        for start in 0..entries.len() {
            let bins = entries.into_iter().cycle().skip(start).take(entries.len()).collect();
            assert_eq!(modal_offset(bins), Some((4, -0.12)));
        }
    }

    #[test]
    fn fast_float_and_compact_format() {
        assert!((fast_parse_f64(b"10.5454102").unwrap() - 10.5454102).abs() < 1e-9);
        assert!((fast_parse_f64(b"-.9333").unwrap() + 0.9333).abs() < 1e-9);
        assert_eq!(fast_parse_f64(b"2955"), Some(2955.0));
        assert_eq!(fast_parse_f64(b"m"), None);

        let mut buf = Vec::new();
        push_num(&mut buf, -0.0001, 2);
        assert_eq!(&buf, b"0");
        buf.clear();
        push_num(&mut buf, 0.25, 2);
        assert_eq!(&buf, b".25");
        buf.clear();
        push_num(&mut buf, -0.5, 2);
        assert_eq!(&buf, b"-.5");
        buf.clear();
        push_num(&mut buf, 12.001, 2);
        assert_eq!(&buf, b"12");
    }

    #[test]
    fn detects_axis_rects_and_rejects_bowties() {
        // Standard Skia 3x1 rect
        let ops = vec![
            PathOp::M(603.0, 2767.0),
            PathOp::L(606.0, 2767.0),
            PathOp::L(606.0, 2768.0),
            PathOp::L(603.0, 2768.0),
        ];
        let r = detect_axis_rect(&ops, 0).expect("should detect rect");
        assert!((r.x - 603.0).abs() < 1e-6);
        assert!((r.y - 2767.0).abs() < 1e-6);
        assert!((r.w - 3.0).abs() < 1e-6);
        assert!((r.h - 1.0).abs() < 1e-6);

        // Self-intersecting bowtie MUST be rejected
        let bowtie = vec![
            PathOp::M(0.0, 0.0),
            PathOp::L(10.0, 10.0),
            PathOp::L(10.0, 0.0),
            PathOp::L(0.0, 10.0),
        ];
        assert!(detect_axis_rect(&bowtie, 0).is_none());
    }

    #[test]
    fn ap_dash_synthesizes_horizontal_run() {
        let content = b"0 0 .9333 RG 0 0 .9333 rg\n\
603 2767 m 606 2767 l 606 2768 l 603 2768 l\n\
608.5 2767 m 611.5 2767 l 611.5 2768 l 608.5 2768 l\n\
614 2767 m 617 2767 l 617 2768 l 614 2768 l\n\
f\n";
        let mut doc = Document::with_version("1.5");
        let stream_id = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), content.to_vec())));
        let mut page_dict = Dictionary::new();
        page_dict.set("Type", Object::Name(b"Page".to_vec()));
        page_dict.set("Contents", Object::Reference(stream_id));
        let page_id = doc.add_object(Object::Dictionary(page_dict));

        let mut decoded = HashMap::new();
        decoded.insert(stream_id, content.to_vec());
        let stats = optimize_vectors_document(
            &mut doc,
            &mut decoded,
            &[(page_id, vec![stream_id])],
            false,
            false,
        );
        let out = String::from_utf8(decoded[&stream_id].clone()).unwrap();
        assert_eq!(stats.dash_runs_synthesized, 1);
        assert_eq!(stats.dash_rects_eliminated, 3);
        assert!(out.contains("1 w 0 J[3 2.5]0 d"));
        assert!(out.contains("S Q"));
        assert!(!out.contains("RG q")); // Stroke color already matches fill color -> elided inside q..Q
    }

    #[test]
    fn ap_dash_skips_when_extgstate_ca_differs_from_stroke_alpha() {
        // /G21 sets /ca 0 (invisible fill) while /CA remains 1 (opaque stroke) — MUST NOT convert fill to stroke!
        let content = b"/G21 gs 0 0 .9333 RG 0 0 .9333 rg\n\
10 100 m 13 100 l 13 101 l 10 101 l\n\
15.5 100 m 18.5 100 l 18.5 101 l 15.5 101 l\n\
21 100 m 24 100 l 24 101 l 21 101 l\n\
f\n";
        let mut doc = Document::with_version("1.5");
        let mut gs_dict = Dictionary::new();
        gs_dict.set("ca", Object::Integer(0));
        let gs_id = doc.add_object(Object::Dictionary(gs_dict));
        let mut extgs = Dictionary::new();
        extgs.set("G21", Object::Reference(gs_id));
        let mut res = Dictionary::new();
        res.set("ExtGState", Object::Dictionary(extgs));
        let stream_id =
            doc.add_object(Object::Stream(Stream::new(Dictionary::new(), content.to_vec())));
        let mut page_dict = Dictionary::new();
        page_dict.set("Type", Object::Name(b"Page".to_vec()));
        page_dict.set("Contents", Object::Reference(stream_id));
        page_dict.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(Object::Dictionary(page_dict));

        let mut decoded = HashMap::new();
        decoded.insert(stream_id, content.to_vec());
        let stats = optimize_vectors_document(
            &mut doc,
            &mut decoded,
            &[(page_id, vec![stream_id])],
            false,
            false,
        );
        // Must NOT synthesize stroked dash (would become visible!), but MUST still collapse mlll -> re!
        assert_eq!(stats.dash_runs_synthesized, 0);
        assert_eq!(stats.rects_collapsed, 3);
        let out = String::from_utf8(decoded[&stream_id].clone()).unwrap();
        assert!(out.contains("10 100 3 1 re"));
        assert!(!out.contains("S Q"));
    }

    #[test]
    fn tivs_type3_separates_italic_aabbs_and_preserves_holes() {
        // 5x4 grid of slanted italic hollow parallelograms ("O"):
        // Each outer contour spans x in [ox..ox+12], y in [oy..oy+20] with 4u italic slant.
        // Next glyph starts at ox+11.5 -> AABBs overlap by 0.5u, yet Bezier capsules are disjoint!
        // Inner hole strictly overlaps outer contour -> MUST stay grouped into 1 compound glyph (2 subpaths)!
        let mut big_content = String::from("0 0 0 rg\n");
        for row in 0..5 {
            let oy = 100.0 + row as f64 * 30.0;
            for col in 0..4 {
                let ox = col as f64 * 11.5;
                // Outer 6-curve slanted contour + inner 4-line hole
                big_content.push_str(&format!(
                    "{:.2} {:.2} m {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c \
{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c \
{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c \
{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c h\n\
{:.2} {:.2} m {:.2} {:.2} l {:.2} {:.2} l {:.2} {:.2} l h\n",
                    ox + 4.0, oy,
                    ox + 6.5, oy, ox + 9.5, oy, ox + 12.0, oy,
                    ox + 11.0, oy + 6.0, ox + 9.0, oy + 14.0, ox + 8.0, oy + 20.0,
                    ox + 5.5, oy + 20.0, ox + 2.5, oy + 20.0, ox, oy + 20.0,
                    ox + 1.0, oy + 14.0, ox + 3.0, oy + 6.0, ox + 4.0, oy,
                    ox + 5.0, oy + 4.0, ox + 9.0, oy + 4.0, ox + 7.0, oy + 16.0, ox + 3.0, oy + 16.0
                ));
            }
        }
        big_content.push_str("f\n");
        let bytes = big_content.into_bytes();

        let mut doc = Document::with_version("1.5");
        let stream_id =
            doc.add_object(Object::Stream(Stream::new(Dictionary::new(), bytes.clone())));
        let mut page_dict = Dictionary::new();
        page_dict.set("Type", Object::Name(b"Page".to_vec()));
        page_dict.set("Contents", Object::Reference(stream_id));
        let page_id = doc.add_object(Object::Dictionary(page_dict));

        let mut decoded = HashMap::new();
        decoded.insert(stream_id, bytes);
        let stats = optimize_vectors_document(
            &mut doc,
            &mut decoded,
            &[(page_id, vec![stream_id])],
            false,
            false,
        );
        assert_eq!(stats.type3_fonts_created, 1);
        assert_eq!(stats.type3_glyphs_defined, 1);
        assert_eq!(stats.type3_instances_replaced, 20);
        let out = String::from_utf8(decoded[&stream_id].clone()).unwrap();
        assert!(out.contains("/FV0 1 Tf"));
        assert!(out.contains("(!!!!)Tj"));
        // Verify /FV0 was attached to page /Resources /Font
        let pdict = doc.get_dictionary(page_id).unwrap();
        let res = pdict.get(b"Resources").unwrap().as_dict().unwrap();
        let fonts = res.get(b"Font").unwrap().as_dict().unwrap();
        assert!(fonts.get(b"FV0").is_ok());
    }

    #[test]
    fn bg_commutation_collapses_interleaved_rows_and_hoists_shared_form() {
        // Two pages with identical 20-row interleaved background rects + text (matching 05_office_vector_bloated pattern)
        let build_page = |page_num: usize| -> Vec<u8> {
            let mut s = String::new();
            for row in 0..20 {
                let y = 738.123457 - (row as f64) * 15.0;
                let ty = y + 2.0;
                s.push_str(&format!(
                    "q 1.000000 0.000000 0.000000 1.000000 0.000000 0.000000 cm \
0.941176 0.960784 0.980392 rg 48.000000 {y:.6} 516.000000 12.500000 re f \
0.100000 0.100000 0.120000 rg BT /F1 10.000000 Tf 54.000000 {ty:.6} Td \
(Page {page_num:02} Row {row:02}: Revenue summary.) Tj ET Q\n"
                ));
            }
            s.into_bytes()
        };

        let mut doc = Document::with_version("1.5");
        let mut decoded = HashMap::new();
        let mut pcm = Vec::new();
        let mut sids = Vec::new();
        let mut pids = Vec::new();

        for p in 1..=5 {
            let raw = build_page(p);
            let sid = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), raw.clone())));
            let mut pdict = Dictionary::new();
            pdict.set("Type", Object::Name(b"Page".to_vec()));
            pdict.set("Contents", Object::Reference(sid));
            let pid = doc.add_object(Object::Dictionary(pdict));
            decoded.insert(sid, raw);
            pcm.push((pid, vec![sid]));
            sids.push(sid);
            pids.push(pid);
        }

        let stats = optimize_vectors_document(&mut doc, &mut decoded, &pcm, false, false);
        assert_eq!(stats.dash_runs_synthesized, 5);
        assert_eq!(stats.dash_rects_eliminated, 100);
        assert!(stats.raw_bytes_saved > 5000);

        for (idx, &sid) in sids.iter().enumerate() {
            let out = String::from_utf8(decoded[&sid].clone()).unwrap();
            // Shared Form XObject hoisted across all 5 pages!
            assert!(out.contains("/VF0 Do"), "page {} missing /VF0 Do: {}", idx, &out[..200.min(out.len())]);
            // Row 0 keeps compact Td, subsequent rows rewritten to `1 0 0 1 x y Tm` for downstream BT/ET fusion!
            assert!(out.contains("54.000000 740.123457 Td"));
            assert!(out.contains("1 0 0 1 54.000000 725.123457 Tm"));
            // Per-row `q ... Q` wrappers eliminated (only single outer `q ... Q`)
            assert_eq!(out.matches(" Q").count(), 1);

            let pdict = doc.get_dictionary(pids[idx]).unwrap();
            let res = pdict.get(b"Resources").unwrap().as_dict().unwrap();
            let xobjs = res.get(b"XObject").unwrap().as_dict().unwrap();
            let form_ref = xobjs.get(b"VF0").unwrap().as_reference().unwrap();
            let form_st = doc.get_object(form_ref).unwrap().as_stream().unwrap();
            assert_eq!(form_st.dict.get(b"Subtype").unwrap().as_name().unwrap(), b"Form");
            assert!(form_st.dict.get(b"BBox").is_ok());
        }
    }

    #[test]
    fn bg_commutation_rejects_overlapping_foreground_text() {
        // Text in row 0 has huge 40pt font size so its descenders overlap row 1's rect!
        // Theorem V-A1 MUST reject commutation to preserve exact paint order!
        let mut s = String::new();
        for row in 0..5 {
            let y = 700.0 - (row as f64) * 15.0;
            s.push_str(&format!(
                "q .9 .9 .9 rg 48 {y} 500 12 re f 0 g BT /F1 40 Tf 54 {y} Td (Overlap {row}) Tj ET Q\n"
            ));
        }
        let raw = s.into_bytes();
        let mut doc = Document::with_version("1.5");
        let sid = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), raw.clone())));
        let mut pdict = Dictionary::new();
        pdict.set("Type", Object::Name(b"Page".to_vec()));
        pdict.set("Contents", Object::Reference(sid));
        let pid = doc.add_object(Object::Dictionary(pdict));
        let mut decoded = HashMap::new();
        decoded.insert(sid, raw.clone());

        let stats = optimize_vectors_document(&mut doc, &mut decoded, &[(pid, vec![sid])], false, false);
        assert_eq!(stats.dash_runs_synthesized, 0);
        assert_eq!(decoded[&sid], raw);
    }

    #[test]
    fn bg_commutation_handles_zebra_stripes() {
        // Alternating tinted (even) and untinted (odd) rows: tinted rows collapse into 1 AP-Dash with pitch 30!
        let mut s = String::new();
        for row in 0..10 {
            let y = 700.0 - (row as f64) * 15.0;
            let ty = y + 2.0;
            if row % 2 == 0 {
                s.push_str(&format!(
                    "q .92 .94 .96 rg 48 {y} 500 12.5 re f .1 .1 .1 rg BT /F1 10 Tf 54 {ty} Td (Even {row}) Tj ET Q\n"
                ));
            } else {
                s.push_str(&format!(
                    "q .1 .1 .1 rg BT /F1 10 Tf 54 {ty} Td (Odd {row}) Tj ET Q\n"
                ));
            }
        }
        let raw = s.into_bytes();
        let mut doc = Document::with_version("1.5");
        let sid = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), raw.clone())));
        let mut pdict = Dictionary::new();
        pdict.set("Type", Object::Name(b"Page".to_vec()));
        pdict.set("Contents", Object::Reference(sid));
        let pid = doc.add_object(Object::Dictionary(pdict));
        let mut decoded = HashMap::new();
        decoded.insert(sid, raw);

        let stats = optimize_vectors_document(&mut doc, &mut decoded, &[(pid, vec![sid])], false, false);
        assert_eq!(stats.dash_runs_synthesized, 1);
        assert_eq!(stats.dash_rects_eliminated, 5);
        let out = String::from_utf8(decoded[&sid].clone()).unwrap();
        // Pitch = 30, dash = 12.5 -> gap = 17.5!
        assert!(out.contains("500 w 0 J[12.5 17.5]0 d"), "unexpected out: {out}");
    }

    #[test]
    fn form_xobject_factors_repeated_vector_motifs_translation_invariant() {
        // Repeated multi-color badge/icon `q ... Q` placed at 4 distinct positions (dx, dy)!
        let mut s = String::new();
        for &(ox, oy) in &[(50.0, 700.0), (150.0, 700.0), (250.0, 620.0), (350.0, 540.0)] {
            s.push_str(&format!(
                "q 0.2 0.4 0.8 rg {ox} {oy} 24 24 re f \
1 0.8 0 rg {} {} m {} {} l {} {} l {} {} l h f \
0 0 0 RG 1.5 w {ox} {oy} 24 24 re S Q\n",
                ox + 12.0, oy + 20.0,
                ox + 20.0, oy + 12.0,
                ox + 12.0, oy + 4.0,
                ox + 4.0, oy + 12.0,
            ));
        }
        let raw = s.into_bytes();
        let mut doc = Document::with_version("1.5");
        let sid = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), raw.clone())));
        let mut pdict = Dictionary::new();
        pdict.set("Type", Object::Name(b"Page".to_vec()));
        pdict.set("Contents", Object::Reference(sid));
        let pid = doc.add_object(Object::Dictionary(pdict));
        let mut decoded = HashMap::new();
        decoded.insert(sid, raw.clone());

        let stats = optimize_vectors_document(&mut doc, &mut decoded, &[(pid, vec![sid])], false, false);
        assert!(stats.raw_bytes_saved > 100);
        let out = String::from_utf8(decoded[&sid].clone()).unwrap();
        assert_eq!(out.matches("/VF0 Do").count(), 4, "out={out}");
        assert!(out.contains("q 1 0 0 1 150 700 cm/VF0 Do Q"), "out={out}");
        let pdict = doc.get_dictionary(pid).unwrap();
        let res = pdict.get(b"Resources").unwrap().as_dict().unwrap();
        let xobjs = res.get(b"XObject").unwrap().as_dict().unwrap();
        assert!(xobjs.get(b"VF0").is_ok());
    }

    #[test]
    fn curvature_dp_collapses_circle_and_preserves_sharp_corners() {
        // 1. Build a 32-segment cubic Bezier circle of radius 25 centered at (100, 100)
        let r = 25.0f64;
        let cx = 100.0f64;
        let cy = 100.0f64;
        let n = 32usize;
        let dtheta = std::f64::consts::TAU / (n as f64);
        let k_tan = (4.0 / 3.0) * (dtheta / 4.0).tan();

        let mut circle_ops = Vec::with_capacity(n + 2);
        circle_ops.push(PathOp::M(cx + r, cy));
        for idx in 0..n {
            let a0 = (idx as f64) * dtheta;
            let a1 = ((idx + 1) as f64) * dtheta;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = (cx + r * c0, cy + r * s0);
            let p3 = (cx + r * c1, cy + r * s1);
            let p1 = (p0.0 - k_tan * r * s0, p0.1 + k_tan * r * c0);
            let p2 = (p3.0 + k_tan * r * s1, p3.1 - k_tan * r * c1);
            circle_ops.push(PathOp::C(p1.0, p1.1, p2.0, p2.1, p3.0, p3.1));
        }
        circle_ops.push(PathOp::H);

        let simp = simplify_subpath_curvature_dp(&circle_ops, 0.35, true, 2)
            .expect("32-cubic circle must simplify");
        let simp_cubics = simp
            .iter()
            .filter(|op| matches!(op, PathOp::C(_, _, _, _, _, _)))
            .count();
        assert!(simp_cubics <= 4, "expected <= 4 cubics, got {}", simp_cubics);

        // Verify true max radial error of every fitted cubic is <= 0.35 pt!
        let mut cur = (cx + r, cy);
        let mut max_err = 0.0f64;
        for &op in &simp {
            match op {
                PathOp::M(x, y) => cur = (x, y),
                PathOp::C(x1, y1, x2, y2, x3, y3) => {
                    for s in 0..=40 {
                        let t = (s as f64) / 40.0;
                        let q = eval_cubic(cur, (x1, y1), (x2, y2), (x3, y3), t);
                        let rad = (q.0 - cx).hypot(q.1 - cy);
                        max_err = max_err.max((rad - r).abs());
                    }
                    cur = (x3, y3);
                }
                _ => {}
            }
        }
        assert!(max_err <= 0.35, "radial error {} exceeded 0.35!", max_err);

        // 2. Sharp-cornered 8-point star (turning angle >> 25 deg at every vertex) MUST NOT simplify!
        let mut star_ops = Vec::new();
        for idx in 0..16 {
            let a = (idx as f64) * std::f64::consts::TAU / 16.0;
            let rad = if idx % 2 == 0 { 40.0 } else { 15.0 };
            let px = 100.0 + rad * a.cos();
            let py = 100.0 + rad * a.sin();
            if idx == 0 {
                star_ops.push(PathOp::M(px, py));
            } else {
                star_ops.push(PathOp::L(px, py));
            }
        }
        star_ops.push(PathOp::H);
        assert!(simplify_subpath_curvature_dp(&star_ops, 0.35, true, 2).is_none());

        // 3. Verify `lossless = true` NEVER invokes Curvature-DP on a standalone 32-cubic stroked circle!
        let mut raw_circle = Vec::new();
        emit_raw_subpath(&mut raw_circle, &circle_ops, false, 3);
        raw_circle.extend_from_slice(b" S\n");
        let mut doc = Document::with_version("1.5");
        let sid = doc.add_object(Object::Stream(Stream::new(Dictionary::new(), raw_circle.clone())));
        let mut pdict = Dictionary::new();
        pdict.set("Type", Object::Name(b"Page".to_vec()));
        pdict.set("Contents", Object::Reference(sid));
        let pid = doc.add_object(Object::Dictionary(pdict));
        let mut decoded_ll = HashMap::new();
        decoded_ll.insert(sid, raw_circle.clone());
        let stats_ll = optimize_vectors_document(&mut doc, &mut decoded_ll, &[(pid, vec![sid])], true, false);
        assert_eq!(stats_ll.raw_bytes_saved, 0);
        assert_eq!(decoded_ll[&sid], raw_circle);

        // And `!lossless` DOES simplify the standalone 32-cubic stroked circle!
        let mut decoded_eb = HashMap::new();
        decoded_eb.insert(sid, raw_circle.clone());
        let stats_eb = optimize_vectors_document(&mut doc, &mut decoded_eb, &[(pid, vec![sid])], false, false);
        assert!(stats_eb.raw_bytes_saved > 300, "expected big byte savings on 32-cubic circle");
    }

    #[test]
    fn swar_bt_skipper_tracks_text_state_and_strings() {
        // Test SWAR BT..ET across all 0..16 byte alignments with literal strings containing ET/Tc, comments, /ET names!
        for pad in 0..16 {
            let mut s = " ".repeat(pad);
            s.push_str(
                "/F1 12 Tf 1 0 0 1 10 20 Tm \
((nested ET) \\( 5 Tc \\) ET) Tj \
% comment with ET and 9 Tz\n\
/ET /Tc <01cb02ed> Tj \
1.5 Tc 95 Tz 2 Tr -0.5 Ts \
10 0 Td (real text) Tj ET AFTER",
            );
            let bytes = s.as_bytes();
            let mut pos = 0usize;
            let mut gs = GState::initial_page_default();
            skip_bt_block_swar(bytes, &mut pos, &mut gs);
            assert_eq!(&bytes[pos..], b" AFTER", "alignment pad={pad}");
            assert!((gs.tc - 1.5).abs() < 1e-6);
            assert!((gs.tz - 95.0).abs() < 1e-6);
            assert_eq!(gs.tr, 2);
            assert!((gs.ts + 0.5).abs() < 1e-6);
        }
    }
}
