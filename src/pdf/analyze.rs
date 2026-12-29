use lopdf::{Document, Object, ObjectId};
use crate::par::*;
use std::collections::{HashMap, HashSet};

/// 2D affine transform matrix [a, b, c, d, e, f] in PDF convention:
/// x' = a*x + c*y + e
/// y' = b*x + d*y + f
#[derive(Debug, Clone, Copy)]
struct Matrix([f64; 6]);

impl Matrix {
    fn identity() -> Self {
        Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    }

    /// PDF `cm` operator pre-multiplies: CTM_new = M * CTM_old
    fn concat(self, m: Self) -> Self {
        let [a1, b1, c1, d1, e1, f1] = m.0;
        let [a2, b2, c2, d2, e2, f2] = self.0;
        Self([
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ])
    }

    /// Rendered width and height in PDF points (1 pt = 1/72 inch) of the unit square [0,1]x[0,1].
    fn unit_square_size_pt(self) -> (f64, f64) {
        let [a, b, c, d, _, _] = self.0;
        let w = (a * a + b * b).sqrt();
        let h = (c * c + d * d).sqrt();
        (w, h)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ImagePlacement {
    /// Maximum rendered width in PDF points (1/72 in) across all invocations
    pub max_width_pt: f64,
    /// Maximum rendered height in PDF points (1/72 in) across all invocations
    pub max_height_pt: f64,
    /// Total number of times this image is drawn across the document
    pub draw_count: usize,
}

/// Describes a page that appears to be a full-page raster scan (candidate for MRC).
#[derive(Debug, Clone)]
pub struct ScanCandidate {
    pub page_id: ObjectId,
    pub page_width_pt: f64,
    pub page_height_pt: f64,
    pub image_id: ObjectId,
    pub xobject_name: Vec<u8>,
    pub drawn_width_pt: f64,
    pub drawn_height_pt: f64,
    pub has_visible_text: bool,
}

#[derive(Debug, Default)]
pub struct DocAnalysis {
    pub image_placements: HashMap<ObjectId, ImagePlacement>,
    pub scan_candidates: Vec<ScanCandidate>,
    pub content_stream_ids: HashSet<ObjectId>,
    pub page_content_map: Vec<(ObjectId, Vec<ObjectId>)>,
}

/// Lightweight, parallel PDF content stream analysis.
/// Computes rendered display dimensions for every Image XObject and detects scan pages.
/// Only scans pages that actually reference XObjects (skips pure-text pages completely!).
pub fn analyze_document(doc: &Document) -> DocAnalysis {
    let mut analysis = DocAnalysis::default();
    let pages: Vec<ObjectId> = doc.get_pages().values().copied().collect();

    // Collect content stream IDs & filter pages that actually have XObjects!
    let mut pages_with_xobjs: Vec<(ObjectId, (f64, f64), HashMap<Vec<u8>, ObjectId>)> = Vec::new();
    analysis.page_content_map.reserve(pages.len());
    for &page_id in &pages {
        let mut page_cids = Vec::new();
        if let Ok(page_dict) = doc.get_dictionary(page_id) {
            if let Ok(contents_obj) = page_dict.get(b"Contents") {
                collect_stream_ids_ordered(doc, contents_obj, &mut page_cids);
                for &cid in &page_cids {
                    analysis.content_stream_ids.insert(cid);
                }
            }
        }
        analysis.page_content_map.push((page_id, page_cids));
        let xobjects = get_page_xobjects(doc, page_id);
        if !xobjects.is_empty() {
            let size = get_page_size_pt(doc, page_id).unwrap_or((612.0, 792.0));
            pages_with_xobjs.push((page_id, size, xobjects));
        }
    }

    // Scan pages with XObjects in parallel across all CPU cores!
    let page_results: Vec<(HashMap<ObjectId, ImagePlacement>, Option<ScanCandidate>)> =
        pages_with_xobjs
            .par_iter()
            .map(|(page_id, (page_w, page_h), xobjects)| {
                let mut local_placements = HashMap::new();
                let content_bytes = match doc.get_page_content(*page_id) {
                    Ok(b) if !b.is_empty() => b,
                    _ => return (local_placements, None),
                };

                let mut page_draws: Vec<(ObjectId, Vec<u8>, f64, f64)> = Vec::new();
                let mut has_visible_text = false;
                let mut visited_forms = HashSet::new();

                scan_content_stream(
                    doc,
                    &content_bytes,
                    xobjects,
                    Matrix::identity(),
                    &mut local_placements,
                    &mut page_draws,
                    &mut has_visible_text,
                    &mut visited_forms,
                    0,
                );

                let scan_cand = if page_draws.len() == 1 {
                    let (img_id, name, dw, dh) = &page_draws[0];
                    let page_area = (page_w * page_h).max(1.0);
                    let coverage = (dw * dh) / page_area;
                    if coverage >= 0.65 && *dw >= 200.0 && *dh >= 200.0 {
                        Some(ScanCandidate {
                            page_id: *page_id,
                            page_width_pt: *page_w,
                            page_height_pt: *page_h,
                            image_id: *img_id,
                            xobject_name: name.clone(),
                            drawn_width_pt: *dw,
                            drawn_height_pt: *dh,
                            has_visible_text,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                (local_placements, scan_cand)
            })
            .collect();

    for (local_pl, maybe_cand) in page_results {
        for (oid, pl) in local_pl {
            let entry = analysis.image_placements.entry(oid).or_insert(ImagePlacement {
                max_width_pt: 0.0,
                max_height_pt: 0.0,
                draw_count: 0,
            });
            if pl.max_width_pt > entry.max_width_pt {
                entry.max_width_pt = pl.max_width_pt;
            }
            if pl.max_height_pt > entry.max_height_pt {
                entry.max_height_pt = pl.max_height_pt;
            }
            entry.draw_count += pl.draw_count;
        }
        if let Some(c) = maybe_cand {
            analysis.scan_candidates.push(c);
        }
    }

    // Filter out scan candidates whose image is shared across multiple pages or has visible text overlay
    analysis.scan_candidates.retain(|c| {
        let single_use = analysis
            .image_placements
            .get(&c.image_id)
            .map(|p| p.draw_count == 1)
            .unwrap_or(false);
        single_use && !c.has_visible_text
    });

    analysis
}

fn collect_stream_ids_ordered(doc: &Document, obj: &Object, out: &mut Vec<ObjectId>) {
    match obj {
        Object::Reference(id) => {
            if let Ok(resolved) = doc.get_object(*id) {
                match resolved {
                    Object::Stream(_) => {
                        out.push(*id);
                    }
                    Object::Array(arr) => {
                        for item in arr {
                            collect_stream_ids_ordered(doc, item, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        Object::Array(arr) => {
            for item in arr {
                collect_stream_ids_ordered(doc, item, out);
            }
        }
        _ => {}
    }
}

fn get_page_size_pt(doc: &Document, page_id: ObjectId) -> Option<(f64, f64)> {
    // Walk up /Parent chain to inherit /MediaBox or /CropBox
    let mut cur = Some(page_id);
    let mut depth = 0;
    while let Some(id) = cur {
        if depth > 16 {
            break;
        }
        depth += 1;
        let dict = doc.get_dictionary(id).ok()?;
        for key in [b"CropBox".as_slice(), b"MediaBox".as_slice()] {
            if let Ok(obj) = dict.get(key) {
                let arr = match obj {
                    Object::Reference(rid) => doc.get_object(*rid).ok()?.as_array().ok()?,
                    Object::Array(a) => a,
                    _ => continue,
                };
                if arr.len() == 4 {
                    let x0 = obj_to_f64(&arr[0])?;
                    let y0 = obj_to_f64(&arr[1])?;
                    let x1 = obj_to_f64(&arr[2])?;
                    let y1 = obj_to_f64(&arr[3])?;
                    return Some(((x1 - x0).abs(), (y1 - y0).abs()));
                }
            }
        }
        cur = dict
            .get(b"Parent")
            .ok()
            .and_then(|o| o.as_reference().ok());
    }
    None
}

fn get_page_xobjects(doc: &Document, page_id: ObjectId) -> HashMap<Vec<u8>, ObjectId> {
    let mut map = HashMap::new();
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
            extract_xobjects_from_resources(doc, res_obj, &mut map);
            if !map.is_empty() {
                break;
            }
        }
        cur = dict
            .get(b"Parent")
            .ok()
            .and_then(|o| o.as_reference().ok());
    }
    map
}

fn extract_xobjects_from_resources(
    doc: &Document,
    res_obj: &Object,
    map: &mut HashMap<Vec<u8>, ObjectId>,
) {
    let res_dict = match res_obj {
        Object::Reference(rid) => match doc.get_dictionary(*rid) {
            Ok(d) => d,
            Err(_) => return,
        },
        Object::Dictionary(d) => d,
        _ => return,
    };
    let Ok(xobj) = res_dict.get(b"XObject") else {
        return;
    };
    let xobj_dict = match xobj {
        Object::Reference(rid) => match doc.get_dictionary(*rid) {
            Ok(d) => d,
            Err(_) => return,
        },
        Object::Dictionary(d) => d,
        _ => return,
    };
    for (name, val) in xobj_dict.iter() {
        if let Ok(oid) = val.as_reference() {
            map.entry(name.clone()).or_insert(oid);
        }
    }
}

fn obj_to_f64(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(f) => Some(*f as f64),
        _ => None,
    }
}

#[derive(Debug, Clone)]
enum Token {
    Number(f64),
    Name(Vec<u8>),
    Op(Vec<u8>),
    Other,
}

/// Fast byte-level tokenizer for PDF content streams.
/// Handles strings (...), hex strings <...>, comments %, arrays, and skips inline images BI..EI.
fn tokenize_content(data: &[u8]) -> Vec<Token> {
    let mut tokens = Vec::with_capacity(data.len() / 8);
    let n = data.len();
    let mut i = 0;

    while i < n {
        let b = data[i];
        // Skip whitespace
        if b.is_ascii_whitespace() || b == 0 {
            i += 1;
            continue;
        }
        // Comment
        if b == b'%' {
            while i < n && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Literal string (...)
        if b == b'(' {
            let mut depth = 1usize;
            i += 1;
            while i < n && depth > 0 {
                match data[i] {
                    b'\\' => i += 2,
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
            tokens.push(Token::Other);
            continue;
        }
        // Dict << >> or hex string <...>
        if b == b'<' {
            if i + 1 < n && data[i + 1] == b'<' {
                i += 2;
                tokens.push(Token::Other);
            } else {
                i += 1;
                while i < n && data[i] != b'>' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                tokens.push(Token::Other);
            }
            continue;
        }
        if b == b'>' {
            if i + 1 < n && data[i + 1] == b'>' {
                i += 2;
            } else {
                i += 1;
            }
            tokens.push(Token::Other);
            continue;
        }
        // Array brackets
        if b == b'[' || b == b']' {
            i += 1;
            tokens.push(Token::Other);
            continue;
        }
        // Name /Foo
        if b == b'/' {
            i += 1;
            let start = i;
            while i < n && !is_pdf_delim_or_ws(data[i]) {
                i += 1;
            }
            tokens.push(Token::Name(data[start..i].to_vec()));
            continue;
        }
        // Number or operator
        let start = i;
        while i < n && !is_pdf_delim_or_ws(data[i]) {
            i += 1;
        }
        let slice = &data[start..i];
        // Handle inline image: BI ... ID <binary> EI
        if slice == b"ID" {
            // Skip until whitespace + "EI" + whitespace/EOF
            if i < n {
                i += 1;
            }
            while i + 2 < n {
                if data[i].is_ascii_whitespace()
                    && data[i + 1] == b'E'
                    && data[i + 2] == b'I'
                    && (i + 3 == n || data[i + 3].is_ascii_whitespace())
                {
                    i += 3;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if let Some(num) = parse_pdf_number(slice) {
            tokens.push(Token::Number(num));
        } else {
            tokens.push(Token::Op(slice.to_vec()));
        }
    }

    tokens
}

#[inline]
fn is_pdf_delim_or_ws(b: u8) -> bool {
    b.is_ascii_whitespace()
        || b == 0
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

#[inline]
fn parse_pdf_number(s: &[u8]) -> Option<f64> {
    if s.is_empty() {
        return None;
    }
    let first = s[0];
    if !(first.is_ascii_digit() || first == b'+' || first == b'-' || first == b'.') {
        return None;
    }
    std::str::from_utf8(s).ok()?.parse::<f64>().ok()
}

#[allow(clippy::too_many_arguments)]
fn scan_content_stream(
    doc: &Document,
    content: &[u8],
    xobjects: &HashMap<Vec<u8>, ObjectId>,
    initial_ctm: Matrix,
    placements: &mut HashMap<ObjectId, ImagePlacement>,
    page_draws: &mut Vec<(ObjectId, Vec<u8>, f64, f64)>,
    has_visible_text: &mut bool,
    visited_forms: &mut HashSet<ObjectId>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }

    let tokens = tokenize_content(content);
    let mut stack: Vec<Matrix> = Vec::with_capacity(16);
    let mut ctm = initial_ctm;
    let mut operands: Vec<Token> = Vec::with_capacity(16);
    let mut text_render_mode: i64 = 0; // 3 = invisible (OCR layer!)

    for tok in tokens {
        match tok {
            Token::Op(op) => {
                match op.as_slice() {
                    b"q" => {
                        stack.push(ctm);
                    }
                    b"Q" => {
                        if let Some(prev) = stack.pop() {
                            ctm = prev;
                        }
                    }
                    b"cm" => {
                        if operands.len() >= 6 {
                            let base = operands.len() - 6;
                            let nums: Vec<f64> = operands[base..]
                                .iter()
                                .filter_map(|t| match t {
                                    Token::Number(v) => Some(*v),
                                    _ => None,
                                })
                                .collect();
                            if nums.len() == 6 {
                                let m = Matrix([
                                    nums[0], nums[1], nums[2], nums[3], nums[4], nums[5],
                                ]);
                                ctm = ctm.concat(m);
                            }
                        }
                    }
                    b"Tr" => {
                        if let Some(Token::Number(v)) = operands.last() {
                            text_render_mode = *v as i64;
                        }
                    }
                    b"Tj" | b"TJ" | b"'" | b"\"" => {
                        if text_render_mode != 3 {
                            *has_visible_text = true;
                        }
                    }
                    b"Do" => {
                        if let Some(Token::Name(name)) = operands.last() {
                            if let Some(&xobj_id) = xobjects.get(name) {
                                handle_xobject_draw(
                                    doc,
                                    xobj_id,
                                    name,
                                    ctm,
                                    placements,
                                    page_draws,
                                    has_visible_text,
                                    visited_forms,
                                    depth,
                                );
                            }
                        }
                    }
                    _ => {}
                }
                operands.clear();
            }
            other => {
                if operands.len() < 32 {
                    operands.push(other);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_xobject_draw(
    doc: &Document,
    xobj_id: ObjectId,
    name: &[u8],
    ctm: Matrix,
    placements: &mut HashMap<ObjectId, ImagePlacement>,
    page_draws: &mut Vec<(ObjectId, Vec<u8>, f64, f64)>,
    has_visible_text: &mut bool,
    visited_forms: &mut HashSet<ObjectId>,
    depth: usize,
) {
    let Ok(Object::Stream(stream)) = doc.get_object(xobj_id) else {
        return;
    };
    let subtype = stream
        .dict
        .get(b"Subtype")
        .ok()
        .and_then(|o| o.as_name().ok());

    match subtype {
        Some(b"Image") => {
            let (w_pt, h_pt) = ctm.unit_square_size_pt();
            let entry = placements.entry(xobj_id).or_insert(ImagePlacement {
                max_width_pt: 0.0,
                max_height_pt: 0.0,
                draw_count: 0,
            });
            if w_pt > entry.max_width_pt {
                entry.max_width_pt = w_pt;
            }
            if h_pt > entry.max_height_pt {
                entry.max_height_pt = h_pt;
            }
            entry.draw_count += 1;
            page_draws.push((xobj_id, name.to_vec(), w_pt, h_pt));
        }
        Some(b"Form") => {
            if !visited_forms.insert(xobj_id) {
                return;
            }
            let mut form_ctm = ctm;
            if let Ok(Object::Array(m_arr)) = stream.dict.get(b"Matrix") {
                if m_arr.len() == 6 {
                    let nums: Vec<f64> = m_arr.iter().filter_map(obj_to_f64).collect();
                    if nums.len() == 6 {
                        form_ctm = form_ctm.concat(Matrix([
                            nums[0], nums[1], nums[2], nums[3], nums[4], nums[5],
                        ]));
                    }
                }
            }
            let mut form_xobjects = HashMap::new();
            if let Ok(res_obj) = stream.dict.get(b"Resources") {
                extract_xobjects_from_resources(doc, res_obj, &mut form_xobjects);
            }
            let decoded = stream
                .decompressed_content()
                .unwrap_or_else(|_| stream.content.clone());
            scan_content_stream(
                doc,
                &decoded,
                &form_xobjects,
                form_ctm,
                placements,
                page_draws,
                has_visible_text,
                visited_forms,
                depth + 1,
            );
            visited_forms.remove(&xobj_id);
        }
        _ => {}
    }
}
