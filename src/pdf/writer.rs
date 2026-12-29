use crate::codecs::flate::{
    apply_png_up_predictor, compress_flate_level, compress_flate_two_block,
};
use crate::config::CompressConfig;
use anyhow::Result;
use lopdf::{Dictionary, Document, Object, ObjectId, StringFormat};
use crate::par::*;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Write};

/// Zero-double-buffer counting writer wrapping any `W: Write` in a 64 KiB `BufWriter`.
/// Eliminates allocating & page-faulting a redundant multi-megabyte output `Vec<u8>`
/// while keeping small dictionary writes buffered in L1/L2 cache!
struct CountingBufWriter<'a, W: Write> {
    inner: BufWriter<&'a mut W>,
    pos: u64,
}

impl<'a, W: Write> CountingBufWriter<'a, W> {
    #[inline]
    fn new(writer: &'a mut W) -> Self {
        Self {
            inner: BufWriter::with_capacity(64 * 1024, writer),
            pos: 0,
        }
    }

    #[inline(always)]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_all(bytes)?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> Result<()> {
        self.inner.flush()?;
        Ok(())
    }
}

const FLAT_REMAP_LIMIT: u32 = 500_000;
/// Maximum number of objects packed into a single `/Type /ObjStm` stream
/// (safely within ISO 32000-1 XRef W[2]=2 u16 limit of 65,535 and Poppler/MuPDF/Acrobat limits).
const MAX_OBJSTM_OBJS: usize = 8192;
/// Target uncompressed body byte budget per `/Type /ObjStm`.
/// Larger chunks amortize ObjStm object dicts, zlib headers, and 11-symbol header Huffman trees.
const TARGET_OBJSTM_BYTES: usize = 1024 * 1024;
/// Break an ObjStm early on a structural type boundary only once the body is already very large
/// (splitting into multiple ObjStms resets the 32 KiB LZ77 history and duplicates ObjStm headers;
/// internal schema/alphabet shifts are tracked via `body_segment_breaks` for multi-block Flate!).
const SOFT_TYPE_BREAK_BYTES: usize = 768 * 1024;
/// Minimum segment byte length before recording an internal `body_segment_breaks` marker
/// at a `(type_rank, schema_hash)` transition inside a `RawObjStm`.
const MIN_SEGMENT_BREAK_BYTES: usize = 4 * 1024;
/// Total raw ObjStm threshold below which we use joint level 10 / Zopfli parsing (< 1 ms).
const OBJSTM_SMALL_L12_BUDGET: usize = 32 * 1024;

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const DIGIT_PAIRS: &[u8; 200] = b"00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";

/// Lookup table for unescaped PDF name bytes (ISO 32000-1 §7.3.5).
const SAFE_NAME_LUT: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0x21usize;
    while i < 0x7F {
        t[i] = !matches!(
            i as u8,
            b'#' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        );
        i += 1;
    }
    t
};

/// Writes a tightly packed PDF 1.5+ file with:
/// - Frequency-ordered, structurally type-clustered dense object renumbering (1..=N)
/// - Constant-prefix canonical dictionary key ordering (maximizing unbroken LZ77 matches)
/// - Homogeneous, byte-budgeted Object Streams (/Type /ObjStm) compressed with
///   heterogeneous two-block zlib (L12 11-symbol offset header + L8 PDF body)
/// - Zero-allocation compact dictionary/array/float serialization
/// - Minimal-width Cross-Reference Stream (/Type /XRef) with adaptive encoding
pub fn save_optimized_pdf<W: Write>(
    doc: &mut Document,
    writer: &mut W,
    cfg: &CompressConfig,
) -> Result<()> {
    save_optimized_pdf_impl(doc, writer, cfg, true)
}

/// Consuming entry point for the compression pipeline: skips rebuilding `doc.objects`'s
/// `BTreeMap` right before `doc` is dropped.
pub(crate) fn save_optimized_pdf_consuming<W: Write>(
    mut doc: Document,
    writer: &mut W,
    cfg: &CompressConfig,
) -> Result<()> {
    save_optimized_pdf_impl(&mut doc, writer, cfg, false)
}

fn save_optimized_pdf_impl<W: Write>(
    doc: &mut Document,
    writer: &mut W,
    cfg: &CompressConfig,
    restore_doc: bool,
) -> Result<()> {
    // 1. Renumber objects densely 1..=N (generation 0) directly into a flat Vec<Option<Object>>
    // for O(1) cache-linear serialization without BTreeMap random-insert or lookup overhead.
    // When object_streams is enabled:
    // - Exact document-wide reference in-degrees assign the hottest shared objects compact 1-2 digit IDs
    // - Packable clusters undergo 32 KiB window-locality combinatorial seriation (ATSP approximation)
    // - Top-level streams follow first-reference order (keeping /Page /Contents IDs strictly monotonic!)
    let (ordered_objs, packable_count, packable_clusters) =
        renumber_dense_clustered(doc, cfg.object_streams, cfg.ultra_flate);
    let total_doc_objs = ordered_objs.len() as u32;

    // 2. If object_streams disabled, write compact PDF 1.5 with classic xref
    if !cfg.object_streams {
        let res = write_classic_compact(&ordered_objs, &doc.trailer, writer);
        if restore_doc {
            restore_doc_objects(doc, ordered_objs);
        }
        return res;
    }

    let num_packable = packable_count as usize;
    let objstm_start_id = total_doc_objs + 1;

    // 2b. Data-driven per-schema variance-ordered dictionary key ranking (Smith's rule over
    // adjacent match rates in final seriated order -> maximal unbroken LZ77 constant prefix!).
    let schema_key_orders = compute_schema_key_orders(&ordered_objs[..num_packable]);

    // 3. Build dynamic byte-budgeted, schema-homogeneous raw ObjStm payloads in one pass,
    // tracking `body_segment_breaks` at internal type/schema alphabet transitions.
    struct RawObjStm {
        objstm_id: u32,
        header: Vec<u8>,
        body: Vec<u8>,
        /// Byte offsets inside `body` where the serialized dictionary type/schema alphabet
        /// shifts (ready for multi-block DP Flate partitioning).
        #[allow(dead_code)]
        body_segment_breaks: Vec<usize>,
        start_obj_id: u32,
        count: u16,
    }

    let mut raw_objstms: Vec<RawObjStm> = Vec::new();
    let mut total_objstm_raw = 0usize;

    if num_packable > 0 {
        let mut idx = 0usize;

        while idx < num_packable {
            let remaining = num_packable - idx;
            let est_objs = remaining.min(MAX_OBJSTM_OBJS);
            let mut header: Vec<u8> = Vec::with_capacity(est_objs * 12);
            let mut body: Vec<u8> =
                Vec::with_capacity((est_objs * 112).min(TARGET_OBJSTM_BYTES + 4096));
            let mut body_segment_breaks: Vec<usize> = Vec::new();

            let chunk_start_id = (idx + 1) as u32;
            let mut count = 0usize;
            let mut prev_cluster = packable_clusters.get(idx).copied().unwrap_or((12, 0));
            let mut last_seg_break = 0usize;

            while idx < num_packable && count < MAX_OBJSTM_OBJS {
                let cluster = packable_clusters.get(idx).copied().unwrap_or((12, 0));
                if count > 0 {
                    let cluster_changed = cluster != prev_cluster;
                    if body.len() >= TARGET_OBJSTM_BYTES
                        || (cluster.0 != prev_cluster.0 && body.len() >= SOFT_TYPE_BREAK_BYTES)
                    {
                        break;
                    }
                    if cluster_changed && body.len().saturating_sub(last_seg_break) >= MIN_SEGMENT_BREAK_BYTES {
                        body_segment_breaks.push(body.len());
                        last_seg_break = body.len();
                    }
                }
                prev_cluster = cluster;

                let obj_id = (idx + 1) as u32;
                let offset = body.len();
                write_u32_ascii(&mut header, obj_id);
                header.push(b' ');
                write_usize_ascii(&mut header, offset);
                header.push(b' ');

                if let Some(obj) = ordered_objs[idx].as_ref() {
                    serialize_object_ordered(&mut body, obj, Some(&schema_key_orders));
                } else {
                    body.extend_from_slice(b"null");
                }
                body.push(b'\n');

                idx += 1;
                count += 1;
            }

            total_objstm_raw += header.len() + body.len();

            let objstm_id = objstm_start_id + raw_objstms.len() as u32;
            raw_objstms.push(RawObjStm {
                objstm_id,
                header,
                body,
                body_segment_breaks,
                start_obj_id: chunk_start_id,
                count: count as u16,
            });
        }
    }

    // 4. Compress ObjStm streams:
    // - Small documents (<= 32 KiB total raw) or `--ultra`: joint L10 / Zopfli (warm compressor!)
    // - Large ObjStms: Heterogeneous Two-Block Zlib (`header` at L12 with dedicated 11-symbol
    //   Huffman tree — <0.5 ms on 8 KiB! — plus `body` at near-optimal L10 for <= 160 KiB or
    //   fast L9 + Token-Stream 1D DP for > 160 KiB so single-core write time stays <= 20 ms!)
    let ultra = cfg.ultra_flate;
    let use_small_l10 = ultra || total_objstm_raw <= OBJSTM_SMALL_L12_BUDGET;

    let compress_one = |stm: RawObjStm| -> Result<(u32, Vec<u8>, usize, u32, u16)> {
        let first = stm.header.len();
        let compressed = if use_small_l10 {
            let mut raw = stm.header;
            raw.extend_from_slice(&stm.body);
            compress_flate_level(&raw, if ultra { 12 } else { 10 }, ultra)?
        } else if stm.header.len() >= 512 && stm.body.len() >= 16 * 1024 {
            let body_lvl = if stm.body.len() <= 160 * 1024 { 10 } else { 9 };
            compress_flate_two_block(&stm.header, 12, &stm.body, body_lvl, false)?
        } else {
            let mut raw = stm.header;
            raw.extend_from_slice(&stm.body);
            compress_flate_level(&raw, 9, false)?
        };
        Ok((
            stm.objstm_id,
            compressed,
            first,
            stm.start_obj_id,
            stm.count,
        ))
    };

    let built_objstms: Result<Vec<(u32, Vec<u8>, usize, u32, u16)>> = if raw_objstms.len() >= 2 {
        raw_objstms.into_par_iter().map(compress_one).collect()
    } else {
        raw_objstms.into_iter().map(compress_one).collect()
    };
    let built_objstms = built_objstms?;

    let xref_id = objstm_start_id + built_objstms.len() as u32;
    let total_size = xref_id + 1;

    // XRef entry table: (type, field2, field3)
    // type 0 = free, type 1 = uncompressed offset, type 2 = compressed in ObjStm
    let mut xref_entries: Vec<(u8, u64, u16)> = vec![(0, 0, 0); total_size as usize];
    xref_entries[0] = (0, 0, 65535);

    // Stream directly to `writer` through a 64 KiB BufWriter (zero redundant 2-3 MiB buffer copy!)
    let mut cw = CountingBufWriter::new(writer);
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    cw.write_bytes(b"%PDF-1.5\n%\xE2\xE3\xCF\xD3\n")?;

    // 5. Write top-level objects (Streams & Encrypt, IDs (packable_count+1)..=total_doc_objs)
    for idx in num_packable..ordered_objs.len() {
        let id = (idx + 1) as u32;
        let offset = cw.pos;
        xref_entries[id as usize] = (1, offset, 0);

        scratch.clear();
        write_u32_ascii(&mut scratch, id);
        match ordered_objs[idx].as_ref() {
            Some(Object::Stream(stream)) => {
                // ISO 32000-1 §7.3.8.1 & §7.3.10: `<<` and `>>` are PDF delimiters, so
                // `N 0 obj<<...>>stream\n` saves 2 redundant newlines per stream!
                scratch.extend_from_slice(b" 0 obj");
                serialize_stream_dict(&mut scratch, &stream.dict, stream.content.len());
                scratch.extend_from_slice(b"stream\n");
                cw.write_bytes(&scratch)?;
                cw.write_bytes(&stream.content)?;
                cw.write_bytes(b"\nendstream\nendobj\n")?;
            }
            Some(obj) => {
                scratch.extend_from_slice(b" 0 obj\n");
                serialize_object(&mut scratch, obj);
                scratch.extend_from_slice(b"\nendobj\n");
                cw.write_bytes(&scratch)?;
            }
            None => {
                scratch.extend_from_slice(b" 0 obj\nendobj\n");
                cw.write_bytes(&scratch)?;
            }
        }
    }

    // 6. Write compressed Object Streams (encoding packable IDs 1..=packable_count)
    let mut max_objstm_idx: u16 = 0;
    for &(objstm_id, ref compressed, first, start_obj_id, count) in &built_objstms {
        let offset = cw.pos;
        xref_entries[objstm_id as usize] = (1, offset, 0);

        if count > 0 {
            max_objstm_idx = max_objstm_idx.max(count - 1);
            for pos in 0..count {
                let inner_id = start_obj_id as usize + pos as usize;
                xref_entries[inner_id] = (2, objstm_id as u64, pos);
            }
        }

        scratch.clear();
        write_u32_ascii(&mut scratch, objstm_id);
        scratch.extend_from_slice(b" 0 obj<</Type/ObjStm/Filter/FlateDecode/N ");
        write_u32_ascii(&mut scratch, count as u32);
        scratch.extend_from_slice(b"/First ");
        write_usize_ascii(&mut scratch, first);
        scratch.extend_from_slice(b"/Length ");
        write_usize_ascii(&mut scratch, compressed.len());
        scratch.extend_from_slice(b">>stream\n");
        cw.write_bytes(&scratch)?;
        cw.write_bytes(compressed)?;
        cw.write_bytes(b"\nendstream\nendobj\n")?;
    }

    // 7. Write minimal-width Cross-Reference Stream (/Type /XRef)
    let xref_offset = cw.pos;
    xref_entries[xref_id as usize] = (1, xref_offset, 0);

    let max_f2 = xref_offset.max(xref_id as u64);
    let w2: usize = minimal_byte_width(max_f2);
    // Omit object 0 via /Index [1 (total_size-1)] when w3=1 fits all indices and saves space
    let omit_obj0_for_w3_1 = max_objstm_idx <= 255 && total_size >= 64;
    let w3: usize = if omit_obj0_for_w3_1 { 1 } else { 2 };
    let row_bytes = 1 + w2 + w3;
    let start_entry = if omit_obj0_for_w3_1 { 1 } else { 0 };
    let entries_slice = &xref_entries[start_entry..];

    let mut raw_xref = Vec::with_capacity(entries_slice.len() * row_bytes);
    for &(ty, f2, f3) in entries_slice {
        raw_xref.push(ty);
        let f2_be = f2.to_be_bytes();
        raw_xref.extend_from_slice(&f2_be[8 - w2..]);
        if w3 == 1 {
            raw_xref.push(f3 as u8);
        } else {
            raw_xref.extend_from_slice(&f3.to_be_bytes());
        }
    }

    let mut xref_dict = Dictionary::new();
    xref_dict.set("Type", Object::Name(b"XRef".to_vec()));
    xref_dict.set("Size", Object::Integer(total_size as i64));
    if omit_obj0_for_w3_1 {
        xref_dict.set(
            "Index",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer((total_size - 1) as i64),
            ]),
        );
    }
    xref_dict.set(
        "W",
        Object::Array(vec![
            Object::Integer(1),
            Object::Integer(w2 as i64),
            Object::Integer(w3 as i64),
        ]),
    );
    // Carry essential trailer keys
    for key in [
        b"Root".as_slice(),
        b"Info".as_slice(),
        b"Encrypt".as_slice(),
        b"ID".as_slice(),
    ] {
        if let Ok(val) = doc.trailer.get(key) {
            xref_dict.set(key.to_vec(), val.clone());
        }
    }

    let (xref_header, xref_data) = encode_xref(xref_dict, raw_xref, row_bytes, cfg.ultra_flate)?;
    scratch.clear();
    write_u32_ascii(&mut scratch, xref_id);
    scratch.extend_from_slice(b" 0 obj");
    scratch.extend_from_slice(&xref_header);
    scratch.extend_from_slice(b"stream\n");
    cw.write_bytes(&scratch)?;
    cw.write_bytes(&xref_data)?;

    scratch.clear();
    scratch.extend_from_slice(b"\nendstream\nendobj\nstartxref\n");
    write_u64_ascii(&mut scratch, xref_offset);
    scratch.extend_from_slice(b"\n%%EOF\n");
    cw.write_bytes(&scratch)?;
    cw.flush()?;

    // Restore `doc.objects` via O(N) bulk-sorted BTreeMap construction when caller retains `doc`.
    if restore_doc {
        restore_doc_objects(doc, ordered_objs);
    }
    Ok(())
}

// A predictor saves bytes on long runs of sequential offsets, but its parameters
// can outweigh the entire table in a small PDF. Price each choice at its actual
// serialized size, including the number of decimal digits in /Length.
fn encode_xref(
    mut dict: Dictionary,
    raw: Vec<u8>,
    columns: usize,
    ultra: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let header = |dict: &mut Dictionary, len: usize| {
        dict.set("Length", Object::Integer(len as i64));
        let mut bytes = Vec::new();
        serialize_dict(&mut bytes, dict);
        bytes
    };
    let rows = raw.len() / columns;
    let level = if raw.len() + rows <= 32 * 1024 { 10 } else { 8 };
    let mut best_header = header(&mut dict, raw.len());
    let mut best_cost = best_header.len() + raw.len();
    let mut best_payload = None;

    dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    // Bound the extra trial on large tables where adjacent rows are cheap deltas.
    if raw.len() <= 8192 {
        let compressed = compress_flate_level(&raw, level, ultra)?;
        let h = header(&mut dict, compressed.len());
        if h.len() + compressed.len() < best_cost {
            best_cost = h.len() + compressed.len();
            best_header = h;
            best_payload = Some(compressed);
        }
    }
    let mut dp = Dictionary::new();
    dp.set("Predictor", 12);
    dp.set("Columns", columns as i64);
    dict.set("DecodeParms", dp);
    // Even empty zlib data needs eight bytes. Avoid a guaranteed losing trial.
    if header(&mut dict, 8).len() + 8 < best_cost {
        let predicted = apply_png_up_predictor(&raw, columns, rows);
        let compressed = compress_flate_level(&predicted, level, ultra)?;
        let h = header(&mut dict, compressed.len());
        if h.len() + compressed.len() < best_cost {
            return Ok((h, compressed));
        }
    }
    Ok((best_header, best_payload.unwrap_or(raw)))
}

/// Rebuilds `doc.objects` from an already-sorted dense `Vec<Option<Object>>` in O(N) time.
fn restore_doc_objects(doc: &mut Document, ordered_objs: Vec<Option<Object>>) {
    let max_id = ordered_objs.len() as u32;
    doc.objects = ordered_objs
        .into_iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.map(|obj| (((i + 1) as u32, 0u16), obj)))
        .collect::<BTreeMap<ObjectId, Object>>();
    doc.max_id = max_id;
}

#[inline]
fn minimal_byte_width(val: u64) -> usize {
    if val <= 0xFF {
        1
    } else if val <= 0xFFFF {
        2
    } else if val <= 0xFF_FFFF {
        3
    } else if val <= 0xFFFF_FFFF {
        4
    } else {
        8
    }
}

fn write_classic_compact<W: Write>(
    ordered_objs: &[Option<Object>],
    doc_trailer: &Dictionary,
    writer: &mut W,
) -> Result<()> {
    let mut est_out = 8192usize;
    for slot in ordered_objs {
        if let Some(Object::Stream(st)) = slot.as_ref() {
            est_out += st.content.len() + 128;
        } else {
            est_out += 96;
        }
    }
    let mut out = Vec::with_capacity(est_out);
    out.extend_from_slice(b"%PDF-1.5\n%\xE2\xE3\xCF\xD3\n");

    let max_id = ordered_objs.len() as u32;
    let mut offsets = vec![0u64; (max_id + 1) as usize];

    for (idx, slot) in ordered_objs.iter().enumerate() {
        let Some(obj) = slot.as_ref() else {
            continue;
        };
        let id = (idx + 1) as u32;
        offsets[id as usize] = out.len() as u64;
        write_u32_ascii(&mut out, id);
        out.extend_from_slice(b" 0 obj\n");
        serialize_object(&mut out, obj);
        out.extend_from_slice(b"\nendobj\n");
    }

    let xref_offset = out.len() as u64;
    out.extend_from_slice(b"xref\n0 ");
    write_u32_ascii(&mut out, max_id + 1);
    out.extend_from_slice(b"\n0000000000 65535 f \n");
    let mut line = [b'0'; 20];
    line[10] = b' ';
    line[16] = b' ';
    line[17] = b'n';
    line[18] = b' ';
    line[19] = b'\n';
    for id in 1..=max_id {
        let mut off = offsets[id as usize];
        for pos in (0..10).rev() {
            line[pos] = b'0' + (off % 10) as u8;
            off /= 10;
        }
        out.extend_from_slice(&line);
    }

    let mut trailer = Dictionary::new();
    trailer.set("Size", Object::Integer((max_id + 1) as i64));
    for key in [
        b"Root".as_slice(),
        b"Info".as_slice(),
        b"Encrypt".as_slice(),
        b"ID".as_slice(),
    ] {
        if let Ok(val) = doc_trailer.get(key) {
            trailer.set(key.to_vec(), val.clone());
        }
    }
    out.extend_from_slice(b"trailer\n");
    serialize_dict(&mut out, &trailer);
    out.extend_from_slice(b"\nstartxref\n");
    write_u64_ascii(&mut out, xref_offset);
    out.extend_from_slice(b"\n%%EOF\n");

    writer.write_all(&out)?;
    Ok(())
}

enum RenumberRemap {
    /// Flat lookup indexed by old object number for generation-0 documents (0 = absent).
    Flat(Vec<u32>),
    /// Fallback when max_old_id >= 500_000 or non-zero generations exist.
    Map(HashMap<ObjectId, ObjectId>),
}

impl RenumberRemap {
    #[inline(always)]
    fn lookup(&self, id: ObjectId) -> Option<ObjectId> {
        match self {
            RenumberRemap::Flat(table) => {
                if id.1 == 0 {
                    let n = *table.get(id.0 as usize)?;
                    if n != 0 {
                        return Some((n, 0));
                    }
                }
                None
            }
            RenumberRemap::Map(map) => map.get(&id).copied(),
        }
    }
}

#[inline(always)]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_combine(a: u64, b: u64) -> u64 {
    mix64(a ^ b.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(19))
}

/// Fast exact document-wide reference in-degree table.
enum InDegreeTable {
    Flat(Vec<u32>),
    Map(HashMap<ObjectId, u32>),
}

impl InDegreeTable {
    fn new(all_gen0: bool, max_old_id: u32, total_objs: usize) -> Self {
        if all_gen0 && max_old_id < FLAT_REMAP_LIMIT {
            InDegreeTable::Flat(vec![0u32; max_old_id as usize + 1])
        } else {
            InDegreeTable::Map(HashMap::with_capacity(total_objs))
        }
    }

    #[inline(always)]
    fn inc(&mut self, id: ObjectId) {
        match self {
            InDegreeTable::Flat(v) => {
                if id.1 == 0 {
                    if let Some(slot) = v.get_mut(id.0 as usize) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
            InDegreeTable::Map(m) => {
                let e = m.entry(id).or_insert(0);
                *e = e.saturating_add(1);
            }
        }
    }

    #[inline(always)]
    fn get(&self, id: ObjectId) -> u32 {
        match self {
            InDegreeTable::Flat(v) => {
                if id.1 == 0 {
                    v.get(id.0 as usize).copied().unwrap_or(0)
                } else {
                    0
                }
            }
            InDegreeTable::Map(m) => m.get(&id).copied().unwrap_or(0),
        }
    }
}

fn tally_refs(obj: &Object, deg: &mut InDegreeTable) {
    match obj {
        Object::Reference(id) => deg.inc(*id),
        Object::Array(arr) => {
            for item in arr {
                tally_refs(item, deg);
            }
        }
        Object::Dictionary(d) => tally_dict_refs(d, deg),
        Object::Stream(s) => tally_dict_refs(&s.dict, deg),
        _ => {}
    }
}

fn tally_dict_refs(dict: &Dictionary, deg: &mut InDegreeTable) {
    for (_, val) in dict.iter() {
        tally_refs(val, deg);
    }
}

/// Structural clustering metadata for packable objects.
/// Separates frequency-optimal hot objects (`is_hot`) from schema-clustered body objects,
/// while retaining a lightweight deterministic pre-sort key before 32 KiB window-locality
/// combinatorial seriation.
struct PackableMeta<'a> {
    type_rank: u8,
    schema_hash: u64,
    key_count: u16,
    in_deg: u32,
    is_hot: bool,
    uri_prefix: [u8; 32],
    dest_page: u32,
    secondary_sort: i64,
    rect_y_bucket: i32,
    rect_x_bucket: i32,
    old_id: ObjectId,
    obj: &'a Object,
}

#[inline(always)]
fn quantize_num_milli(obj: &Object) -> Option<i64> {
    match obj {
        Object::Real(f) if f.is_finite() => {
            let af = (*f as f64).abs();
            if af < 1_000_000.0 {
                let q = (af * 1_000.0).round() as i64;
                Some(if f.is_sign_negative() && q != 0 { -q } else { q })
            } else {
                Some((*f as f64).round().clamp(-1e15, 1e15) as i64)
            }
        }
        Object::Integer(i) => i.checked_mul(1_000).or(Some(*i)),
        _ => None,
    }
}

/// Computes commutative schema hash of a dictionary (identical for any key permutation).
#[inline]
fn dict_schema_hash(d: &Dictionary) -> u64 {
    let mut kh = 0u64;
    let mut ty_h = 0u64;
    let mut sub_h = 0u64;
    let mut action_s_h = 0u64;
    for (k, v) in d.iter() {
        let kb = k.as_slice();
        kh = kh.wrapping_add(fnv1a_bytes(kb));
        match kb {
            b"Type" => {
                if let Object::Name(n) = v {
                    ty_h = fnv1a_bytes(n);
                }
            }
            b"Subtype" => {
                if let Object::Name(n) = v {
                    sub_h = fnv1a_bytes(n);
                }
            }
            b"A" => {
                if let Object::Dictionary(ad) = v {
                    if let Ok(Object::Name(sn)) = ad.get(b"S") {
                        action_s_h = fnv1a_bytes(sn);
                    }
                }
            }
            _ => {}
        }
    }
    kh ^ ty_h.rotate_left(7) ^ sub_h.rotate_left(17) ^ action_s_h.rotate_left(29)
}

/// Single-pass structural metadata extraction for a packable object.
fn compute_packable_meta<'a>(id: ObjectId, obj: &'a Object, in_deg: u32) -> PackableMeta<'a> {
    match obj {
        Object::Dictionary(d) => {
            let mut ty: Option<&[u8]> = None;
            let mut ty_h = 0u64;
            let mut sub_h = 0u64;
            let mut action_s_h = 0u64;
            let mut kh = 0u64;
            let mut has_gs = false;
            let mut has_s = false;
            let mut has_rect = false;
            let mut has_annot_sub = false;
            let mut has_title = false;
            let mut uri_prefix = [0u8; 32];
            let mut dest_page = 0u32;
            let mut secondary_sort = 0i64;
            let mut rect_y_bucket = 0i32;
            let mut rect_x_bucket = 0i32;

            for (k, v) in d.iter() {
                let kb = k.as_slice();
                kh = kh.wrapping_add(fnv1a_bytes(kb));
                match kb {
                    b"Type" => {
                        if let Object::Name(n) = v {
                            ty = Some(n.as_slice());
                            ty_h = fnv1a_bytes(n);
                        }
                    }
                    b"Subtype" => {
                        if let Object::Name(n) = v {
                            sub_h = fnv1a_bytes(n);
                            if matches!(
                                n.as_slice(),
                                b"Link"
                                    | b"Widget"
                                    | b"Text"
                                    | b"Highlight"
                                    | b"Underline"
                                    | b"StrikeOut"
                                    | b"Squiggly"
                                    | b"FreeText"
                                    | b"Popup"
                                    | b"Stamp"
                                    | b"Line"
                                    | b"Square"
                                    | b"Circle"
                                    | b"Polygon"
                                    | b"PolyLine"
                                    | b"Ink"
                                    | b"FileAttachment"
                                    | b"Redact"
                            ) {
                                has_annot_sub = true;
                            }
                        }
                    }
                    b"A" => {
                        if let Object::Dictionary(ad) = v {
                            for (ak, av) in ad.iter() {
                                match ak.as_slice() {
                                    b"S" => {
                                        if let Object::Name(sn) = av {
                                            action_s_h = fnv1a_bytes(sn);
                                        }
                                    }
                                    b"URI" | b"D" => {
                                        if let Object::String(u, _) = av {
                                            let take = u.len().min(32);
                                            uri_prefix[..take].copy_from_slice(&u[..take]);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    b"URI" => {
                        if let Object::String(u, _) = v {
                            let take = u.len().min(32);
                            uri_prefix[..take].copy_from_slice(&u[..take]);
                        }
                    }
                    b"Dest" => match v {
                        Object::String(u, _) | Object::Name(u) => {
                            let take = u.len().min(32);
                            uri_prefix[..take].copy_from_slice(&u[..take]);
                        }
                        Object::Array(dest) => {
                            if let Some(Object::Reference((pg, _))) = dest.first() {
                                dest_page = *pg;
                            }
                            if let Some(oy) = dest.get(3) {
                                secondary_sort = quantize_num_milli(oy).unwrap_or(0);
                            }
                        }
                        _ => {}
                    },
                    b"Rect" => {
                        has_rect = true;
                        if let Object::Array(rect) = v {
                            if let Some(rx) = rect.first().and_then(quantize_num_milli) {
                                rect_x_bucket = (rx / 4_000).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                            }
                            if let Some(ry) = rect.get(1).and_then(quantize_num_milli) {
                                rect_y_bucket = (ry / 4_000).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                            }
                        }
                    }
                    b"Pg" => {
                        if let Object::Reference((pg, _)) = v {
                            if dest_page == 0 {
                                dest_page = *pg;
                            }
                        }
                    }
                    b"Alt" => {
                        if let Object::String(u, _) = v {
                            if uri_prefix[0] == 0 {
                                let take = u.len().min(32);
                                uri_prefix[..take].copy_from_slice(&u[..take]);
                            }
                        }
                    }
                    b"BM" | b"ca" | b"CA" => has_gs = true,
                    b"S" => has_s = true,
                    b"Title" => has_title = true,
                    _ => {}
                }
            }

            let type_rank: u8 = match ty {
                Some(b"Pages") => 0,
                Some(b"Catalog") => 1,
                Some(b"ExtGState") => 2,
                Some(b"Font") => 3,
                Some(b"FontDescriptor") => 4,
                Some(b"Encoding") => 5,
                Some(b"Page") => 6,
                Some(b"Action") => 7,
                Some(b"StructElem") => 8,
                Some(b"Annot") => 10,
                Some(_) => 9,
                None => {
                    if has_annot_sub && has_rect {
                        10
                    } else if has_title {
                        // Outline/bookmark items have doubly-linked /Prev+/Next refs (in_deg >= 2);
                        // keep them in one contiguous cluster instead of polluting the hot Font tier!
                        9
                    } else if has_gs {
                        2
                    } else if has_s {
                        7
                    } else {
                        5
                    }
                }
            };

            // Promote shared high-in-degree structural/resource objects (/Pages, /ExtGState,
            // /Font, /Encoding, shared /Resources dicts) to the frequency-optimal 1-2 digit ID tier!
            // Keeps /Page and /Annot clusters contiguous so /Pages /Kids and /Page /Contents stay intact.
            let is_hot = type_rank == 0 || (type_rank <= 5 && in_deg >= 2);

            PackableMeta {
                type_rank,
                schema_hash: kh
                    ^ ty_h.rotate_left(7)
                    ^ sub_h.rotate_left(17)
                    ^ action_s_h.rotate_left(29),
                key_count: d.len().min(u16::MAX as usize) as u16,
                in_deg,
                is_hot,
                uri_prefix,
                dest_page,
                secondary_sort,
                rect_y_bucket,
                rect_x_bucket,
                old_id: id,
                obj,
            }
        }
        Object::Array(a) => PackableMeta {
            type_rank: 11,
            schema_hash: a.len() as u64,
            key_count: a.len().min(u16::MAX as usize) as u16,
            in_deg,
            is_hot: in_deg >= 4,
            uri_prefix: [0u8; 32],
            dest_page: 0,
            secondary_sort: 0,
            rect_y_bucket: 0,
            rect_x_bucket: 0,
            old_id: id,
            obj,
        },
        _ => PackableMeta {
            type_rank: 12,
            schema_hash: 0,
            key_count: 0,
            in_deg,
            is_hot: in_deg >= 4,
            uri_prefix: [0u8; 32],
            dest_page: 0,
            secondary_sort: 0,
            rect_y_bucket: 0,
            rect_x_bucket: 0,
            old_id: id,
            obj,
        },
    }
}

/// Fast zero-allocation 64-bit structural fingerprint of a single `Object` for feature hashing.
fn hash_object_value(obj: &Object, depth: u8) -> (u64, u16) {
    match obj {
        Object::Null => (0x101, 4),
        Object::Boolean(b) => (if *b { 0x201 } else { 0x200 }, if *b { 4 } else { 5 }),
        Object::Integer(i) => {
            let q = quantize_num_milli(obj).unwrap_or(*i);
            (mix64(q as u64 ^ 0x300), est_i64_len(*i))
        }
        Object::Real(f) => {
            let q = quantize_num_milli(obj).unwrap_or(0);
            let len = if f.fract() == 0.0 { 4 } else { 6 };
            (mix64(q as u64 ^ 0x300), len)
        }
        Object::Name(n) => (mix64(fnv1a_bytes(n) ^ 0x400), (n.len() + 1).min(255) as u16),
        Object::String(s, _) => {
            let take = s.len().min(256);
            (
                mix64(fnv1a_bytes(&s[..take]) ^ ((s.len() as u64) << 32) ^ 0x500),
                (s.len() + 2).min(255) as u16,
            )
        }
        Object::Reference((id, gen_num)) => {
            let h = mix64(((*id as u64) << 16) ^ (*gen_num as u64) ^ 0x600);
            let len = if *id < 10 {
                5
            } else if *id < 100 {
                6
            } else if *id < 1000 {
                7
            } else {
                8
            };
            (h, len)
        }
        Object::Array(arr) => {
            let mut h = mix64(arr.len() as u64 ^ 0x700);
            let mut len = 2u16;
            if depth < 3 {
                let lim = arr.len().min(16);
                for item in &arr[..lim] {
                    let (ih, il) = hash_object_value(item, depth + 1);
                    h = hash_combine(h, ih);
                    len = len.saturating_add(il + 1);
                }
            }
            (h, len.min(255))
        }
        Object::Dictionary(d) => {
            // Commutative hash across key-value pairs so dict key order never changes the value hash
            let mut sum = 0u64;
            let mut len = 4u16;
            if depth < 3 {
                for (k, v) in d.iter() {
                    let kh = fnv1a_bytes(k);
                    let (vh, vl) = hash_object_value(v, depth + 1);
                    sum = sum.wrapping_add(hash_combine(kh, vh));
                    len = len.saturating_add((k.len() as u16) + 2 + vl);
                }
            }
            (mix64(sum ^ ((d.len() as u64) << 40) ^ 0x800), len.min(255))
        }
        Object::Stream(_) => (0x900, 16),
    }
}

#[inline(always)]
fn est_i64_len(v: i64) -> u16 {
    let a = v.unsigned_abs();
    let d = if a < 10 {
        1
    } else if a < 100 {
        2
    } else if a < 1_000 {
        3
    } else if a < 10_000 {
        4
    } else {
        6
    };
    if v < 0 { d + 1 } else { d }
}

/// Extracts true-LZ77-calibrated structural `(token_hash, weight)` features directly from any
/// `&Object` with zero ASCII serialization and zero heap allocations per token.
/// `skip_top_keys` optionally lists key hashes detected as constant across the cluster so
/// constant boilerplate keys (e.g. `/Type`, `/Subtype`, `/F`, `/Border`) are skipped in O(1)!
fn extract_obj_features(
    obj: &Object,
    key_ctx: u64,
    depth: u8,
    skip_top_keys: &[u64],
    out: &mut Vec<(u64, u16)>,
) {
    match obj {
        Object::Dictionary(d) => {
            if depth > 0 {
                let (dh, dlen) = hash_object_value(obj, depth);
                out.push((
                    hash_combine(key_ctx ^ 0xD1C7, dh),
                    (dlen.min(80) * 2).max(4),
                ));
            }
            if depth >= 2 {
                return;
            }
            for (k, v) in d.iter() {
                let raw_kh = fnv1a_bytes(k);
                if depth == 0 && !skip_top_keys.is_empty() && skip_top_keys.contains(&raw_kh) {
                    continue;
                }
                let kh = hash_combine(key_ctx, raw_kh);
                extract_obj_features(v, kh, depth + 1, &[], out);
            }
        }
        Object::String(bytes, _) => {
            if bytes.len() < 2 {
                return;
            }
            const PREFIX_STEPS: [usize; 16] = [
                4, 7, 10, 13, 16, 19, 22, 25, 28, 32, 36, 40, 46, 54, 68, 96,
            ];
            let mut h = 0xcbf29ce484222325u64;
            let mut pos = 0usize;
            let mut prev_p = 0usize;
            let scan_lim = bytes.len().min(128);

            for &p in &PREFIX_STEPS {
                if bytes.len() < p {
                    break;
                }
                while pos < p {
                    h = (h ^ bytes[pos] as u64).wrapping_mul(0x100000001b3);
                    pos += 1;
                }
                let w = ((p - prev_p) * 3).min(64) as u16;
                out.push((hash_combine(key_ctx ^ (p as u64).wrapping_mul(0x51), h), w));
                prev_p = p;
            }
            while pos < scan_lim {
                h = (h ^ bytes[pos] as u64).wrapping_mul(0x100000001b3);
                pos += 1;
            }
            let full_w = (((scan_lim.saturating_sub(prev_p)) * 3 + 16).clamp(10, 128)) as u16;
            out.push((
                hash_combine(key_ctx ^ 0x57F1, h ^ ((bytes.len() as u64) << 32)),
                full_w,
            ));

            // 8-byte suffix (captures shared endings / extensions / numeric IDs when prefixes differ)
            if bytes.len() >= 10 {
                let suf_h = fnv1a_bytes(&bytes[bytes.len() - 8..]);
                out.push((hash_combine(key_ctx ^ 0x50F8, suf_h), 6));
            }

            // Delimiter-split segments (domain, path components, DOI publisher slugs, words)
            let seg_lim = bytes.len().min(192);
            let mut seg_start = 0usize;
            let mut seg_count = 0usize;
            for i in 0..=seg_lim {
                let is_delim = i == seg_lim
                    || matches!(
                        bytes[i],
                        b'/' | b'.' | b'_' | b'?' | b'&' | b'=' | b'-' | b' ' | b':'
                    );
                if is_delim {
                    let seg_len = i - seg_start;
                    if seg_len >= 5 {
                        let sh = fnv1a_bytes(&bytes[seg_start..i]);
                        out.push((hash_combine(key_ctx ^ 0x5E60, sh), seg_len.min(14) as u16));
                        seg_count += 1;
                        if seg_count >= 12 {
                            break;
                        }
                    }
                    seg_start = i + 1;
                }
            }
        }
        Object::Array(arr) => {
            let n = arr.len();
            if n == 0 {
                return;
            }
            if n <= 16 {
                let lim = n.min(8);
                let mut elem_h = [0u64; 8];
                let mut elem_l = [0u16; 8];
                let mut ah = mix64(n as u64 ^ 0x700);
                let mut alen = 2u16;
                for i in 0..lim {
                    let (eh, el) = hash_object_value(&arr[i], depth + 1);
                    elem_h[i] = eh;
                    elem_l[i] = el;
                    ah = hash_combine(ah, eh);
                    alen = alen.saturating_add(el + 1);
                    if el >= 2 {
                        out.push((
                            hash_combine(key_ctx ^ ((i as u64 + 1) << 24), eh),
                            el + 1,
                        ));
                    }
                }
                for item in &arr[lim..n] {
                    let (eh, el) = hash_object_value(item, depth + 1);
                    ah = hash_combine(ah, eh);
                    alen = alen.saturating_add(el + 1);
                }
                out.push((
                    hash_combine(key_ctx ^ 0xAF00, ah),
                    (alen.min(48) * 2).max(4),
                ));
                for i in 0..lim.saturating_sub(1) {
                    if elem_l[i] >= 2 || elem_l[i + 1] >= 2 {
                        let ph = hash_combine(elem_h[i], elem_h[i + 1]);
                        out.push((hash_combine(key_ctx ^ ((i as u64 + 1) << 32), ph), 5));
                    }
                }
                if n == 4 {
                    // 2D bounding-box / Rect structural invariants: (e0, e2) and (e1, e3)
                    out.push((
                        hash_combine(key_ctx ^ 0xA020, hash_combine(elem_h[0], elem_h[2])),
                        5,
                    ));
                    out.push((
                        hash_combine(key_ctx ^ 0xA130, hash_combine(elem_h[1], elem_h[3])),
                        6,
                    ));
                }
                if n >= 4 && matches!(arr[0], Object::Reference(_)) {
                    // Reference-anchored destination tuples (e.g. [PageRef /XYZ x y z])
                    out.push((
                        hash_combine(key_ctx ^ 0xA030, hash_combine(elem_h[0], elem_h[3])),
                        8,
                    ));
                    let t023 = hash_combine(hash_combine(elem_h[0], elem_h[2]), elem_h[3]);
                    out.push((hash_combine(key_ctx ^ 0xA023, t023), 10));
                }
            } else {
                // Large arrays (e.g. /Annots, /Kids, /Widths): hash length bucket + first 4 elements
                let mut h = mix64((n as u64) ^ 0xAF99);
                for item in &arr[..4] {
                    let (ih, _) = hash_object_value(item, depth + 1);
                    h = hash_combine(h, ih);
                }
                out.push((hash_combine(key_ctx ^ 0xAF99, h), 8));
            }
        }
        Object::Reference(_) => {
            let (rh, rl) = hash_object_value(obj, depth);
            out.push((hash_combine(key_ctx ^ 0xBEF0, rh), rl + 4));
        }
        Object::Name(_) => {
            let (nh, nl) = hash_object_value(obj, depth);
            out.push((hash_combine(key_ctx ^ 0xAA00, nh), nl + 2));
        }
        Object::Integer(_) | Object::Real(_) => {
            let (vh, vl) = hash_object_value(obj, depth);
            out.push((hash_combine(key_ctx ^ 0x9000, vh), vl + 2));
        }
        _ => {}
    }
}

/// Tiny cache-resident open-addressed hash table mapping pre-mixed `u64` token hashes -> `u32` ID.
/// Eliminates SipHash-1-3 overhead during feature indexing (~5x faster than `std::HashMap`).
struct FastU64Map {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl FastU64Map {
    fn with_capacity(est: usize) -> Self {
        let cap = (est * 2).next_power_of_two().max(64);
        Self {
            keys: vec![0u64; cap],
            vals: vec![u32::MAX; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn get_or_insert(&mut self, raw_key: u64, next_val: u32) -> (u32, bool) {
        let key = if raw_key == 0 { 1 } else { raw_key };
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (key as usize) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return (self.vals[idx], false);
            }
            if k == 0 {
                self.keys[idx] = key;
                self.vals[idx] = next_val;
                self.len += 1;
                return (next_val, true);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_vals = vec![u32::MAX; new_cap];
        for (i, &k) in self.keys.iter().enumerate() {
            if k != 0 {
                let mut idx = (k as usize) & new_mask;
                while new_keys[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }
}

/// Bit-packed 4-byte token sliding-window + recency state (16 tokens per 64-byte cache line!):
/// - bits `0..11`  (11 bits): `rec_weight` (0..=2047)
/// - bits `11..16` (5 bits):  `win_cnt` (0..=31, window size is 16)
/// - bits `16..32` (16 bits): `rec_epoch` (never wraps inside MAX_BLOCK = 16,384)
#[inline(always)]
fn pack_tok_weight(tid: u32, w: u16) -> u32 {
    debug_assert!(tid < (1 << 22));
    (tid << 10) | ((w.min(1023)) as u32)
}

#[inline(always)]
fn unpack_tid(pw: u32) -> usize {
    (pw >> 10) as usize
}

#[inline(always)]
fn unpack_w(pw: u32) -> u32 {
    pw & 0x3FF
}

/// 32 KiB Window-Locality Combinatorial Seriation (Buchsbaum–Fowler–Giancarlo ATSP heuristic).
///
/// Reorders a homogeneous cluster of `(ObjectId, &Object)` pairs to maximize recency-weighted
/// structural token overlap inside a sliding window modeling DEFLATE's 32 KiB LZ77 dictionary
/// and $\log_2(\text{distance})$ distance-code bit cost:
/// - Zero `BTreeMap` lookups (operates directly on `&Object` references)
/// - Zero-SipHash flat open-addressed token index + CSR posting lists
/// - Bit-packed 4-byte token-weight entries and 4-byte `tok_state` (16 tokens/cache line!)
/// - Pure candidate-driven sliding-window greedy with O(1) swap-compacting cursors
/// - Cached O(N) windowed 2-opt local refinement pass (radius 6)
/// - Optional gain-gating (`min_gain_pct`): preserves pre-existing sequential order (e.g.
///   document-order `/Page`s) unless seriation improves window locality by `>= min_gain_pct`%!
///
/// Fully deterministic: tie-breaks exclusively by input slice index.
fn seriate_cluster_window_locality(items: &mut [(ObjectId, &Object)], min_gain_pct: u32) {
    let n = items.len();
    if n < 4 {
        return;
    }
    const MAX_BLOCK: usize = 16_384;
    if n > MAX_BLOCK {
        for chunk in items.chunks_mut(MAX_BLOCK) {
            seriate_cluster_window_locality(chunk, min_gain_pct);
        }
        return;
    }

    // 0. Fast 8-sample constant-key pre-filter: skip top-level keys identical across 8 evenly
    // spaced cluster members (e.g. `/Type`, `/Subtype`, `/F`, `/Border`) to avoid hashing &
    // inserting tens of thousands of boilerplate tokens that `max_df` would immediately discard!
    let mut skip_top_keys: Vec<u64> = Vec::new();
    if n >= 16 {
        if let Object::Dictionary(d0) = items[0].1 {
            if d0.len() <= 24 {
                let mut candidates: Vec<(u64, &[u8], u64)> = Vec::with_capacity(d0.len());
                for (k, v) in d0.iter() {
                    candidates.push((fnv1a_bytes(k), k.as_slice(), hash_object_value(v, 0).0));
                }
                let mut still_const = vec![true; candidates.len()];
                for s_idx in 1..8usize {
                    let pos = (s_idx * (n - 1)) / 7;
                    if let Object::Dictionary(ds) = items[pos].1 {
                        for (ci, &(_, kb, vh0)) in candidates.iter().enumerate() {
                            if still_const[ci] {
                                let matches = ds
                                    .get(kb)
                                    .ok()
                                    .is_some_and(|vs| hash_object_value(vs, 0).0 == vh0);
                                if !matches {
                                    still_const[ci] = false;
                                }
                            }
                        }
                    } else {
                        still_const.fill(false);
                        break;
                    }
                }
                for (ci, &(kh, _, _)) in candidates.iter().enumerate() {
                    if still_const[ci] {
                        skip_top_keys.push(kh);
                    }
                }
            }
        }
    }

    // 1. Extract structural token hashes directly from `&Object` into flat arrays
    let mut raw_offsets: Vec<u32> = Vec::with_capacity(n + 1);
    let mut raw_tokens: Vec<u32> = Vec::with_capacity(n * 16);
    let mut tok_map = FastU64Map::with_capacity(n * 4);
    let mut tok_df: Vec<u32> = Vec::with_capacity(n * 4);
    let mut tok_seen_obj: Vec<u32> = Vec::with_capacity(n * 4);
    let mut tok_pos_in_obj: Vec<u32> = Vec::with_capacity(n * 4);
    let mut scratch_feats: Vec<(u64, u16)> = Vec::with_capacity(48);

    raw_offsets.push(0);
    for (obj_idx, &(_, obj)) in items.iter().enumerate() {
        scratch_feats.clear();
        extract_obj_features(
            obj,
            0x1234_5678_9abc_def0,
            0,
            &skip_top_keys,
            &mut scratch_feats,
        );
        let stamp = (obj_idx + 1) as u32;
        for &(th, w) in &scratch_feats {
            let next_id = tok_df.len() as u32;
            if next_id >= (1 << 22) - 1 {
                break;
            }
            let (tid, inserted) = tok_map.get_or_insert(th, next_id);
            if inserted {
                tok_df.push(0);
                tok_seen_obj.push(0);
                tok_pos_in_obj.push(0);
            }
            let t_usize = tid as usize;
            if tok_seen_obj[t_usize] == stamp {
                let p = tok_pos_in_obj[t_usize] as usize;
                let cur_w = unpack_w(raw_tokens[p]) as u16;
                if w > cur_w {
                    raw_tokens[p] = pack_tok_weight(tid, w);
                }
            } else {
                tok_seen_obj[t_usize] = stamp;
                tok_pos_in_obj[t_usize] = raw_tokens.len() as u32;
                tok_df[t_usize] += 1;
                raw_tokens.push(pack_tok_weight(tid, w));
            }
        }
        raw_offsets.push(raw_tokens.len() as u32);
    }
    drop(tok_map);
    drop(tok_seen_obj);
    drop(tok_pos_in_obj);

    // 2. Compact to informative tokens (`2 <= df <= max_df`, where `max_df = 96%` keeps strong
    // cluster-separating prefixes like `https://doi.org/` while discarding constant boilerplate!)
    let max_df = ((n * 96) / 100).max(16) as u32;
    let mut remap_tid: Vec<u32> = vec![u32::MAX; tok_df.len()];
    let mut filt_df: Vec<u32> = Vec::new();
    for (old_t, &df) in tok_df.iter().enumerate() {
        if df >= 2 && df <= max_df {
            remap_tid[old_t] = filt_df.len() as u32;
            filt_df.push(df);
        }
    }
    let num_toks = filt_df.len();
    if num_toks == 0 {
        return;
    }

    // Build per-object filtered token slices sorted by `(df ASC, weight DESC, tid ASC)`
    let mut obj_tok_off: Vec<u32> = Vec::with_capacity(n + 1);
    let mut obj_toks: Vec<u32> = Vec::with_capacity(raw_tokens.len());

    obj_tok_off.push(0);
    for i in 0..n {
        let s = raw_offsets[i] as usize;
        let e = raw_offsets[i + 1] as usize;
        let out_s = obj_toks.len();
        for &pw in &raw_tokens[s..e] {
            let nt = remap_tid[unpack_tid(pw)];
            if nt != u32::MAX {
                obj_toks.push(pack_tok_weight(nt, unpack_w(pw) as u16));
            }
        }
        obj_toks[out_s..].sort_unstable_by(|&a, &b| {
            let ta = unpack_tid(a);
            let tb = unpack_tid(b);
            filt_df[ta]
                .cmp(&filt_df[tb])
                .then_with(|| unpack_w(b).cmp(&unpack_w(a)))
                .then_with(|| ta.cmp(&tb))
        });
        obj_tok_off.push(obj_toks.len() as u32);
    }
    drop(raw_offsets);
    drop(raw_tokens);
    drop(remap_tid);

    // 3. Build flat CSR inverted index `inv_offsets` / `inv_data` in 2 linear passes
    let mut inv_offsets: Vec<u32> = Vec::with_capacity(num_toks + 1);
    let mut sum = 0u32;
    for &df in &filt_df {
        inv_offsets.push(sum);
        sum += df;
    }
    inv_offsets.push(sum);

    let mut inv_data: Vec<u32> = vec![0u32; sum as usize];
    let mut inv_write: Vec<u32> = inv_offsets[..num_toks].to_vec();
    for i in 0..n {
        let s = obj_tok_off[i] as usize;
        let e = obj_tok_off[i + 1] as usize;
        for &pw in &obj_toks[s..e] {
            let dst = &mut inv_write[unpack_tid(pw)];
            inv_data[*dst as usize] = i as u32;
            *dst += 1;
        }
    }
    drop(inv_write);
    let mut inv_cursor: Vec<u32> = inv_offsets[..num_toks].to_vec();

    // 4. Pure candidate-driven sliding-window greedy nearest-neighbor seriation!
    // Bit-packed 4-byte `tok_state`: [rec_epoch:16 | win_cnt:5 | rec_weight:11] -> 16/cache line!
    const WIN_SIZE: usize = 16;
    const REC_MULTS: [u32; 4] = [6, 3, 2, 1];
    const LAG_QUOTAS: [(usize, usize); 3] = [(24, 10), (10, 4), (6, 3)];

    let mut tok_state: Vec<u32> = vec![0u32; num_toks];
    let mut win_ring: [u32; WIN_SIZE] = [0u32; WIN_SIZE];
    let mut win_len = 0usize;
    let mut win_head = 0usize;

    let mut visited: Vec<bool> = vec![false; n];
    let mut rec_stamp = 0u32;

    let mut cand_epoch: Vec<u16> = vec![0u16; n];
    let mut cand_list: Vec<u32> = Vec::with_capacity(48);
    let mut cand_stamp = 0u16;

    let mut out_idx: Vec<u32> = Vec::with_capacity(n);
    let mut next_unvisited = 0usize;

    for step in 0..n {
        let u: usize = if step == 0 {
            0
        } else {
            rec_stamp = (rec_stamp + 1) & 0xFFFF;
            if rec_stamp == 0 {
                for ts in &mut tok_state {
                    *ts &= 0xFFFF; // clear rec_epoch bits, preserve win_cnt
                }
                rec_stamp = 1;
            }
            let stamp_hi = rec_stamp << 16;
            for (lag_i, &mult) in REC_MULTS.iter().enumerate() {
                if step > lag_i {
                    let lag_obj = out_idx[step - 1 - lag_i] as usize;
                    let s = obj_tok_off[lag_obj] as usize;
                    let e = obj_tok_off[lag_obj + 1] as usize;
                    for &pw in &obj_toks[s..e] {
                        let ts = &mut tok_state[unpack_tid(pw)];
                        let val = (unpack_w(pw) * mult).min(2047);
                        let cur = *ts;
                        if (cur & 0xFFFF_0000) != stamp_hi {
                            *ts = stamp_hi | (cur & 0xF800) | val;
                        } else if val > (cur & 0x7FF) {
                            *ts = (cur & 0xFFFF_F800) | val;
                        }
                    }
                }
            }

            cand_stamp = cand_stamp.wrapping_add(1);
            if cand_stamp == 0 {
                cand_epoch.fill(0);
                cand_stamp = 1;
            }
            cand_list.clear();

            let max_lag = step.min(WIN_SIZE);
            for lag_i in 0..max_lag {
                let (quota, per_tok) = if lag_i < LAG_QUOTAS.len() {
                    LAG_QUOTAS[lag_i]
                } else {
                    if cand_list.len() >= 12 {
                        break;
                    }
                    (12 - cand_list.len(), 4)
                };
                let src_obj = out_idx[step - 1 - lag_i] as usize;
                let ps = obj_tok_off[src_obj] as usize;
                let pe = obj_tok_off[src_obj + 1] as usize;
                let mut added = 0usize;

                for &pw in &obj_toks[ps..pe] {
                    if added >= quota {
                        break;
                    }
                    let t = unpack_tid(pw);
                    let end_p = inv_offsets[t + 1];
                    let mut cur = inv_cursor[t];
                    while cur < end_p && visited[inv_data[cur as usize] as usize] {
                        cur += 1;
                    }
                    let mut j = cur;
                    let mut taken = 0usize;
                    let mut probes = 0usize;
                    while j < end_p && taken < per_tok && added < quota && probes < 16 {
                        let v = inv_data[j as usize] as usize;
                        if visited[v] {
                            inv_data[j as usize] = inv_data[cur as usize];
                            cur += 1;
                            j += 1;
                            continue;
                        }
                        j += 1;
                        probes += 1;
                        if cand_epoch[v] != cand_stamp {
                            cand_epoch[v] = cand_stamp;
                            cand_list.push(v as u32);
                            taken += 1;
                            added += 1;
                        }
                    }
                    inv_cursor[t] = cur;
                }
                // Exact-match fast path: if lag 1 already found a rare high-weight exact duplicate
                // (e.g. identical /Dest or /URI), avoid scanning deeper lags!
                if lag_i == 0 && !cand_list.is_empty() && ps < pe {
                    let top_pw = obj_toks[ps];
                    let top_t = unpack_tid(top_pw);
                    if filt_df[top_t] <= 16 && unpack_w(top_pw) >= 32 {
                        let v0 = cand_list[0] as usize;
                        // Verify v0 actually shares `top_t` (first token yielded it!)
                        let vs = obj_tok_off[v0] as usize;
                        let ve = obj_tok_off[v0 + 1] as usize;
                        if obj_toks[vs..ve].iter().any(|&x| unpack_tid(x) == top_t) {
                            break;
                        }
                    }
                }
            }

            if !cand_list.is_empty() {
                let mut best_u = usize::MAX;
                let mut best_sc = 0u32;
                let mut has_best = false;
                for &v32 in &cand_list {
                    let v = v32 as usize;
                    let mut total = 0u32;
                    let vs = obj_tok_off[v] as usize;
                    let ve = obj_tok_off[v + 1] as usize;
                    for &pw in &obj_toks[vs..ve] {
                        let ts = tok_state[unpack_tid(pw)];
                        if (ts & 0xF800) != 0 {
                            total += unpack_w(pw);
                        }
                        if (ts & 0xFFFF_0000) == stamp_hi {
                            total += ts & 0x7FF;
                        }
                    }
                    if !has_best || total > best_sc || (total == best_sc && v < best_u) {
                        has_best = true;
                        best_sc = total;
                        best_u = v;
                    }
                }
                best_u
            } else {
                while next_unvisited < n && visited[next_unvisited] {
                    next_unvisited += 1;
                }
                next_unvisited
            }
        };

        visited[u] = true;
        out_idx.push(u as u32);

        let us = obj_tok_off[u] as usize;
        let ue = obj_tok_off[u + 1] as usize;
        for &pw in &obj_toks[us..ue] {
            tok_state[unpack_tid(pw)] += 1 << 11;
        }

        if win_len == WIN_SIZE {
            let old = win_ring[win_head] as usize;
            win_ring[win_head] = u as u32;
            win_head = (win_head + 1) % WIN_SIZE;
            let os = obj_tok_off[old] as usize;
            let oe = obj_tok_off[old + 1] as usize;
            for &pw in &obj_toks[os..oe] {
                tok_state[unpack_tid(pw)] -= 1 << 11;
            }
        } else {
            win_ring[win_len] = u as u32;
            win_len += 1;
        }
    }

    // 5. Cached O(N) windowed 2-opt refinement (radius 6, 2 passes) using sorted packed u32 merge!
    for i in 0..n {
        let s = obj_tok_off[i] as usize;
        let e = obj_tok_off[i + 1] as usize;
        obj_toks[s..e].sort_unstable();
    }

    let pair_sim = |a: u32, b: u32| -> u32 {
        let sa = &obj_toks[obj_tok_off[a as usize] as usize..obj_tok_off[a as usize + 1] as usize];
        let sb = &obj_toks[obj_tok_off[b as usize] as usize..obj_tok_off[b as usize + 1] as usize];
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut sim = 0u32;
        while ia < sa.len() && ib < sb.len() {
            let ta = sa[ia] >> 10;
            let tb = sb[ib] >> 10;
            if ta == tb {
                sim += sa[ia] & 0x3FF;
                ia += 1;
                ib += 1;
            } else if ta < tb {
                ia += 1;
            } else {
                ib += 1;
            }
        }
        sim
    };

    let mut adj_sim: Vec<u32> = Vec::with_capacity(n);
    for k in 0..n.saturating_sub(1) {
        adj_sim.push(pair_sim(out_idx[k], out_idx[k + 1]));
    }

    for _ in 0..2 {
        let mut improved = 0usize;
        for i in 1..n.saturating_sub(2) {
            let a0 = out_idx[i - 1];
            let mut a1 = out_idx[i];
            let mut cur_a = adj_sim[i - 1];
            let j_end = (i + 7).min(n - 1);
            for j in (i + 1)..j_end {
                let b0 = out_idx[j];
                let b1 = out_idx[j + 1];
                let cur_b = adj_sim[j];
                let new_a = pair_sim(a0, b0);
                let new_b = pair_sim(a1, b1);
                if new_a + new_b > cur_a + cur_b {
                    out_idx[i..=j].reverse();
                    adj_sim[i..j].reverse();
                    adj_sim[i - 1] = new_a;
                    adj_sim[j] = new_b;
                    a1 = out_idx[i];
                    cur_a = new_a;
                    improved += 1;
                }
            }
        }
        if improved == 0 {
            break;
        }
    }

    // Optional gain-gate: preserve pre-existing sequential order unless seriation achieves
    // at least `+min_gain_pct%` improvement in lag-1/lag-2 window overlap!
    if min_gain_pct > 0 {
        let mut orig_obj = 0u64;
        let mut new_obj = 0u64;
        for i in 1..n {
            orig_obj += (pair_sim((i - 1) as u32, i as u32) as u64) * 2;
            new_obj += (adj_sim[i - 1] as u64) * 2;
            if i >= 2 {
                orig_obj += pair_sim((i - 2) as u32, i as u32) as u64;
                new_obj += pair_sim(out_idx[i - 2], out_idx[i]) as u64;
            }
        }
        if new_obj == 0 || new_obj * 100 < orig_obj * (100 + min_gain_pct as u64) {
            return;
        }
    }

    // Apply final permutation in-place
    let orig: Vec<(ObjectId, &Object)> = items.to_vec();
    for (dst, &src_i) in items.iter_mut().zip(out_idx.iter()) {
        *dst = orig[src_i as usize];
    }
}

/// Collects references to top-level objects in deterministic first-reference traversal order.
fn collect_top_refs_order(
    obj: &Object,
    is_top: &impl Fn(ObjectId) -> bool,
    mark_seen: &mut impl FnMut(ObjectId) -> bool,
    out: &mut Vec<ObjectId>,
) {
    match obj {
        Object::Reference(id) => {
            if is_top(*id) && mark_seen(*id) {
                out.push(*id);
            }
        }
        Object::Array(arr) => {
            for item in arr {
                collect_top_refs_order(item, is_top, mark_seen, out);
            }
        }
        Object::Dictionary(d) => {
            for (_, v) in d.iter() {
                collect_top_refs_order(v, is_top, mark_seen, out);
            }
        }
        Object::Stream(s) => {
            for (_, v) in s.dict.iter() {
                collect_top_refs_order(v, is_top, mark_seen, out);
            }
        }
        _ => {}
    }
}

/// Renumbers all objects densely to `(1, 0)..=(N, 0)` directly into a flat `Vec<Option<Object>>`
/// (zero BTreeMap insertions!).
/// When `cluster_for_objstm` is true:
/// - Counts exact document-wide reference in-degrees (`in_deg`) across all dicts, arrays, streams, trailer
/// - Assigns shortest 1-2 digit IDs to the hottest shared packable objects (`in_deg DESC`)
/// - Groups remaining packable objects by `(type_rank, schema_hash)` and applies 32 KiB
///   Window-Locality Combinatorial Seriation within every cluster
/// - Orders top-level objects (Streams & `/Encrypt`) by first-reference order so `/Page /Contents`
///   and resource stream IDs stay strictly monotonic!
/// Returns `(ordered_objs, packable_count, packable_clusters)`.
fn renumber_dense_clustered(
    doc: &mut Document,
    cluster_for_objstm: bool,
    ultra: bool,
) -> (Vec<Option<Object>>, u32, Vec<(u8, u64)>) {
    let encrypt_id = doc
        .trailer
        .get(b"Encrypt")
        .ok()
        .and_then(|o| o.as_reference().ok());

    let total_objs = doc.objects.len();
    let mut max_old_id = 0u32;
    let mut all_gen0 = true;
    for &id in doc.objects.keys() {
        max_old_id = max_old_id.max(id.0);
        if id.1 != 0 {
            all_gen0 = false;
        }
    }

    let mut ordered_old_ids: Vec<ObjectId> = Vec::with_capacity(total_objs);
    let packable_count: u32;
    let mut packable_clusters: Vec<(u8, u64)> = Vec::new();

    if cluster_for_objstm {
        // 1. Exact single-pass document-wide in-degree count
        let mut in_deg = InDegreeTable::new(all_gen0, max_old_id, total_objs);
        for obj in doc.objects.values() {
            tally_refs(obj, &mut in_deg);
        }
        tally_dict_refs(&doc.trailer, &mut in_deg);

        // 2. Partition into top-level objects vs hot packable vs body packable clusters
        let mut top_old_ids: Vec<ObjectId> = Vec::new();
        let mut hot_metas: Vec<PackableMeta> = Vec::new();
        let mut body_metas: Vec<PackableMeta> = Vec::with_capacity(total_objs);

        for (&id, obj) in &doc.objects {
            let is_top = matches!(obj, Object::Stream(_)) || encrypt_id == Some(id);
            if is_top {
                top_old_ids.push(id);
            } else {
                let meta = compute_packable_meta(id, obj, in_deg.get(id));
                if meta.is_hot {
                    hot_metas.push(meta);
                } else {
                    body_metas.push(meta);
                }
            }
        }

        // 3. Hot tier: strictly frequency-optimal (highest in-degree gets 1-digit IDs 1..9!)
        hot_metas.sort_unstable_by(|a, b| {
            b.in_deg
                .cmp(&a.in_deg)
                .then_with(|| a.type_rank.cmp(&b.type_rank))
                .then_with(|| a.schema_hash.cmp(&b.schema_hash))
                .then_with(|| a.old_id.cmp(&b.old_id))
        });

        // 4. Body clusters: O(N log N) multi-key structural sort by
        // `(type_rank, schema_hash, key_count, uri_prefix, dest_page, secondary_sort, rect_y_bucket, rect_x_bucket, old_id)`
        // which already yields strong LZ77 locality for huge clusters (> 512 objects) in < 1 ms!
        body_metas.sort_unstable_by(|a, b| {
            a.type_rank
                .cmp(&b.type_rank)
                .then_with(|| a.schema_hash.cmp(&b.schema_hash))
                .then_with(|| a.key_count.cmp(&b.key_count))
                .then_with(|| a.uri_prefix.cmp(&b.uri_prefix))
                .then_with(|| a.dest_page.cmp(&b.dest_page))
                .then_with(|| a.secondary_sort.cmp(&b.secondary_sort))
                .then_with(|| a.rect_y_bucket.cmp(&b.rect_y_bucket))
                .then_with(|| a.rect_x_bucket.cmp(&b.rect_x_bucket))
                .then_with(|| a.old_id.cmp(&b.old_id))
        });

        packable_count = (hot_metas.len() + body_metas.len()) as u32;
        packable_clusters.reserve(packable_count as usize);

        let mut ordered_packable_refs: Vec<(ObjectId, &Object)> =
            Vec::with_capacity(packable_count as usize);

        for hm in &hot_metas {
            packable_clusters.push((hm.type_rank, hm.schema_hash));
            ordered_packable_refs.push((hm.old_id, hm.obj));
        }

        // 5. Partition into contiguous `(type_rank, schema_hash)` clusters, order clusters by
        // descending average reference in-degree (so heavily-linked `/Page` clusters occupy
        // compact 2-digit IDs ahead of 1-ref cold metadata/fonts without splitting any cluster!),
        // and apply 32 KiB Window-Locality Combinatorial Seriation within every cluster!
        struct ClusterSpan {
            start: usize,
            end: usize,
            type_rank: u8,
            schema_hash: u64,
            avg_in_deg_x100: u64,
        }
        let mut spans: Vec<ClusterSpan> = Vec::new();
        let mut c_start = 0usize;
        while c_start < body_metas.len() {
            let tr = body_metas[c_start].type_rank;
            let sh = body_metas[c_start].schema_hash;
            let mut c_end = c_start + 1;
            let mut deg_sum = body_metas[c_start].in_deg as u64;
            while c_end < body_metas.len()
                && body_metas[c_end].type_rank == tr
                && body_metas[c_end].schema_hash == sh
            {
                deg_sum += body_metas[c_end].in_deg as u64;
                c_end += 1;
            }
            let clen = (c_end - c_start) as u64;
            spans.push(ClusterSpan {
                start: c_start,
                end: c_end,
                type_rank: tr,
                schema_hash: sh,
                avg_in_deg_x100: (deg_sum * 100) / clen.max(1),
            });
            c_start = c_end;
        }

        // Order clusters by descending quantized average in-degree bucket (so high-ref clusters
        // like `/Page` come right after the hot tier, ahead of 1-ref cold objects and `/Annot`s,
        // while keeping same-type clusters contiguous!).
        spans.sort_unstable_by(|a, b| {
            let bucket = |s: &ClusterSpan| -> u8 {
                if s.avg_in_deg_x100 >= 250 {
                    0 // heavily referenced cluster (e.g., /Page targets, shared /StructElem parents)
                } else if s.type_rank <= 6 {
                    1 // structural / page / font / resource clusters
                } else {
                    2 // leaf / annot / array clusters
                }
            };
            bucket(a)
                .cmp(&bucket(b))
                .then_with(|| a.type_rank.cmp(&b.type_rank))
                .then_with(|| b.avg_in_deg_x100.cmp(&a.avg_in_deg_x100))
                .then_with(|| a.schema_hash.cmp(&b.schema_hash))
        });

        for span in spans {
            let out_start = ordered_packable_refs.len();
            for m in &body_metas[span.start..span.end] {
                packable_clusters.push((span.type_rank, span.schema_hash));
                ordered_packable_refs.push((m.old_id, m.obj));
            }
            let clen = span.end - span.start;
            // Full 32 KiB window-locality combinatorial seriation for medium clusters (<= 512)
            // or `--ultra`; huge clusters (> 512) rely on the O(N log N) multi-key structural sort
            // above (20x faster with tight LZ77 grouping on /Dest, /URI, /Rect, /Pg, /Alt!).
            if clen >= 4 && (ultra || clen <= 512) {
                // For `/Page` clusters (referenced sequentially by `/Pages /Kids`), require a
                // meaningful (+35%) window-locality gain before permuting out of document order
                // so already-coherent chapters stay sequential while shuffled `/Page` PDFs seriate!
                let min_gain = if span.type_rank == 6 { 35 } else { 0 };
                seriate_cluster_window_locality(
                    &mut ordered_packable_refs[out_start..],
                    min_gain,
                );
            }
        }

        for &(oid, _) in &ordered_packable_refs {
            ordered_old_ids.push(oid);
        }

        // 6. Order top-level streams by first-reference order from the finalized packable objects
        // so /Page /Contents and resource stream references stay strictly monotonic!
        if !top_old_ids.is_empty() {
            let mut ordered_top: Vec<ObjectId> = Vec::with_capacity(top_old_ids.len());
            if all_gen0 && max_old_id < FLAT_REMAP_LIMIT {
                let mut top_state = vec![0u8; max_old_id as usize + 1];
                for &tid in &top_old_ids {
                    top_state[tid.0 as usize] = 1; // 1 = top, unvisited
                }
                let is_top = |id: ObjectId| -> bool {
                    id.1 == 0 && top_state.get(id.0 as usize).copied().unwrap_or(0) != 0
                };
                let mut seen = vec![false; max_old_id as usize + 1];
                let mut mark_seen = |id: ObjectId| -> bool {
                    if id.1 == 0 {
                        if let Some(slot) = seen.get_mut(id.0 as usize) {
                            if !*slot {
                                *slot = true;
                                return true;
                            }
                        }
                    }
                    false
                };
                for &(_, obj) in &ordered_packable_refs {
                    collect_top_refs_order(obj, &is_top, &mut mark_seen, &mut ordered_top);
                }
                for &tid in &top_old_ids {
                    if !seen[tid.0 as usize] {
                        ordered_top.push(tid);
                    }
                }
            } else {
                let top_set: std::collections::HashSet<ObjectId> =
                    top_old_ids.iter().copied().collect();
                let mut seen: std::collections::HashSet<ObjectId> =
                    std::collections::HashSet::with_capacity(top_old_ids.len());
                let is_top = |id: ObjectId| top_set.contains(&id);
                let mut mark_seen = |id: ObjectId| seen.insert(id);
                for &(_, obj) in &ordered_packable_refs {
                    collect_top_refs_order(obj, &is_top, &mut mark_seen, &mut ordered_top);
                }
                for &tid in &top_old_ids {
                    if !seen.contains(&tid) {
                        ordered_top.push(tid);
                    }
                }
            }
            ordered_old_ids.extend_from_slice(&ordered_top);
        }
    } else {
        for &id in doc.objects.keys() {
            ordered_old_ids.push(id);
        }
        packable_count = 0;
    }

    let remap = if all_gen0 && max_old_id < FLAT_REMAP_LIMIT {
        let mut flat = vec![0u32; max_old_id as usize + 1];
        for (idx, &old_id) in ordered_old_ids.iter().enumerate() {
            flat[old_id.0 as usize] = (idx + 1) as u32;
        }
        RenumberRemap::Flat(flat)
    } else {
        let mut map = HashMap::with_capacity(ordered_old_ids.len());
        for (idx, &old_id) in ordered_old_ids.iter().enumerate() {
            map.insert(old_id, ((idx + 1) as u32, 0));
        }
        RenumberRemap::Map(map)
    };

    let old_objects = std::mem::take(&mut doc.objects);
    let mut ordered_objs: Vec<Option<Object>> = vec![None; total_objs];
    for (old_id, mut obj) in old_objects {
        rewrite_refs(&mut obj, &remap);
        if let Object::Stream(ref mut st) = obj {
            let actual_len = st.content.len() as i64;
            if !matches!(st.dict.get(b"Length"), Ok(Object::Integer(v)) if *v == actual_len) {
                st.dict.set("Length", Object::Integer(actual_len));
            }
        }
        if let Some((new_num, _)) = remap.lookup(old_id) {
            let slot_idx = (new_num - 1) as usize;
            if slot_idx < ordered_objs.len() {
                ordered_objs[slot_idx] = Some(obj);
            }
        }
    }

    rewrite_dict_refs(&mut doc.trailer, &remap);

    (ordered_objs, packable_count, packable_clusters)
}

/// Per-schema data-driven key priority map (ISO 32000-1 §7.3.7: dict keys are unordered).
/// Stores only schemas whose data-driven order differs from `canonical_key_priority`:
/// 1. 100% constant keys across the schema (guaranteed unbroken LZ77 prefix!)
/// 2. Smith-rule descending expected adjacent match bytes `p_k * L_k / (1 - p_k)`
/// 3. Fallback `canonical_key_priority(k)` and lexicographic tie-break.
/// Uses a flat `Vec` for tiny schema sets (<= 16 entries -> 3 ns linear scan, zero SipHash!).
struct SchemaKeyOrders {
    small: Vec<(u64, Vec<(u64, u8)>)>,
    large: HashMap<u64, Vec<(u64, u8)>>,
}

impl SchemaKeyOrders {
    #[inline]
    fn is_empty(&self) -> bool {
        self.small.is_empty() && self.large.is_empty()
    }

    #[inline]
    fn get_schema(&self, schema_hash: u64) -> Option<&[(u64, u8)]> {
        if !self.small.is_empty() {
            for (sh, ranks) in &self.small {
                if *sh == schema_hash {
                    return Some(ranks.as_slice());
                }
            }
            return None;
        }
        self.large.get(&schema_hash).map(|v| v.as_slice())
    }
}

struct SchemaStats {
    keys: Vec<(u64, Vec<u8>)>, // sorted by key_hash for O(1)/small-scan alignment
    first_hash: Vec<u64>,
    prev_hash: Vec<u64>,
    is_constant: Vec<bool>,
    adj_exact: Vec<u32>,
    total_len: Vec<u64>,
    count: u32,
}

/// Cap per-schema observation samples to keep variance estimation < 0.3 ms even on 50k-object PDFs
/// (256 consecutive objects spans ~30 KiB, an entire DEFLATE sliding window!).
const MAX_SCHEMA_SAMPLES: u32 = 256;

fn observe_dict_for_schema_order(d: &Dictionary, stats: &mut HashMap<u64, SchemaStats>, depth: u8) {
    let n = d.len();
    let mut saturated = false;
    if (2..=24).contains(&n) {
        let sh = dict_schema_hash(d);
        if let Some(st) = stats.get_mut(&sh) {
            if st.count >= MAX_SCHEMA_SAMPLES {
                saturated = true;
            } else if st.keys.len() == n {
                // Verify keys align (defends against any 64-bit hash collision)
                let mut matched = 0usize;
                for (k, v) in d.iter() {
                    let kh = fnv1a_bytes(k);
                    if let Some(idx) = st.keys.iter().position(|&(skh, _)| skh == kh) {
                        let (vh, vl) = hash_object_value(v, 0);
                        if vh != st.first_hash[idx] {
                            st.is_constant[idx] = false;
                        }
                        if vh == st.prev_hash[idx] {
                            st.adj_exact[idx] += 1;
                        }
                        st.prev_hash[idx] = vh;
                        st.total_len[idx] += vl as u64;
                        matched += 1;
                    }
                }
                if matched == n {
                    st.count += 1;
                }
            }
        } else {
            let mut keys: Vec<(u64, Vec<u8>, u64, u16)> = Vec::with_capacity(n);
            for (k, v) in d.iter() {
                let (vh, vl) = hash_object_value(v, 0);
                keys.push((fnv1a_bytes(k), k.clone(), vh, vl));
            }
            keys.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let first_hash = keys.iter().map(|x| x.2).collect();
            let prev_hash = keys.iter().map(|x| x.2).collect();
            let total_len = keys.iter().map(|x| x.3 as u64).collect();
            let key_pairs = keys.into_iter().map(|(kh, kb, _, _)| (kh, kb)).collect();
            stats.insert(
                sh,
                SchemaStats {
                    keys: key_pairs,
                    first_hash,
                    prev_hash,
                    is_constant: vec![true; n],
                    adj_exact: vec![0; n],
                    total_len,
                    count: 1,
                },
            );
        }
    }
    if depth < 1 && !saturated {
        for (_, v) in d.iter() {
            if let Object::Dictionary(sub) = v {
                observe_dict_for_schema_order(sub, stats, depth + 1);
            }
        }
    }
}

/// Computes data-driven per-schema variance-ordered dictionary key ranks in a single linear pass
/// over the finalized packable objects:
/// - Tier 0: 100% constant keys across the schema (provably maximal unbroken LZ77 prefix!)
/// - Tier 1: High-locality variable keys (`adj_exact >= 50%` of consecutive pairs), ordered by
///   Smith's rule `p_k * L_k / (1 - p_k)`
/// - Tier 2: Per-instance varying keys in `canonical_key_priority` order (preserving `/Dest`, `/A`,
///   `/Contents`, `/Rect`, `/Annots`, `/W` suffix ordering!).
fn compute_schema_key_orders(packable_objs: &[Option<Object>]) -> SchemaKeyOrders {
    if packable_objs.len() < 4 {
        return SchemaKeyOrders {
            small: Vec::new(),
            large: HashMap::new(),
        };
    }
    let mut stats: HashMap<u64, SchemaStats> = HashMap::with_capacity(32);
    for slot in packable_objs {
        if let Some(Object::Dictionary(d)) = slot.as_ref() {
            observe_dict_for_schema_order(d, &mut stats, 0);
        }
    }

    let mut entries: Vec<(u64, Vec<(u64, u8)>)> = Vec::with_capacity(stats.len());
    for (sh, st) in stats {
        if st.count < 4 {
            continue;
        }
        let n_pairs = (st.count - 1) as u64;
        let k_len = st.keys.len();
        let mut order: Vec<usize> = (0..k_len).collect();

        let tier_and_score = |idx: usize| -> (u8, u64) {
            if st.is_constant[idx] {
                return (0, u64::MAX);
            }
            let exact = st.adj_exact[idx] as u64;
            if exact * 2 >= n_pairs && exact >= 3 {
                let avg_len = (st.total_len[idx] / st.count as u64).max(2);
                let misses = n_pairs.saturating_sub(exact) + 1;
                return (1, (exact * avg_len * 1024) / misses);
            }
            (2, 0)
        };

        order.sort_unstable_by(|&a, &b| {
            let (ta, sa) = tier_and_score(a);
            let (tb, sb) = tier_and_score(b);
            ta.cmp(&tb)
                .then_with(|| sb.cmp(&sa))
                .then_with(|| {
                    canonical_key_priority(&st.keys[a].1)
                        .cmp(&canonical_key_priority(&st.keys[b].1))
                })
                .then_with(|| st.keys[a].1.cmp(&st.keys[b].1))
        });

        // Only store schema entry if it actually differs from canonical order (saves lookups!)
        let mut canonical_order: Vec<usize> = (0..k_len).collect();
        canonical_order.sort_unstable_by(|&a, &b| {
            canonical_key_priority(&st.keys[a].1)
                .cmp(&canonical_key_priority(&st.keys[b].1))
                .then_with(|| st.keys[a].1.cmp(&st.keys[b].1))
        });
        if order != canonical_order {
            let mut ranked: Vec<(u64, u8)> = Vec::with_capacity(k_len);
            for (rank, &idx) in order.iter().enumerate() {
                ranked.push((st.keys[idx].0, rank as u8));
            }
            entries.push((sh, ranked));
        }
    }

    if entries.len() <= 16 {
        SchemaKeyOrders {
            small: entries,
            large: HashMap::new(),
        }
    } else {
        SchemaKeyOrders {
            small: Vec::new(),
            large: entries.into_iter().collect(),
        }
    }
}

fn rewrite_refs(obj: &mut Object, remap: &RenumberRemap) {
    match obj {
        Object::Reference(id) => {
            if let Some(new_id) = remap.lookup(*id) {
                *id = new_id;
            }
        }
        Object::Array(arr) => {
            for item in arr.iter_mut() {
                rewrite_refs(item, remap);
            }
        }
        Object::Dictionary(d) => rewrite_dict_refs(d, remap),
        Object::Stream(s) => rewrite_dict_refs(&mut s.dict, remap),
        _ => {}
    }
}

fn rewrite_dict_refs(dict: &mut Dictionary, remap: &RenumberRemap) {
    for (_, val) in dict.iter_mut() {
        rewrite_refs(val, remap);
    }
}

/// Constant-prefix canonical dictionary key priority (ISO 32000-1 §7.3.7: dict keys are unordered).
/// Groups high-invariance schema/template keys together at the start of every serialized object
/// and places clustered prefix keys (/A, /Dest) ahead of per-instance /Rect coordinates,
/// collapsing fragmented dictionary boilerplate into one unbroken LZ77 match!
#[inline(always)]
fn canonical_key_priority(k: &[u8]) -> u8 {
    // Fast first-byte dispatch (avoids scanning all 38 arms per key!)
    match k.first().copied().unwrap_or(0) {
        b'T' => match k {
            b"Type" => 0,
            b"Tabs" => 20,
            b"ToUnicode" => 43,
            _ => 50,
        },
        b'S' => match k {
            b"Subtype" => 1,
            b"S" => 2,
            _ => 50,
        },
        b'P' => match k {
            b"Parent" => 10,
            b"ProcSet" => 47,
            _ => 50,
        },
        b'F' => match k {
            b"F" => 11,
            b"Flags" => 23,
            b"FontBBox" => 24,
            b"FirstChar" => 40,
            b"FontDescriptor" => 42,
            b"Font" => 44,
            _ => 50,
        },
        b'B' => match k {
            b"Border" => 12,
            b"BaseFont" => 22,
            b"BM" => 25,
            _ => 50,
        },
        b'C' => match k {
            b"C" => 13,
            b"CropBox" => 16,
            b"CA" => 27,
            b"Contents" => 80,
            _ => 50,
        },
        b'H' => if k == b"H" { 14 } else { 50 },
        b'M' => if k == b"MediaBox" { 15 } else { 50 },
        b'R' => match k {
            b"Rotate" => 17,
            b"Resources" => 18,
            b"Rect" => 85,
            _ => 50,
        },
        b'G' => if k == b"Group" { 19 } else { 50 },
        b'E' => match k {
            b"Encoding" => 21,
            b"ExtGState" => 46,
            _ => 50,
        },
        b'c' => if k == b"ca" { 26 } else { 50 },
        b'L' => if k == b"LastChar" { 41 } else { 50 },
        b'X' => if k == b"XObject" { 45 } else { 50 },
        b'A' => match k {
            b"A" => 81,
            b"Annots" => 86,
            _ => 50,
        },
        b'D' => match k {
            b"Dest" => 81,
            b"D" => 82,
            _ => 50,
        },
        b'U' => if k == b"URI" { 86 } else { 50 },
        b'W' => if k == b"Widths" { 87 } else { 50 },
        b'K' => if k == b"Kids" { 88 } else { 50 },
        _ => 50,
    }
}

/// Zero-allocation compact PDF object serializer (ISO 32000-1 compliant, minimal whitespace).
#[inline]
fn serialize_object(out: &mut Vec<u8>, obj: &Object) {
    serialize_object_ordered(out, obj, None);
}

fn serialize_object_ordered(
    out: &mut Vec<u8>,
    obj: &Object,
    schema_orders: Option<&SchemaKeyOrders>,
) {
    match obj {
        Object::Null => out.extend_from_slice(b"null"),
        Object::Boolean(true) => out.extend_from_slice(b"true"),
        Object::Boolean(false) => out.extend_from_slice(b"false"),
        Object::Integer(i) => write_i64_fast(out, *i),
        Object::Real(f) => write_f32_compact(out, *f),
        Object::Name(name) => write_pdf_name(out, name),
        Object::String(bytes, fmt) => match fmt {
            StringFormat::Hexadecimal => {
                out.reserve(bytes.len() * 2 + 2);
                out.push(b'<');
                for &b in bytes {
                    out.push(HEX_UPPER[(b >> 4) as usize]);
                    out.push(HEX_UPPER[(b & 0x0F) as usize]);
                }
                out.push(b'>');
            }
            StringFormat::Literal => {
                out.push(b'(');
                // Fast path: if no escape characters exist, emit the entire string in one memcpy!
                let needs_escape = bytes
                    .iter()
                    .any(|&b| matches!(b, b'\\' | b'(' | b')' | b'\r' | b'\n'));
                if !needs_escape {
                    out.extend_from_slice(bytes);
                } else {
                    out.reserve(bytes.len() + 8);
                    for &b in bytes {
                        match b {
                            b'\\' => out.extend_from_slice(b"\\\\"),
                            b'(' => out.extend_from_slice(b"\\("),
                            b')' => out.extend_from_slice(b"\\)"),
                            b'\r' => out.extend_from_slice(b"\\r"),
                            b'\n' => out.extend_from_slice(b"\\n"),
                            _ => out.push(b),
                        }
                    }
                }
                out.push(b')');
            }
        },
        Object::Array(arr) => {
            out.push(b'[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 && needs_space_before(item) && needs_space_after(&arr[idx - 1]) {
                    out.push(b' ');
                }
                // `compute_schema_key_orders` never observes dicts inside arrays (e.g. inline
                // /Annots links), so passing `None` skips thousands of guaranteed-miss schema hashes!
                serialize_object_ordered(out, item, None);
            }
            out.push(b']');
        }
        Object::Dictionary(dict) => serialize_dict_ordered(out, dict, schema_orders),
        Object::Reference((id, gen_num)) => {
            write_u32_ascii(out, *id);
            if *gen_num == 0 {
                out.extend_from_slice(b" 0 R");
            } else {
                out.push(b' ');
                write_u32_ascii(out, *gen_num as u32);
                out.extend_from_slice(b" R");
            }
        }
        Object::Stream(stream) => {
            // Serialize stream dictionary directly without cloning `stream.dict`!
            serialize_stream_dict(out, &stream.dict, stream.content.len());
            out.extend_from_slice(b"\nstream\n");
            out.extend_from_slice(&stream.content);
            out.extend_from_slice(b"\nendstream");
        }
    }
}

#[inline]
fn serialize_dict(out: &mut Vec<u8>, dict: &Dictionary) {
    serialize_dict_ordered(out, dict, None);
}

#[inline]
fn lookup_schema_rank(ranks: &[(u64, u8)], key: &[u8]) -> u8 {
    let kh = fnv1a_bytes(key);
    for &(rkh, rank) in ranks {
        if rkh == kh {
            return rank;
        }
    }
    128u8.saturating_add(canonical_key_priority(key))
}

#[inline]
fn serialize_dict_ordered(
    out: &mut Vec<u8>,
    dict: &Dictionary,
    schema_orders: Option<&SchemaKeyOrders>,
) {
    out.extend_from_slice(b"<<");
    let n = dict.len();
    if n <= 1 {
        for (key, val) in dict.iter() {
            write_pdf_name(out, key);
            if needs_space_before(val) {
                out.push(b' ');
            }
            serialize_object_ordered(out, val, schema_orders);
        }
    } else {
        let schema_ranks: Option<&[(u64, u8)]> = if (2..=24).contains(&n) {
            schema_orders
                .filter(|m| !m.is_empty())
                .and_then(|m| m.get_schema(dict_schema_hash(dict)))
        } else {
            None
        };
        if n <= 16 {
            // Zero-allocation stack insertion sort with already-sorted fast path
            let mut entries: [(u8, &[u8], &Object); 16] = [(0, b"", &Object::Null); 16];
            let mut sorted = true;
            let mut prev_p = 0u8;
            let mut prev_k: &[u8] = b"";
            for (i, (k, v)) in dict.iter().enumerate() {
                let ks = k.as_slice();
                let p = match schema_ranks {
                    Some(ranks) => lookup_schema_rank(ranks, ks),
                    None => canonical_key_priority(ks),
                };
                if i > 0 && (p < prev_p || (p == prev_p && ks < prev_k)) {
                    sorted = false;
                }
                prev_p = p;
                prev_k = ks;
                entries[i] = (p, ks, v);
            }
            let slice = &mut entries[..n];
            if !sorted {
                for i in 1..n {
                    let cur = slice[i];
                    let mut j = i;
                    while j > 0
                        && (cur.0 < slice[j - 1].0
                            || (cur.0 == slice[j - 1].0 && cur.1 < slice[j - 1].1))
                    {
                        slice[j] = slice[j - 1];
                        j -= 1;
                    }
                    slice[j] = cur;
                }
            }
            for &(_, key, val) in slice.iter() {
                write_pdf_name(out, key);
                if needs_space_before(val) {
                    out.push(b' ');
                }
                serialize_object_ordered(out, val, schema_orders);
            }
        } else {
            let mut entries: Vec<(u8, &[u8], &Object)> = dict
                .iter()
                .map(|(k, v)| {
                    let ks = k.as_slice();
                    let p = match schema_ranks {
                        Some(ranks) => lookup_schema_rank(ranks, ks),
                        None => canonical_key_priority(ks),
                    };
                    (p, ks, v)
                })
                .collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            for (_, key, val) in entries {
                write_pdf_name(out, key);
                if needs_space_before(val) {
                    out.push(b' ');
                }
                serialize_object_ordered(out, val, schema_orders);
            }
        }
    }
    out.extend_from_slice(b">>");
}

#[inline]
fn serialize_stream_dict(out: &mut Vec<u8>, dict: &Dictionary, actual_len: usize) {
    out.extend_from_slice(b"<<");
    for (key, val) in dict.iter() {
        if key.as_slice() == b"Length" {
            continue;
        }
        write_pdf_name(out, key);
        if needs_space_before(val) {
            out.push(b' ');
        }
        serialize_object(out, val);
    }
    out.extend_from_slice(b"/Length ");
    write_usize_ascii(out, actual_len);
    out.extend_from_slice(b">>");
}

#[inline(always)]
fn write_pdf_name(out: &mut Vec<u8>, name: &[u8]) {
    out.push(b'/');
    if name.iter().all(|&b| SAFE_NAME_LUT[b as usize]) {
        out.extend_from_slice(name);
        return;
    }
    for &b in name {
        if !SAFE_NAME_LUT[b as usize] {
            out.push(b'#');
            out.push(HEX_UPPER[(b >> 4) as usize]);
            out.push(HEX_UPPER[(b & 0x0F) as usize]);
        } else {
            out.push(b);
        }
    }
}

#[inline]
fn needs_space_before(obj: &Object) -> bool {
    !matches!(
        obj,
        Object::Name(_) | Object::Array(_) | Object::Dictionary(_) | Object::String(_, _)
    )
}

#[inline]
fn needs_space_after(obj: &Object) -> bool {
    !matches!(
        obj,
        Object::Array(_) | Object::Dictionary(_) | Object::String(_, _)
    )
}

/// Zero-allocation compact PDF real serializer (ISO 32000-1 §7.3.3: no scientific notation).
/// Trims float noise (e.g. `77.25001` -> `77.25`, `446.99997` -> `447`) while preserving
/// high relative precision for tiny matrix values (e.g. `FontMatrix` `0.0004883`).
#[inline]
fn write_f32_compact(out: &mut Vec<u8>, f: f32) {
    if !f.is_finite() || f == 0.0 {
        out.push(b'0');
        return;
    }
    let neg = f.is_sign_negative();
    let af = (f as f64).abs();
    // Fast u32 path for the 99.9% common coordinate range [1.0, 1_000_000.0)
    if af >= 1.0 && af < 1_000_000.0 {
        let scaled = (af * 1_000.0).round() as u32;
        if scaled == 0 {
            out.push(b'0');
            return;
        }
        if neg {
            out.push(b'-');
        }
        let int_part = scaled / 1_000;
        let frac = scaled % 1_000;
        write_u32_ascii(out, int_part);
        if frac != 0 {
            let d0 = b'0' + (frac / 100) as u8;
            let r = frac % 100;
            if r == 0 {
                out.extend_from_slice(&[b'.', d0]);
            } else {
                let d1 = b'0' + (r / 10) as u8;
                let d2 = r % 10;
                if d2 == 0 {
                    out.extend_from_slice(&[b'.', d0, d1]);
                } else {
                    out.extend_from_slice(&[b'.', d0, d1, b'0' + d2 as u8]);
                }
            }
        }
        return;
    }
    if af >= 1e15 {
        let _ = write!(out, "{f:.0}");
        return;
    }
    let (scale, decimals, div): (f64, usize, u64) = if af >= 1.0 {
        (1_000.0, 3, 1_000)
    } else if af >= 0.01 {
        (10_000.0, 4, 10_000)
    } else if af >= 1e-7 {
        (10_000_000.0, 7, 10_000_000)
    } else {
        (1_000_000_000.0, 9, 1_000_000_000)
    };

    let scaled = (af * scale).round() as u64;
    if scaled == 0 {
        out.push(b'0');
        return;
    }
    if neg {
        out.push(b'-');
    }
    let int_part = scaled / div;
    let mut frac_part = scaled % div;
    write_u64_ascii(out, int_part);
    if frac_part != 0 {
        out.push(b'.');
        let mut fbuf = [b'0'; 9];
        let mut p = decimals;
        while p > 0 {
            p -= 1;
            fbuf[p] = b'0' + (frac_part % 10) as u8;
            frac_part /= 10;
        }
        let mut end = decimals;
        while end > 0 && fbuf[end - 1] == b'0' {
            end -= 1;
        }
        out.extend_from_slice(&fbuf[..end]);
    }
}

#[inline(always)]
fn write_i64_fast(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
    }
    write_u64_ascii(out, v.unsigned_abs());
}

#[inline(always)]
fn write_u32_ascii(out: &mut Vec<u8>, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10usize;
    while v >= 100 {
        let rem = ((v % 100) * 2) as usize;
        v /= 100;
        i -= 2;
        buf[i] = DIGIT_PAIRS[rem];
        buf[i + 1] = DIGIT_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v * 2) as usize;
        i -= 2;
        buf[i] = DIGIT_PAIRS[rem];
        buf[i + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    out.extend_from_slice(&buf[i..]);
}

#[inline(always)]
fn write_u64_ascii(out: &mut Vec<u8>, v: u64) {
    if v <= u32::MAX as u64 {
        write_u32_ascii(out, v as u32);
        return;
    }
    let mut v = v;
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    while v >= 100 {
        let rem = ((v % 100) * 2) as usize;
        v /= 100;
        i -= 2;
        buf[i] = DIGIT_PAIRS[rem];
        buf[i + 1] = DIGIT_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v * 2) as usize;
        i -= 2;
        buf[i] = DIGIT_PAIRS[rem];
        buf[i + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    out.extend_from_slice(&buf[i..]);
}

#[inline]
fn write_usize_ascii(out: &mut Vec<u8>, v: usize) {
    write_u64_ascii(out, v as u64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Preset;
    use lopdf::Stream;

    fn fmt_f32(f: f32) -> String {
        let mut out = Vec::new();
        write_f32_compact(&mut out, f);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn compact_float_formatting_cases() {
        assert_eq!(fmt_f32(0.0), "0");
        assert_eq!(fmt_f32(-0.0), "0");
        assert_eq!(fmt_f32(f32::NAN), "0");
        assert_eq!(fmt_f32(f32::INFINITY), "0");
        assert_eq!(fmt_f32(77.25001), "77.25");
        assert_eq!(fmt_f32(446.99997), "447");
        assert_eq!(fmt_f32(461.24997), "461.25");
        assert_eq!(fmt_f32(-1.5), "-1.5");
        assert_eq!(fmt_f32(0.75001), "0.75");
        assert_eq!(fmt_f32(0.00048828125), "0.0004883");
        assert_eq!(fmt_f32(-0.00000001), "-0.00000001");
        assert_eq!(fmt_f32(612.0), "612");
    }

    #[test]
    fn fast_integer_and_name_serialization() {
        let mut out = Vec::new();
        write_i64_fast(&mut out, i64::MIN);
        assert_eq!(std::str::from_utf8(&out).unwrap(), "-9223372036854775808");

        out.clear();
        write_i64_fast(&mut out, 0);
        assert_eq!(&out, b"0");

        out.clear();
        write_pdf_name(&mut out, b"Type");
        assert_eq!(&out, b"/Type");

        out.clear();
        write_pdf_name(&mut out, b"A B#1");
        assert_eq!(&out, b"/A#20B#231");
    }

    #[test]
    fn xref_selection_includes_dictionary_overhead() {
        for rows in [5, 24, 512, 2048] {
            let raw: Vec<u8> = (0..rows)
                .flat_map(|i| [2, 0, 5, (i >> 8) as u8, i as u8])
                .collect();
            let (header, bytes) = encode_xref(Dictionary::new(), raw.clone(), 5, false).unwrap();
            let header = String::from_utf8(header).unwrap();
            assert!(header.contains(&format!("/Length {}", bytes.len())));
            if rows == 5 {
                assert!(!header.contains("/Filter"));
            }
            if rows >= 512 {
                assert!(header.contains("/Predictor 12"));
            }
            let decoded = if header.contains("/Filter") {
                crate::codecs::flate::decompress_flate(&bytes, None).unwrap()
            } else {
                bytes
            };
            if header.contains("/Predictor") {
                assert_eq!(decoded, apply_png_up_predictor(&raw, 5, rows));
            } else {
                assert_eq!(decoded, raw);
            }
        }
    }

    #[test]
    fn canonical_dict_key_ordering_groups_constant_prefix() {
        let mut d = Dictionary::new();
        d.set("Rect", Object::Array(vec![Object::Integer(1), Object::Integer(2)]));
        d.set("Dest", Object::Array(vec![Object::Reference((5, 0)), Object::Name(b"XYZ".to_vec())]));
        d.set("Subtype", Object::Name(b"Link".to_vec()));
        d.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
        d.set("F", Object::Integer(4));
        d.set("Type", Object::Name(b"Annot".to_vec()));

        let mut out = Vec::new();
        serialize_dict(&mut out, &d);
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            "<</Type/Annot/Subtype/Link/F 4/Border[0 0 0]/Dest[5 0 R/XYZ]/Rect[1 2]>>"
        );
    }

    #[test]
    fn roundtrip_two_block_objstm_and_freq_ids() {
        // Build a synthetic PDF with >400 /Annot objects (>40 KiB raw) to exercise the
        // heterogeneous two-block ObjStm encoder + frequency-ordered ID layout end-to-end!
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let content_id = doc.add_object(Stream::new(Dictionary::new(), b"BT ET\n".to_vec()));

        let page_id = doc.new_object_id();
        let mut annot_refs = Vec::new();
        for i in 0..420u32 {
            let mut a = Dictionary::new();
            a.set("Type", Object::Name(b"Annot".to_vec()));
            a.set("Subtype", Object::Name(b"Link".to_vec()));
            a.set("F", Object::Integer(4));
            a.set(
                "Border",
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            );
            a.set(
                "Dest",
                Object::Array(vec![
                    Object::Reference(page_id),
                    Object::Name(b"XYZ".to_vec()),
                    Object::Real(76.5),
                    Object::Real(100.0 + (i % 10) as f32 * 20.0),
                    Object::Integer(0),
                ]),
            );
            a.set(
                "Rect",
                Object::Array(vec![
                    Object::Real(72.0),
                    Object::Real(50.0 + i as f32),
                    Object::Real(120.0),
                    Object::Real(65.0 + i as f32),
                ]),
            );
            annot_refs.push(Object::Reference(doc.add_object(a)));
        }

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("Contents", Object::Reference(content_id));
        page.set("Annots", Object::Array(annot_refs));
        doc.objects.insert(page_id, Object::Dictionary(page));

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages.set("Count", Object::Integer(1));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference(pages_id));
        let cat_id = doc.add_object(catalog);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let mut pdf_bytes = Vec::new();
        save_optimized_pdf(&mut doc, &mut pdf_bytes, &cfg).unwrap();

        // Reload via lopdf and verify all 420 annotations & page tree survived intact!
        let reloaded = Document::load_mem(&pdf_bytes).unwrap();
        let root_ref = reloaded.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let root_dict = reloaded.get_object(root_ref).unwrap().as_dict().unwrap();
        let p_ref = root_dict.get(b"Pages").unwrap().as_reference().unwrap();
        // Frequency-ordered ID layout gives /Pages object ID 1!
        assert_eq!(p_ref, (1, 0));
        let p_dict = reloaded.get_object(p_ref).unwrap().as_dict().unwrap();
        let kids = p_dict.get(b"Kids").unwrap().as_array().unwrap();
        assert_eq!(kids.len(), 1);
        let pg_ref = kids[0].as_reference().unwrap();
        let pg_dict = reloaded.get_object(pg_ref).unwrap().as_dict().unwrap();
        let annots = pg_dict.get(b"Annots").unwrap().as_array().unwrap();
        assert_eq!(annots.len(), 420);
    }

    /// Helper: verify zero dangling references and exact reachable object preservation.
    fn assert_no_dangling_refs(doc: &Document) {
        fn check_obj(obj: &Object, doc: &Document) {
            match obj {
                Object::Reference(id) => {
                    assert!(
                        doc.objects.contains_key(id),
                        "dangling reference to missing object {:?}",
                        id
                    );
                }
                Object::Array(arr) => {
                    for item in arr {
                        check_obj(item, doc);
                    }
                }
                Object::Dictionary(d) => {
                    for (_, v) in d.iter() {
                        check_obj(v, doc);
                    }
                }
                Object::Stream(s) => {
                    for (_, v) in s.dict.iter() {
                        check_obj(v, doc);
                    }
                }
                _ => {}
            }
        }
        for obj in doc.objects.values() {
            check_obj(obj, doc);
        }
        for (_, v) in doc.trailer.iter() {
            check_obj(v, doc);
        }
    }

    #[test]
    fn bijective_remap_and_in_degree_hot_ids() {
        // Sparse, non-monotonic IDs with sharply skewed reference in-degrees across fonts & ExtGStates.
        let mut doc = Document::with_version("1.5");
        let pages_id = (900, 0);
        let gs_hot_id = (850, 0);
        let gs_cold_id = (10, 0);
        let font_hot_id = (777, 0);
        let font_med_id = (666, 0);
        let font_cold_id = (12, 0);
        let cat_id = (5, 0);

        let mut gs_hot = Dictionary::new();
        gs_hot.set("Type", Object::Name(b"ExtGState".to_vec()));
        gs_hot.set("BM", Object::Name(b"Normal".to_vec()));
        gs_hot.set("ca", Object::Real(1.0));
        doc.objects.insert(gs_hot_id, Object::Dictionary(gs_hot));

        let mut gs_cold = Dictionary::new();
        gs_cold.set("Type", Object::Name(b"ExtGState".to_vec()));
        gs_cold.set("BM", Object::Name(b"Multiply".to_vec()));
        gs_cold.set("ca", Object::Real(0.5));
        doc.objects.insert(gs_cold_id, Object::Dictionary(gs_cold));

        for &(fid, name) in &[
            (font_hot_id, b"HotFont".as_slice()),
            (font_med_id, b"MedFont".as_slice()),
            (font_cold_id, b"ColdFont".as_slice()),
        ] {
            let mut f = Dictionary::new();
            f.set("Type", Object::Name(b"Font".to_vec()));
            f.set("Subtype", Object::Name(b"Type1".to_vec()));
            f.set("BaseFont", Object::Name(name.to_vec()));
            doc.objects.insert(fid, Object::Dictionary(f));
        }

        let mut kids = Vec::new();
        for p in 0..16u32 {
            let content_id = (2000 + (15 - p) * 7, 0); // intentionally reversed & sparse stream IDs
            doc.objects.insert(
                content_id,
                Object::Stream(Stream::new(
                    Dictionary::new(),
                    format!("BT /F1 12 Tf (Page {p}) Tj ET\n").into_bytes(),
                )),
            );

            let mut fonts = Dictionary::new();
            fonts.set("F1", Object::Reference(font_hot_id)); // 16 refs!
            if p < 6 {
                fonts.set("F2", Object::Reference(font_med_id)); // 6 refs!
            }
            if p == 0 {
                fonts.set("F3", Object::Reference(font_cold_id)); // 1 ref!
            }
            let mut gs = Dictionary::new();
            gs.set("G0", Object::Reference(gs_hot_id)); // 16 refs!
            if p == 0 {
                gs.set("G1", Object::Reference(gs_cold_id)); // 1 ref!
            }
            let mut res = Dictionary::new();
            res.set("Font", Object::Dictionary(fonts));
            res.set("ExtGState", Object::Dictionary(gs));

            let pid = (400 + p * 3, 0);
            let mut page = Dictionary::new();
            page.set("Type", Object::Name(b"Page".to_vec()));
            page.set("Parent", Object::Reference(pages_id));
            page.set("Resources", Object::Dictionary(res));
            page.set("Contents", Object::Reference(content_id));
            doc.objects.insert(pid, Object::Dictionary(page));
            kids.push(Object::Reference(pid));
        }

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(kids));
        pages.set("Count", Object::Integer(16));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference(pages_id));
        doc.objects.insert(cat_id, Object::Dictionary(catalog));
        doc.trailer.set("Root", Object::Reference(cat_id));

        let orig_count = doc.objects.len();
        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let mut pdf_bytes = Vec::new();
        save_optimized_pdf(&mut doc, &mut pdf_bytes, &cfg).unwrap();

        let reloaded = Document::load_mem(&pdf_bytes).unwrap();
        assert_no_dangling_refs(&reloaded);

        // Extract every non-ObjStm object and verify exact count preservation (bijective remap)
        let root_ref = reloaded.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let root = reloaded.get_object(root_ref).unwrap().as_dict().unwrap();
        let p_ref = root.get(b"Pages").unwrap().as_reference().unwrap();
        assert_eq!(p_ref, (1, 0), "/Pages (highest in-degree 17) must get ID 1");

        let p_dict = reloaded.get_object(p_ref).unwrap().as_dict().unwrap();
        let reloaded_kids = p_dict.get(b"Kids").unwrap().as_array().unwrap();
        assert_eq!(reloaded_kids.len(), 16);

        // Verify hot font (16 refs) and hot ExtGState (16 refs) get compact IDs <= 4,
        // strictly ahead of 1-ref cold font & cold ExtGState & Catalog!
        let pg0 = reloaded
            .get_object(reloaded_kids[0].as_reference().unwrap())
            .unwrap()
            .as_dict()
            .unwrap();
        let res0 = pg0.get(b"Resources").unwrap().as_dict().unwrap();
        let f1_ref = res0.get(b"Font").unwrap().as_dict().unwrap().get(b"F1").unwrap().as_reference().unwrap();
        let f2_ref = res0.get(b"Font").unwrap().as_dict().unwrap().get(b"F2").unwrap().as_reference().unwrap();
        let f3_ref = res0.get(b"Font").unwrap().as_dict().unwrap().get(b"F3").unwrap().as_reference().unwrap();
        let g0_ref = res0.get(b"ExtGState").unwrap().as_dict().unwrap().get(b"G0").unwrap().as_reference().unwrap();
        let g1_ref = res0.get(b"ExtGState").unwrap().as_dict().unwrap().get(b"G1").unwrap().as_reference().unwrap();

        assert!(f1_ref.0 <= 4, "hot font (16 refs) should be in 1-digit hot tier, got {:?}", f1_ref);
        assert!(g0_ref.0 <= 4, "hot ExtGState (16 refs) should be in 1-digit hot tier, got {:?}", g0_ref);
        assert!(f2_ref.0 < f3_ref.0, "6-ref font {:?} must get lower ID than 1-ref font {:?}", f2_ref, f3_ref);
        assert!(g0_ref.0 < g1_ref.0, "16-ref ExtGState {:?} must get lower ID than 1-ref {:?}", g0_ref, g1_ref);

        // Verify top-level /Contents streams received strictly monotonic IDs matching /Page order!
        let mut prev_content_id = 0u32;
        for (idx, k) in reloaded_kids.iter().enumerate() {
            let pg = reloaded.get_object(k.as_reference().unwrap()).unwrap().as_dict().unwrap();
            let cid = pg.get(b"Contents").unwrap().as_reference().unwrap();
            assert!(
                cid.0 > prev_content_id,
                "page {idx} /Contents ID {:?} should be strictly monotonic after {prev_content_id}",
                cid
            );
            prev_content_id = cid.0;
            let st = reloaded.get_object(cid).unwrap().as_stream().unwrap();
            assert_eq!(st.content, format!("BT /F1 12 Tf (Page {idx}) Tj ET\n").into_bytes());
        }
        assert!(reloaded.objects.len() >= orig_count);
    }

    #[test]
    fn data_driven_schema_key_ordering_puts_custom_constant_keys_first() {
        // Non-hardcoded keys: `/ZConstAlpha` & `/MConstBeta` are constant across all 12 dicts,
        // while `/AVar` and `/BVar` vary on every dict (alphabetically `/AVar` would come first!).
        let mut objs: Vec<Option<Object>> = Vec::new();
        for i in 0..12i64 {
            let mut d = Dictionary::new();
            d.set("AVar", Object::Integer(i * 13 + 7));
            d.set("BVar", Object::String(format!("unique-instance-{i:04}").into_bytes(), StringFormat::Literal));
            d.set("MConstBeta", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(612), Object::Integer(792)]));
            d.set("ZConstAlpha", Object::Name(b"ConstantCustomTag".to_vec()));
            objs.push(Some(Object::Dictionary(d)));
        }
        let orders = compute_schema_key_orders(&objs);
        assert!(!orders.is_empty());

        let mut out = Vec::new();
        serialize_object_ordered(&mut out, objs[0].as_ref().unwrap(), Some(&orders));
        let s = std::str::from_utf8(&out).unwrap();
        let pos_m = s.find("/MConstBeta").unwrap();
        let pos_z = s.find("/ZConstAlpha").unwrap();
        let pos_a = s.find("/AVar").unwrap();
        let pos_b = s.find("/BVar").unwrap();
        assert!(
            pos_m < pos_a && pos_z < pos_a && pos_m < pos_b && pos_z < pos_b,
            "constant keys must precede varying keys for maximal LZ77 prefix: {s}"
        );
    }

    #[test]
    fn window_locality_seriation_shrinks_shuffled_multi_schema_pdf() {
        // Synthetic shuffled multi-schema PDF exceeding 160 KiB raw (> 5x the 32 KiB DEFLATE window)
        // where matching /Annot (/Dest & /URI), /Page, and /StructElem objects are scattered
        // > 40 KiB apart across interleaved object IDs — completely outside LZ77's 32 KiB window!
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_ids: Vec<ObjectId> = (0..12)
            .map(|i| {
                let mut f = Dictionary::new();
                f.set("Type", Object::Name(b"Font".to_vec()));
                f.set("Subtype", Object::Name(b"Type1".to_vec()));
                f.set("BaseFont", Object::Name(format!("TemplateFont{i:02}").into_bytes()));
                doc.add_object(f)
            })
            .collect();

        // Pre-allocate 120 page IDs so interleaved annotations & struct elems can reference them
        let page_ids: Vec<ObjectId> = (0..120).map(|_| doc.new_object_id()).collect();
        let struct_root_id = doc.new_object_id();
        let mut all_annots = Vec::new();
        let mut struct_kids = Vec::new();

        // 120 distinct multi-pass rounds: each round emits 1 /Page, 4 /Annot (/Dest & /URI), and
        // 3 /StructElem objects with 120 distinct long patterns repeated across passes (> 40 KiB apart!).
        for pass in 0..4u32 {
            for k in 0..120u32 {
                // Interleave /Page objects on pass 0..4 (30 pages per pass, 12 distinct templates)
                if k % 4 == pass {
                    let p = k as usize;
                    let tpl = ((p * 7 + 3) % 12) as usize;
                    let content_id = doc.add_object(Stream::new(Dictionary::new(), b"q Q\n".to_vec()));
                    let mut fdict = Dictionary::new();
                    fdict.set(format!("F{tpl}"), Object::Reference(font_ids[tpl]));
                    fdict.set(format!("F{}", (tpl + 1) % 12), Object::Reference(font_ids[(tpl + 1) % 12]));
                    let mut res = Dictionary::new();
                    res.set("Font", Object::Dictionary(fdict));
                    let mut pg = Dictionary::new();
                    pg.set("Type", Object::Name(b"Page".to_vec()));
                    pg.set("Parent", Object::Reference(pages_id));
                    pg.set(
                        "MediaBox",
                        Object::Array(vec![
                            Object::Integer(0),
                            Object::Integer(0),
                            Object::Integer(if tpl % 2 == 0 { 612 } else { 595 }),
                            Object::Integer(if tpl % 2 == 0 { 792 } else { 842 }),
                        ]),
                    );
                    pg.set("Resources", Object::Dictionary(res));
                    pg.set("Contents", Object::Reference(content_id));
                    doc.objects.insert(page_ids[p], Object::Dictionary(pg));
                }

                // Dest annot: 120 distinct (dst_pg, dy, rect) targets repeated once per pass (> 45 KiB apart!)
                let dst_pg = page_ids[k as usize];
                let dy = 113.25 + (k as f32) * 5.75;
                let rx = 77.25 + ((k * 37) % 120) as f32 * 3.25;
                let ry = 84.5 + ((k * 53) % 120) as f32 * 4.5;
                let mut ad = Dictionary::new();
                ad.set("Type", Object::Name(b"Annot".to_vec()));
                ad.set("Subtype", Object::Name(b"Link".to_vec()));
                ad.set("F", Object::Integer(4));
                ad.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
                ad.set(
                    "Dest",
                    Object::Array(vec![
                        Object::Reference(dst_pg),
                        Object::Name(b"XYZ".to_vec()),
                        Object::Real(76.5 + (k % 17) as f32 * 11.25),
                        Object::Real(dy),
                        Object::Integer(0),
                    ]),
                );
                ad.set(
                    "Rect",
                    Object::Array(vec![
                        Object::Real(rx),
                        Object::Real(ry),
                        Object::Real(rx + 96.5),
                        Object::Real(ry + 14.25),
                    ]),
                );
                all_annots.push(Object::Reference(doc.add_object(ad)));

                // URI annot: 120 distinct long URLs (distinct journal/slug/suffix) repeated once per pass!
                let url = format!(
                    "https://journal-{:03x}.science.org/volumes/202{}/article-{:04x}-protocol-rev{}/section-{:02}.html",
                    k.wrapping_mul(29) ^ 0xA5,
                    k % 6,
                    k.wrapping_mul(137) + 1000,
                    pass,
                    k % 31,
                );
                let mut act = Dictionary::new();
                act.set("Type", Object::Name(b"Action".to_vec()));
                act.set("S", Object::Name(b"URI".to_vec()));
                act.set("URI", Object::String(url.into_bytes(), StringFormat::Literal));
                let mut au = Dictionary::new();
                au.set("Type", Object::Name(b"Annot".to_vec()));
                au.set("Subtype", Object::Name(b"Link".to_vec()));
                au.set("F", Object::Integer(4));
                au.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
                au.set("A", Object::Dictionary(act));
                au.set(
                    "Rect",
                    Object::Array(vec![
                        Object::Real(77.25),
                        Object::Real(ry),
                        Object::Real(485.0),
                        Object::Real(ry + 15.0),
                    ]),
                );
                all_annots.push(Object::Reference(doc.add_object(au)));

                // StructElem: 120 distinct (Alt text + Pg + custom immutable attrs) repeated once per pass!
                let mut se = Dictionary::new();
                se.set("Type", Object::Name(b"StructElem".to_vec()));
                se.set("S", Object::Name(if k % 2 == 0 { b"P".to_vec() } else { b"Span".to_vec() }));
                se.set("P", Object::Reference(struct_root_id));
                se.set("Pg", Object::Reference(dst_pg));
                se.set("ZCustomRole", Object::Name(b"BodyParagraphImmutableAttribute".to_vec()));
                se.set(
                    "Alt",
                    Object::String(
                        format!("Semantic accessibility caption block #{:03x} ref-idx-{}", k.wrapping_mul(41), pass).into_bytes(),
                        StringFormat::Literal,
                    ),
                );
                se.set("K", Object::Integer((pass * 120 + k) as i64));
                struct_kids.push(Object::Reference(doc.add_object(se)));
            }
        }

        if let Some(Object::Dictionary(pg0)) = doc.objects.get_mut(&page_ids[0]) {
            pg0.set("Annots", Object::Array(all_annots));
        }

        let mut struct_root = Dictionary::new();
        struct_root.set("Type", Object::Name(b"StructTreeRoot".to_vec()));
        struct_root.set("K", Object::Array(struct_kids));
        doc.objects.insert(struct_root_id, Object::Dictionary(struct_root));

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set(
            "Kids",
            Object::Array(page_ids.iter().map(|&id| Object::Reference(id)).collect()),
        );
        pages.set("Count", Object::Integer(page_ids.len() as i64));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference(pages_id));
        catalog.set("StructTreeRoot", Object::Reference(struct_root_id));
        let cat_id = doc.add_object(catalog);
        doc.trailer.set("Root", Object::Reference(cat_id));

        // 1. Measure baseline compressed ObjStm body in naive interleaved ID order (static keys)
        let mut naive_body = Vec::new();
        for (_, obj) in &doc.objects {
            if !matches!(obj, Object::Stream(_)) {
                serialize_object(&mut naive_body, obj);
                naive_body.push(b'\n');
            }
        }
        assert!(
            naive_body.len() > 150 * 1024,
            "synthetic benchmark must exceed 5x 32 KiB window, got {} B",
            naive_body.len()
        );
        let naive_comp = compress_flate_level(&naive_body, 8, false).unwrap().len();

        // 2. Run full optimized writer (in-degree IDs + Window-Locality Seriation + SchemaKeyOrders)
        let mut opt_doc = doc.clone();
        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let mut pdf_bytes = Vec::new();
        save_optimized_pdf(&mut opt_doc, &mut pdf_bytes, &cfg).unwrap();

        // Measure optimized body size from the finalized ordered document
        let mut opt_body = Vec::new();
        let packable_objs: Vec<Option<Object>> = opt_doc
            .objects
            .values()
            .filter(|o| !matches!(o, Object::Stream(_)))
            .cloned()
            .map(Some)
            .collect();
        let orders = compute_schema_key_orders(&packable_objs);
        for slot in &packable_objs {
            if let Some(obj) = slot.as_ref() {
                serialize_object_ordered(&mut opt_body, obj, Some(&orders));
                opt_body.push(b'\n');
            }
        }
        let opt_comp = compress_flate_level(&opt_body, 8, false).unwrap().len();

        assert!(
            opt_comp * 100 < naive_comp * 65,
            "Window-Locality Seriation + Variance Keys must cut shuffled >32KiB multi-schema ObjStm body by >35%: naive={naive_comp} B -> opt={opt_comp} B"
        );

        // 3. Reload end-to-end and verify 100% structural & reference integrity!
        let reloaded = Document::load_mem(&pdf_bytes).unwrap();
        assert_no_dangling_refs(&reloaded);
        let root_ref = reloaded.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let root = reloaded.get_object(root_ref).unwrap().as_dict().unwrap();
        let p_dict = reloaded
            .get_object(root.get(b"Pages").unwrap().as_reference().unwrap())
            .unwrap()
            .as_dict()
            .unwrap();
        assert_eq!(p_dict.get(b"Kids").unwrap().as_array().unwrap().len(), 120);
        let sr = reloaded
            .get_object(root.get(b"StructTreeRoot").unwrap().as_reference().unwrap())
            .unwrap()
            .as_dict()
            .unwrap();
        assert_eq!(sr.get(b"K").unwrap().as_array().unwrap().len(), 480);
    }

    #[test]
    fn fast_multikey_sort_on_large_cluster_and_compact_stream_wrappers_roundtrip() {
        // Exercises the >512 cluster O(N log N) multi-key sort path (no Type/Annot!) and
        // compact `N 0 obj<<...>>stream\n` top-level stream wrapper roundtrip!
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let page_id = doc.new_object_id();
        let content_id = doc.add_object(Stream::new(Dictionary::new(), b"q 1 0 0 1 0 0 cm Q\n".to_vec()));

        let mut annots = Vec::with_capacity(600);
        for i in 0..600u32 {
            let mut a = Dictionary::new();
            // Intentionally omit optional /Type /Annot to verify type_rank=10 detection!
            a.set("Subtype", Object::Name(b"Link".to_vec()));
            a.set("Border", Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]));
            a.set(
                "Dest",
                Object::Array(vec![
                    Object::Reference(page_id),
                    Object::Name(b"XYZ".to_vec()),
                    Object::Real(72.0),
                    Object::Real(100.0 + ((i * 17) % 30) as f32 * 10.0),
                    Object::Integer(0),
                ]),
            );
            a.set(
                "Rect",
                Object::Array(vec![
                    Object::Real(72.0 + (i % 5) as f32 * 40.0),
                    Object::Real(60.0 + (i / 5) as f32 * 12.0),
                    Object::Real(110.0 + (i % 5) as f32 * 40.0),
                    Object::Real(72.0 + (i / 5) as f32 * 12.0),
                ]),
            );
            annots.push(Object::Reference(doc.add_object(a)));
        }

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("Contents", Object::Reference(content_id));
        page.set("Annots", Object::Array(annots));
        doc.objects.insert(page_id, Object::Dictionary(page));

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages.set("Count", Object::Integer(1));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Pages", Object::Reference(pages_id));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let mut pdf_bytes = Vec::new();
        save_optimized_pdf(&mut doc, &mut pdf_bytes, &cfg).unwrap();

        let reloaded = Document::load_mem(&pdf_bytes).unwrap();
        assert_no_dangling_refs(&reloaded);
        let root_ref = reloaded.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let p_ref = reloaded.get_object(root_ref).unwrap().as_dict().unwrap().get(b"Pages").unwrap().as_reference().unwrap();
        let pg_ref = reloaded.get_object(p_ref).unwrap().as_dict().unwrap().get(b"Kids").unwrap().as_array().unwrap()[0].as_reference().unwrap();
        let pg = reloaded.get_object(pg_ref).unwrap().as_dict().unwrap();
        assert_eq!(pg.get(b"Annots").unwrap().as_array().unwrap().len(), 600);
        let cid = pg.get(b"Contents").unwrap().as_reference().unwrap();
        assert_eq!(reloaded.get_object(cid).unwrap().as_stream().unwrap().content, b"q 1 0 0 1 0 0 cm Q\n");
    }

    #[test]
    fn outline_items_stay_clustered_outside_hot_font_tier_and_consuming_save_matches() {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(Dictionary::from_iter(vec![
            ("Type", Object::Name(b"Font".to_vec())),
            ("Subtype", Object::Name(b"Type1".to_vec())),
            ("BaseFont", Object::Name(b"Helvetica".to_vec())),
        ]));

        let mut kids = Vec::new();
        let mut page_ids = Vec::new();
        for p in 0..8u32 {
            let cid = doc.add_object(Stream::new(Dictionary::new(), format!("BT /F1 12 Tf ({p}) Tj ET\n").into_bytes()));
            let mut f = Dictionary::new();
            f.set("F1", Object::Reference(font_id));
            let mut res = Dictionary::new();
            res.set("Font", Object::Dictionary(f));
            let mut pg = Dictionary::new();
            pg.set("Type", Object::Name(b"Page".to_vec()));
            pg.set("Parent", Object::Reference(pages_id));
            pg.set("Resources", Object::Dictionary(res));
            pg.set("Contents", Object::Reference(cid));
            let pid = doc.add_object(pg);
            kids.push(Object::Reference(pid));
            page_ids.push(pid);
        }

        // Doubly-linked /Outlines chain (each middle item has in_deg >= 3 from Parent+Prev+Next!)
        let outlines_root = doc.new_object_id();
        let item_ids: Vec<ObjectId> = (0..6).map(|_| doc.new_object_id()).collect();
        for i in 0..item_ids.len() {
            let mut item = Dictionary::new();
            item.set("Title", Object::String(format!("Chapter {}", i + 1).into_bytes(), StringFormat::Literal));
            item.set("Parent", Object::Reference(outlines_root));
            if i > 0 {
                item.set("Prev", Object::Reference(item_ids[i - 1]));
            }
            if i + 1 < item_ids.len() {
                item.set("Next", Object::Reference(item_ids[i + 1]));
            }
            item.set("Dest", Object::Array(vec![Object::Reference(page_ids[i]), Object::Name(b"Fit".to_vec())]));
            doc.objects.insert(item_ids[i], Object::Dictionary(item));
        }
        let mut oroot = Dictionary::new();
        oroot.set("Type", Object::Name(b"Outlines".to_vec()));
        oroot.set("First", Object::Reference(item_ids[0]));
        oroot.set("Last", Object::Reference(*item_ids.last().unwrap()));
        doc.objects.insert(outlines_root, Object::Dictionary(oroot));

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(kids));
        pages.set("Count", Object::Integer(8));
        doc.objects.insert(pages_id, Object::Dictionary(pages));

        let mut cat = Dictionary::new();
        cat.set("Type", Object::Name(b"Catalog".to_vec()));
        cat.set("Pages", Object::Reference(pages_id));
        cat.set("Outlines", Object::Reference(outlines_root));
        let cat_id = doc.add_object(cat);
        doc.trailer.set("Root", Object::Reference(cat_id));

        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let mut doc_a = doc.clone();
        let mut bytes_a = Vec::new();
        save_optimized_pdf(&mut doc_a, &mut bytes_a, &cfg).unwrap();

        let mut bytes_b = Vec::new();
        save_optimized_pdf_consuming(doc, &mut bytes_b, &cfg).unwrap();
        assert_eq!(bytes_a, bytes_b, "consuming writer must produce byte-identical PDF");

        let reloaded = Document::load_mem(&bytes_a).unwrap();
        assert_no_dangling_refs(&reloaded);
        let root_ref = reloaded.trailer.get(b"Root").unwrap().as_reference().unwrap();
        let root = reloaded.get_object(root_ref).unwrap().as_dict().unwrap();
        let p_ref = root.get(b"Pages").unwrap().as_reference().unwrap();
        let pg0 = reloaded
            .get_object(reloaded.get_object(p_ref).unwrap().as_dict().unwrap().get(b"Kids").unwrap().as_array().unwrap()[0].as_reference().unwrap())
            .unwrap()
            .as_dict()
            .unwrap();
        let f1_ref = pg0.get(b"Resources").unwrap().as_dict().unwrap().get(b"Font").unwrap().as_dict().unwrap().get(b"F1").unwrap().as_reference().unwrap();
        let o_ref = root.get(b"Outlines").unwrap().as_reference().unwrap();
        let first_outline = reloaded.get_object(o_ref).unwrap().as_dict().unwrap().get(b"First").unwrap().as_reference().unwrap();
        assert!(
            f1_ref.0 < first_outline.0,
            "hot Font {:?} must stay ahead of Outline item {:?}",
            f1_ref,
            first_outline
        );
    }
}
