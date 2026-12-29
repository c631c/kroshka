use crate::clock::Instant;
use crate::codecs::flate::{compress_flate, decompress_flate};
use crate::codecs::jbig2::BilevelEncoded;
use crate::codecs::jbig2_sym::{Jbig2PageInput, encode_jbig2_pages_symbolic};
use crate::config::{CompressConfig, Preset};
use crate::image_opt::{
    ImageOptStats, apply_images_batch, compute_images_parallel, compute_images_with_predecoded,
};
use crate::mrc::{
    MrcStats, apply_mrc_batch, apply_mrc_raw_batch_with_shared_jbig2, compute_mrc_layers_raw,
    finish_mrc_raw_batch_standalone,
};
use crate::par::*;
use crate::pdf::analyze::analyze_document;
use crate::pdf::dedup::{DedupStats, deduplicate_objects};
use crate::pdf::fast_load::load_pdf_fast;
use crate::pdf::font_opt::{FontOptStats, optimize_fonts_document_ext, synthesize_grammar_fonts};
use crate::pdf::strip::{
    StripStats, optimize_page_tree_only, prune_unreachable, strip_bloat_prune_and_inline_links,
};
use crate::pdf::text_coalesce::{build_content_font_maps, coalesce_and_minify_content_ext};
use crate::pdf::vector_opt::{VectorOptStats, optimize_vectors_document};
use crate::pdf::writer::save_optimized_pdf_consuming;
use crate::progress;
use anyhow::{Context, Result};
use lopdf::{Document, Object, ObjectId};
use std::collections::{HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Default, Clone)]
pub struct StageTimings {
    pub load_ms: f64,
    pub strip_ms: f64,
    pub dedup_ms: f64,
    pub analyze_ms: f64,
    pub mrc_ms: f64,
    pub jbig2_sym_ms: f64,
    pub images_ms: f64,
    pub vector_ms: f64,
    pub font_ms: f64,
    pub streams_ms: f64,
    pub write_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct CompressionReport {
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub elapsed: Duration,
    pub timings: StageTimings,
    pub strip_stats: StripStats,
    pub dedup_stats: DedupStats,
    pub mrc_stats: MrcStats,
    pub image_stats: ImageOptStats,
    pub vector_stats: VectorOptStats,
    pub font_stats: FontOptStats,
    pub recompressed_streams: usize,
    pub stream_bytes_saved: usize,
}

impl CompressionReport {
    pub fn ratio(&self) -> f64 {
        if self.input_bytes == 0 {
            1.0
        } else {
            self.output_bytes as f64 / self.input_bytes as f64
        }
    }

    pub fn reduction_pct(&self) -> f64 {
        (1.0 - self.ratio()) * 100.0
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn compress_file(input: &Path, output: &Path, cfg: &CompressConfig) -> Result<CompressionReport> {
    let raw_in = fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;
    let (out_bytes, report) = compress_bytes(&raw_in, cfg)?;
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(output, &out_bytes)
        .with_context(|| format!("failed to write {}", output.display()))?;
    Ok(report)
}

pub fn compress_bytes(input: &[u8], cfg: &CompressConfig) -> Result<(Vec<u8>, CompressionReport)> {
    let target = crate::target_bytes(input.len() as u64) as usize;
    let (out, report, _) = compress_to_size(input, cfg, target)?;
    Ok((out, report))
}

/// Start at the requested quality. Retry only when images could make a
/// material difference, always from the input, preserving text and vectors.
pub(crate) fn compress_to_size(
    input: &[u8],
    cfg: &CompressConfig,
    target: usize,
) -> Result<(Vec<u8>, CompressionReport, Preset)> {
    let started = Instant::now();
    let defaults = CompressConfig::from_preset(cfg.preset);
    let may_reduce = cfg.allow_size_retries
        && !cfg.lossless
        && cfg.mrc_bg_quality == defaults.mrc_bg_quality
        && cfg.mrc_bg_scale == defaults.mrc_bg_scale
        && cfg.photo_dpi == defaults.photo_dpi
        && cfg.mask_dpi == defaults.mask_dpi
        && cfg.jpeg_quality == defaults.jpeg_quality
        && cfg.min_jpeg_quality == defaults.min_jpeg_quality
        && cfg.target_ssim == defaults.target_ssim;
    progress::set_range(0, if may_reduce { 700 } else { 990 });
    let (mut best, mut report, mut image_bytes) = compress_once(input, cfg)?;
    let mut used = cfg.preset;
    if may_reduce {
        for (i, dpi) in [96.0, 80.0].into_iter().enumerate() {
            if best.len() <= target || image_bytes < 1024 || image_bytes < best.len() / 20 {
                break;
            }
            if dpi >= cfg.photo_dpi {
                continue;
            }
            let mut next = cfg.clone();
            next.preset = Preset::Screen;
            next.photo_dpi = dpi;
            next.mask_dpi = cfg.mask_dpi.min(if i == 0 { 200.0 } else { 180.0 });
            next.jpeg_quality = if i == 0 { 58 } else { 50 };
            next.min_jpeg_quality = 38;
            next.target_ssim = 0.935;
            next.mrc_bg_quality = cfg.mrc_bg_quality.min(36);
            next.mrc_bg_scale = 4;
            let (start, end) = if i == 0 { (700, 855) } else { (855, 990) };
            progress::set_range(start, end);
            if let Ok((out, stats, bytes)) = compress_once(input, &next) {
                if out.len() < best.len() {
                    best = out;
                    report = stats;
                    image_bytes = bytes;
                    used = next.preset;
                }
            }
        }
    }
    report.elapsed = started.elapsed();
    Ok((best, report, used))
}

fn compress_once(input: &[u8], cfg: &CompressConfig) -> Result<(Vec<u8>, CompressionReport, usize)> {
    let t0 = Instant::now();
    let input_bytes = input.len();
    let mut timings = StageTimings::default();

    let ts = Instant::now();
    progress::report(20);
    let (mut doc, skipped_orphans_on_load) = match load_pdf_fast(input) {
        Ok(res) => res,
        Err(e) => {
            if e.to_string().contains("encrypted PDFs") {
                return Err(e);
            }
            let d = Document::load_mem(input).context("failed to parse PDF document")?;
            (d, 0)
        }
    };
    timings.load_ms = ts.elapsed().as_secs_f64() * 1000.0;
    if doc.is_encrypted() || doc.trailer.has(b"Encrypt") {
        anyhow::bail!("encrypted PDFs are not supported without decryption first");
    }
    if doc.trailer.get(b"Root").is_err() || doc.objects.is_empty() {
        anyhow::bail!("PDF document is missing /Root catalog or contains no objects");
    }
    if has_digital_signature(&doc) {
        anyhow::bail!("digitally signed PDFs (/ByteRange) cannot be modified without invalidating signatures");
    }
    progress::report(80);

    // 1. Fused single-pass bloat strip + opaque SMask drop + reachability prune + O(N) single-ref
    // /Link inlining & non-overlapping /Annots clustering (collapses doc.objects 5x up front!).
    let ts = Instant::now();
    let mut strip_stats = strip_bloat_prune_and_inline_links(&mut doc, cfg);
    strip_stats.pruned_objects += skipped_orphans_on_load;
    timings.strip_ms = ts.elapsed().as_secs_f64() * 1000.0;
    progress::report(140);

    // 2. First deduplication pass BEFORE image/font/content optimization (avoids redundant work!)
    let ts = Instant::now();
    let mut dedup_stats = deduplicate_objects(&mut doc);
    timings.dedup_ms = ts.elapsed().as_secs_f64() * 1000.0;
    progress::report(200);

    // 3. Lightweight content stream analysis: rendered DPI per Image XObject, scan pages, page content map
    let ts = Instant::now();
    let analysis = analyze_document(&doc);
    timings.analyze_ms = ts.elapsed().as_secs_f64() * 1000.0;
    progress::report(260);

    // Partition eligible streams into:
    //   (a) content & Form XObject streams (decoded ONCE for vector_opt -> font_opt -> text_coalesce -> Flate)
    //   (b) byte-preserving Flate jobs (fonts, metadata, ICC, explicitly mapped images)
    let mut content_jobs: Vec<(ObjectId, usize, bool)> = Vec::new();
    let mut other_jobs: Vec<(ObjectId, usize, bool, u64)> = Vec::new();
    for (&id, obj) in &doc.objects {
        let Object::Stream(stream) = obj else {
            continue;
        };
        if stream.content.is_empty() {
            continue;
        }
        let subtype = stream
            .dict
            .get(b"Subtype")
            .ok()
            .and_then(|o| o.as_name().ok());
        // Preserve the sample domain of explicitly mapped images. We can
        // still Flate-compress their bytes without changing the dictionary.
        if subtype == Some(b"Image")
            && !(stream.dict.has(b"Decode") || stream.dict.has(b"Mask"))
        {
            continue;
        }
        if stream.dict.get(b"DecodeParms").is_ok() {
            continue;
        }
        let is_flate = match stream.dict.get(b"Filter") {
            Err(_) => false,
            Ok(Object::Name(n)) if n == b"FlateDecode" => true,
            Ok(Object::Array(a)) if a.is_empty() => false,
            Ok(Object::Array(a))
                if a.len() == 1 && matches!(&a[0], Object::Name(n) if n == b"FlateDecode") =>
            {
                true
            }
            _ => continue,
        };
        let is_content_or_form =
            analysis.content_stream_ids.contains(&id) || subtype == Some(b"Form");
        if is_content_or_form {
            content_jobs.push((id, stream.content.len(), is_flate));
        } else {
            other_jobs.push((
                id,
                stream.content.len(),
                is_flate,
                fast_bytes_fingerprint(&stream.content),
            ));
        }
    }

    // 4. Parallel Phase A: MRC raw layer extraction + non-scan image opt + content stream decompression!
    let ts_par = Instant::now();
    let mrc_cand_ids: HashSet<ObjectId> =
        analysis.scan_candidates.iter().map(|c| c.image_id).collect();
    let empty_skip = HashSet::new();

    let (mut mrc_raw, (img_batch, decoded_content_vec)) = {
        let doc_ref: &Document = &doc;
        join(
            || {
                let r = compute_mrc_layers_raw(doc_ref, &analysis.scan_candidates, cfg);
                progress::report(340);
                r
            },
            || {
                join(
                    || {
                        let r = compute_images_parallel(
                            doc_ref,
                            &analysis.image_placements,
                            &mrc_cand_ids,
                            cfg,
                        );
                        progress::report(430);
                        r
                    },
                    || {
                        let r = decode_content_streams_parallel(doc_ref, &content_jobs);
                        progress::report(500);
                        r
                    },
                )
            },
        )
    };
    timings.mrc_ms = ts_par.elapsed().as_secs_f64() * 1000.0;

    // Extract pre-decoded rejected MRC scan candidates BEFORE consuming `mrc_raw` (ZERO double-decoding!)
    let rejected_predecoded = mrc_raw.take_rejected_map();

    // 4b. Multi-Page Shared Symbolic JBIG2 (/JBIG2Globals + 2D-BPE) for MRC scan masks!
    let ts_jb2 = Instant::now();
    let (mrc_handled_ids, mrc_stats) = if cfg.use_jbig2 && !mrc_raw.pages.is_empty() {
        let sym_inputs: Vec<Jbig2PageInput<'_>> = mrc_raw
            .pages
            .iter()
            .map(|p| Jbig2PageInput {
                width: p.mask_w as usize,
                height: p.mask_h as usize,
                bitmap: &p.mask,
            })
            .collect();
        if let Some(sym_res) = encode_jbig2_pages_symbolic(&sym_inputs, cfg.lossless) {
            let has_globals = sym_res.globals.as_ref().is_some_and(|g| !g.is_empty());
            let page_masks: Vec<BilevelEncoded> = sym_res
                .page_streams
                .into_iter()
                .map(BilevelEncoded::Jbig2)
                .collect();
            let uses_globals = vec![has_globals; page_masks.len()];
            apply_mrc_raw_batch_with_shared_jbig2(
                &mut doc,
                mrc_raw,
                sym_res.globals,
                page_masks,
                &uses_globals,
                cfg,
            )
        } else {
            let mrc_batch = finish_mrc_raw_batch_standalone(mrc_raw, cfg);
            apply_mrc_batch(&mut doc, mrc_batch, cfg)
        }
    } else {
        let mrc_batch = finish_mrc_raw_batch_standalone(mrc_raw, cfg);
        apply_mrc_batch(&mut doc, mrc_batch, cfg)
    };
    timings.jbig2_sym_ms = ts_jb2.elapsed().as_secs_f64() * 1000.0;
    progress::report(560);

    // 4c. Commit non-scan images + run zero-double-decode fallback for rejected MRC candidates
    let ts_img = Instant::now();
    let mut image_stats = apply_images_batch(&mut doc, img_batch, &mrc_handled_ids);

    let rejected_mrc: Vec<ObjectId> = mrc_cand_ids
        .difference(&mrc_handled_ids)
        .copied()
        .collect();
    if !rejected_mrc.is_empty() {
        let rejected_set: HashSet<ObjectId> = rejected_mrc.iter().copied().collect();
        let only_keep: HashSet<ObjectId> = analysis
            .image_placements
            .keys()
            .copied()
            .filter(|id| !rejected_set.contains(id))
            .collect();
        let fb_batch = compute_images_with_predecoded(
            &doc,
            &analysis.image_placements,
            &only_keep,
            &rejected_predecoded,
            cfg,
        );
        let fb_stats = apply_images_batch(&mut doc, fb_batch, &empty_skip);
        image_stats.total_images += fb_stats.total_images;
        image_stats.optimized_images += fb_stats.optimized_images;
        image_stats.downsampled_images += fb_stats.downsampled_images;
        image_stats.converted_bilevel += fb_stats.converted_bilevel;
        image_stats.converted_grayscale += fb_stats.converted_grayscale;
        image_stats.converted_indexed += fb_stats.converted_indexed;
        image_stats.converted_jpeg += fb_stats.converted_jpeg;
        image_stats.bytes_before += fb_stats.bytes_before;
        image_stats.bytes_after += fb_stats.bytes_after;
    }
    timings.images_ms = ts_img.elapsed().as_secs_f64() * 1000.0;
    progress::report(620);

    // 5. Unified Single-Decode Content Pipeline: Vector Alchemy -> Font & Text Wizard -> Coalesce & Flate!
    let mut decoded_content: HashMap<ObjectId, Vec<u8>> =
        HashMap::with_capacity(decoded_content_vec.len());
    let mut content_orig_lens: HashMap<ObjectId, usize> =
        HashMap::with_capacity(decoded_content_vec.len());
    let mut pre_opt_fingerprints: HashMap<ObjectId, (usize, u64)> =
        HashMap::with_capacity(decoded_content_vec.len());

    for (id, orig_len, decoded) in decoded_content_vec {
        if !mrc_handled_ids.contains(&id) {
            if cfg.minify_streams {
                pre_opt_fingerprints.insert(id, (decoded.len(), fast_bytes_fingerprint(&decoded)));
            }
            content_orig_lens.insert(id, orig_len);
            decoded_content.insert(id, decoded);
        }
    }

    let mut vector_stats = VectorOptStats::default();
    let mut font_stats = FontOptStats::default();
    let mut must_commit: HashSet<ObjectId> = HashSet::new();

    if cfg.minify_streams && !decoded_content.is_empty() {
        // 5a. Vector Alchemy: AP-Dash Synthesis + Rect Collapse + TIVS-Type3 Vector Font Synthesis!
        let ts_vec = Instant::now();
        vector_stats = optimize_vectors_document(
            &mut doc,
            &mut decoded_content,
            &analysis.page_content_map,
            cfg.lossless,
            cfg.ultra_flate,
        );
        timings.vector_ms = ts_vec.elapsed().as_secs_f64() * 1000.0;
        progress::report(680);

        // 5b. Font & Text Wizard: TrueType Subset Merging + Type0 Unification + Universal 1-Byte CMap!
        let ts_font = Instant::now();
        font_stats = optimize_fonts_document_ext(
            &mut doc,
            &mut decoded_content,
            &analysis.page_content_map,
            cfg.lossless,
            cfg.ultra_flate,
        );
        timings.font_ms = ts_font.elapsed().as_secs_f64() * 1000.0;
        progress::report(740);

        // Track any content stream semantically altered by vector_opt or font_opt so it ALWAYS commits!
        for (&id, data) in &decoded_content {
            if let Some(&(pre_len, pre_fp)) = pre_opt_fingerprints.get(&id) {
                if data.len() != pre_len || fast_bytes_fingerprint(data) != pre_fp {
                    must_commit.insert(id);
                }
            }
        }
    }

    // 5c. Parallel Text Coalescing (BT/ET Fusion + TD/T*/'/" + Tw Justification)
    //     + Cross-Page GLC-SLG Grammar Font Synthesis (multi-page text docs) + Final Single Flate!
    let ts_stm = Instant::now();
    let font_maps = if cfg.minify_streams && !decoded_content.is_empty() {
        build_content_font_maps(&doc)
    } else {
        HashMap::new()
    };

    let content_work: Vec<(ObjectId, usize, bool, Vec<u8>)> = decoded_content
        .into_iter()
        .filter_map(|(id, data)| {
            let orig_len = *content_orig_lens.get(&id)?;
            let force = must_commit.contains(&id);
            Some((id, orig_len, force, data))
        })
        .collect();

    let run_glc = cfg.minify_streams
        && !content_work.is_empty()
        && (cfg.ultra_flate || analysis.page_content_map.len() >= 10);

    let mut glc_ms = 0.0f64;
    let mut glc_replaced = 0usize;

    let final_content_work: Vec<(ObjectId, usize, bool, Vec<u8>)> = if run_glc {
        // Coalesce text first so GLC-SLG grammar font synthesis operates on healed,
        // unbroken word tokens before final Flate compression!
        let coalesced_vec: Vec<(ObjectId, usize, bool, Vec<u8>)> = content_work
            .into_par_iter()
            .map(|(id, orig_len, force_commit, decoded)| {
                let processed = coalesce_and_minify_content_ext(
                    &decoded,
                    font_maps.get(&id),
                    true,
                    cfg.lossless,
                );
                (id, orig_len, force_commit, processed)
            })
            .collect();

        let mut coalesced_map: HashMap<ObjectId, Vec<u8>> =
            HashMap::with_capacity(coalesced_vec.len());
        let mut meta_list: Vec<(ObjectId, usize, bool, usize, u64)> =
            Vec::with_capacity(coalesced_vec.len());
        for (id, orig_len, force_commit, processed) in coalesced_vec {
            // Only fingerprint streams not already marked force_commit!
            let (pre_len, pre_fp) = if force_commit {
                (0, 0)
            } else {
                (processed.len(), fast_bytes_fingerprint(&processed))
            };
            meta_list.push((id, orig_len, force_commit, pre_len, pre_fp));
            coalesced_map.insert(id, processed);
        }

        let page_content_map_hash: HashMap<ObjectId, Vec<ObjectId>> =
            analysis.page_content_map.into_iter().collect();
        let ts_glc = Instant::now();
        glc_replaced = synthesize_grammar_fonts(
            &mut doc,
            &mut coalesced_map,
            &page_content_map_hash,
            cfg.ultra_flate,
        );
        glc_ms = ts_glc.elapsed().as_secs_f64() * 1000.0;
        timings.font_ms += glc_ms;

        meta_list
            .into_iter()
            .filter_map(|(id, orig_len, force_commit, pre_len, pre_fp)| {
                let processed = coalesced_map.remove(&id)?;
                let glc_mutated = !force_commit
                    && glc_replaced > 0
                    && (processed.len() != pre_len
                        || fast_bytes_fingerprint(&processed) != pre_fp);
                Some((id, orig_len, force_commit || glc_mutated, processed))
            })
            .collect()
    } else {
        content_work
    };

    // Only recompress surviving non-content streams that weren't already updated by font_opt/GLC/MRC
    let surviving_other_jobs: Vec<(ObjectId, usize, bool)> = other_jobs
        .into_iter()
        .filter_map(|(id, orig_len, is_flate, orig_fp)| {
            if mrc_handled_ids.contains(&id) {
                return None;
            }
            let Object::Stream(st) = doc.objects.get(&id)? else {
                return None;
            };
            if st.content.len() != orig_len || fast_bytes_fingerprint(&st.content) != orig_fp {
                return None;
            }
            Some((id, orig_len, is_flate))
        })
        .collect();

    const FILTER_COST: usize = b"/Filter/FlateDecode".len();
    let (content_results, other_results) = join(
        || {
            final_content_work
                .into_par_iter()
                .map(|(id, orig_len, force_commit, data)| {
                    let processed = if !run_glc && cfg.minify_streams {
                        coalesce_and_minify_content_ext(
                            &data,
                            font_maps.get(&id),
                            true,
                            cfg.lossless,
                        )
                    } else {
                        data
                    };
                    // A small minified stream may cost less without a filter.
                    let compressed = if processed.len() > FILTER_COST + 8 {
                        compress_flate(&processed, cfg.ultra_flate).ok()
                    } else {
                        None
                    };
                    let (bytes, flate) = match compressed {
                        Some(z) if z.len() + FILTER_COST < processed.len() => (z, true),
                        _ => (processed, false),
                    };
                    let was_flate = doc.objects.get(&id)
                        .and_then(|obj| obj.as_stream().ok())
                        .is_some_and(|st| match st.dict.get(b"Filter") {
                            Ok(Object::Name(_)) => true,
                            Ok(Object::Array(filters)) => !filters.is_empty(),
                            _ => false,
                        });
                    let smaller = bytes.len() + usize::from(flate) * FILTER_COST
                        < orig_len + usize::from(was_flate) * FILTER_COST;
                    (id, orig_len, (force_commit || smaller).then_some((bytes, flate)))
                })
                .collect::<Vec<_>>()
        },
        || {
            let doc_ref: &Document = &doc;
            surviving_other_jobs
                .par_iter()
                .map(|&(id, orig_len, is_flate)| {
                    let Ok(Object::Stream(stream)) = doc_ref.get_object(id) else {
                        return (id, orig_len, None);
                    };
                    let decoded_owned;
                    let decoded: &[u8] = if is_flate {
                        match decompress_flate(&stream.content, None) {
                            Ok(d) => {
                                decoded_owned = d;
                                &decoded_owned
                            }
                            Err(_) => return (id, orig_len, None),
                        }
                    } else {
                        &stream.content
                    };
                    match compress_flate(decoded, cfg.ultra_flate) {
                        Ok(comp) if comp.len() + usize::from(!is_flate) * FILTER_COST < orig_len => {
                            (id, orig_len, Some((comp, true)))
                        }
                        _ => (id, orig_len, None),
                    }
                })
                .collect::<Vec<_>>()
        },
    );

    let (c_cnt, c_saved) = apply_stream_results(&mut doc, content_results);
    let (o_cnt, o_saved) = apply_stream_results(&mut doc, other_results);
    let recompressed_streams = c_cnt + o_cnt;
    let stream_bytes_saved = c_saved + o_saved;
    timings.streams_ms = (ts_stm.elapsed().as_secs_f64() * 1000.0 - glc_ms).max(0.0);
    progress::report(820);

    // 6. Conditional second deduplication + prune pass (skipped when nothing mutated!)
    let mutated = recompressed_streams > 0
        || glc_replaced > 0
        || image_stats.optimized_images > 0
        || mrc_stats.applied_pages > 0
        || vector_stats.raw_bytes_saved > 0
        || font_stats.type0_unified > 0
        || font_stats.fontfiles_merged > 0
        || font_stats.fonts_reencoded_1byte > 0;
    if mutated {
        let ts = Instant::now();
        let dedup2 = deduplicate_objects(&mut doc);
        dedup_stats.merged_streams += dedup2.merged_streams;
        dedup_stats.merged_dicts += dedup2.merged_dicts;
        dedup_stats.bytes_saved += dedup2.bytes_saved;
        let _ = prune_unreachable(&mut doc);
        timings.dedup_ms += ts.elapsed().as_secs_f64() * 1000.0;
    }

    // 6b. Theory V-B Structural Compaction: inheritable /Pages /MediaBox & Chromatic Superset
    // /Resources hoisting (single-ref /Link inlining & /Annots clustering already fused in Step 1!).
    {
        let ts = Instant::now();
        let pt_stats = optimize_page_tree_only(&mut doc, cfg);
        strip_stats.stripped_keys +=
            pt_stats.mediabox_hoisted_pages + pt_stats.resources_inherited_pages;
        strip_stats.pruned_objects += pt_stats.annots_inlined + pt_stats.pruned_objects;
        timings.strip_ms += ts.elapsed().as_secs_f64() * 1000.0;
    }
    progress::report(900);

    // 7. Serialize to compact PDF 1.5 with type-clustered compressed Object Streams & XRef Stream
    let ts = Instant::now();
    let est_stream_bytes: usize = doc
        .objects
        .values()
        .map(|o| match o {
            Object::Stream(s) => s.content.len() + 96,
            _ => 0,
        })
        .sum();
    let cap = (est_stream_bytes + 256 * 1024).min(32 * 1024 * 1024);
    let mut out_buf = Vec::with_capacity(cap);
    save_optimized_pdf_consuming(doc, &mut out_buf, cfg)?;
    timings.write_ms = ts.elapsed().as_secs_f64() * 1000.0;
    progress::report(990);

    // Keep per-pass image costs even if serialization negates the savings.
    let image_bytes = image_stats.bytes_after.saturating_add(mrc_stats.bytes_after);
    // Include all serialization overhead in the decision. Report only changes
    // actually present in the returned file, even on a size tie.
    if out_buf.len() >= input_bytes {
        out_buf.clear();
        out_buf.extend_from_slice(input);
        let report = CompressionReport {
            input_bytes,
            output_bytes: input_bytes,
            elapsed: t0.elapsed(),
            timings,
            ..Default::default()
        };
        return Ok((out_buf, report, image_bytes));
    }

    let report = CompressionReport {
        input_bytes,
        output_bytes: out_buf.len(),
        elapsed: t0.elapsed(),
        timings,
        strip_stats,
        dedup_stats,
        mrc_stats,
        image_stats,
        vector_stats,
        font_stats,
        recompressed_streams,
        stream_bytes_saved,
    };

    Ok((out_buf, report, image_bytes))
}

fn decode_content_streams_parallel(
    doc: &Document,
    jobs: &[(ObjectId, usize, bool)],
) -> Vec<(ObjectId, usize, Vec<u8>)> {
    jobs.par_iter()
        .filter_map(|&(id, orig_len, is_flate)| {
            let Ok(Object::Stream(stream)) = doc.get_object(id) else {
                return None;
            };
            let decoded = if is_flate {
                decompress_flate(&stream.content, None).ok()?
            } else {
                stream.content.clone()
            };
            Some((id, orig_len, decoded))
        })
        .collect()
}

fn apply_stream_results(
    doc: &mut Document,
    results: Vec<(ObjectId, usize, Option<(Vec<u8>, bool)>)>,
) -> (usize, usize) {
    let mut count = 0usize;
    let mut saved = 0usize;
    for (id, orig_len, maybe_out) in results {
        if let Some((data, is_flate)) = maybe_out {
            if let Some(Object::Stream(stream)) = doc.objects.get_mut(&id) {
                saved += orig_len.saturating_sub(data.len());
                count += 1;
                if is_flate {
                    stream
                        .dict
                        .set("Filter", Object::Name(b"FlateDecode".to_vec()));
                } else {
                    stream.dict.remove(b"Filter");
                }
                stream.dict.set("Length", Object::Integer(data.len() as i64));
                stream.content = data;
            }
        }
    }
    (count, saved)
}

fn has_digital_signature(doc: &Document) -> bool {
    let dict_has_byterange = |d: &lopdf::Dictionary| -> bool {
        d.iter()
            .any(|(k, _)| k.len() == 9 && k.as_slice() == b"ByteRange")
    };
    doc.objects.values().any(|obj| match obj {
        Object::Dictionary(d) => dict_has_byterange(d),
        Object::Stream(s) => dict_has_byterange(&s.dict),
        _ => false,
    })
}

/// Ultra-fast 64-bit full-buffer fingerprint (processes 8 bytes/iter at >15 GB/s, zero heap allocs).
#[inline]
fn fast_bytes_fingerprint(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325u64 ^ (data.len() as u64);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ w).wrapping_mul(0x100000001b3u64);
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3u64);
    }
    h ^ (h >> 33)
}
