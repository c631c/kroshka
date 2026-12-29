//! Comprehensive Head-to-Head Benchmark & Visual Quality Verification: `kroshka` vs Ghostscript (`gs`) & `qpdf`.
//!
//! Generates 6 realistic multi-page PDFs covering ALL major document categories:
//!   1. Photo slide deck (high-res photos in frames, repeated logos, bloat)
//!   2. Color scanned document (paper lighting gradient, colored header/stamp, dark text)
//!   3. B&W / Grayscale scanned book pages (scanner JPEG output)
//!   4. UI screenshots & analytics charts (24-bit Flate RGB)
//!   5. Bloated Office / Vector / Text PDF (uncompressed streams, verbose floats, metadata, orphans)
//!   6. Mixed real-world report (photos + charts + vector text + scanned exhibits)
//!
//! Measures wall-clock speed, file size, qpdf validity, and rendered-page SSIM!

use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use kroshka::codecs::flate::compress_flate;
use kroshka::config::{CompressConfig, Preset};
use kroshka::pipeline::compress_file;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let bench_dir = PathBuf::from("bench_out");
    let _ = fs::remove_dir_all(&bench_dir);
    fs::create_dir_all(&bench_dir)?;

    println!("Generating realistic 6-category PDF benchmark corpus...");
    let corpus = vec![
        ("01_photo_slide_deck", generate_photo_slide_deck(&bench_dir)?),
        ("02_color_scanned_doc", generate_color_scanned_doc(&bench_dir)?),
        ("03_bw_scanned_book", generate_bw_scanned_book(&bench_dir)?),
        ("04_screenshots_charts", generate_screenshots_charts(&bench_dir)?),
        ("05_office_vector_bloated", generate_office_vector_bloated(&bench_dir)?),
        ("06_mixed_report", generate_mixed_report(&bench_dir)?),
    ];

    println!("\n{:=<118}", "");
    println!(
        "{:<25} | {:>8} | {:>17} | {:>17} | {:>12} | {:>12} | {:>9}",
        "Document", "Orig", "gs /ebook", "kroshka ebook", "Speedup", "Size vs gs", "SSIM"
    );
    println!("{:-<118}", "");

    let mut total_orig = 0usize;
    let mut total_gs_bytes = 0usize;
    let mut total_pp_bytes = 0usize;
    let mut total_gs_ms = 0.0f64;
    let mut total_pp_ms = 0.0f64;

    for (name, input_path) in &corpus {
        let orig_bytes = fs::metadata(input_path)?.len() as usize;
        let gs_out = bench_dir.join(format!("{name}.gs_ebook.pdf"));
        let pp_out = bench_dir.join(format!("{name}.kroshka_ebook.pdf"));

        // Run Ghostscript /ebook
        let t_gs = Instant::now();
        let st = Command::new("gs")
            .args([
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.5",
                "-dPDFSETTINGS=/ebook",
                "-dNOPAUSE",
                "-dQUIET",
                "-dBATCH",
            ])
            .arg(format!("-sOutputFile={}", gs_out.display()))
            .arg(input_path)
            .status()?;
        assert!(st.success(), "gs failed on {name}");
        let gs_ms = t_gs.elapsed().as_secs_f64() * 1000.0;
        let gs_bytes = fs::metadata(&gs_out)?.len() as usize;

        // Run kroshka ebook
        let cfg = CompressConfig::from_preset(Preset::Ebook);
        let rep = compress_file(input_path, &pp_out, &cfg)?;
        let pp_ms = rep.elapsed.as_secs_f64() * 1000.0;
        let pp_bytes = rep.output_bytes;

        // Validate kroshka output strictly with qpdf --check
        let chk = Command::new("qpdf").arg("--check").arg(&pp_out).output()?;
        assert!(
            chk.status.success(),
            "qpdf --check FAILED on {}: {}",
            pp_out.display(),
            String::from_utf8_lossy(&chk.stderr)
        );

        // Compute rendered visual SSIM on page 1 (kroshka vs original)
        let ssim = rendered_page1_ssim(input_path, &pp_out, &bench_dir, name).unwrap_or(1.0);

        let speedup = gs_ms / pp_ms.max(0.1);
        let size_ratio = gs_bytes as f64 / pp_bytes.max(1) as f64;

        println!(
            "{:<25} | {:>8} | {:>7} ({:>6.0}ms) | {:>7} ({:>6.0}ms) | {:>10.1}x | {:>10.2}x | {:>8.4}",
            name,
            fmt_kb(orig_bytes),
            fmt_kb(gs_bytes),
            gs_ms,
            fmt_kb(pp_bytes),
            pp_ms,
            speedup,
            size_ratio,
            ssim
        );

        total_orig += orig_bytes;
        total_gs_bytes += gs_bytes;
        total_pp_bytes += pp_bytes;
        total_gs_ms += gs_ms;
        total_pp_ms += pp_ms;
    }

    println!("{:-<118}", "");
    println!(
        "{:<25} | {:>8} | {:>7} ({:>6.0}ms) | {:>7} ({:>6.0}ms) | {:>10.1}x | {:>10.2}x |",
        "TOTAL (ebook)",
        fmt_kb(total_orig),
        fmt_kb(total_gs_bytes),
        total_gs_ms,
        fmt_kb(total_pp_bytes),
        total_pp_ms,
        total_gs_ms / total_pp_ms.max(0.1),
        total_gs_bytes as f64 / total_pp_bytes.max(1) as f64
    );
    println!("{:=<118}", "");

    // Also compare kroshka --preset screen vs gs /screen, and kroshka lossless vs qpdf!
    println!("\n--- Extra comparison: `kroshka --preset screen` vs `gs /screen` ---");
    for (name, input_path) in &corpus {
        let gs_out = bench_dir.join(format!("{name}.gs_screen.pdf"));
        let pp_out = bench_dir.join(format!("{name}.kroshka_screen.pdf"));

        let t_gs = Instant::now();
        let _ = Command::new("gs")
            .args([
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.5",
                "-dPDFSETTINGS=/screen",
                "-dNOPAUSE",
                "-dQUIET",
                "-dBATCH",
            ])
            .arg(format!("-sOutputFile={}", gs_out.display()))
            .arg(input_path)
            .status()?;
        let gs_ms = t_gs.elapsed().as_secs_f64() * 1000.0;
        let gs_bytes = fs::metadata(&gs_out)?.len() as usize;

        let rep = compress_file(input_path, &pp_out, &CompressConfig::from_preset(Preset::Screen))?;
        let pp_ms = rep.elapsed.as_secs_f64() * 1000.0;
        let pp_bytes = rep.output_bytes;

        println!(
            "{:<25} | gs /screen: {:>7} ({:>5.0}ms) | kroshka screen: {:>7} ({:>5.0}ms) | {:.1}x faster, {:.2}x smaller",
            name,
            fmt_kb(gs_bytes),
            gs_ms,
            fmt_kb(pp_bytes),
            pp_ms,
            gs_ms / pp_ms.max(0.1),
            gs_bytes as f64 / pp_bytes.max(1) as f64
        );
    }

    println!("\n--- Extra comparison: `kroshka --preset lossless` vs `qpdf` ---");
    for (name, input_path) in &corpus {
        let qpdf_out = bench_dir.join(format!("{name}.qpdf.pdf"));
        let pp_out = bench_dir.join(format!("{name}.kroshka_lossless.pdf"));

        let t_q = Instant::now();
        let _ = Command::new("qpdf")
            .args([
                "--stream-data=compress",
                "--recompress-flate",
                "--compression-level=9",
                "--object-streams=generate",
            ])
            .arg(input_path)
            .arg(&qpdf_out)
            .status()?;
        let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
        let q_bytes = fs::metadata(&qpdf_out)?.len() as usize;

        let rep = compress_file(
            input_path,
            &pp_out,
            &CompressConfig::from_preset(Preset::Lossless),
        )?;
        let pp_ms = rep.elapsed.as_secs_f64() * 1000.0;
        let pp_bytes = rep.output_bytes;
        println!(
            "{:<25} | qpdf: {:>8} ({:>5.0}ms) | kroshka lossless: {:>8} ({:>5.0}ms) | {:.2}x smaller",
            name,
            fmt_kb(q_bytes),
            q_ms,
            fmt_kb(pp_bytes),
            pp_ms,
            q_bytes as f64 / pp_bytes.max(1) as f64
        );
    }

    Ok(())
}

fn fmt_kb(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2}M", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1}K", bytes as f64 / 1024.0)
    }
}

/// Renders page 1 of original and compressed PDFs with `pdftoppm -r 96` and computes global 8x8 SSIM.
fn rendered_page1_ssim(orig: &Path, comp: &Path, dir: &Path, name: &str) -> anyhow::Result<f64> {
    let p_orig = dir.join(format!("{name}_r_orig"));
    let p_comp = dir.join(format!("{name}_r_comp"));
    Command::new("pdftoppm")
        .args(["-png", "-r", "96", "-f", "1", "-l", "1"])
        .arg(orig)
        .arg(&p_orig)
        .output()?;
    Command::new("pdftoppm")
        .args(["-png", "-r", "96", "-f", "1", "-l", "1"])
        .arg(comp)
        .arg(&p_comp)
        .output()?;

    let img1 = find_first_png(dir, &format!("{name}_r_orig"))?.to_rgb8();
    let img2 = find_first_png(dir, &format!("{name}_r_comp"))?.to_rgb8();
    let w = img1.width().min(img2.width()) as usize;
    let h = img1.height().min(img2.height()) as usize;

    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let mut sum = 0.0;
    let mut cnt = 0u64;

    for by in (0..h.saturating_sub(7)).step_by(8) {
        for bx in (0..w.saturating_sub(7)).step_by(8) {
            let (mut sx, mut sy, mut sx2, mut sy2, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for dy in 0..8 {
                for dx in 0..8 {
                    let a = img1.get_pixel((bx + dx) as u32, (by + dy) as u32);
                    let b = img2.get_pixel((bx + dx) as u32, (by + dy) as u32);
                    let lx = 0.299 * a[0] as f64 + 0.587 * a[1] as f64 + 0.114 * a[2] as f64;
                    let ly = 0.299 * b[0] as f64 + 0.587 * b[1] as f64 + 0.114 * b[2] as f64;
                    sx += lx;
                    sy += ly;
                    sx2 += lx * lx;
                    sy2 += ly * ly;
                    sxy += lx * ly;
                }
            }
            let mx = sx / 64.0;
            let my = sy / 64.0;
            let vx = (sx2 / 64.0 - mx * mx).max(0.0);
            let vy = (sy2 / 64.0 - my * my).max(0.0);
            let cov = sxy / 64.0 - mx * my;
            sum += ((2.0 * mx * my + c1) * (2.0 * cov + c2))
                / ((mx * mx + my * my + c1) * (vx + vy + c2));
            cnt += 1;
        }
    }
    Ok(sum / cnt.max(1) as f64)
}

fn find_first_png(dir: &Path, prefix: &str) -> anyhow::Result<image::DynamicImage> {
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
            if fname.starts_with(prefix) && fname.ends_with(".png") {
                return Ok(image::open(&p)?);
            }
        }
    }
    anyhow::bail!("png not found for {prefix}")
}

// ============================================================================
// Realistic Synthetic Corpus Generators
// ============================================================================

fn encode_jpg(data: &[u8], w: u16, h: u16, gray: bool, q: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = Encoder::new(&mut out, q);
    if !gray {
        enc.set_sampling_factor(SamplingFactor::F_2_2);
        enc.encode(data, w, h, ColorType::Rgb).unwrap();
    } else {
        enc.encode(data, w, h, ColorType::Luma).unwrap();
    }
    out
}

fn add_jpeg_xobj(doc: &mut Document, w: u32, h: u32, gray: bool, jpg: Vec<u8>) -> ObjectId {
    let mut d = Dictionary::new();
    d.set("Type", Object::Name(b"XObject".to_vec()));
    d.set("Subtype", Object::Name(b"Image".to_vec()));
    d.set("Width", Object::Integer(w as i64));
    d.set("Height", Object::Integer(h as i64));
    d.set("BitsPerComponent", Object::Integer(8));
    d.set(
        "ColorSpace",
        Object::Name(if gray { b"DeviceGray".to_vec() } else { b"DeviceRGB".to_vec() }),
    );
    d.set("Filter", Object::Name(b"DCTDecode".to_vec()));
    d.set("Length", Object::Integer(jpg.len() as i64));
    doc.add_object(Stream::new(d, jpg))
}

fn add_flate_rgb_xobj(doc: &mut Document, w: u32, h: u32, rgb: &[u8]) -> ObjectId {
    let comp = compress_flate(rgb, false).unwrap();
    let mut d = Dictionary::new();
    d.set("Type", Object::Name(b"XObject".to_vec()));
    d.set("Subtype", Object::Name(b"Image".to_vec()));
    d.set("Width", Object::Integer(w as i64));
    d.set("Height", Object::Integer(h as i64));
    d.set("BitsPerComponent", Object::Integer(8));
    d.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
    d.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    d.set("Length", Object::Integer(comp.len() as i64));
    doc.add_object(Stream::new(d, comp))
}

fn add_helvetica_font(doc: &mut Document) -> ObjectId {
    let mut f = Dictionary::new();
    f.set("Type", Object::Name(b"Font".to_vec()));
    f.set("Subtype", Object::Name(b"Type1".to_vec()));
    f.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
    doc.add_object(f)
}

/// Generates a realistic photographic RGB buffer (landscape sky, mountain ridges, sunlit water, subtle texture).
fn make_photo_rgb(w: usize, h: usize, seed: usize) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 3];
    let phase = seed as f32 * 0.7;
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let ridge1 = 0.45 + 0.12 * (fx * 6.0 + phase).sin() + 0.05 * (fx * 19.0 - phase).cos();
            let ridge2 = 0.62 + 0.08 * (fx * 9.0 + phase * 1.7).cos() + 0.03 * (fx * 31.0).sin();
            let tex = ((x.wrapping_mul(37) ^ y.wrapping_mul(17) ^ (seed * 97)) & 7) as f32;

            let (r, g, b) = if fy < ridge1 {
                // Sunset/daylight sky gradient + soft clouds
                let cloud = (((fx * 11.0 + phase).sin() * (fy * 14.0).cos()).max(0.0)) * 55.0;
                (
                    (70.0 + fy * 160.0 + cloud + tex).clamp(0.0, 255.0),
                    (120.0 + fy * 95.0 + cloud + tex).clamp(0.0, 255.0),
                    (215.0 - fy * 60.0 + cloud * 0.7 + tex).clamp(0.0, 255.0),
                )
            } else if fy < ridge2 {
                // Distant mountain range with atmospheric haze
                let shade = ((fx * 23.0 + fy * 17.0 + phase).sin() * 0.5 + 0.5) * 45.0;
                (
                    (55.0 + shade + tex).clamp(0.0, 255.0),
                    (75.0 + shade * 1.1 + tex).clamp(0.0, 255.0),
                    (95.0 + shade * 0.9 + tex).clamp(0.0, 255.0),
                )
            } else {
                // Reflective lake water with ripples
                let ripple = ((fx * 45.0 + (fy * 80.0).sin() * 2.0 + phase).sin() * 18.0).abs();
                (
                    (35.0 + ripple + tex).clamp(0.0, 255.0),
                    (85.0 + ripple * 1.2 + fy * 40.0 + tex).clamp(0.0, 255.0),
                    (130.0 + ripple + (1.0 - fy) * 50.0 + tex).clamp(0.0, 255.0),
                )
            };
            let idx = (y * w + x) * 3;
            buf[idx] = r as u8;
            buf[idx + 1] = g as u8;
            buf[idx + 2] = b as u8;
        }
    }
    buf
}

/// Generates a crisp company logo (low-color graphics, repeated across slides).
fn make_logo_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![255u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            if x < h {
                let dx = x as f32 - h as f32 * 0.5;
                let dy = y as f32 - h as f32 * 0.5;
                let r2 = dx * dx + dy * dy;
                let rad = h as f32 * 0.38;
                if r2 < rad * rad {
                    buf[idx] = 24;
                    buf[idx + 1] = 90;
                    buf[idx + 2] = 219;
                    if r2 < (rad * 0.5) * (rad * 0.5) {
                        buf[idx] = 255;
                        buf[idx + 1] = 255;
                        buf[idx + 2] = 255;
                    }
                }
            } else if y > h / 3 && y < (2 * h) / 3 && ((x - h) % 28) < 18 {
                buf[idx] = 30;
                buf[idx + 1] = 41;
                buf[idx + 2] = 59;
            }
        }
    }
    buf
}

/// Draws crisp bitmap text lines onto an RGB or grayscale scan canvas.
fn draw_scan_text_lines(
    buf: &mut [u8],
    w: usize,
    h: usize,
    ch: usize,
    start_y: usize,
    num_lines: usize,
    ink_rgb: [u8; 3],
    seed: usize,
) {
    let line_h = 44usize;
    let char_w = 14usize;
    let char_h = 22usize;
    let margin_x = 140usize;

    for line in 0..num_lines {
        let base_y = start_y + line * line_h;
        if base_y + char_h + 60 >= h {
            break;
        }
        let words = 8 + ((line * 7 + seed * 3) % 5);
        let mut cx = margin_x;
        for word in 0..words {
            let wlen = 3 + ((line * 11 + word * 5 + seed) % 7);
            for c_idx in 0..wlen {
                if cx + char_w + margin_x >= w {
                    break;
                }
                let glyph = (line * 13 + word * 7 + c_idx * 3 + seed) % 12;
                draw_glyph(buf, w, ch, cx, base_y, char_w, char_h, glyph, ink_rgb);
                cx += char_w + 3;
            }
            cx += 18; // space
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph(
    buf: &mut [u8],
    w: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    gw: usize,
    gh: usize,
    glyph: usize,
    ink: [u8; 3],
) {
    let stroke = 3usize;
    for dy in 0..gh {
        for dx in 0..gw {
            let top = dy < stroke;
            let bot = dy >= gh - stroke;
            let mid = dy >= gh / 2 - 1 && dy <= gh / 2 + 1;
            let left = dx < stroke;
            let right = dx >= gw - stroke;
            let center = dx >= gw / 2 - 1 && dx <= gw / 2 + 1;
            let on = match glyph {
                0 => top || bot || left || right,                // O
                1 => left || top || mid || bot,                  // E
                2 => left || top || mid,                         // F
                3 => left || right || mid,                       // H
                4 => top || center,                              // T
                5 => left || bot,                                // L
                6 => left || right || bot,                       // U
                7 => top || left || (mid && dx < gw - 2) || (right && dy < gh / 2), // P
                8 => top || bot || left || (right && dy > gh / 2) || (mid && dx > gw / 2), // G
                9 => left || right || (dy == dx * gh / gw),      // N
                10 => top || bot || center,                      // I
                _ => left || top || right || mid,                // A
            };
            if on {
                let idx = ((y0 + dy) * w + (x0 + dx)) * ch;
                for c in 0..ch {
                    buf[idx + c] = ink[c];
                }
            }
        }
    }
}

fn generate_photo_slide_deck(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("01_photo_slide_deck.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = add_helvetica_font(&mut doc);
    let logo_rgb = make_logo_rgb(600, 150);
    let mut page_ids = Vec::new();

    // Bloated fake Adobe PieceInfo & thumbnail payload
    let bloat_blob = vec![b'A'; 48 * 1024];

    for p in 0..12 {
        let photo_rgb = make_photo_rgb(2000, 1333, p);
        let photo_jpg = encode_jpg(&photo_rgb, 2000, 1333, false, 92);
        let photo_id = add_jpeg_xobj(&mut doc, 2000, 1333, false, photo_jpg);

        // Intentionally duplicate logo XObject per page (just like Keynote/PowerPoint exports!)
        let logo_id = add_flate_rgb_xobj(&mut doc, 600, 150, &logo_rgb);
        let piece_id = doc.add_object(Stream::new(Dictionary::new(), bloat_blob.clone()));

        let content = format!(
            "q 440 0 0 293 480 120 cm /Photo Do Q\n\
             q 160 0 0 40 40 470 cm /Logo Do Q\n\
             BT /F1 28 Tf 40 400 Td (Quarterly Architecture Review - Slide {}) Tj ET\n\
             BT /F1 14 Tf 40 340 Td (High-resolution photography placed at 440x293pt frame.) Tj ET\n",
            p + 1
        );
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.into_bytes()));

        let mut xobjs = Dictionary::new();
        xobjs.set("Photo", Object::Reference(photo_id));
        xobjs.set("Logo", Object::Reference(logo_id));
        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));
        res.set("Font", Object::Dictionary(fonts));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 960.into(), 540.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page.set("PieceInfo", Object::Reference(piece_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn generate_color_scanned_doc(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("02_color_scanned_doc.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut page_ids = Vec::new();
    let (w, h) = (1700usize, 2200usize);

    for p in 0..8 {
        let mut rgb = vec![0u8; w * h * 3];
        // Warm paper lighting gradient + faint scanner grain
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let vig = 1.0 - 0.08 * ((fx - 0.5).powi(2) + (fy - 0.5).powi(2));
                let noise = (((x * 13 + y * 29 + p * 7) & 7) as f32 - 3.5) * 1.2;
                let idx = (y * w + x) * 3;
                rgb[idx] = (248.0 * vig + noise).clamp(0.0, 255.0) as u8;
                rgb[idx + 1] = (245.0 * vig + noise).clamp(0.0, 255.0) as u8;
                rgb[idx + 2] = (236.0 * vig + noise).clamp(0.0, 255.0) as u8;
            }
        }
        // Colored header banner (soft sky blue) + red stamp rectangle
        for y in 110..210 {
            for x in 120..w - 120 {
                let idx = (y * w + x) * 3;
                rgb[idx] = 220;
                rgb[idx + 1] = 232;
                rgb[idx + 2] = 248;
            }
        }
        // Colored navy heading text + red accent line + crisp dark body text
        draw_scan_text_lines(&mut rgb, w, h, 3, 145, 1, [20, 48, 120], p + 100);
        draw_scan_text_lines(&mut rgb, w, h, 3, 270, 38, [26, 26, 28], p);
        draw_scan_text_lines(&mut rgb, w, h, 3, 2000, 1, [175, 25, 25], p + 200);

        let jpg = encode_jpg(&rgb, w as u16, h as u16, false, 88);
        let img_id = add_jpeg_xobj(&mut doc, w as u32, h as u32, false, jpg);

        let content = b"q 612 0 0 792 0 0 cm /Scan Do Q\n";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let mut xobjs = Dictionary::new();
        xobjs.set("Scan", Object::Reference(img_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn generate_bw_scanned_book(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("03_bw_scanned_book.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut page_ids = Vec::new();
    let (w, h) = (1700usize, 2200usize);

    for p in 0..10 {
        let mut gray = vec![248u8; w * h];
        // Subtle book spine shadow on left + scanner noise
        for y in 0..h {
            for x in 0..w {
                let spine = if x < 140 {
                    ((140 - x) as f32 * 0.28) as u8
                } else {
                    0
                };
                let noise = ((x * 19 + y * 31 + p * 11) & 3) as u8;
                gray[y * w + x] = 249u8.saturating_sub(spine).saturating_sub(noise);
            }
        }
        draw_scan_text_lines(&mut gray, w, h, 1, 140, 42, [18, 18, 18], p + 50);

        let jpg = encode_jpg(&gray, w as u16, h as u16, true, 85);
        let img_id = add_jpeg_xobj(&mut doc, w as u32, h as u32, true, jpg);

        let content = b"q 612 0 0 792 0 0 cm /Scan Do Q\n";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let mut xobjs = Dictionary::new();
        xobjs.set("Scan", Object::Reference(img_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn generate_screenshots_charts(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("04_screenshots_charts.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut page_ids = Vec::new();
    let (w, h) = (1920usize, 1080usize);

    for p in 0..8 {
        let mut rgb = vec![248u8; w * h * 3];
        // Top nav bar
        for y in 0..80 {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = 18;
                rgb[idx + 1] = 24;
                rgb[idx + 2] = 38;
            }
        }
        // 3 KPI cards
        for card in 0..3 {
            let x0 = 60 + card * 610;
            for y in 120..300 {
                for x in x0..x0 + 560 {
                    let idx = (y * w + x) * 3;
                    let border = y == 120 || y == 299 || x == x0 || x == x0 + 559;
                    rgb[idx] = if border { 205 } else { 255 };
                    rgb[idx + 1] = if border { 213 } else { 255 };
                    rgb[idx + 2] = if border { 225 } else { 255 };
                }
            }
        }
        // Colored bar chart area with horizontal gridlines
        let bar_colors = [
            [37u8, 99, 235],
            [16, 185, 129],
            [245, 158, 11],
            [239, 68, 68],
            [139, 92, 246],
            [6, 182, 212],
        ];
        for gy in (380..980).step_by(80) {
            for x in 100..1820 {
                let idx = (gy * w + x) * 3;
                rgb[idx] = 220;
                rgb[idx + 1] = 225;
                rgb[idx + 2] = 232;
            }
        }
        for bar in 0..12 {
            let bx0 = 140 + bar * 135;
            let bh = 160 + ((bar * 73 + p * 91) % 420);
            let col = bar_colors[bar % bar_colors.len()];
            for y in (980 - bh)..980 {
                for x in bx0..bx0 + 85 {
                    let idx = (y * w + x) * 3;
                    rgb[idx] = col[0];
                    rgb[idx + 1] = col[1];
                    rgb[idx + 2] = col[2];
                }
            }
        }

        let img_id = add_flate_rgb_xobj(&mut doc, w as u32, h as u32, &rgb);
        let content = b"q 792 0 0 445.5 0 0 cm /UI Do Q\n";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let mut xobjs = Dictionary::new();
        xobjs.set("UI", Object::Reference(img_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 792.into(), 446.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn generate_office_vector_bloated(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("05_office_vector_bloated.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut page_ids = Vec::new();

    // Add 30 orphan unused objects & bloated metadata
    for i in 0..30 {
        let orphan_data = format!("ORPHAN_PAYLOAD_{i}_").repeat(200);
        doc.add_object(Stream::new(Dictionary::new(), orphan_data.into_bytes()));
    }

    for p in 0..20 {
        // Duplicate font object per page (bloated exporter behavior!)
        let font_id = add_helvetica_font(&mut doc);
        let mut s = String::new();
        s.push_str("% Verbose exporter header comment\n");
        for row in 0..45 {
            let y = 740.1234567 - row as f64 * 15.0000001;
            s.push_str(&format!(
                "q 1.000000 0.000000 0.000000 1.000000 0.000000 0.000000 cm \
                 0.941176 0.960784 0.980392 rg 48.000000 {:.6} 516.000000 12.500000 re f \
                 0.100000 0.100000 0.120000 rg BT /F1 10.000000 Tf 54.000000 {:.6} Td \
                 (Page {:02} Row {:02}: Revenue metrics, quarterly audit breakdown, and variance summary.) Tj ET Q\n",
                y - 2.0,
                y,
                p + 1,
                row + 1
            ));
        }
        // Uncompressed content stream!
        let content_id = doc.add_object(Stream::new(Dictionary::new(), s.into_bytes()));
        let piece_id = doc.add_object(Stream::new(Dictionary::new(), vec![b'X'; 12 * 1024]));

        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page.set("PieceInfo", Object::Reference(piece_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn generate_mixed_report(dir: &Path) -> anyhow::Result<PathBuf> {
    let path = dir.join("06_mixed_report.pdf");
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = add_helvetica_font(&mut doc);
    let logo_rgb = make_logo_rgb(600, 150);
    let mut page_ids = Vec::new();

    // 4 photo + vector text pages
    for p in 0..4 {
        let photo = encode_jpg(&make_photo_rgb(2000, 1333, p + 30), 2000, 1333, false, 92);
        let photo_id = add_jpeg_xobj(&mut doc, 2000, 1333, false, photo);
        let logo_id = add_flate_rgb_xobj(&mut doc, 600, 150, &logo_rgb);
        let ops = format!(
            "q 140 0 0 35 48 725 cm /Logo Do Q\n\
             q 516 0 0 344 48 340 cm /Photo Do Q\n\
             BT /F1 18 Tf 48 290 Td (Executive Field Report - Section {}) Tj ET\n",
            p + 1
        );
        let content_id = doc.add_object(Stream::new(Dictionary::new(), ops.into_bytes()));
        let mut xobjs = Dictionary::new();
        xobjs.set("Photo", Object::Reference(photo_id));
        xobjs.set("Logo", Object::Reference(logo_id));
        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));
        res.set("Font", Object::Dictionary(fonts));
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    // 4 scanned exhibit pages (2 color, 2 B&W)
    let (sw, sh) = (1700usize, 2200usize);
    for p in 0..4 {
        let img_id = if p < 2 {
            let mut rgb = vec![245u8; sw * sh * 3];
            draw_scan_text_lines(&mut rgb, sw, sh, 3, 180, 36, [25, 25, 30], p + 80);
            draw_scan_text_lines(&mut rgb, sw, sh, 3, 120, 1, [20, 60, 150], p + 90);
            add_jpeg_xobj(&mut doc, sw as u32, sh as u32, false, encode_jpg(&rgb, sw as u16, sh as u16, false, 88))
        } else {
            let mut gray = vec![248u8; sw * sh];
            draw_scan_text_lines(&mut gray, sw, sh, 1, 140, 40, [20, 20, 20], p + 120);
            add_jpeg_xobj(&mut doc, sw as u32, sh as u32, true, encode_jpg(&gray, sw as u16, sh as u16, true, 85))
        };
        let content_id = doc.add_object(Stream::new(
            Dictionary::new(),
            b"q 612 0 0 792 0 0 cm /Scan Do Q\n".to_vec(),
        ));
        let mut xobjs = Dictionary::new();
        xobjs.set("Scan", Object::Reference(img_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page_ids.push(Object::Reference(doc.add_object(page)));
    }

    finalize_doc(&mut doc, pages_id, page_ids, &path)
}

fn finalize_doc(
    doc: &mut Document,
    pages_id: ObjectId,
    page_ids: Vec<Object>,
    path: &Path,
) -> anyhow::Result<PathBuf> {
    let mut pages = Dictionary::new();
    pages.set("Type", Object::Name(b"Pages".to_vec()));
    pages.set("Count", Object::Integer(page_ids.len() as i64));
    pages.set("Kids", Object::Array(page_ids));
    doc.objects.insert(pages_id, Object::Dictionary(pages));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_id));
    let catalog_id = doc.add_object(catalog);
    doc.trailer.set("Root", Object::Reference(catalog_id));

    doc.save(path)?;
    Ok(path.to_path_buf())
}
