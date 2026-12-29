use lopdf::{Dictionary, Document, Object, Stream};
use kroshka::codecs::ccitt_g4::encode_ccitt_g4;
use kroshka::codecs::jbig2::encode_jbig2_pdf;
use kroshka::config::{CompressConfig, Preset};
use kroshka::pipeline::compress_bytes;
use std::process::Command;

/// Helper: build a minimal valid 1-page PDF displaying a single 1-bit Image XObject at exact 1:1 pixel scale (72 DPI).
fn build_bilevel_pdf(width: u32, height: u32, filter: &str, decode_parms: Option<Dictionary>, data: Vec<u8>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");

    let mut img_dict = Dictionary::new();
    img_dict.set("Type", Object::Name(b"XObject".to_vec()));
    img_dict.set("Subtype", Object::Name(b"Image".to_vec()));
    img_dict.set("Width", Object::Integer(width as i64));
    img_dict.set("Height", Object::Integer(height as i64));
    img_dict.set("BitsPerComponent", Object::Integer(1));
    img_dict.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
    img_dict.set("Filter", Object::Name(filter.as_bytes().to_vec()));
    if let Some(dp) = decode_parms {
        img_dict.set("DecodeParms", Object::Dictionary(dp));
    }
    img_dict.set("Length", Object::Integer(data.len() as i64));
    let img_id = doc.add_object(Stream::new(img_dict, data));

    let ops = format!("q {width} 0 0 {height} 0 0 cm /Im0 Do Q\n");
    let content_id = doc.add_object(Stream::new(Dictionary::new(), ops.into_bytes()));

    let mut xobjs = Dictionary::new();
    xobjs.set("Im0", Object::Reference(img_id));
    let mut res = Dictionary::new();
    res.set("XObject", Object::Dictionary(xobjs));

    let pages_id = doc.new_object_id();
    let mut page = Dictionary::new();
    page.set("Type", Object::Name(b"Page".to_vec()));
    page.set("Parent", Object::Reference(pages_id));
    page.set(
        "MediaBox",
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(width as i64),
            Object::Integer(height as i64),
        ]),
    );
    page.set("Resources", Object::Dictionary(res));
    page.set("Contents", Object::Reference(content_id));
    let page_id = doc.add_object(page);

    let mut pages = Dictionary::new();
    pages.set("Type", Object::Name(b"Pages".to_vec()));
    pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
    pages.set("Count", Object::Integer(1));
    doc.objects.insert(pages_id, Object::Dictionary(pages));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_id));
    let catalog_id = doc.add_object(catalog);

    doc.trailer.set("Root", Object::Reference(catalog_id));

    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn make_test_bitmap(w: usize, h: usize) -> Vec<u8> {
    let mut bm = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            // Borders, diagonal lines, checkerboard block, solid block, repeated horizontal rows
            let black = (x == 0 || x == w - 1 || y == 0 || y == h - 1)
                || (y >= 10 && y < 30 && ((x / 3) % 2 == 0))
                || (y >= 40 && y < 70 && x >= 15 && x < 120 && ((x + y) % 2 == 0))
                || (y >= 80 && y < 110 && (x == y || x + y == w))
                || (y >= 120 && y < 140 && x >= 5 && x < w - 5 && (x % 7 < 3));
            if black {
                bm[y * w + x] = 1;
            }
        }
    }
    bm
}

fn verify_rendered_exact(pdf_bytes: &[u8], expected_bm: &[u8], w: usize, h: usize, tag: &str) {
    let tmp = std::env::temp_dir().join(format!("kroshka_test_{tag}"));
    let _ = std::fs::create_dir_all(&tmp);
    let pdf_path = tmp.join("test.pdf");
    let png_prefix = tmp.join("render");
    std::fs::write(&pdf_path, pdf_bytes).unwrap();

    // Verify with qpdf --check if installed
    if let Ok(st) = Command::new("qpdf").arg("--check").arg(&pdf_path).output() {
        assert!(
            st.status.success(),
            "qpdf --check failed for {tag}: {}",
            String::from_utf8_lossy(&st.stderr)
        );
    }

    // Extract exact raw decoded image using Poppler's `pdfimages -png` (no rasterizer anti-aliasing!)
    let out = Command::new("pdfimages")
        .args(["-png"])
        .arg(&pdf_path)
        .arg(&png_prefix)
        .output()
        .expect("pdfimages must be installed for pixel-exact verification");
    assert!(
        out.status.success(),
        "pdfimages failed for {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let png_path = tmp.join("render-000.png");
    let img = image::open(&png_path).unwrap().to_luma8();
    assert_eq!(img.width() as usize, w, "rendered width mismatch for {tag}");
    assert_eq!(img.height() as usize, h, "rendered height mismatch for {tag}");

    let mut mismatches = 0usize;
    for y in 0..h {
        for x in 0..w {
            let rendered_black = img.get_pixel(x as u32, y as u32)[0] < 128;
            let expected_black = expected_bm[y * w + x] != 0;
            if rendered_black != expected_black {
                mismatches += 1;
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "{tag} decoded bitmap had {mismatches} mismatched pixels out of {}",
        w * h
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_ccitt_g4_bit_exact() {
    let (w, h) = (257, 160); // intentionally non-multiple-of-8 width!
    let bm = make_test_bitmap(w, h);
    let encoded = encode_ccitt_g4(&bm, w, h);

    let mut dp = Dictionary::new();
    dp.set("K", Object::Integer(-1));
    dp.set("Columns", Object::Integer(w as i64));
    dp.set("Rows", Object::Integer(h as i64));
    let pdf = build_bilevel_pdf(w as u32, h as u32, "CCITTFaxDecode", Some(dp), encoded);
    verify_rendered_exact(&pdf, &bm, w, h, "ccitt_g4");
}

#[test]
fn test_jbig2_bit_exact() {
    let (w, h) = (257, 160);
    let bm = make_test_bitmap(w, h);
    let encoded = encode_jbig2_pdf(&bm, w, h);

    let pdf = build_bilevel_pdf(w as u32, h as u32, "JBIG2Decode", None, encoded);
    verify_rendered_exact(&pdf, &bm, w, h, "jbig2");
}

#[test]
fn test_full_pipeline_lossless_and_ebook() {
    let (w, h) = (257, 160);
    let bm = make_test_bitmap(w, h);
    // Start from uncompressed 8-bit grayscale PDF
    let mut raw = vec![255u8; w * h];
    for (i, &b) in bm.iter().enumerate() {
        if b != 0 {
            raw[i] = 0;
        }
    }
    let mut doc = Document::with_version("1.5");
    let mut img_dict = Dictionary::new();
    img_dict.set("Type", Object::Name(b"XObject".to_vec()));
    img_dict.set("Subtype", Object::Name(b"Image".to_vec()));
    img_dict.set("Width", Object::Integer(w as i64));
    img_dict.set("Height", Object::Integer(h as i64));
    img_dict.set("BitsPerComponent", Object::Integer(8));
    img_dict.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
    img_dict.set("Length", Object::Integer(raw.len() as i64));
    let img_id = doc.add_object(Stream::new(img_dict, raw));

    let ops = format!("q {w} 0 0 {h} 0 0 cm /Im0 Do Q\n");
    let content_id = doc.add_object(Stream::new(Dictionary::new(), ops.into_bytes()));

    let mut xobjs = Dictionary::new();
    xobjs.set("Im0", Object::Reference(img_id));
    let mut res = Dictionary::new();
    res.set("XObject", Object::Dictionary(xobjs));

    let pages_id = doc.new_object_id();
    let mut page = Dictionary::new();
    page.set("Type", Object::Name(b"Page".to_vec()));
    page.set("Parent", Object::Reference(pages_id));
    page.set(
        "MediaBox",
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(w as i64),
            Object::Integer(h as i64),
        ]),
    );
    page.set("Resources", Object::Dictionary(res));
    page.set("Contents", Object::Reference(content_id));
    let page_id = doc.add_object(page);

    let mut pages = Dictionary::new();
    pages.set("Type", Object::Name(b"Pages".to_vec()));
    pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
    pages.set("Count", Object::Integer(1));
    doc.objects.insert(pages_id, Object::Dictionary(pages));

    let mut catalog = Dictionary::new();
    catalog.set("Type", Object::Name(b"Catalog".to_vec()));
    catalog.set("Pages", Object::Reference(pages_id));
    let catalog_id = doc.add_object(catalog);
    doc.trailer.set("Root", Object::Reference(catalog_id));

    let mut orig = Vec::new();
    doc.save_to(&mut orig).unwrap();

    let (compressed, rep) = compress_bytes(&orig, &CompressConfig::from_preset(Preset::Ebook)).unwrap();
    assert!(compressed.len() < orig.len() / 5, "expected >5x compression, got {} -> {}", orig.len(), compressed.len());
    assert_eq!(rep.image_stats.converted_bilevel, 1);
    verify_rendered_exact(&compressed, &bm, w, h, "pipeline_ebook");
}
