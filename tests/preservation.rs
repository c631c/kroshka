use lopdf::{Document, Object, Stream, dictionary};
use kroshka::config::{CompressConfig, Preset};
use kroshka::pipeline::compress_bytes;

fn one_page(mut doc: Document, resources: lopdf::Dictionary, ops: &[u8]) -> Vec<u8> {
    let pages = doc.new_object_id();
    let content = doc.add_object(Stream::new(dictionary! {}, ops.to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages, "Resources" => resources,
        "MediaBox" => vec![0.into(), 0.into(), 256.into(), 256.into()],
        "Contents" => content,
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", catalog);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

fn image_pdf(mask: bool, invert: bool) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let mut dict = dictionary! {
        "Type" => "XObject", "Subtype" => "Image", "ColorSpace" => "DeviceGray",
        "Width" => 256, "Height" => 256, "BitsPerComponent" => 8,
    };
    let mut mapped = dict.clone();
    if invert {
        mapped.set("Decode", vec![1.into(), 0.into()]);
    }
    if mask {
        let id = doc.add_object(Stream::new(mapped, vec![255; 65536]));
        dict.set("SMask", id);
    } else {
        dict = mapped;
    }
    let image = doc.add_object(Stream::new(dict, [32, 211].repeat(32768)));
    let resources = dictionary! {"XObject" => dictionary!{"Im" => image}};
    // Ensure the pipeline commits a rewrite even when it must retain the image.
    let mut ops = vec![b' '; 2048];
    ops.extend_from_slice(b"q 256 0 0 256 0 0 cm /Im Do Q\n");
    one_page(doc, resources, &ops)
}

#[test]
fn size_goal_retries_photos_but_respects_explicit_quality_and_lossless() {
    // A JPEG near ebook resolution leaves little headroom on the first pass.
    let mut doc = Document::with_version("1.5");
    let mut jpeg = vec![];
    let mut seed = 42u32;
    let samples: Vec<_> = (0..512 * 512)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    jpeg_encoder::Encoder::new(&mut jpeg, 85)
        .encode(&samples, 512, 512, jpeg_encoder::ColorType::Luma)
        .unwrap();
    let image = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "ColorSpace" => "DeviceGray",
            "Width" => 512, "Height" => 512, "BitsPerComponent" => 8, "Filter" => "DCTDecode"
        },
        jpeg.clone(),
    ));
    let input = one_page(
        doc,
        dictionary! {"XObject" => dictionary! {"Im" => image}},
        b"q 256 0 0 256 0 0 cm /Im Do Q",
    );
    let mut ebook = CompressConfig::from_preset(Preset::Ebook);
    ebook.mrc_mode = kroshka::config::MrcMode::Never;
    let (adaptive, report) = compress_bytes(&input, &ebook).unwrap();
    assert_eq!(report.output_bytes, adaptive.len());
    assert_eq!(Document::load_mem(&adaptive).unwrap().get_pages().len(), 1);
    assert_eq!(report.image_stats.downsampled_images, 1);
    ebook.photo_dpi = 160.0;
    let (fixed, report) = compress_bytes(&input, &ebook).unwrap();
    assert_eq!(report.image_stats.downsampled_images, 0);
    assert!(adaptive.len() < fixed.len());
    let (lossless, _) =
        compress_bytes(&input, &CompressConfig::from_preset(Preset::Lossless)).unwrap();
    let doc = Document::load_mem(&lossless).unwrap();
    assert!(
        doc.objects
            .values()
            .any(|o| o.as_stream().is_ok_and(|s| s.content == jpeg))
    );
}

#[test]
fn non_default_decode_survives_image_and_scan_optimization() {
    for mask in [false, true] {
        let input = image_pdf(mask, true);
        for preset in [Preset::Lossless, Preset::Ebook, Preset::Scan] {
            let (bytes, _) = compress_bytes(&input, &CompressConfig::from_preset(preset)).unwrap();
            assert!(bytes.len() < input.len());
            let doc = Document::load_mem(&bytes).unwrap();
            let (id, obj) = doc
                .objects
                .iter()
                .find(|(_, obj)| obj.as_stream().is_ok_and(|s| s.dict.has(b"Decode")))
                .unwrap();
            let image = obj.as_stream().unwrap();
            assert_eq!(
                image
                    .dict
                    .get(b"Decode")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .as_slice(),
                &[Object::Integer(1), Object::Integer(0)]
            );
            let samples = image.decompressed_content().unwrap();
            if mask {
                assert!(
                    doc.objects
                        .values()
                        .filter_map(|o| o.as_stream().ok())
                        .any(|s| {
                            s.dict.get(b"SMask").and_then(Object::as_reference).ok() == Some(*id)
                        })
                );
                assert_eq!(samples, vec![255; 65536]);
            } else {
                assert_eq!(samples, [32, 211].repeat(32768));
            }
        }
    }
    let (_, report) = compress_bytes(
        &image_pdf(true, false),
        &CompressConfig::from_preset(Preset::Lossless),
    )
    .unwrap();
    assert_eq!(report.strip_stats.dropped_opaque_smasks, 1);
}

#[test]
fn rewriting_never_increases_size_or_reports_discarded_changes() {
    let mut cfg = CompressConfig::from_preset(Preset::Ebook);
    let tiny = one_page(
        Document::with_version("1.4"),
        dictionary! {},
        b"0 g 0 0 64 64 re f",
    );
    let (out, report) = compress_bytes(&tiny, &cfg).unwrap();
    assert!(out.len() <= tiny.len());
    assert_eq!(report.output_bytes, out.len());
    // A compact object stream of distinct graphics states is smaller than
    // serializing every dictionary as a standalone object with a classic xref.
    let mut doc = Document::with_version("1.5");
    let mut states = dictionary! {};
    for i in 1..=40 {
        states.set(
            format!("S{i}"),
            doc.add_object(dictionary! {"Type"=>"ExtGState", "LW"=>i}),
        );
    }
    let original = one_page(
        doc,
        dictionary! {"ExtGState" => states},
        b"/S1 gs 0 0 m 1 1 l S",
    );
    let (compact, _) = compress_bytes(&original, &cfg).unwrap();
    assert!(compact.len() < original.len());
    cfg.object_streams = false;
    let (out, report) = compress_bytes(&compact, &cfg).unwrap();
    assert_eq!(out, compact);
    assert_eq!(report.input_bytes, report.output_bytes);
    assert_eq!(report.stream_bytes_saved, 0);
}

#[cfg(feature = "cli")]
#[test]
fn batch_does_not_clobber_same_named_inputs_or_previous_outputs() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("kroshka-batch-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let first = dir.join("a/report.pdf");
    let second = dir.join("b/report.pdf");
    let out = dir.join("out");
    fs::create_dir(&out).unwrap();
    fs::create_dir(dir.join("a")).unwrap();
    fs::create_dir(dir.join("b")).unwrap();
    let a = image_pdf(false, true);
    let b = image_pdf(true, true);
    fs::write(&first, &a).unwrap();
    fs::write(&second, &b).unwrap();
    fs::write(out.join("report.pdf"), b"previous").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_kroshka"))
        .args([&first, &second])
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(result.status.success(), "{:?}", result.stderr);
    assert_eq!(fs::read(out.join("report.pdf")).unwrap(), b"previous");
    let cfg = CompressConfig::from_preset(Preset::Ebook);
    for (name, original) in [("report_2.pdf", a), ("report_3.pdf", b)] {
        assert_eq!(
            fs::read(out.join(name)).unwrap(),
            compress_bytes(&original, &cfg).unwrap().0
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
