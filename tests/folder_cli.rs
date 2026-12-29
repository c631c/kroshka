#![cfg(feature = "cli")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Temp(PathBuf);
impl Temp {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("kroshka-cli-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn file(&self, path: &str, data: &[u8]) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }
    fn run(&self, dir: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_kroshka"))
            .current_dir(self.0.join(dir))
            .args(args)
            .output()
            .unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn svg() -> Vec<u8> {
    format!(
        "<!-- {} -->\n<svg xmlns=\"http://www.w3.org/2000/svg\"><rect width=\"9\" height=\"9\"/></svg>",
        "x".repeat(600)
    )
    .into_bytes()
}

fn bmp() -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(64, 64, image::Rgb([9, 90, 200]))
        .write_to(&mut out, image::ImageFormat::Bmp)
        .unwrap();
    out.into_inner()
}

fn files(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for item in fs::read_dir(dir).unwrap() {
            let path = item.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let relative = path.strip_prefix(root).unwrap();
                found.push(relative.to_str().unwrap().replace('\\', "/"));
            }
        }
    }
    found.sort();
    found
}

#[test]
fn nested_folder_becomes_a_complete_smaller_copy() {
    let t = Temp::new("nested");
    t.file("Проект/a/b/c/logo.svg", &svg());
    t.file("Проект/a/pic.bmp", &bmp());
    t.file("Проект/a/pic.png", b"not really a png");
    t.file("Проект/notes.txt", b"keep me");
    t.file("Проект/bad.pdf", b"not a pdf");
    t.file("Проект/zz.svg", &svg());
    fs::create_dir(t.0.join("Проект/empty")).unwrap();
    let before = files(&t.0.join("Проект"));

    let run = t.run("", &["Проект/"]);
    let out = t.0.join("Проект_compressed");
    // The broken files are reported, and everything after them is still done.
    let errors = String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success());
    assert!(errors.contains("bad.pdf") && errors.contains("pic.png"), "{errors}");
    assert_eq!(
        files(&out),
        ["a/b/c/logo.svg", "a/pic.png", "a/pic_2.png", "bad.pdf", "notes.txt", "zz.svg"]
    );
    assert!(out.join("empty").is_dir());
    assert_eq!(fs::read(out.join("bad.pdf")).unwrap(), b"not a pdf");
    assert_eq!(fs::read(out.join("a/pic.png")).unwrap(), b"not really a png");
    for name in ["a/b/c/logo.svg", "zz.svg"] {
        assert!(fs::read(out.join(name)).unwrap().len() < svg().len());
    }
    // Originals are untouched.
    assert_eq!(files(&t.0.join("Проект")), before);
    assert_eq!(fs::read(t.0.join("Проект/zz.svg")).unwrap(), svg());
}

#[test]
fn output_option_and_current_directory() {
    let t = Temp::new("output");
    t.file("in/a/x.svg", &svg());
    t.file("one.svg", &svg());

    // An unused path becomes the folder itself, an existing one receives it.
    assert!(t.run("", &["in", "-o", "small"]).status.success());
    assert_eq!(files(&t.0.join("small")), ["a/x.svg"]);
    assert!(t.run("", &["in", "-o", "small"]).status.success());
    assert!(t.0.join("small/in_compressed/a/x.svg").exists());

    // Files and folders together.
    let mixed = t.run("", &["in", "one.svg", "-o", "mixed"]);
    assert!(mixed.status.success(), "{mixed:?}");
    assert_eq!(files(&t.0.join("mixed")), ["in_compressed/a/x.svg", "one.svg"]);

    assert!(t.run("in", &["."]).status.success());
    assert_eq!(files(&t.0.join("in_compressed")), ["a/x.svg"]);

    let inside = t.run("", &["in", "-o", "in/out"]);
    assert!(!inside.status.success());
    assert_eq!(files(&t.0.join("in")), ["a/x.svg"]);
}
