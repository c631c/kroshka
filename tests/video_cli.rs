#![cfg(feature = "cli")]

use std::fs;
use std::process::Command;

const CLI: &str = env!("CARGO_BIN_EXE_kroshka");

#[test]
fn both_shortcuts_require_input_and_offer_video_options() {
    for shortcut in ["video", "squeeze"] {
        let help = Command::new(CLI)
            .args([shortcut, "--help"])
            .output()
            .unwrap();
        assert!(help.status.success());
        assert!(String::from_utf8_lossy(&help.stdout).contains("--video-mode"));
        let empty = Command::new(CLI).arg(shortcut).output().unwrap();
        assert!(!empty.status.success());
        assert!(String::from_utf8_lossy(&empty.stderr).contains("Usage:"));
    }
}

// A lossless run only needs movie headers and trailing padding. No codec is required.
fn atom(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
    [&((data.len() + 8) as u32).to_be_bytes()[..], name, data].concat()
}

fn movie() -> Vec<u8> {
    let mut header = [0; 20];
    header[12..16].copy_from_slice(&1000_u32.to_be_bytes());
    let mut track = [0; 84];
    track[20..24].copy_from_slice(&3000_u32.to_be_bytes());
    track[76..80].copy_from_slice(&(640_u32 << 16).to_be_bytes());
    track[80..84].copy_from_slice(&(360_u32 << 16).to_be_bytes());
    let media = atom(b"mdia", &atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"));
    let video = atom(b"trak", &[atom(b"tkhd", &track), media].concat());
    let moov = atom(b"moov", &[atom(b"mvhd", &header), video].concat());
    [moov, atom(b"mdat", &[1; 64])].concat()
}

#[test]
fn video_only_commands_validate_the_batch_and_preserve_existing_files() {
    let dir = std::env::temp_dir().join(format!("kroshka-shortcuts-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let name = "Demo - trimmed.mov";
    let original = movie();
    let padded = [original.clone(), atom(b"free", &[0; 256])].concat();
    fs::write(dir.join(name), &padded).unwrap();
    fs::write(dir.join("report.pdf"), b"%PDF-1.5").unwrap();

    for shortcut in ["video", "squeeze"] {
        let mixed = Command::new(CLI)
            .current_dir(&dir)
            .args([shortcut, "--video-mode", "lossless", name, "report.pdf"])
            .output()
            .unwrap();
        assert!(!mixed.status.success());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    }

    let explicit = Command::new(CLI)
        .current_dir(&dir)
        .args([
            "video",
            name,
            "--video-mode",
            "lossless",
            "-v",
            "-o",
            "other.mov",
        ])
        .output()
        .unwrap();
    assert!(explicit.status.success(), "{explicit:?}");
    assert!(String::from_utf8_lossy(&explicit.stdout).contains("5x goal missed"));
    assert!(String::from_utf8_lossy(&explicit.stderr).contains("100%"));
    assert_eq!(fs::read(dir.join("other.mov")).unwrap(), original);

    let existing = dir.join("Demo - trimmed.compressed.mov");
    fs::write(&existing, b"previous").unwrap();
    let automatic = Command::new(CLI)
        .current_dir(&dir)
        .args(["squeeze", "--video-mode", "lossless", name])
        .output()
        .unwrap();
    assert!(automatic.status.success(), "{automatic:?}");
    assert_eq!(
        fs::read(dir.join("Demo - trimmed.compressed_2.mov")).unwrap(),
        original
    );
    assert_eq!(fs::read(existing).unwrap(), b"previous");
    assert_eq!(fs::read(dir.join(name)).unwrap(), padded);
    fs::remove_dir_all(dir).unwrap();
}
