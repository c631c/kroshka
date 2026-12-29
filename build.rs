use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/video/export.swift");
    println!("cargo:rerun-if-changed=src/video/Screen.swift");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    // Compile the system encoder as a standalone helper, without linking
    // Swift or AVFoundation into the PDF engine or requiring Xcode at runtime.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => panic!("unsupported macOS architecture: {other}"),
    };
    let status = Command::new("swiftc")
        .args(["-O", "-target", &format!("{arch}-apple-macosx12.0")])
        .arg("-module-cache-path")
        .arg(out.join("swift-cache"))
        .args(["src/video/export.swift", "src/video/Screen.swift", "-o"])
        .arg(out.join("video-export"))
        .status()
        .expect("macOS builds need the Apple command line tools");
    assert!(status.success(), "compiling macOS video helper");
}
