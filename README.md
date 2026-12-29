# Kroshka

**Big files, crumb-sized.** Kroshka (Крошка) is Russian for "crumb" or "little one".

Kroshka compresses PDFs, videos, images and Office documents locally. The native CLI and desktop app support mixed batches. The WebAssembly package handles PDFs.

## Download

Get the app or the command-line tool from [Releases](https://github.com/c631c/kroshka/releases/latest). The app's interface is in Russian.

| | App | Command line |
| --- | --- | --- |
| macOS 12 or later, Apple silicon | `Kroshka-…-macos-arm64.zip` | `kroshka-cli-…-macos-arm64.zip` |
| Windows 10 or 11, 64-bit | `Kroshka-…-windows-x64.zip` | `kroshka-cli-…-windows-x64.zip` |

The downloads are not signed with a developer certificate. On macOS, try to open the app once, then choose **Open Anyway** in System Settings → Privacy & Security. On Windows, choose **More info → Run anyway** if SmartScreen appears.

To build all four yourself on an Apple silicon Mac, run `bash scripts/build-release.sh`.

## Default size goal

Kroshka aims to save **80% of each file**. It measures the entire output against one fifth of the input, rounded down to whole bytes. The CLI reports `5x goal met` or `5x goal missed` per file. A miss can still produce a smaller, usable copy. Already compact files, small documents and lossless exports often miss.

```bash
kroshka video "$HOME/Documents/Demo - trimmed.mov"
kroshka report.pdf slides.pptx photo.jpg clip.mov -o compressed/
kroshka --preset lossless diagram.png
```

- **PDFs** start at the selected preset (Ebook by default). If images account for substantial space, Ebook, Screen and Scan can retry from the original down to 80 DPI for photos and 180 DPI for text masks. Printer, Prepress, Lossless and explicit CLI DPI or quality settings disable these retries. In Rust, set `allow_size_retries` to `false` to keep a fixed preset.
- **Images** include JPEG, PNG, WebP, BMP, TIFF, GIF and SVG. BMP exports as PNG. Large opaque images may be resized when full-resolution compression misses. Small images, transparency and 16-bit samples have extra safeguards. Animated PNG, WebP and GIF files and multipage TIFFs are left unchanged.
- **Documents** include DOCX, XLSX, PPTX, ODT, ODS and ODP. Kroshka repacks the archive and optimizes supported embedded images. It leaves embedded video streams intact and skips signed documents.
- **Videos** use a duration-based bitrate budget. The encoder reserves space for audio and container overhead, then allows one correction from the source if needed. A minimum video bitrate limits quality loss on difficult inputs.

The native CLI creates separate copies by default. Use `--preset lossless` to avoid reducing visual quality. For JavaScript, `targetMaxBytes` overrides the default goal. Check `result.targetMet` and `result.targetBytes` when a smaller PDF is returned.

## Folders

Pass a folder to compress everything in it, at any depth. The desktop app accepts folders by drag and drop or with the folder button.

```bash
kroshka MyFolder                    # creates MyFolder_compressed beside it
kroshka MyFolder -o smaller         # creates smaller/, or smaller/MyFolder_compressed if it exists
kroshka MyFolder report.pdf -o out/ # folders and files together
```

- The new folder is a complete copy with the same subfolders. Unsupported files and files that do not shrink are copied unchanged. BMP becomes PNG, and re-encoded videos become MP4.
- Originals are never changed, except in the desktop replace mode, which compresses in place.
- A failed file does not stop the batch. Its original is copied, the failure is listed at the end, and the CLI exits with an error.
- Symlinks, `.DS_Store`, `Thumbs.db` and similar system files are left out. Contents of `.app`, `.photoslibrary` and similar packages are copied, not recompressed.

## Key Capabilities

1. **Pure-Rust SIMD `/JPXDecode` (ISO 15444-1 JPEG 2000) & Adaptive Psychovisual JPEG**
   - Standalone zero-FFI, WASM32-native JPEG 2000 encoder supporting **Irreversible CDF 9/7 + ICT** (lossy) and **Reversible Le Gall 5/3 + RCT** (bit-exact lossless) with CSF + SSIM-sensitivity contrast-masked PCRD-opt and 85-byte JP2 container wrapping for zero viewer warnings across Apple PDFKit, Poppler, MuPDF, and PDFium.
   - Full ISO 32000-1 multi-filter chain decoder (`/ASCII85Decode`, `/ASCIIHexDecode`, `/RunLengthDecode`, `/LZWDecode`, `/FlateDecode` PNG/TIFF predictors, `/DCTDecode`).
2. **3-Layer Mixed Raster Content (MRC) & Anti-Substitution JBIG2 Engine**
   - Automatically detects full-page raster scans (preserving invisible `3 Tr` OCR text layers intact) and splits them into a high-resolution 1-bit text mask + harmonic-inpainted JPX/JPEG background and optional foreground layer.
   - Lossless vertical projection valley-splitting for touching glyph pairs, exact 4-connected Hausdorff-1 + L-triad erosion anti-substitution medoids, exact Chu–Liu/Edmonds Minimum Spanning Arborescence refinement dictionary (`SDREFAGG=1`), and mutual-information adaptive template placement.
3. **Hybrid Vector-Rectangle + Shared Lossless JBIG2 Chart Decomposition & Prequential-KT PNG**
   - Converts crisp flat-color charts and UI screenshots (`1–16` exact colors) into exact integer-coordinate PDF vector rectangles (`re f`) plus shared lossless JBIG2 residual `/ImageMask` planes inside Form XObjects, and races prequential Krichevsky–Trofimov PNG prediction for richer graphics.
4. **Cross-Page Grammar-Lifted Font Coding (`GLC-SLG`) & Content-Stream Algebra**
   - Folds frequent kerned glyph pairs (`0.000 pt` geometric shift) and cross-page Re-Pair morphemes into unused 1-byte composite glyph slots in shared TrueType fonts while preserving exact `Tw` word-spacing and `/ToUnicode` text extraction.
   - Strips TrueType bytecode hinting and redundant quadratic-spline midpoints, compiles monochrome Type-3 CharProc fonts into compact em-normalized TrueType fonts (`cu2qu`), lifts redundant `/ActualText` ligature spans into `/ToUnicode`, and commutes non-occluding strokes/underlays to fuse `BT...ET` text runs at multi-GB/s SWAR speed.
5. **Structural Optimization & PDF 1.5 Object Streams**
   - Strips `/PieceInfo`, `/Thumb`, `/SpiderInfo`, `/ProcSet`, orphan `/StructParents`, and unreachable objects; hoists collision-free superset `/Resources` and `/MediaBox` onto `/Pages`; inlines single-ref stateless `/Link` annotations; deduplicates streams with BLAKE3; packs objects into compressed `/Type /ObjStm` + adaptive `/Type /XRef` streams.
   - The native compressor returns the original bytes when the complete rewrite would tie or exceed the input size. JavaScript returns `null` in this case. The native API rejects encrypted and digitally signed PDFs, and JavaScript skips them.
   - The compressor compares the cost of short DEFLATE matches against the literal bytes on each page. It keeps the smaller encoding and accounts for filter overhead on short streams.
   - Batch and directory output preserve existing files by adding suffixes such as `_2` and `_3`. A single explicit output file can still be overwritten.

## Video compression

Drop MP4, MOV or M4V files into the desktop app, or run `kroshka video` for a compact MP4. The alias `kroshka squeeze` does the same thing. Both commands take video files only. Use the regular CLI for mixed batches of PDFs and videos.

```bash
kroshka video "Demo - trimmed.mov"
kroshka squeeze recording.mp4 -o share.mp4
kroshka clip.mov -o smaller.mp4
kroshka report.pdf clip.mov recording.m4v -o compressed/
```

| Video mode | Result |
| --- | --- |
| Balanced (regular CLI and desktop default) | MP4 using a 1080p, 720p or 540p preset based on the available bitrate |
| Compact (video command default) | On macOS, eligible screen recordings use hardware HEVC with a variable frame rate. Other videos use a 720p or 540p preset |
| Lossless | Removes only trailing unused `free` boxes. Preserves the original container and media samples |

Balanced and Compact re-encode video and can change quality, resolution, audio encoding and metadata. Dimensions depend on the aspect ratio and system encoder. For example, the macOS 720p preset can produce 1280 × 828 for a screen recording. Without an explicit `--video-mode`, `--preset screen` selects Compact and `--preset lossless` selects Lossless. Use `-v` for progress.

Video exports always keep the original, including in the desktop replace mode. A smaller result is saved separately after checking video and audio duration, track counts and display aspect ratio. If there is no saving, no copy is created. Automatic names get a suffix on collision. Explicit video destinations must be unused.

### Text and whiteboards on macOS

`kroshka video` and `kroshka squeeze` automatically check three thumbnails for flat areas, narrow strokes and scene changes. Screen recordings can keep up to 1728 pixels on the long edge. The encoder estimates a bitrate from the amount of detail and motion. It compares brightness and color with the last frame it kept, so slow changes accumulate. It checks motion about 30 times per second on 60 fps sources and holds nearly identical frames for up to about half a second. It keeps the original timestamps of retained frames and copies AAC audio.

This mode trades motion smoothness for sharper text. Rapid flashes and very small changes may be missed. If the encoder detects sustained large changes, it restarts from the original with the standard preset. Unsupported hardware, HDR, rotated tracks and unsupported audio also use the standard preset. The CLI identifies screen exports with `screen recording, HEVC, variable frame rate`. For players without HEVC support, use `kroshka video --video-mode balanced recording.mov`.

The native clients stream local files through the system encoder. macOS uses AVFoundation through a bundled helper built with `swiftc` from Apple's Command Line Tools. The compiled CLI needs no developer tools at runtime. Windows uses Windows PowerShell and the built-in MediaTranscoder with hardware acceleration enabled. Other native platforms need the `ffmpeg` executable with libx264 and AAC on PATH for transcoding. Available input codecs depend on the system. Fragmented movies and multiple video tracks are unsupported.

## Standalone Reusable Packaging

`kroshka` ships these targets from one Rust codebase. `bash desktop/build-windows.sh` cross-compiles the 64-bit Windows app to `dist-win/Kroshka.exe` and the Windows CLI to `dist-win/cli/kroshka.exe`. It needs llvm-mingw in `~/.local/llvm-mingw`.


1. **Native CLI Application (`kroshka`)**
   ```bash
   # Build and install to ~/.local/bin/kroshka.
   npm run install:cli

   # Compress PDFs directly from any directory
   kroshka input.pdf -o output.pdf
   kroshka --preset screen slides.pdf -o slides_small.pdf
   kroshka --preset scan scanned_contract.pdf -o contract_mrc.pdf
   kroshka --preset lossless report.pdf -o report_lossless.pdf
   kroshka *.pdf -o compressed/
   ```
2. **Rust Library Crate (`kroshka`)**
   ```toml
   [dependencies]
   kroshka = { path = "../kroshka", default-features = false }
   ```
3. **JavaScript / TypeScript + WebAssembly Package (`kroshka`)**
   Runs off the main thread in an ES Module Web Worker in browsers (with live progress and instant `AbortSignal` termination) and directly via WebAssembly in Node.js 20+.
   ```bash
   # Build dist/ (kroshka.wasm + ESM SDK + Web Worker + Node CLI) and pack tarball
   npm run pack:tgz
   npm test
   ```
   ```ts
   import { compressPdf, verifyPdfStructure } from 'kroshka';

   const result = await compressPdf(pdfBytes, {
     preset: 'auto',
     targetMaxBytes: 10 * 1024 * 1024,
     onProgress: fraction => console.log(`${Math.round(fraction * 100)}%`),
     signal: abortController.signal,
   });
   ```
   ```bash
   # Portable Node.js WASM CLI (no native binary required)
   npx kroshka-wasm input.pdf output.pdf --preset ebook
   ```

## Tests & Benchmarks

```bash
# Run Rust unit & integration tests
cargo test --lib --tests
cargo test --manifest-path desktop/Cargo.toml
cargo check --target wasm32-unknown-unknown --lib --no-default-features

# Screen classification and frame selection tests on macOS
swiftc -module-cache-path target/swift-cache src/video/Screen.swift tests/ScreenTests.swift -o target/screen-tests
target/screen-tests

# Run JS/WASM package tests
npm test

# Compare the current fast build against bench_baseline.json
python3 scripts/bench.py --seq
```

## License

The source code in this repository is released under the [MIT License](LICENSE).

It depends on [`imagequant`](https://crates.io/crates/imagequant), which is licensed under GPL-3.0-or-later or a separate commercial license. Compiled programs and the WebAssembly package include that library, so distributing them means following the GPL or obtaining a commercial license from its author.
