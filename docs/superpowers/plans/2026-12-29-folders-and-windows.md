# Folder compression and Windows builds: implementation plan

**Spec:** `docs/superpowers/specs/2026-12-29-folders-and-windows-design.md`

**Architecture:** `src/folder.rs` owns scanning, naming and copying. The CLI and desktop app keep their own compression calls and use it for everything folder-related.

## Global constraints
No new dependencies. wasm32 check has 0 warnings. `--profile fast` until final packaging. Not a git repo, so no commit steps.

## Review focus
1. `a.bmp` next to `a.png`: the converted file must not take the real file's name.
2. `kroshka .` and a trailing slash still produce a sensibly named sibling.
3. Output inside the input folder is refused before anything is written.
4. Removing a queued row, or adding a file after queueing, still gives a complete copy.
5. A folder dropped after one of its own files is still compressed in full.

## Tasks
- [x] **1. `src/folder.rs`** (unit tests in file)
  - `scan(root: &Path) -> Result<Scan>`; `Scan { root, name, dirs, entries, skipped, errors }`; `Entry { source, relative, kind: Option<FileKind>, size }`
  - `Mirror::create(&Scan, parent: Option<&Path>)`, `Mirror::create_at(&Scan, &Path)`; `mirror.target(relative, ext) -> PathBuf`; `mirror.copy(&Entry) -> Result<PathBuf>`
  - Contents of `.app`, `.photoslibrary` and similar packages are copied, never recompressed.
- [x] **2. CLI** (`src/main.rs`, `tests/folder_cli.rs`): nested tree, failures, `-o` rules, exit code.
- [x] **3. Desktop** (`desktop/src/{app,compressor,formats}.rs`): folder intake, button, mirrored save, replace mode, limit on loose files only.
- [x] **4. Windows** (`desktop/build-windows.sh`): `dist-win/Kroshka.exe` and `dist-win/cli/kroshka.exe`.
- [x] **5. Verify:** all tests, wasm check, benchmark, README.
