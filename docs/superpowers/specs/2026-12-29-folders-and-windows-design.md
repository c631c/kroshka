# Folder compression and Windows builds

Status: approved 2026-12-29.

**Intent.** Point Kroshka at a whole folder and get back the same folder, only smaller.

**Goals**
- Folders at any depth, in the CLI (`kroshka MyFolder`) and the desktop app (drop, or "Выбрать папку"). Files and folders can be mixed.
- Output is a sibling `MyFolder_compressed` with the same subfolders and file names. An existing one is never merged into: `_2`, `_3` follow.
- The output is a complete copy: unsupported files, files that do not shrink and files that fail are copied unchanged.
- App replace mode compresses in place; videos are still saved separately.
- One failed file never stops a folder. Failures are listed at the end; the CLI then exits non-zero.
- The 30-file limit does not apply to files that come from folders.
- Symlinks and system files (`.DS_Store`, `Thumbs.db`, `desktop.ini`, `._*`) are skipped.
- Windows: rebuilt `Kroshka.exe`, plus a command-line `kroshka.exe`.

**Non-goals.** Folder support in the WASM package, an installer, code signing.

**Anti-goals.** Changing originals outside replace mode; silently leaving files out; walking into the output.

**Constraints.** No new C/FFI dependencies, wasm32 check stays warning-free, dev builds use `--profile fast`, no Windows machine here to run the results.

**Approaches**
1. Mirrored complete copy (picked): can be sent or archived as is; costs disk space.
2. Mirrored, compressed files only: smaller, but has missing files.
3. Copies beside each original: matches single files today, but clutters every subfolder.

**Builder's calls**
- Scanning lives in the library, shared by CLI and app.
- With `-o DIR`, the CLI writes the mirrored folder inside `DIR` if it exists or there are several inputs; otherwise `DIR` becomes the mirrored folder.
- A file whose format changes (BMP to PNG, MOV to MP4) takes the new extension, with a numeric suffix on collision.
- The two exe names differ only by case, so the CLI goes in `dist-win/cli/`.
