#!/usr/bin/env bash
# Build the downloads for a GitHub release. Runs on an Apple silicon Mac with
# llvm-mingw in ~/.local/llvm-mingw and the Rust targets below installed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
MAC=aarch64-apple-darwin
WIN=x86_64-pc-windows-gnullvm
OUT="$ROOT/dist-release"
WORK="$ROOT/target/release-work"

export PATH="$HOME/.local/llvm-mingw/bin:$HOME/.local/bin:$PATH"
export CC_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang
export CXX_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang++
export AR_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-ar
export WINDRES=x86_64-w64-mingw32-windres
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
export MACOSX_DEPLOYMENT_TARGET=12.0
# Keep the builder's home folder out of panic messages.
export RUSTFLAGS="--remap-path-prefix=$HOME=/build"

rm -rf "$OUT" "$WORK"
mkdir -p "$OUT" "$WORK"

# Each build has its own output directory, so they can share the CPU.
JOBS=$(( ($(getconf _NPROCESSORS_ONLN) + 3) / 4 ))
pids=()
for target in "$MAC" "$WIN"; do
  cargo build --locked --release -j "$JOBS" --target "$target" --bin kroshka 2>"$WORK/cli-$target.log" &
  pids+=($!)
  cargo build --locked --release -j "$JOBS" --target "$target" --manifest-path desktop/Cargo.toml 2>"$WORK/app-$target.log" &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [[ $failed -ne 0 ]]; then tail -n 20 "$WORK"/*.log; exit 1; fi

# folder, target, manifest
prepare() {
  mkdir -p "$WORK/$1"
  cp LICENSE README.md "$WORK/$1/"
  python3 scripts/third-party.py "$WORK/$1/THIRD-PARTY-LICENSES.txt" "$2" "$3"
  cat > "$WORK/$1/SOURCE.txt" <<TXT
Kroshka's own code is under the MIT license (see LICENSE).

This compiled program includes imagequant, licensed under GPL-3.0-or-later, so
the program as a whole is distributed under GPL-3.0-or-later. The complete
source code, including build scripts, is at:
https://github.com/c631c/kroshka/tree/v$VERSION
TXT
}

MAC_APP="Kroshka-$VERSION-macos-arm64"
MAC_CLI="kroshka-cli-$VERSION-macos-arm64"
WIN_APP="Kroshka-$VERSION-windows-x64"
WIN_CLI="kroshka-cli-$VERSION-windows-x64"
prepare "$MAC_APP" "$MAC" desktop/Cargo.toml
prepare "$MAC_CLI" "$MAC" Cargo.toml
prepare "$WIN_APP" "$WIN" desktop/Cargo.toml
prepare "$WIN_CLI" "$WIN" Cargo.toml

cp "target/$MAC/release/kroshka" "$WORK/$MAC_CLI/"
cp "target/$WIN/release/kroshka.exe" "$WORK/$WIN_CLI/"
cp "desktop/target/$WIN/release/Kroshka.exe" "$WORK/$WIN_APP/"

APP="$WORK/$MAC_APP/Kroshka.app"
ICONS="$WORK/Kroshka.iconset"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$ICONS"
cp "desktop/target/$MAC/release/Kroshka" "$APP/Contents/MacOS/Kroshka"
for size in 16 32 128; do
  sips -s format png -z $size $size desktop/assets/app.ico --out "$ICONS/icon_${size}x$size.png" >/dev/null
  sips -s format png -z $((size * 2)) $((size * 2)) desktop/assets/app.ico --out "$ICONS/icon_${size}x$size@2x.png" >/dev/null
done
iconutil -c icns "$ICONS" -o "$APP/Contents/Resources/Kroshka.icns"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>io.github.c631c.kroshka</string>
  <key>CFBundleName</key><string>Kroshka</string>
  <key>CFBundleExecutable</key><string>Kroshka</string>
  <key>CFBundleIconFile</key><string>Kroshka</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
# Ad-hoc signature: required on Apple silicon, but not a developer identity.
codesign --force --sign - "$APP"

for name in "$MAC_APP" "$MAC_CLI" "$WIN_APP" "$WIN_CLI"; do
  ditto -c -k --norsrc --noextattr --keepParent "$WORK/$name" "$OUT/$name.zip"
done
(cd "$OUT" && shasum -a 256 ./*.zip | sed 's#\./##' > SHA256SUMS.txt)
ls -lh "$OUT"
