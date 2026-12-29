#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$ROOT_DIR/dist-win"

export PATH="$HOME/.local/llvm-mingw/bin:$HOME/.local/bin:$PATH"
if [[ -n "${SSL_CERT_FILE:-}" ]]; then
  export CARGO_HTTP_CAINFO="$SSL_CERT_FILE"
fi

export CC_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang
export CXX_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang++
export AR_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-ar
export WINDRES=x86_64-w64-mingw32-windres
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang

TARGET=x86_64-pc-windows-gnullvm
CORES="$(getconf _NPROCESSORS_ONLN)"
JOBS=$(( CORES > 1 ? CORES / 2 : 1 ))

# The app and CLI use separate target directories, so build them together.
(cd "$SCRIPT_DIR" && cargo build --release -j "$JOBS" --target "$TARGET") &
APP=$!
(cd "$ROOT_DIR" && cargo build --release -j "$JOBS" --target "$TARGET" --bin kroshka) &
CLI=$!
STATUS=0
wait "$APP" || STATUS=1
wait "$CLI" || STATUS=1
[[ $STATUS -eq 0 ]] || exit 1

# The names differ only by case, so the CLI needs its own folder.
mkdir -p "$OUT_DIR/cli"
cp "$SCRIPT_DIR/target/$TARGET/release/Kroshka.exe" "$OUT_DIR/Kroshka.exe"
cp "$ROOT_DIR/target/$TARGET/release/kroshka.exe" "$OUT_DIR/cli/kroshka.exe"
ls -lh "$OUT_DIR/Kroshka.exe" "$OUT_DIR/cli/kroshka.exe"
