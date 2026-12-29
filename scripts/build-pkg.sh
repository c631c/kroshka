#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

RUSTFLAGS="-C target-feature=+simd128" \
  CARGO_HTTP_CAINFO="${SSL_CERT_FILE:-}" \
  cargo build --profile wasm-release --target wasm32-unknown-unknown --lib --no-default-features

rm -rf dist
mkdir -p dist
cp target/wasm32-unknown-unknown/wasm-release/kroshka.wasm dist/kroshka.wasm
cp js/index.js dist/index.js
cp js/index.d.ts dist/index.d.ts
cp js/worker.js dist/worker.js
cp js/cli.mjs dist/cli.mjs
chmod +x dist/cli.mjs

echo "Built kroshka package in $ROOT_DIR/dist:"
ls -lh dist/
