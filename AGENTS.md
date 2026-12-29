# kroshka Development & Benchmarking Rules

## 1. Benchmarks: `kroshka` Only (No External Tools)
- **NEVER run Ghostscript (`gs`), `mutool`, `qpdf`, or `pdftoppm` during benchmark iterations.**
- Always benchmark **only the current version of `kroshka`** against `bench_baseline.json` using `scripts/bench.py`:
  - Full 10-PDF parallel run (~0.4 s wall time): `python3 scripts/bench.py`
  - Fast 4-PDF quick loop: `python3 scripts/bench.py --quick`
  - Single-PDF targeted run: `python3 scripts/bench.py --only text_heavy`
  - Uncontended single-core (`-j 1`) sequential timing: `python3 scripts/bench.py --seq`
  - Update baseline after a verified milestone: `python3 scripts/bench.py --seq --update-baseline`

## 2. Fast Incremental Build & Test Loop (`--profile fast`)
- **NEVER use `--release` (which enables thin LTO + `codegen-units = 1`, taking ~80 s per edit) during iterative development.**
- Always use **`--profile fast`** (`opt-level = 2`, `lto = false`, `codegen-units = 64`, `incremental = true`) for dev builds & benchmarks, and default **`dev` profile** (`debug = 0`, all deps `-O2`) for ultra-fast unit tests:
  - Build & benchmark in one shot (~2.3 s incremental): `python3 scripts/bench.py --quick` (or `python3 scripts/bench.py` for all 10 PDFs)
  - Targeted unit tests (~1.4 s incremental): `cargo test --lib <module> --quiet`
  - Full unit test suite (~1.8 s run): `cargo test --lib --quiet`
  - Combined build + filtered test + 4-PDF benchmark (~3.6 s total): `python3 scripts/bench.py --quick --test codecs::jpx`
- Keep the shared `target/` directory for `--profile fast` rather than creating cold `/tmp/cargo_*` target directories (fast incremental rebuilds hold the Cargo lock for only ~1–2 s).
- Reserve `--release` and `npm run pack:tgz` strictly for **final shipping/packaging** once all iterations are complete.

## 3. WASM32 & Purity Guarantees
- Zero new external C/FFI dependencies.
- Never use `std::time::Instant` in non-test library code (use `crate::clock::Instant`).
- Verify `cargo check --target wasm32-unknown-unknown --lib --no-default-features` (0 warnings) before shipping.
