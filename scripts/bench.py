#!/usr/bin/env python3
"""Ultra-fast, kroshka-only benchmark & regression runner.

Benchmarks ONLY the current kroshka binary against bench_baseline.json
(no Ghostscript, MuPDF, Poppler, or qpdf invocations).

Examples:
  python3 scripts/bench.py                     # fast incremental build + all 10 PDFs in parallel (~0.4s run)
  python3 scripts/bench.py --quick             # 4 key PDFs (photo, text, 2 scans)
  python3 scripts/bench.py --only text_heavy   # single PDF
  python3 scripts/bench.py --seq               # exact uncontended single-core (-j 1) timings
  python3 scripts/bench.py --test codecs::jpx  # also run fast filtered unit tests
  python3 scripts/bench.py --update-baseline   # refresh bench_baseline.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "bench_baseline.json"

# PDFs in bench_out/ and bench_local/ are not in the repository. Missing ones are skipped.
CORPUS: list[tuple[str, Path, bool]] = [
    ("01_photo_slide_deck.pdf", ROOT / "bench_out/01_photo_slide_deck.pdf", True),
    ("02_color_scanned_doc.pdf", ROOT / "bench_out/02_color_scanned_doc.pdf", False),
    ("03_bw_scanned_book.pdf", ROOT / "bench_out/03_bw_scanned_book.pdf", False),
    ("04_screenshots_charts.pdf", ROOT / "bench_out/04_screenshots_charts.pdf", False),
    ("05_office_vector_bloated.pdf", ROOT / "bench_out/05_office_vector_bloated.pdf", False),
    ("06_mixed_report.pdf", ROOT / "bench_out/06_mixed_report.pdf", False),
    ("07_text_heavy.pdf", ROOT / "bench_local/07_text_heavy.pdf", True),
    ("08_image_mockups.pdf", ROOT / "bench_local/08_image_mockups.pdf", False),
    ("09_scan_a.pdf", ROOT / "bench_local/09_scan_a.pdf", True),
    ("10_scan_b.pdf", ROOT / "bench_local/10_scan_b.pdf", True),
]

TIME_RE = re.compile(r"in\s+([0-9.]+)\s*ms")


def run_build(profile: str) -> float:
    cmd = ["cargo", "build", "--bin", "kroshka", "--features", "cli,ultra"]
    if profile == "release":
        cmd.insert(2, "--release")
    else:
        cmd[2:2] = ["--profile", profile]
    env = os.environ.copy()
    if env.get("SSL_CERT_FILE"):
        env["CARGO_HTTP_CAINFO"] = env["SSL_CERT_FILE"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        sys.exit(res.returncode)
    return dt_ms


def run_tests(profile: str, test_filter: str | None) -> float:
    cmd = ["cargo", "test", "--lib"]
    if profile == "release":
        cmd.insert(2, "--release")
    # In fast dev iterations, run unit tests on the debug=0 / deps=-O2 dev profile (~1s incremental)
    if test_filter and test_filter != "ALL":
        cmd.append(test_filter)
    cmd.append("--quiet")
    env = os.environ.copy()
    if env.get("SSL_CERT_FILE"):
        env["CARGO_HTTP_CAINFO"] = env["SSL_CERT_FILE"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        sys.exit(res.returncode)
    return dt_ms


def run_one(bin_path: Path, name: str, src: Path, out_dir: Path, preset: str, threads: int, verbose: bool) -> dict:
    out_path = out_dir / name
    cmd = [str(bin_path), "-j", str(threads), "-p", preset, str(src), "-o", str(out_path)]
    if verbose:
        cmd.insert(1, "-v")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"kroshka failed on {name}: {res.stderr.strip() or res.stdout.strip()}")
    in_bytes = src.stat().st_size
    out_bytes = out_path.stat().st_size if out_path.exists() else in_bytes
    m = TIME_RE.search(res.stdout)
    inner_ms = float(m.group(1)) if m else wall_ms
    timings_line = ""
    if verbose:
        for line in res.stdout.splitlines():
            if "timings (ms):" in line:
                timings_line = line.strip()
                break
    return {
        "name": name,
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
        "ms": round(inner_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "timings": timings_line,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast kroshka-only benchmark runner")
    ap.add_argument("--profile", default="fast", choices=["fast", "release"], help="Cargo profile (default: fast)")
    ap.add_argument("--release", action="store_true", help="Shortcut for --profile release")
    ap.add_argument("--no-build", action="store_true", help="Skip cargo build")
    ap.add_argument("--preset", "-p", default="ebook", help="kroshka preset (default: ebook)")
    ap.add_argument("--threads", "-j", type=int, default=1, help="kroshka -j threads per PDF (default: 1)")
    ap.add_argument("--quick", action="store_true", help="Run only 4 core representative PDFs")
    ap.add_argument("--only", default="", help="Substring filter on PDF filename")
    ap.add_argument("--seq", action="store_true", help="Run PDFs sequentially for exact uncontended single-core ms")
    ap.add_argument("--verbose", "-v", action="store_true", help="Print kroshka per-stage timings")
    ap.add_argument("--test", nargs="?", const="ALL", default=None, help="Run fast unit tests (optional filter)")
    ap.add_argument("--update-baseline", action="store_true", help="Write current results to bench_baseline.json")
    args = ap.parse_args()

    profile = "release" if args.release else args.profile
    bin_path = ROOT / "target" / profile / "kroshka"

    build_ms = 0.0
    if not args.no_build:
        build_ms = run_build(profile)

    test_ms = 0.0
    if args.test is not None:
        test_ms = run_tests(profile, args.test)

    if not bin_path.exists():
        sys.exit(f"Binary not found: {bin_path}")

    selected = []
    for name, path, is_quick in CORPUS:
        if not path.exists():
            continue
        if args.quick and not is_quick:
            continue
        if args.only and args.only.lower() not in name.lower():
            continue
        selected.append((name, path))

    if not selected:
        sys.exit("No matching benchmark PDFs found.")

    baseline: dict = {}
    if BASELINE_PATH.exists():
        try:
            baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        except Exception:
            baseline = {}
    base_preset = baseline.get(args.preset, {})

    t_bench0 = time.perf_counter()
    results_map: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="kroshka_bench_") as tmp:
        out_dir = Path(tmp)
        if args.seq or len(selected) == 1:
            for name, path in selected:
                results_map[name] = run_one(bin_path, name, path, out_dir, args.preset, args.threads, args.verbose)
        else:
            max_workers = min(len(selected), os.cpu_count() or 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(run_one, bin_path, name, path, out_dir, args.preset, args.threads, args.verbose): name
                    for name, path in selected
                }
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    results_map[r["name"]] = r
    bench_wall_ms = (time.perf_counter() - t_bench0) * 1000.0

    results = [results_map[name] for name, _ in selected]

    print(
        f"\n=== kroshka-only bench | profile={profile} preset={args.preset} j={args.threads} "
        f"mode={'seq' if args.seq else 'par'} ==="
    )
    print(f"{'PDF':32s} | {'Output':>10s} | {'Delta B':>10s} | {'Delta %':>8s} | {'ms':>7s} | {'Base ms':>7s}")
    print("-" * 89)

    tot_in = 0
    tot_out = 0
    tot_base_out = 0
    tot_ms = 0.0
    tot_base_ms = 0.0
    all_have_base = True

    for r in results:
        tot_in += r["in_bytes"]
        tot_out += r["out_bytes"]
        tot_ms += r["ms"]
        b = base_preset.get(r["name"])
        if b:
            db = r["out_bytes"] - b["out_bytes"]
            dp = (db / b["out_bytes"] * 100.0) if b["out_bytes"] else 0.0
            tot_base_out += b["out_bytes"]
            tot_base_ms += b["ms"]
            db_s = f"{db:+,d}"
            dp_s = f"{dp:+.2f}%"
            bms_s = f"{b['ms']:.1f}"
        else:
            all_have_base = False
            db_s = "—"
            dp_s = "—"
            bms_s = "—"
        print(f"{r['name']:32s} | {r['out_bytes']:10,d} | {db_s:>10s} | {dp_s:>8s} | {r['ms']:7.1f} | {bms_s:>7s}")
        if args.verbose and r["timings"]:
            print(f"   {r['timings']}")

    print("-" * 89)
    if all_have_base and tot_base_out > 0:
        tdb = tot_out - tot_base_out
        tdp = tdb / tot_base_out * 100.0
        print(
            f"{'TOTAL':32s} | {tot_out:10,d} | {tdb:+10,d} | {tdp:+7.2f}% | {tot_ms:7.1f} | {tot_base_ms:7.1f}"
        )
    else:
        print(f"{'TOTAL':32s} | {tot_out:10,d} | {'—':>10s} | {'—':>8s} | {tot_ms:7.1f} | {'—':>7s}")

    ratio = tot_in / max(1, tot_out)
    hits = sum(0 < r["out_bytes"] <= r["in_bytes"] // 5 for r in results)
    parts = [f"ratio={ratio:.2f}x", f"5x goal={hits}/{len(results)}", f"bench_wall={bench_wall_ms:.0f}ms"]
    if not args.no_build:
        parts.insert(0, f"build={build_ms:.0f}ms")
    if args.test is not None:
        parts.insert(1, f"test={test_ms:.0f}ms")
    print("SUMMARY: " + " | ".join(parts))

    if args.update_baseline:
        if args.preset not in baseline:
            baseline[args.preset] = {}
        for r in results:
            baseline[args.preset][r["name"]] = {
                "in_bytes": r["in_bytes"],
                "out_bytes": r["out_bytes"],
                "ms": r["ms"],
            }
        BASELINE_PATH.write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated {BASELINE_PATH} ({args.preset}, {len(results)} PDFs)")


if __name__ == "__main__":
    main()
