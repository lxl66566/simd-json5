#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run the tourbillon benchmarks in two git refs and export the dated record.

The bench suites (`benches/parse.rs`, `benches/serialize.rs`) are the single
measurement definition; this script only orchestrates them in one detached
worktree: measure `base_ref` solo, check out `head_ref`, then measure it with
`--compare <base fingerprint>` per bench target. Tourbillon replays the cached
base executable interleaved with the head workers, so machine drift hits both
sides equally and the comparison verdict comes from paired samples; the solo
medians of both run documents are kept alongside it. The record goes to
`benches/results/{date}_{slug}_ab.json`.

Each bench target is a separate executable with its own fingerprint, so the
script builds and compares parse and serialize independently rather than
passing two `--bench` targets to one run.

Both refs must use tourbillon 0.3 or newer: older run documents lack
`estimate.min_ns` and the replay comparison target. Each side runs
`--no-resume`, because the dated record should describe fresh measurements.
Defaults target a quick configuration (2% precision, 3 s cap
per bench, one confirmation draw); pass tighter values for a firmer record.
Tourbillon exits 1 when a comparison reports a regression; the record is
written either way.

The record stores the median and the minimum per-iteration time per bench,
both as reported in tourbillon's run documents, plus the paired comparison
(pct, diff CI, verdict, mode, confidence, pair count).

Metadata is limited to what is collectable automatically (date, cpu, rustc,
os, commits, corpus sizes); the human-written fields of older records (kind,
purpose, method, note) are omitted.

Usage: uv run benches/ab.py <base_ref> [head_ref] [--slug S]
       [--precision PCT] [--max-time DUR] [--confirm-draws N]

`head_ref` defaults to HEAD; both sides are measured from committed state,
so commit before running.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benches" / "results"
DATA = REPO / "benches" / "data"
AB_TARGETS = REPO / "target" / "ab"

CORPORA = ["twitter.json", "citm_catalog.json", "canada.json", "json5.json5"]
TARGETS = ["parse", "serialize"]
OP_ORDER = ["parse", "parse/slice", "parse/typed", "serialize", "serialize/typed"]
OURS = "simd-json5"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def environment() -> dict:
    cpu = platform.processor() or "unknown"
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    rustc = subprocess.run(
        ["rustc", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        # local date: records are named by the user-facing day, unlike report.py's UTC
        "date": dt.datetime.now().astimezone().strftime("%Y-%m-%d"),
        "cpu": cpu,
        "rustc": rustc,
        "os": f"{platform.system()} {platform.release()}",
    }


def bench_command(
    target: str, out: Path, args: argparse.Namespace, *, compare_fp: str | None
) -> list[str]:
    cmd = [
        "cargo", "bench", "--bench", target, "--",
        OURS,
        "--json", str(out),
        "--no-resume",
        "--precision", f"{args.precision:g}%",
        "--max-time", args.max_time,
    ]
    if compare_fp is not None:
        cmd.extend([
            "--compare", compare_fp,
            "--confirm-draws", str(args.confirm_draws),
        ])
    return cmd


def run_bench(
    cmd: list[str], cwd: Path, env: dict, *, allow_regression: bool = False
) -> None:
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    allowed = (0, 1) if allow_regression else (0,)
    if proc.returncode not in allowed:
        sys.exit(f"command failed with exit {proc.returncode}: {' '.join(cmd)}")


def fingerprint(path: Path) -> str:
    doc = json.loads(path.read_text())
    fp = doc.get("fingerprint")
    if not isinstance(fp, str):
        sys.exit(f"{path}: run document carries no executable fingerprint")
    return fp


def measure_refs(
    base_commit: str, head_commit: str, tmp: Path, args: argparse.Namespace
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Measure each target of base solo, then head against that fingerprint."""
    wt = tmp / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), base_commit],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    target_dir = AB_TARGETS / "replay"
    # Wipe once: both refs share the worktree path (the history key) and the
    # target dir, so the head build reuses base artifacts where unchanged.
    shutil.rmtree(target_dir, ignore_errors=True)
    env = os.environ | {"CARGO_TARGET_DIR": str(target_dir)}

    print(f"benching base ({base_commit})...", flush=True)
    base_out = {target: tmp / f"base-{target}.json" for target in TARGETS}
    for target, out in base_out.items():
        run_bench(bench_command(target, out, args, compare_fp=None), wt, env)
    base_fp = {target: fingerprint(out) for target, out in base_out.items()}

    print(f"benching head ({head_commit}) with replay comparison...", flush=True)
    subprocess.run(
        ["git", "checkout", "--detach", head_commit],
        cwd=wt,
        capture_output=True,
        text=True,
        check=True,
    )
    head_out = {target: tmp / f"head-{target}.json" for target in TARGETS}
    for target, out in head_out.items():
        run_bench(
            bench_command(target, out, args, compare_fp=base_fp[target]),
            wt,
            env,
            allow_regression=True,
        )
        baseline = json.loads(out.read_text()).get("compare_baseline")
        if baseline != base_fp[target]:
            sys.exit(f"{out}: baseline {baseline!r} does not match base fingerprint {base_fp[target]}")
    return base_out, head_out


def bench_parts(result: dict) -> tuple[str, str] | None:
    """`(op, corpus)` of this crate's result ids, where op may contain slashes."""
    parts = result["id"].split("/")
    if len(parts) < 3 or parts[-1] != OURS:
        return None
    return "/".join(parts[:-2]), parts[-2]


def collect_side(paths: dict[str, Path]) -> dict[tuple[str, str], dict]:
    """Median/min/sample count per (op, corpus) from the per-target run documents."""
    acc: dict[tuple[str, str], dict] = {}
    for path in paths.values():
        doc = json.loads(path.read_text())
        for result in doc["results"]:
            key = bench_parts(result)
            if key is None:
                continue
            estimate = result["estimate"]
            if "min_ns" not in estimate:
                sys.exit(
                    f"{path}: run document predates tourbillon 0.3 (no estimate.min_ns); "
                    "measure both refs with tourbillon >= 0.3"
                )
            acc[key] = {
                "median_ns": estimate["median_ns"],
                "min_ns": estimate["min_ns"],
                "samples": result["samples"]["count"],
                "note": result["note"],
            }
    return acc


def collect_comparisons(paths: dict[str, Path]) -> dict[tuple[str, str], dict]:
    """Paired comparison record per (op, corpus) from the head run documents."""
    acc: dict[tuple[str, str], dict] = {}
    for path in paths.values():
        doc = json.loads(path.read_text())
        for result in doc["results"]:
            key = bench_parts(result)
            if key is None or "comparison" not in result:
                continue
            comparison = result["comparison"]
            acc[key] = {
                "diff_mean_ns": comparison["diff_mean_ns"],
                "pct": comparison["pct"],
                "diff_ci_ns": comparison["ci"],
                "verdict": comparison["verdict"],
                "mode": comparison["mode"],
                "confidence": comparison["confidence"],
                "pairs": comparison["pairs"],
            }
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("base", help="git ref to measure as the baseline")
    parser.add_argument(
        "head", nargs="?", default="HEAD", help="git ref to measure as the head (default HEAD)"
    )
    parser.add_argument("--slug", help="record filename slug: {date}_{slug}_ab.json")
    parser.add_argument("--precision", type=float, default=2.0, help="target CI half-width in percent")
    parser.add_argument("--max-time", default="3s", help="per-bench wall-time cap (e.g. 3s, 500ms)")
    parser.add_argument("--confirm-draws", type=int, default=1, help="confirmation draws per change verdict")
    args = parser.parse_args()

    # Resolve in the caller's repository: `HEAD` inside the detached worktree
    # would name the base checkout, not the requested head ref.
    base_commit = git("rev-parse", args.base)
    head_commit = git("rev-parse", args.head)

    if git("status", "--porcelain"):
        print(
            "note: working tree is dirty; both sides are measured from committed state",
            file=sys.stderr,
        )

    tmp = Path(tempfile.mkdtemp(prefix="simd-json5-ab-"))
    try:
        base_paths, head_paths = measure_refs(base_commit, head_commit, tmp, args)
        sides = {"base": collect_side(base_paths), "head": collect_side(head_paths)}
        comparisons = collect_comparisons(head_paths)
    finally:
        shutil.rmtree(tmp)
        subprocess.run(
            ["git", "worktree", "prune"], cwd=REPO, capture_output=True, check=False
        )

    if not sides["base"]:
        sys.exit(f"no {OURS} results in the base run document")
    if set(sides["base"]) != set(sides["head"]):
        sys.exit("base and head produced different (op, corpus) sets; bench suites likely differ")
    missing = sorted(set(sides["head"]) - set(comparisons))
    if missing:
        sys.exit(f"head run has no paired comparison for {missing}; is the base executable cached?")
    unknown = {op for op, _ in sides["base"] if op not in OP_ORDER}
    if unknown:
        sys.exit(f"tourbillon reports ops outside {OP_ORDER}: {sorted(unknown)}")
    keys = sorted(
        sides["base"], key=lambda k: (OP_ORDER.index(k[0]), CORPORA.index(k[1]))
    )

    sizes = {p.name: p.stat().st_size for p in DATA.iterdir() if p.suffix in (".json", ".json5")}
    results = []
    for key in keys:
        base, head = sides["base"][key], sides["head"][key]
        base_med, head_med = round(base["median_ns"]), round(head["median_ns"])
        op, corpus = key
        results.append(
            {
                "op": op,
                "corpus": corpus,
                "base_median_ns": base_med,
                "head_median_ns": head_med,
                "median_delta_pct": round((head_med - base_med) / base_med * 100, 2),
                "base_min_ns": round(base["min_ns"]),
                "head_min_ns": round(head["min_ns"]),
                "base_median_mb_s": round(sizes[corpus] * 1e3 / base_med, 1),
                "head_median_mb_s": round(sizes[corpus] * 1e3 / head_med, 1),
                "samples": head["samples"],
                "comparison": comparisons[key],
            }
        )

    record = environment() | {
        "base_commit": base_commit,
        "head_commit": head_commit,
        "corpus_bytes": sizes,
        "results": results,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    slug = f"_{args.slug}" if args.slug else ""
    out = RESULTS / f"{record['date']}{slug}_ab.json"
    if out.exists():
        sys.exit(f"{out} already exists; pass --slug to pick another name")
    out.write_text(json.dumps(record, indent=2) + "\n")

    for r in results:
        comparison = r["comparison"]
        print(
            f"{r['op']:16} {r['corpus']:18} "
            f"{r['base_median_ns']:>10} -> {r['head_median_ns']:>10} ns  "
            f"{r['median_delta_pct']:+.2f}%  |  "
            f"A/B {comparison['pct']:+.2f}% {comparison['verdict']} "
            f"({comparison['mode']}, {comparison['pairs']} pairs)"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
