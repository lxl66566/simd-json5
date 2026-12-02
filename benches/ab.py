#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run the tourbillon benchmarks in two git refs and export the dated record.

The bench suites (`benches/parse.rs`, `benches/serialize.rs`) are the single
measurement definition; this script only orchestrates them: create a detached
worktree per ref under a temp dir, run `cargo bench` there with a per-side
`--json` run document, and write `benches/results/{date}_{slug}_ab.json`.

Sides are measured sequentially (base first) with each side's own target
dir; tourbillon's interleaved A/B is available via `--compare latest` within
one workspace, not across worktrees, so cross-ref records rely on the dated
modal measurement. Each side runs `--no-resume`, because a worktree's
fingerprint is fresh anyway and a resumed run would report cached samples.
Defaults target a quick configuration (2% precision, 3 s cap per bench,
~2 minutes per side including the build); pass tighter values for a firmer
record.

The record stores the median and the minimum per-iteration time for each
bench, both as reported in tourbillon's run document.

Metadata is limited to what is collectable automatically (date, cpu, rustc,
os, commits, corpus sizes); the human-written fields of older records (kind,
purpose, method, note) are omitted.

Usage: uv run benches/ab.py <base_ref> [head_ref] [--slug S]
       [--precision PCT] [--max-time DUR]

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


def bench_side(side: str, ref: str, tmp: Path, args: argparse.Namespace) -> Path:
    """Worktree at `ref`, tourbillon run there into target/ab/{side}."""
    print(f"benching {side} ({ref})...", flush=True)
    wt = tmp / side
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), ref],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    target = AB_TARGETS / side
    # wipe fully: a cached bench binary embeds its (long-gone) worktree path
    # via CARGO_MANIFEST_DIR, so cross-run incremental reuse is unsound
    shutil.rmtree(target, ignore_errors=True)
    out = tmp / f"{side}.json"
    env = os.environ | {"CARGO_TARGET_DIR": str(target)}
    subprocess.run(
        [
            "cargo", "bench", "--bench", "parse", "--bench", "serialize", "--",
            OURS,
            "--json", str(out),
            "--no-resume",
            "--precision", f"{args.precision:g}%",
            "--max-time", args.max_time,
        ],
        cwd=wt,
        env=env,
        check=True,
    )
    return out


def collect_side(path: Path) -> dict[tuple[str, str], dict]:
    """Median/min/sample count per (op, corpus) from one tourbillon run document.

    Bench ids are `op/corpus/implementation`, where `op` itself may contain
    slashes (`parse/slice`, `serialize/typed`).
    """
    doc = json.loads(path.read_text())
    acc: dict[tuple[str, str], dict] = {}
    for result in doc["results"]:
        parts = result["id"].split("/")
        if len(parts) < 3 or parts[-1] != OURS:
            continue
        op, corpus = "/".join(parts[:-2]), parts[-2]
        estimate = result["estimate"]
        if "min_ns" not in estimate:
            sys.exit(
                f"{path}: run document predates tourbillon 0.3 (no estimate.min_ns); "
                "measure both refs with tourbillon >= 0.3"
            )
        acc[(op, corpus)] = {
            "median_ns": estimate["median_ns"],
            "min_ns": estimate["min_ns"],
            "samples": result["samples"]["count"],
            "note": result["note"],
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
    args = parser.parse_args()

    if git("status", "--porcelain"):
        print(
            "note: working tree is dirty; both sides are measured from committed state",
            file=sys.stderr,
        )

    tmp = Path(tempfile.mkdtemp(prefix="simd-json5-ab-"))
    try:
        paths = {
            side: bench_side(side, ref, tmp, args)
            for side, ref in (("base", args.base), ("head", args.head))
        }

        sides = {side: collect_side(path) for side, path in paths.items()}
        if not sides["base"]:
            sys.exit(f"no {OURS} results in {paths['base']}")
        if set(sides["base"]) != set(sides["head"]):
            sys.exit("base and head produced different (op, corpus) sets; bench suites likely differ")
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
                }
            )

        record = environment() | {
            "base_commit": git("rev-parse", args.base),
            "head_commit": git("rev-parse", args.head),
            "corpus_bytes": sizes,
            "results": results,
        }

        RESULTS.mkdir(parents=True, exist_ok=True)
        slug = f"_{args.slug}" if args.slug else ""
        out = RESULTS / f"{record['date']}{slug}_ab.json"
        if out.exists():
            sys.exit(f"{out} already exists; pass --slug to pick another name")
        out.write_text(json.dumps(record, indent=2) + "\n")
    finally:
        shutil.rmtree(tmp)
        subprocess.run(
            ["git", "worktree", "prune"], cwd=REPO, capture_output=True, check=False
        )

    for r in results:
        print(
            f"{r['op']:16} {r['corpus']:18} "
            f"{r['base_median_ns']:>10} -> {r['head_median_ns']:>10} ns  "
            f"{r['median_delta_pct']:+.2f}%"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
