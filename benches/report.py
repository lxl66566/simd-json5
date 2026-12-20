#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
"""Collect tourbillon results into benches/results/ and render SVG charts.

Reads the run documents written to target/tourbillon/{parse,serialize}.json
by `cargo bench --bench <target> -- --json ...` and writes the JSON record
plus parse.svg / serialize.svg throughput charts for the README. Each bench
target is a separate executable with its own fingerprint, so each writes its
own document. A second pair of documents, `{parse,serialize}-native.json`,
measures `sonic-rs` compiled with `-C target-cpu=native`; only that row is
recorded, as `sonic-rs-native`. The record file has a fixed name so the repo
carries exactly one latest benchmark record.

Throughput uses the median (robust against tail noise, matching ab.py); the
mean is kept in the record for reference.

Usage: uv run benches/report.py [--run] [--full]
       [--precision PCT] [--max-time DUR]

--run executes the benches first with a quick configuration (2% precision,
3 s cap per bench). --full measures with tighter settings (1% precision,
10 s cap). Both run every group; the record keeps the README comparison
groups plus the typed/slice diagnostics. The native sonic-rs documents are
measured on each run with the same precision and time cap.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = REPO / "target" / "tourbillon"
RUN_JSON = {target: RUN_DIR / f"{target}.json" for target in ("parse", "serialize")}
NATIVE_RUN_JSON = {
    target: RUN_DIR / f"{target}-native.json" for target in ("parse", "serialize")
}
NATIVE_IMPL = "sonic-rs"
DATA = REPO / "benches" / "data"
RESULTS = REPO / "benches" / "results"
RECORD = RESULTS / "benchmarks.json"

CORPORA = ["twitter.json", "citm_catalog.json", "canada.json", "json5.json5"]
IMPLS = [
    "simd-json5",
    "json5",
    "serde-json5",
    "serde_json",
    "simd-json",
    "sonic-rs",
    "sonic-rs-native",
]
OURS = "simd-json5"
JSON5_IMPLS = {"json5", "serde-json5"}
# Engineering sample model strings reported by /proc/cpuinfo.
CPU_ALIASES = {
    "AMD Eng Sample: 100-000000870-32_Y": "AMD Ryzen 9 7945HX",
}

COLOR_OURS = "#d1495b"
COLOR_JSON5 = "#3d6fb4"
COLOR_JSON = "#8a8f98"
COLOR_JSON_NATIVE = "#b9bec7"


def color(impl: str) -> str:
    if impl == OURS:
        return COLOR_OURS
    if impl in JSON5_IMPLS:
        return COLOR_JSON5
    return COLOR_JSON_NATIVE if impl.endswith("-native") else COLOR_JSON


def load_docs() -> dict[tuple[str, bool], dict]:
    docs = {}
    for native, mapping in ((False, RUN_JSON), (True, NATIVE_RUN_JSON)):
        for target, path in mapping.items():
            if path.is_file():
                docs[(target, native)] = json.loads(path.read_text())
    if len({doc["config_hash"] for doc in docs.values()}) > 1:
        sys.exit("run documents used different configs; rerun benches/report.py --run")
    for target in RUN_JSON:
        generic = docs.get((target, False))
        native = docs.get((target, True))
        if generic and native and native["session_start"] < generic["session_start"]:
            sys.exit(
                f"{NATIVE_RUN_JSON[target].name} is older than {RUN_JSON[target].name}; "
                "rerun benches/report.py --run"
            )
    return docs


def collect_run(docs: dict[tuple[str, bool], dict]) -> list[dict]:
    """Latest results for every comparison benchmark.

    Bench ids are `benchmark/corpus/implementation`; `parse/slice` and
    `parse/typed` (and `serialize/typed`) carry an extra path segment and are
    collected as diagnostics instead.
    """
    out = []
    for (_, native), doc in docs.items():
        for result in doc["results"]:
            parts = result["id"].split("/")
            if len(parts) != 3 or native:
                continue
            benchmark, corpus, impl = parts
            if benchmark not in ("parse", "serialize") or corpus not in CORPORA:
                continue
            if impl not in IMPLS:
                continue
            estimate = result["estimate"]
            out.append({
                "benchmark": benchmark,
                "corpus": corpus,
                "impl": impl,
                "mean_ns": estimate["mean_ns"],
                "median_ns": estimate["median_ns"],
                "mad_ns": estimate["mad_ns"],
                "ci_ns": estimate.get("ci"),
                "samples": result["samples"]["count"],
                "clone_share_pct": result.get("clone_share_pct"),
            })
    for (target, native), doc in docs.items():
        if not native:
            continue
        for result in doc["results"]:
            parts = result["id"].split("/")
            if len(parts) != 3:
                continue
            benchmark, corpus, impl = parts
            if (
                benchmark not in ("parse", "serialize")
                or corpus not in CORPORA
                or impl != NATIVE_IMPL
            ):
                continue
            estimate = result["estimate"]
            out.append({
                "benchmark": benchmark,
                "corpus": corpus,
                "impl": f"{NATIVE_IMPL}-native",
                "mean_ns": estimate["mean_ns"],
                "median_ns": estimate["median_ns"],
                "mad_ns": estimate["mad_ns"],
                "ci_ns": estimate.get("ci"),
                "samples": result["samples"]["count"],
                "clone_share_pct": result.get("clone_share_pct"),
            })
    return out


def collect_diagnostics(docs: dict[tuple[str, bool], dict]) -> list[dict]:
    out = []
    for (_, native), doc in docs.items():
        if native:
            continue
        for result in doc["results"]:
            parts = result["id"].split("/")
            if len(parts) != 4 or parts[1] not in ("slice", "typed"):
                continue
            benchmark, corpus, impl = "/".join(parts[:2]), parts[2], parts[3]
            if corpus not in CORPORA:
                continue
            estimate = result["estimate"]
            out.append({
                "benchmark": benchmark,
                "corpus": corpus,
                "impl": impl,
                "mean_ns": estimate["mean_ns"],
                "median_ns": estimate["median_ns"],
                "mad_ns": estimate["mad_ns"],
                "ci_ns": estimate.get("ci"),
                "samples": result["samples"]["count"],
                "clone_share_pct": result.get("clone_share_pct"),
            })
    out.sort(key=lambda r: (r["benchmark"], CORPORA.index(r["corpus"]), r["impl"]))
    return out


def cargo_env(native: bool) -> dict[str, str]:
    env = os.environ.copy()
    if "CARGO_ENCODED_RUSTFLAGS" in env:
        sys.exit("CARGO_ENCODED_RUSTFLAGS is set; unset it before running report.py")
    rustflags = env.get("RUSTFLAGS", "").strip()
    if native:
        env["RUSTFLAGS"] = f"{rustflags} -C target-cpu=native".strip()
    elif "target-cpu" in rustflags:
        sys.exit("RUSTFLAGS contains target-cpu; unset it for the generic run")
    return env


def run_benches(args: argparse.Namespace) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    for path in (*RUN_JSON.values(), *NATIVE_RUN_JSON.values()):
        path.unlink(missing_ok=True)
    common = [
        "--no-resume",
        "--precision", f"{args.precision:g}%",
        "--max-time", args.max_time,
    ]
    generic_env = cargo_env(False)
    native_env = cargo_env(True)
    runs = [
        (RUN_JSON, lambda target: [], generic_env),
        (NATIVE_RUN_JSON, lambda target: [NATIVE_IMPL], native_env),
    ]
    for mapping, prefix_args, env in runs:
        for target, out in mapping.items():
            cmd = [
                "cargo", "bench", "--bench", target, "--",
                *prefix_args(target),
                "--json", str(out),
                *common,
            ]
            flags = env.get("RUSTFLAGS", "").strip()
            shown = f"RUSTFLAGS={flags} " if flags else ""
            print(f"$ {shown}" + " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=REPO, check=True, env=env)


def environment() -> dict:
    cpu = platform.processor() or "unknown"
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    cpu = CPU_ALIASES.get(cpu, cpu)
    rustc = subprocess.run(
        ["rustc", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
        "cpu": cpu,
        "rustc": rustc,
        "os": f"{platform.system()} {platform.release()}",
    }


def fmt_size(n: float) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def fmt_mb(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def plot(record: dict, bench: str, path: Path) -> None:
    cells = [
        (
            corpus,
            sorted(
                (
                    r
                    for r in record["results"]
                    if r["benchmark"] == bench and r["corpus"] == corpus
                ),
                key=lambda r: r["mb_s"],
                reverse=True,
            ),
        )
        for corpus in CORPORA
    ]
    cells = [(corpus, rows) for corpus, rows in cells if rows]
    if not cells:
        return

    nrows = math.ceil(len(cells) / 2)
    height = 3.2 * nrows + 0.9
    fig, axes = plt.subplots(nrows, 2, figsize=(10, height), squeeze=False)
    fig.subplots_adjust(
        left=0.125, right=0.985, top=1 - 0.55 / height, bottom=0.85 / height,
        hspace=0.55, wspace=0.75,
    )

    for ax, (corpus, rows) in zip(axes.flat, cells):
        names = [r["impl"] for r in rows]
        values = [r["mb_s"] for r in rows]
        colors = [color(r["impl"]) for r in rows]
        y = range(len(rows))

        ax.barh(y, values, color=colors, height=0.62)
        ax.set_yticks(y, names, fontsize=9)
        ax.invert_yaxis()
        top = max(values)
        ax.set_xlim(0, top * 1.15)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(axis="x", which="major", alpha=0.35)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
        for yi, v in zip(y, values):
            ax.text(v + top * 0.015, yi, fmt_mb(v), va="center", fontsize=8, color="#333")
        ax.set_title(f"{corpus} ({fmt_size(record['corpus_bytes'][corpus])})", fontsize=11)

    for ax in axes.flat[len(cells):]:
        ax.axis("off")

    handles = [
        Patch(color=COLOR_OURS, label="simd-json5 (this crate)"),
        Patch(color=COLOR_JSON5, label="other JSON5 implementations"),
        Patch(color=COLOR_JSON, label="JSON implementations"),
        Patch(color=COLOR_JSON_NATIVE, label="sonic-rs with -C target-cpu=native"),
    ]
    fig.suptitle(f"{bench} throughput (MB/s, higher is better)", fontsize=13)
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.055),
        ncol=4, fontsize=8, frameon=False,
    )
    fig.text(
        0.5, 0.004,
        f"{record['cpu']}   |   {record['rustc'].split(' (')[0]}   |   {record['date']}",
        ha="center", fontsize=7.5, color="#555",
    )
    fig.savefig(path)
    plt.close(fig)


def summarize(record: dict) -> None:
    for bench in ("parse", "serialize"):
        for corpus in CORPORA:
            rows = {
                r["impl"]: r["mb_s"]
                for r in record["results"]
                if r["benchmark"] == bench and r["corpus"] == corpus
            }
            if not rows:
                continue
            ours = rows[OURS]
            cells = "  ".join(f"{k}={v:8.2f}" for k, v in rows.items())
            print(f"{bench:9} {corpus:18} {cells}")
            ratios = "  ".join(f"{k}={ours / v:8.1f}x" for k, v in rows.items() if k != OURS)
            print(f"{'':28} vs {OURS}: {ratios}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", action="store_true", help="run the benches before collecting")
    parser.add_argument(
        "--full", action="store_true",
        help="with --run: tighten precision and the per-bench time cap instead of the quick "
        "configuration",
    )
    parser.add_argument("--precision", type=float, default=2.0, help="target CI half-width in percent")
    parser.add_argument("--max-time", default="3s", help="per-bench wall-time cap (e.g. 3s, 500ms)")
    args = parser.parse_args()

    if args.full:
        args.precision, args.max_time = 1.0, "10s"
    if args.run:
        run_benches(args)

    if not any(path.is_file() for path in RUN_JSON.values()):
        sys.exit(f"no run documents in {RUN_DIR}; run `cargo bench --bench <target> -- --json ...` first")
    docs = load_docs()
    results = collect_run(docs)
    if not results:
        sys.exit("no comparison results found; run the parse and serialize benches first")
    diagnostics = collect_diagnostics(docs)

    sizes = {p.name: p.stat().st_size for p in DATA.iterdir() if p.suffix in (".json", ".json5")}
    first = next(iter(docs.values()))
    started = min(doc["session_start"] for doc in docs.values())
    warnings = sorted({
        warning
        for doc in docs.values()
        for warning in doc.get("environment_warnings", [])
    })
    record = environment() | {
        "date": dt.datetime.fromtimestamp(started, dt.UTC).strftime("%Y-%m-%d"),
        "config": first["config"],
        "environment_warnings": warnings,
        "corpus_bytes": sizes,
        "results": results,
        "diagnostics": diagnostics,
    }
    for r in results + diagnostics:
        r["mb_s"] = sizes[r["corpus"]] * 1e3 / r.get("median_ns", r["mean_ns"])
    order = {
        (bench, corpus): i
        for i, (bench, corpus) in enumerate(
            (bench, corpus) for bench in ("parse", "serialize") for corpus in CORPORA
        )
    }
    record["results"] = sorted(
        results, key=lambda r: (order[(r["benchmark"], r["corpus"])], -r["mb_s"])
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RECORD
    out.write_text(json.dumps(record, indent=2) + "\n")
    for bench in ("parse", "serialize"):
        if any(r["benchmark"] == bench for r in results):
            plot(record, bench, RESULTS / f"{bench}.svg")

    summarize(record)
    print(f"\nwrote {out} plus parse.svg / serialize.svg in {RESULTS}")


if __name__ == "__main__":
    main()
