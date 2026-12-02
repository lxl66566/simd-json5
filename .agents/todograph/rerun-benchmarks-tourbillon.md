---
id: rerun-benchmarks-tourbillon
description: Re-measure benches/results/benchmarks.json and SVGs with tourbillon and refresh the README tables
status: done
priority: 2
type: task
created_at: 2026-12-01T18:55:12.486205475Z
updated_at: 2026-12-02T19:08:01.198379688Z
done_at: 2026-12-02T19:08:01.198379688Z
---
The committed record and README benchmark tables predate the tourbillon migration. The new report.py writes `mad_ns` instead of criterion's `std_dev_ns`, and two harness details changed: simd-json's input clone is now inside the measured routine (`bench_with_setup_mut`), and every entry is a solo tourbillon measurement. Run `uv run benches/report.py --run --full` under the benchmark lock, then update the README throughput tables from the record. `ab.py` records replay-interleaved comparisons and needs both measured refs on tourbillon >= 0.3.