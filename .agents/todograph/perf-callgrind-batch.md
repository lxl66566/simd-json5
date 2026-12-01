---
id: perf-callgrind-batch
description: Investigate low-confidence perf opportunities P1-P4 from the 2026-11-30 review via callgrind Ir first
status: done
priority: 3
type: task
assignee: perf-finalize
created_at: 2026-11-30T20:33:59.794479463Z
updated_at: 2026-12-01T04:04:01.089735464Z
done_at: 2026-12-01T04:04:01.089735464Z
---
All non-breaking, all gated on AGENTS.md benchmark policy (callgrind Ir on criterion binaries, two ab.py runs, discount >4% single-run outliers): P1 de.rs fn-pointer indirection in number fast paths (check devirtualization first); P2 token_end per-byte scan cost in stage-2 token location; P3 stage2 frame stack unconditional with_capacity(16); P4 AVX2/512 classifier per-block LUT loads (check LICM). Source: code-review-2026-11-30.md section 3.2026-12-01 callgrind batch verdicts (two runs per cell, Ir deterministic within 0.01%):

- P1 (devirtualize number parse fn pointers): dropped. LLVM already devirtualizes: parse_num/parse_num_wide/parse_num_f32 are called as GOT-constant targets with no register-loaded fn pointers in the de.rs number paths, so there is nothing left to remove.
- P2 (SWAR fast path for token_end decimal-number bytes): landed in src/parser/stage1.rs, commit 61a6b73. 8-byte word advance for all-decimal-number-byte words (digits, e, E, +, -, .), scalar fallback for everything else. Measured Ir on the criterion parse/typed cells: parse canada -3.48%, citm_catalog -0.60%, twitter -0.24%, json5 -0.28%; typed canada -3.01%, citm_catalog -0.34%, twitter +0.23%, json5 -0.02%. token_end's own exclusive Ir dropped ~65% (per-parse share was 7.2% canada, 3.6% citm_catalog, 0.8% twitter, ~0% json5).
- P3 (allocate stage-1 buffer on first container): dropped. Regressed every benched corpus by +0.18-0.34% Ir; reverted.
- P4 (restructure 64-byte block loop to hoist LUT loads): dropped. Callgrind confirms LICM does not hoist the LUT loads, but the loop body calls out to scalar/string scanners every iteration, so keeping the vectors in registers across those calls is not free; restructuring was not attempted as no win was indicated.