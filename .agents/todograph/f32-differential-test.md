---
id: f32-differential-test
description: Add differential test pinning fast_float2 acceptance of every grammar number spelling for f32_value
status: done
priority: 2
type: task
assignee: lane-a
created_at: 2026-11-30T20:33:59.78513325Z
updated_at: 2026-12-01T03:13:41.815916113Z
done_at: 2026-12-01T03:13:41.815916113Z
---
f32_value (number.rs:186) does fast_float2::parse::<f32>(token).unwrap_or(f64_value as f32). If fast_float2 rejects a legal spelling (5., .5e3, +.5, Infinity, ...), the silent fallback double-rounds and no current test can catch it (existing cases pick values where both backends agree). Test: assert fast_float2 parses every spelling shape; if any fails, switch to explicit normalization instead of silent fallback. Source: code-review-2026-11-30.md B5.Landed 2026-12-01: differential tests added in src/parser/number.rs (commit 882d99b). Probe of fast_float2 0.2.4 found zero rejections: every decimal spelling that reaches f32_value via Num::F64 (elided digits 5./.5/1.e3, signs +.5/-5e-3, leading zeros, long mantissas, saturated and padded exponents, subnormals, integer runs overflowing u64/i64) plus the Infinity/NaN keywords all parse; only hex literals past the 64-bit variants are rejected, which is the documented intended fallback (hex narrows its exact f64 value). f32_value kept as-is. Tests: f32_fast_float_accepts_every_decimal_spelling (acceptance + hex rejection pins) and f32_entry_matches_std_rounding (value differential against std's correctly rounded f32 parse).