# simd-json5

Project policy for agents working in this repository:

- This crate targets the JSON5 spec (https://spec.json5.org) only. Compatibility with serde_json is not a goal.
- Intentional behavioral divergences from serde_json are JavaScript/JSON5 semantics, and each one is recorded in this file so future agents judge changes against the JSON5 spec instead of serde_json.

## Decisions

- i128/u128 visitors parse decimal and hex integer literals exactly, up to 128 bits; larger magnitudes raise `InvalidNumber`. The DOM `Value` and `deserialize_any` still cap integers at 64 bits and fall back to f64, because `Value` has no 128-bit variant.
- f32 targets (values and map keys) round once, decimal to f32; only hex literals wider than 64 bits narrow from their exact f64 value.
- Type-error offsets are the read cursor where the error surfaced, not the start of the offending value.
- Serializer map keys must be string-like: `str`, `char`, unit-variant names, and `Some(inner)` of a string-like value. `None` and other non-strings are rejected.
- `serialize_bytes` is rejected with an error; JSON5 has no binary type, and a serde_json-style byte array would misrepresent the input. Only hand-written impls or `serde_bytes` reach this.
- Unquoted identifier keys validate only the ASCII classes `[A-Za-z0-9_$]`; every non-ASCII code point is accepted without ID_Start/ID_Continue category checks, and `\u` escapes are not category-checked. Full Unicode identifier tables are out of scope.
- `SerializeMap` protocol violations (key without value, and similar) raise an error instead of emitting malformed JSON5.
- `Value::Object` equality compares member sets and ignores insertion order; insertion order governs iteration and serialization only.
- Numeric map keys parse with the JSON5 number grammar, same as the value path: hex, leading `+`, `Infinity`/`NaN` accepted; Rust `FromStr` keyword spellings (`inf`, `nan`) rejected; `-0` keys narrow to signless zero for unsigned targets.
- The DOM folds the integer literal `-0` to `I64(0)`, losing the sign; only `-0.0` spellings with a fraction or exponent reach f64 and keep `-0.0`. `Value` has no signed-zero integer variant.
- `\u` escapes that decode to a lone surrogate raise `InvalidUnicodeEscape`; `char` cannot represent surrogate code points, and U+FFFD replacement would silently corrupt data.
- `Display for Value` honors the alternate flag: `{:#}` matches `to_string_pretty`, `{}` stays compact.
- `parser::parse` and `de::from_str` draw stage-1 buffers from thread-local pools (the COUNTS_POOL policy); new stage-1 entry points should use `parser::Stage1Buffers::take` instead of allocating.

## Benchmarking

- Tourbillon wall deltas are dominated by per-build code-layout rolls: ±5-15% per cell, stable per source state, affecting even code a change never touched. Instruction counts are the deterministic truth. Attribute a regression with callgrind Ir per call on the bench binaries (`valgrind --tool=callgrind <bench-bin> '<op>/<corpus>/simd-json5' --no-resume --max-time 2s`, inclusive Ir of the entry fn over its call count) before believing a wall delta; two independent `ab.py` runs for merge verdicts; discount single-run >4% outliers.
- `ab.py` records tourbillon's replay-interleaved `comparison.pct/verdict` per cell; `median_delta_pct` is the unpaired solo-median delta for context. Both measured refs must use tourbillon >= 0.3.
- The release profile keeps `lto = "thin"`: fat LTO measured equal instruction counts with no wall gain and slower builds; no-LTO measured no gain either.
- A stage-1 token-end table was measured and dropped: it trades string-heavy corpora for number-heavy ones (citm/twitter +3-8% Ir versus canada -5.5% Ir). A fused single-push (start, end) index is the design that could pay; see `perf/parser-core-orig`.
