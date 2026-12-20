# simd-json5

A fast, SIMD-accelerated JSON5 parser and serializer for Rust, with optional serde support.

## Benchmarks

simd-json5 is the fastest of the benchmarked JSON5 implementations on every corpus: it parses 2.0-3.5x faster than `json5` and 12-50x faster than `serde-json5`, and serializes 12-33x faster than `json5` and 5.2-34x faster than `serde-json5`. Against `serde_json` it parses 1.4-1.8x faster and serializes 1.5-2.8x faster. On strict-JSON input it serializes 1.4-2.2x faster than `sonic-rs` (1.3-2.1x against the native build), while `sonic-rs` parses 2.4-3.0x faster (3.1-4.0x with `-C target-cpu=native`); `simd-json` is 1.0-1.5x faster on parse and 1.9-4.0x slower on serialize. The canonical-API serialization ratios include the writer-layer difference between simd-json5's direct DOM writer and the other crates' generic serde serializers; see the serde-layer table below.

Measured on AMD Ryzen 9 7945HX on 2026-12-20 with rustc 1.102.0-nightly (3839a756d 2026-12-08), 1% CI precision, 10s cap per bench. Tourbillon reports CPU frequency scaling active on CPUs 0-31: 1492-5386 MHz; values are single-run medians from `benches/results/benchmarks.json`, so small gaps within run-to-run noise and code layout variation are not ordered.

Bold marks the fastest value in each row across default and native builds. `sonic-rs-native` is a separate annotation: only `sonic-rs` varies build mode because it enables AVX2/PCLMUL kernels at compile time, whereas simd-json5 and simd-json select SIMD kernels at runtime in the default build. The JSON crates serialize their own DOM types through their canonical APIs: `simd-json5::to_vec` writes `simd_json5::Value` directly, while `serde_json::Value`, `simd_json::BorrowedValue` and `sonic_rs::Value` go through each crate's generic `serde::Serialize` serializer; `json5` and `serde-json5` serialize `serde_json::Value` through their serde APIs. `json5` always emits pretty-printed JSON5 (larger output, so input-byte throughput understates its codec speed); on `json5.json5` the `serde_json::Value` setups degrade `Infinity`/`NaN` literals to `null`. The workspace enables `serde_json`'s `preserve_order` and `float_roundtrip` features for all rows. The corpus mix is three object/key-heavy JSON files plus one synthetic JSON5 file; `canada.json` is f64-array-heavy.

Parse throughput, decimal MB/s, higher is better:

| Corpus            |      simd-json5 |           json5 |     serde-json5 |      serde_json |       simd-json |        sonic-rs | sonic-rs-native |
| ----------------- | --------------: | --------------: | --------------: | --------------: | --------------: | --------------: | --------------: |
| twitter.json      |             807 |             232 |              16 |             455 |           1,184 |           2,134 |       **3,192** |
| citm_catalog.json |           1,002 |             335 |              33 |             622 |           1,207 |           2,435 |       **3,981** |
| canada.json       |             501 |             224 |              39 |             367 |             510 |           1,487 |       **1,539** |
| json5.json5       |         **366** |             188 |              30 |               - |               - |               - |               - |

Serialization throughput, decimal MB/s, higher is better:

| Corpus            |      simd-json5 |           json5 |     serde-json5 |      serde_json |       simd-json |        sonic-rs | sonic-rs-native |
| ----------------- | --------------: | --------------: | --------------: | --------------: | --------------: | --------------: | --------------: |
| twitter.json      |       **7,881** |             240 |             232 |           2,817 |           1,995 |           3,592 |           3,722 |
| citm_catalog.json |       **9,216** |             435 |             713 |           5,098 |           3,893 |           4,604 |           4,623 |
| canada.json       |       **1,618** |             114 |             314 |           1,094 |             837 |           1,121 |           1,241 |
| json5.json5       |       **3,244** |             281 |             357 |               - |               - |               - |               - |

Serde-layer serialization throughput, decimal MB/s, higher is better. `simd-json5` uses `typed::to_vec` (its serde serializer); the other JSON crates serialize through generic serde and reuse their canonical rows above (including `sonic-rs-native`), and the JSON5 crates use their serde APIs:

| Corpus            | simd-json5 (serde) |           json5 |     serde-json5 |      serde_json |       simd-json |        sonic-rs | sonic-rs-native |
| ----------------- | -----------------: | --------------: | --------------: | --------------: | --------------: | --------------: | --------------: |
| twitter.json      |          **7,304** |             240 |             232 |           2,817 |           1,995 |           3,592 |           3,722 |
| citm_catalog.json |          **9,207** |             435 |             713 |           5,098 |           3,893 |           4,604 |           4,623 |
| canada.json       |              1,134 |             114 |             314 |           1,094 |             837 |           1,121 |       **1,241** |
| json5.json5       |          **3,034** |             281 |             357 |               - |               - |               - |               - |

Reproduce with `uv run benches/report.py --run --full`; `cargo bench --bench parse --bench serialize` runs the full tourbillon suites.

## Usage

DOM parse and serialize:

```rust
// Unquoted keys, comments, trailing commas, hex, Infinity all parse.
let value = simd_json5::from_str("{ a: 1, // comment\n  b: [2, 3,] }").unwrap();
assert_eq!(value["b"][0], simd_json5::Value::U64(2));

let text = simd_json5::to_string(&value); // {"a":1,"b":[2,3]}
let pretty = simd_json5::to_string_pretty(&value);
```

Point lookups without building a DOM:

```rust
let src = r#"{ artist: { name: 'Helen', tags: ["a", "b",] } }"#;

let name = simd_json5::get(src, &["artist", "name"]).unwrap().unwrap();
assert_eq!(name.as_str().unwrap().as_deref(), Some("Helen"));

let tag = simd_json5::get(src, &["artist", "tags", "1"]).unwrap().unwrap();
assert_eq!(tag.raw(), r#""b""#);
```

Typed via serde with `serde` feature (enabled by default):

```rust
#[derive(serde::Deserialize, serde::Serialize)]
struct Point {
    x: i64,
    y: i64,
}

let p: Point = simd_json5::de::from_str("{ x: 1, y: 2 }").unwrap();
assert_eq!(simd_json5::typed::to_string(&p).unwrap(), r#"{"x":1,"y":2}"#);
```

## Safety

Production code uses `unsafe` sparingly: 15 blocks, each with a safety argument and its invariant.

437M execution libFuzzer campaign across all four targets found no crashes on v0.3.1; earlier 1.83B execution campaign ran against v0.2.0; see `fuzz/README.md`.

## Serialization notes

Parsing runs in two stages — a SIMD scan indexes structural characters (comments, unquoted keys and single-quoted strings included), then a semantic pass builds a zero-copy `Value` borrowing from the input.

- Map keys must be strings (or string-like: `char`, unit variant names). Integer, bool or float keys are rejected with an error instead of being rendered as quoted strings the way `serde_json` does.
- Non-finite floats serialize as the JSON5 literals `NaN` / `Infinity` / `-Infinity`; all other output is strict JSON.

## Feature flags

The DOM core does not depend on serde; disable the default feature for a DOM-only build.

- `serde` (default): zero-copy `Deserialize`/`Serialize` for `Value`/`Str`, plus `de::from_str` / `typed::to_string` for any serde type.
