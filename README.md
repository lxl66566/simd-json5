# simd-json5

A fast, SIMD-accelerated JSON5 parser and serializer for Rust, with optional serde support.

## Benchmarks

Each JSON crate serializes its own DOM through its canonical API; `json5` emits pretty-printed JSON5. Results are also recorded in `benches/results/benchmarks.json`.

Parse throughput (MB/s):

![Parse throughput](https://raw.githubusercontent.com/lxl66566/simd-json5/main/benches/results/parse.svg)

Serialization throughput (MB/s):

![Serialization throughput](https://raw.githubusercontent.com/lxl66566/simd-json5/main/benches/results/serialize.svg)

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
