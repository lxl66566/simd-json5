//! Serialization benchmarks: `simd-json5` against the other Rust JSON5
//! implementations (`json5`, `serde-json5`) and `serde_json`.
//!
//! simd-json5 and serde_json emit strict JSON; `json5` and `serde-json5` emit
//! JSON5. Every corpus is valid JSON5 (JSON is a subset); `serde_json` runs
//! on the strict-JSON corpora only.

use std::{fs, hint::black_box, path::PathBuf};

use tourbillon::{BenchSpec, RegistryBuilder, Throughput, bench_with_setup};

/// `(file, is_strict_json)`.
const CORPORA: [(&str, bool); 4] = [
    ("twitter.json", true),
    ("citm_catalog.json", true),
    ("canada.json", true),
    ("json5.json5", false),
];

fn corpus(name: &str) -> String {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "benches", "data", name]
        .iter()
        .collect();
    fs::read_to_string(path.as_path()).expect("corpus file must exist; see benches/data")
}

fn id(op: &str, corpus: &str, implementation: &str) -> String {
    format!("{op}/{corpus}/{implementation}")
}

/// Group the spec by operation and declare the whole corpus as its
/// per-iteration throughput volume.
fn grouped(spec: BenchSpec, op: &str, bytes: usize) -> BenchSpec {
    let mut spec = spec.throughput(Throughput::BytesDecimal(bytes as u64));
    spec.group = op.split('/').map(str::to_owned).collect();
    spec
}

fn main() {
    let mut registry = RegistryBuilder::new();
    for (name, is_json) in CORPORA {
        // The benchmark process is short-lived; leaking lets the parsed DOMs
        // borrow the corpus for the whole run.
        let text: &'static str = Box::leak(corpus(name).into_boxed_str());

        // The DOMs are prepared outside the measured routine; any JSON5
        // parser can produce the same serde_json::Value content. Known
        // distortion on the JSON5 corpora: serde_json::Value cannot hold
        // non-finite floats, so their Infinity/NaN literals degrade to Null
        // (a slightly shorter output than what simd-json5 serializes for its
        // own DOM).
        registry = registry.bench(grouped(
            bench_with_setup(
                &id("serialize", name, "simd-json5"),
                move || simd_json5::from_str(text).unwrap(),
                |value| {
                    black_box(simd_json5::to_vec(value));
                },
            ),
            "serialize",
            text.len(),
        ));

        registry = registry.bench(grouped(
            bench_with_setup(
                &id("serialize", name, "json5"),
                move || serde_json5::from_str::<serde_json::Value>(text).unwrap(),
                |value| {
                    black_box(json5::to_string(value).unwrap());
                },
            ),
            "serialize",
            text.len(),
        ));

        registry = registry.bench(grouped(
            bench_with_setup(
                &id("serialize", name, "serde-json5"),
                move || serde_json5::from_str::<serde_json::Value>(text).unwrap(),
                |value| {
                    black_box(serde_json5::to_string(value).unwrap());
                },
            ),
            "serialize",
            text.len(),
        ));

        if is_json {
            registry = registry.bench(grouped(
                bench_with_setup(
                    &id("serialize", name, "serde_json"),
                    move || serde_json5::from_str::<serde_json::Value>(text).unwrap(),
                    |value| {
                        black_box(serde_json::to_vec(value).unwrap());
                    },
                ),
                "serialize",
                text.len(),
            ));
        }

        // Typed (serde) serialization: our serde `Serializer` against
        // `serde_json`'s, isolating the serde-layer cost against the groups
        // above.
        #[cfg(feature = "serde")]
        {
            registry = registry.bench(grouped(
                bench_with_setup(
                    &id("serialize/typed", name, "simd-json5"),
                    move || simd_json5::from_str(text).unwrap(),
                    |value| {
                        black_box(simd_json5::typed::to_vec(value).unwrap());
                    },
                ),
                "serialize/typed",
                text.len(),
            ));

            if is_json {
                registry = registry.bench(grouped(
                    bench_with_setup(
                        &id("serialize/typed", name, "serde_json"),
                        move || serde_json5::from_str::<serde_json::Value>(text).unwrap(),
                        |value| {
                            black_box(serde_json::to_vec(value).unwrap());
                        },
                    ),
                    "serialize/typed",
                    text.len(),
                ));
            }
        }
    }
    tourbillon::main_with(registry);
}
