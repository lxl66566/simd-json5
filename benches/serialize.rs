//! Serialization benchmarks: `simd-json5` against the other Rust JSON5
//! implementations (`json5`, `serde-json5`) and the established JSON
//! implementations (`serde_json`, `simd-json`, `sonic-rs`).
//!
//! simd-json5 emits compact JSON except non-finite floats use JSON5 literals;
//! serde_json, simd-json and sonic-rs emit compact JSON; serde-json5 emits
//! compact JSON; json5 emits pretty-printed JSON5. Every corpus is valid JSON5
//! (JSON is a subset); the JSON-only implementations run on the strict-JSON
//! corpora only.

use std::{fs, hint::black_box, path::PathBuf};

use tourbillon::{BenchSpec, RegistryBuilder, Throughput, bench_with_setup};

/// `(file, is_strict_json)`.
const CORPORA: [(&str, bool); 4] = [
    ("twitter.json", true),
    ("citm_catalog.json", true),
    ("canada.json", true),
    ("json5.json5", false),
];

/// sonic-rs SIMD kernels need AVX2 and PCLMULQDQ on x86_64; skip its rows
/// on hosts without them instead of measuring the scalar fallback.
#[cfg(target_arch = "x86_64")]
fn sonic_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("pclmulqdq")
}

#[cfg(not(target_arch = "x86_64"))]
fn sonic_available() -> bool {
    true
}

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
    spec.throughput(Throughput::BytesDecimal(bytes as u64))
        .group(op.split('/'))
}

fn main() {
    let mut registry = RegistryBuilder::new();
    for (name, is_json) in CORPORA {
        // The benchmark process is short-lived; leaking lets the parsed DOMs
        // borrow the corpus for the whole run.
        let text: &'static str = Box::leak(corpus(name).into_boxed_str());

        // Each DOM is prepared once, outside the measured routine, in the
        // implementation's own type: simd-json5 writes its Value directly,
        // while the other JSON crates serialize their Value through generic
        // serde::Serialize; json5 and serde-json5 serialize serde_json::Value
        // through their serde APIs. Known distortion for the serde_json::Value
        // setups on the JSON5 corpora: serde_json::Value cannot hold
        // non-finite floats, so their Infinity/NaN literals degrade to Null
        // (a slightly shorter output).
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
                move || json5::from_str::<serde_json::Value>(text).unwrap(),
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
                    move || serde_json::from_str::<serde_json::Value>(text).unwrap(),
                    |value| {
                        black_box(serde_json::to_vec(value).unwrap());
                    },
                ),
                "serialize",
                text.len(),
            ));

            registry = registry.bench(grouped(
                bench_with_setup(
                    &id("serialize", name, "simd-json"),
                    move || {
                        let bytes: &'static mut [u8] =
                            Box::leak(text.as_bytes().to_vec().into_boxed_slice());
                        simd_json::to_borrowed_value(bytes).unwrap()
                    },
                    |value| {
                        black_box(simd_json::to_vec(value).unwrap());
                    },
                ),
                "serialize",
                text.len(),
            ));

            if sonic_available() {
                registry = registry.bench(grouped(
                    bench_with_setup(
                        &id("serialize", name, "sonic-rs"),
                        move || sonic_rs::from_str::<sonic_rs::Value>(text).unwrap(),
                        |value| {
                            black_box(sonic_rs::to_vec(value).unwrap());
                        },
                    ),
                    "serialize",
                    text.len(),
                ));
            }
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
                        move || serde_json::from_str::<serde_json::Value>(text).unwrap(),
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
