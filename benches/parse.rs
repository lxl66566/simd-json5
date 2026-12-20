//! Parse benchmarks: `simd-json5` against the other Rust JSON5
//! implementations (`json5`, `serde-json5`) and the established JSON
//! implementations (`serde_json`, `simd-json`, `sonic-rs`).
//!
//! Every corpus is valid JSON5 (JSON is a subset); the JSON-only
//! implementations run on the strict-JSON corpora only.

use std::{fs, hint::black_box, path::PathBuf};

use tourbillon::{BenchSpec, RegistryBuilder, Throughput, bench_fn, bench_with_setup_mut};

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
        let bytes: &'static [u8] = text.as_bytes();

        registry = registry.bench(grouped(
            bench_fn(&id("parse", name, "simd-json5"), move || {
                black_box(simd_json5::from_str(black_box(text)).unwrap());
            }),
            "parse",
            text.len(),
        ));

        registry = registry.bench(grouped(
            bench_fn(&id("parse", name, "json5"), move || {
                black_box(json5::from_str::<serde_json::Value>(black_box(text)).unwrap());
            }),
            "parse",
            text.len(),
        ));

        registry = registry.bench(grouped(
            bench_fn(&id("parse", name, "serde-json5"), move || {
                black_box(serde_json5::from_str::<serde_json::Value>(black_box(text)).unwrap());
            }),
            "parse",
            text.len(),
        ));

        if is_json {
            registry = registry.bench(grouped(
                bench_fn(&id("parse", name, "serde_json"), move || {
                    black_box(serde_json::from_str::<serde_json::Value>(black_box(text)).unwrap());
                }),
                "parse",
                text.len(),
            ));

            // simd-json mutates its input, so each execution receives a fresh
            // copy; the clone is inside the measured routine. The borrowed
            // DOM keeps the input zero-copy like simd-json5's Value.
            registry = registry.bench(grouped(
                bench_with_setup_mut(
                    &id("parse", name, "simd-json"),
                    move || bytes.to_vec(),
                    |mut data: Vec<u8>| {
                        black_box(simd_json::to_borrowed_value(data.as_mut_slice()).unwrap());
                    },
                ),
                "parse",
                text.len(),
            ));

            if sonic_available() {
                registry = registry.bench(grouped(
                    bench_fn(&id("parse", name, "sonic-rs"), move || {
                        black_box(sonic_rs::from_str::<sonic_rs::Value>(black_box(text)).unwrap());
                    }),
                    "parse",
                    text.len(),
                ));
            }
        }

        // `from_slice` adds whole-input UTF-8 validation on top of `from_str`.
        registry = registry.bench(grouped(
            bench_fn(&id("parse/slice", name, "simd-json5"), move || {
                black_box(simd_json5::from_slice(black_box(bytes)).unwrap());
            }),
            "parse/slice",
            text.len(),
        ));

        // Typed (serde) parsing: our serde layer into a zero-copy `Value`
        // DOM against `serde_json`'s `Value`. The DOM benches above show the
        // serde-layer overhead by comparison.
        #[cfg(feature = "serde")]
        {
            if is_json {
                registry = registry.bench(grouped(
                    bench_fn(&id("parse/typed", name, "serde_json"), move || {
                        black_box(
                            serde_json::from_str::<serde_json::Value>(black_box(text)).unwrap(),
                        );
                    }),
                    "parse/typed",
                    text.len(),
                ));
            }

            registry = registry.bench(grouped(
                bench_fn(&id("parse/typed", name, "simd-json5"), move || {
                    black_box(
                        simd_json5::de::from_str::<simd_json5::Value>(black_box(text)).unwrap(),
                    );
                }),
                "parse/typed",
                text.len(),
            ));
        }
    }
    tourbillon::main_with(registry);
}
