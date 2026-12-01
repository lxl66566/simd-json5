---
id: map-serde-impls
description: Add Deserialize/Serialize impls for the publicly exported Map type
status: done
priority: 2
type: task
assignee: lane-b
created_at: 2026-11-30T20:33:59.789285799Z
updated_at: 2026-12-01T03:13:45.081859924Z
done_at: 2026-12-01T03:13:45.081859924Z
---
Map (exported via lib.rs, payload of Value::Object) has no Deserialize/Serialize impl: de::from_str::<Map> and typed::to_string(&map) fail to compile, unlike serde_json::Map. Add visit_map/SerializeMap bridges (additive, non-breaking); or document the omission as intentional. Source: code-review-2026-11-30.md Q2.
2026-12-01: Local impls are impossible (orphan rule: Map is an alias of foreign generic IndexMap). Landed via indexmap's `serde` feature (gated under this crate's `serde` feature, Cargo.toml one-liner), ser.rs Value::Object now routes through the same impl, doc note on Map in value.rs, tests in typed_deserialize/typed_serialize. Commit 6de11ed.