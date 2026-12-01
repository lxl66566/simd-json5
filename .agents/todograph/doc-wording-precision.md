---
id: doc-wording-precision
description: "Fix doc wording: serde_json byte-compat version caveat (ser.rs) and get()/object_member key-validation scope (lazy.rs)"
status: done
priority: 3
type: task
assignee: lane-b
created_at: 2026-11-30T20:33:59.791993132Z
updated_at: 2026-12-01T03:15:40.924753983Z
done_at: 2026-12-01T03:15:40.924753983Z
---
(1) ser.rs:8-10 and 1394-1397 claim byte compatibility with serde_json output; true only for serde_json >= 1.0.15x (zmij era). Add the version caveat. (2) lazy.rs:508-514 says skipped members are not grammar-checked; actual semantics: every traversed key IS validated (needed for comparison), only skipped member VALUES are not. Reword both. Doc-only. Source: code-review-2026-11-30.md D2, D3.
2026-12-01: ser.rs module doc and the Value Serialize doc now name the zmij cutoff (serde_json 1.0.147, verified against upstream tags; zmij 0.1.7 vs 1.0 output-identical). lazy.rs get/object_member now distinguish fully-validated keys from located-only member values. Commit 4558a0f.