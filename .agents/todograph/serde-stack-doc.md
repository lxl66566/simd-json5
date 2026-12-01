---
id: serde-stack-doc
description: Document the ~32 MiB stack requirement of the serde walk on de::from_str and typed::from_str fn docs
status: done
priority: 1
type: task
assignee: lane-b
created_at: 2026-11-30T20:33:59.780243816Z
updated_at: 2026-12-01T03:15:40.924552589Z
done_at: 2026-12-01T03:15:40.924552589Z
---
de.rs module docs state ~32 KiB per recursion level / 32 MiB total near MAX_DEPTH; depth ~64-256 aborts on default thread stacks with no catchable error. Public entry fn docs (de::from_str, typed::from_str, crate root) lack the warning. Doc-only, no behavior change. Source: code-review-2026-11-30.md B6.
2026-12-01: Stack warnings added to de::from_str, typed::from_str and the crate root doc. Commit 4558a0f.