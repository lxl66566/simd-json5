---
id: agents-md-decisions
description: "Record un-archived intentional divergences in AGENTS.md: serialize_bytes rejection, identifier charset, lone surrogate, DOM -0"
status: done
priority: 1
type: task
assignee: parent
created_at: 2026-11-30T20:33:59.782854384Z
updated_at: 2026-12-01T03:06:27.055382399Z
done_at: 2026-12-01T03:06:27.055382399Z
---
Per AGENTS.md policy every intentional divergence must be recorded. Missing entries: (1) ser.rs serialize_bytes rejects binary data (serde_json would emit a number array); (2) identifier validation is ASCII [A-Za-z0-9_$] only, any non-whitespace non-ASCII accepted, \u escapes not category-checked (stage2.rs parse_identifier); (3) lone surrogates like \uD800 rejected since Rust char cannot represent them (stage2.rs decode_unicode_escape); (4) DOM -0 folds to I64(0), sign lost (number.rs parse_decimal, pinned by test at number.rs:722). Doc-only. Source: code-review-2026-11-30.md B2-B4, D1.

2026-12-01: Added four Decisions entries to AGENTS.md (serialize_bytes rejection, ASCII-only identifier validation, lone-surrogate escape rejection, DOM -0 sign fold) in commit 9cda9fc. Doc-only.