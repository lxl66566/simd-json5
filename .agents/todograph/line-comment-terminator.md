---
id: line-comment-terminator
description: "Decide: line comments end at full LineTerminator set (CR/LS/PS) per ES5.1, or record the LF-only deviation in AGENTS.md"
status: done
priority: 0
type: decision
created_at: 2026-11-30T20:33:59.778050203Z
updated_at: 2026-12-01T03:06:06.498113252Z
done_at: 2026-12-01T03:06:06.498113252Z
---
simd-json5 line comments only terminate at \n (stage1.rs skip_comment, simd.rs skip_line_simd), while the JSON5/ES5.1 grammar ends SingleLineComment at LF|CR|LS|PS. Verified against json5 crate 1.3.6 (is_json5_line_terminator). Consequence: `{"a":1, // c\r "b":2}` is legal JSON5 but rejected here. Fix = memchr2(b"\n", b"\r") + U+2028/2029 check, both stage1 and simd paths in lockstep (differential tests enforce it). Source: code-review-2026-11-30.md B1.

2026-12-01: Resolution (parent, authorized by user's fix request per the 2026-11-30 review): implement the full LineTerminator set (LF, CR, LS, PS) in both the stage1 scalar path and the simd path, widening acceptance to match the JSON5/ES5.1 grammar. No AGENTS.md divergence entry needed once fixed. Implementation handed to lane A.