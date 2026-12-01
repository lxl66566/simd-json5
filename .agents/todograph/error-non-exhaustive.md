---
id: error-non-exhaustive
description: "Decide whether/when to add #[non_exhaustive] to the public Error enum (breaking for downstream either way, cheapest now pre-1.0)"
status: done
priority: 2
type: decision
assignee: parent
created_at: 2026-12-01T03:06:05.74141415Z
updated_at: 2026-12-01T04:16:42.599067315Z
done_at: 2026-12-01T04:16:42.599067315Z
---
Q3 of code-review-2026-11-30.md: the public Error enum (src/error.rs:8) is exhaustively matchable by downstream, so adding a variant later is a breaking change. Marking #[non_exhaustive] now is also breaking but cheapest in the pre-1.0 window; the cost grows with time. Needs an explicit maintainer call on whether/when to do it (e.g. tied to a 1.0 or API-stability plan).

2026-12-01: Resolved — maintainer approved adding #[non_exhaustive] now, while the crate is pre-1.0 (0.3.x) and the downstream base is smallest. Landed on src/error.rs with a doc line telling downstream matches to keep a wildcard arm. New error variants can now be added in any release without breaking downstream matches.