---
id: de-skip-finish-dedup
description: Merge skip_seq_contents/skip_map_contents with finish_seq(false)/finish_map(false) in de.rs
status: done
priority: 2
type: task
assignee: lane-b
created_at: 2026-11-30T20:33:59.787090613Z
updated_at: 2026-12-01T03:07:53.885413176Z
done_at: 2026-12-01T03:07:53.885413176Z
---
skip_seq_contents (de.rs:655-683) is line-identical to finish_seq started=false; same for map. skip_value container arms can call self.finish_seq(false)/finish_map(false) directly, removing ~24 duplicated lines and the risk of patching only one copy later. All private, no API change. Source: code-review-2026-11-30.md Q1.
2026-12-01: skip_value container arms now call finish_seq(false)/finish_map(false); the two duplicated bodies deleted. Commit b4d4f77.