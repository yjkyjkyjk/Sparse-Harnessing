# Coordinator tool reference

OpenCode exposes these tools and their argument schemas from the local `qiwu` MCP server.

- `qiwu_delegate` requires `role`, `brief`, and `evidence_ids`. The supported role names are `planner`, `coder`, and `diagnostician`. Write a focused brief of at most 4,000 characters and pass up to 12 evidence IDs from the current matrix. An empty list requests the standard matrix features only. The host rejects stale NCU IDs and checks the available slots before invoking a worker.
- `qiwu_profile_incumbent` takes `{}`. The host measures the initial CSR reference if needed and profiles the current incumbent. An `available` result provides an NCU `evidence_id`; the profiling result is cached for that source.

Read `remaining` for the role budgets. A valid Planner or Diagnostician response carries `artifact` and `evidence_id`. A Coder response carries the measured verdict (`status`, `correct`, `solve_ms`, `improved`) and a feedback `evidence_id`. A stale-reference response names `stale_evidence_ids` and returns `active_ncu_evidence_id` (or null). Use `next_attempt_hint` when a Coder ran out of output tokens. The host compiles candidates, runs correctness checks before timing, and qualifies the final candidate. Use `failure_stage` and `error` to interpret a failed attempt.
