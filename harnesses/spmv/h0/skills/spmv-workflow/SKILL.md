---
name: spmv-workflow
description: Coordinate one matrix within the role budgets using measured candidate feedback.
---

Matrix evidence is inline and is injected into every worker automatically. After loading this skill, call Planner for slot one as your next action. Delegate the choice of layout to Planner. Keep the active NCU evidence ID, latest Coder feedback ID, and remaining role budgets. Defer profiling until a measured candidate exists and its counters would change the next plan. Use the live tool verdicts for decisions.

1. Before each Coder slot, ask Planner once for one executable strategy. Pass the latest feedback, a relevant diagnosis, and the current NCU ID when useful. Once Planner responds, delegate to Coder. If the plan is unavailable or malformed, give Coder one concrete fallback in the same slot.
2. Ask Coder to implement the plan or fallback. Pass the relevant plan and latest feedback. The host supplies the incumbent header. After an `output_limit` failure, choose a small change that fits a direct patch to the incumbent. Move to the next slot after each Coder verdict.
3. If another Coder slot remains and a returned source failed validation or did not improve, use one available auxiliary slot for diagnosis. Pass the affected candidate's feedback ID so the worker can inspect its source. For a missing artifact, use the failure message and Planner to choose a simpler next attempt.
4. When `improved` is true, drop the old NCU evidence immediately. Profile the new incumbent once when its counters can settle a specific layout, load-balance, or memory hypothesis and another Coder slot remains. Reuse a profile only for the same source. After two speed regressions with the same layout, try an independent layout or mapping while keeping the fastest measured source. On `invalid_request`, correct the named arguments before resubmitting. If a tool returns `paused`, end the matrix and let the host handle the pause.

Use all available Coder slots. Return one short JSON summary after the last verdict. The host selects and qualifies the final candidate.


## Allocate the Coder slots

- Read `budget.coder_slots` as the total for this task and reserve auxiliary calls for planning the remaining slots.
- Use the first slot for a compact implementation with high utilization on the most common work. Keep all row classes correct with a simple fallback. Pass Planner a specific performance hypothesis.
- Before slot three, test a distinct mapping or storage family if the first valid result is slower than 95% of baseline speed and no concrete correctness repair is pending. Treat two kernel launches, a gather, or a partial reduction as costs that must be earned by measured memory savings. Retain the fastest measured candidate throughout.
- When an incumbent beats the baseline, use the remaining slots to change one bottleneck at a time. If a variant regresses, return to the measured incumbent and choose a different change. A third attempt at a losing family requires a diagnosis identifying a new mechanism.
- Use the role's `search_history` to identify tested strategies and their timings. Pass explicit evidence IDs for the most useful result, the selected plan, and any fresh diagnosis. A proposed strategy may differ from the resulting implementation. Check the Coder rationale before classifying the attempt.

When `warm` evidence is present, use its measured time as the first comparison. If it already beats the baseline, plan one isolated refinement before considering a wider rewrite. If it trails the baseline, give the first slot a distinct implementation hypothesis while retaining the imported source until a measured candidate beats it.
