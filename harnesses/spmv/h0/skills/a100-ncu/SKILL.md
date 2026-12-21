---
name: a100-ncu
description: Interpret same-source A100 profiling counters for SpMV.
---

Match evidence to the source SHA-256 and the individual kernel launch. Distinguish the measured candidate from the incumbent when they differ. Compare the whole solve with uninstrumented timing.

- Inspect grid size, waves, and active warps together when latency seems dominated by small launches, uneven work, or resource pressure.
- Compare DRAM throughput with memory transactions and register use. High throughput can justify reducing bytes. Low throughput can arise from underfill, gather dependencies, or poor access efficiency. Choose a counter that can distinguish the current alternatives.
- Inspect the complete launch sequence for split-row implementations. Initialization or merging can dominate the total even when the main kernel looks efficient.

Turn a counter observation into a falsifiable change and an expected measurement. If matching counters are unavailable, use the measured verdict and structural evidence and mark performance explanations as hypotheses.
