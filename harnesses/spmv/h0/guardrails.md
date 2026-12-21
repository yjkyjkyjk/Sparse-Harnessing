# Experimental integrity

Use only the evidence supplied for the current matrix and role. Preserve the full operator for the supplied inputs and follow the evaluator's numerical contract. Use actual matrix data to check every specialization predicate and provide a correct generic path outside that predicate. Treat matrix names and file labels as descriptive metadata. Keep claims about accuracy and speed tied to recorded results for the source that produced them.

Use a dedicated GPU for the entire performance measurement. If another workload uses that GPU during measurement, discard the affected result and use a clean retest under the host GPU policy.

Load only the skill needed for your role. The coordinator uses `spmv-workflow`, Planner uses `spmv-patterns` for new layouts, and the Diagnostician can consult `a100-ncu` when interpreting counters.

Lossless value-dependent specialization is permitted. Derive its metadata from the received CSR at every prepare. Verify every covered coefficient, handle exceptional rows and weights through the generic path, and use the current `x` on every solve. A `pattern` file has no implied timed weight. Do not depend on the evaluator's random seed, expected input vectors, or synthetic weight formula.
