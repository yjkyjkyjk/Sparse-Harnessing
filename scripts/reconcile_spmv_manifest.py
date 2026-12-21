#!/usr/bin/env python3
"""Match SuiteSparse manifest structure to the coordinate counts in KernelPerf timings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    shape_counts: dict[str, Counter] = defaultdict(Counter)
    for path in sorted(args.results_root.glob("*-fp32.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if (row["backend_id"], row["dataset_id"], row["operator_id"], row["dtype"],
                    row["selection_role"], row["status"]) != (
                        "A100-SXM4-80GB", "suitesparse_all", "spmv.csr.fp32", "fp32", "candidate", "pass"):
                    continue
                shape_counts[row["matrix_id"]][tuple(int(row[key]) for key in ("rows", "cols", "nnz"))] += 1
    conflicts = {key: {str(shape): count for shape, count in values.items()}
                 for key, values in shape_counts.items() if len(values) != 1}
    updates = 0
    for item in manifest:
        key = item["matrix_id"]
        dims = shape_counts.get(key)
        if dims and key not in conflicts:
            rows, cols, nnz = next(iter(dims))
            if (item["rows"], item["cols"]) != (rows, cols):
                raise ValueError(f"Matrix dimension mismatch in {key}")
            if item["nnz"] != nnz:
                item["catalog_nnz"] = item["nnz"]
                item["nnz"] = nnz
                updates += 1
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest_count": len(manifest), "timed_count": len(shape_counts),
                      "nnz_reconciled": updates, "conflicts": conflicts}, indent=2))


if __name__ == "__main__":
    main()
