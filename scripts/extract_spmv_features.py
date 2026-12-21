#!/usr/bin/env python3
"""Extract deterministic structural features from a SuiteSparse Matrix Market manifest."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from pathlib import Path

import numpy as np
from scipy import io, sparse
from threadpoolctl import threadpool_limits

FEATURES = (
    "rows", "cols", "nnz", "log_rows", "log_cols", "log_nnz", "avg_row_length",
    "density", "aspect_ratio", "row_length_cv", "row_length_p50", "row_length_p90",
    "row_length_p95", "row_length_p99", "row_length_max", "row_length_max_over_mean",
    "empty_row_fraction", "row_length_gini", "row_length_skewness", "row_length_lag1_corr",
    "column_length_cv", "column_length_p50", "column_length_p95", "column_length_max",
    "column_length_max_over_mean", "empty_column_fraction", "diagonal_nnz_fraction",
    "mean_row_span_norm", "adjacent_row_jaccard_mean", "adjacent_row_jaccard_p90",
    "adjacent_pair_sample_count",
)



def matrix_file(roots: list[Path], item: dict, ambiguous: bool) -> Path:
    matrix_id = item["matrix_id"]
    name = matrix_id.rsplit("/", 1)[-1]
    directories = [matrix_id, item.get("local_dir") or matrix_id]
    if not ambiguous:
        directories.append(name)
    for directory in dict.fromkeys(directories):
        for root in roots:
            for filename in (f"{name}.mtx", f"{name}.mtx.gz", "matrix.mtx", "matrix.mtx.gz"):
                candidate = root / directory / filename
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(f"No unambiguous local Matrix Market file for {matrix_id}")


def read_matrix_market(source: Path):
    with threadpool_limits(limits=1):
        if source.suffix == ".gz":
            with gzip.open(source, "rb") as handle:
                matrix = io.mmread(handle)
        else:
            matrix = io.mmread(source)
    if not sparse.issparse(matrix):
        raise ValueError("Matrix Market array format is not supported")
    return matrix


def extract(source: Path, matrix_id: str, pair_limit: int) -> dict:
    # Retain coordinate counts for compatibility with prior structural CSVs.
    # For Jaccard, use unique column sets after symmetry expansion.
    coo = read_matrix_market(source)
    rows, cols = coo.shape
    effective_nnz = int(coo.nnz)
    if rows < 1 or cols < 1:
        raise ValueError("Empty dimensions")
    row = np.bincount(coo.row, minlength=rows).astype(np.float64, copy=False)
    col = np.bincount(coo.col, minlength=cols).astype(np.float64, copy=False)
    diagonal_nnz = int(np.count_nonzero(coo.row == coo.col))
    csr = coo.tocsr()
    del coo
    starts_at, ends_at = csr.indptr[:-1], csr.indptr[1:]
    active = ends_at > starts_at
    index = csr.indices
    mean_span = float(np.mean(index[ends_at[active] - 1] - index[starts_at[active]])) / (cols - 1) if cols > 1 and active.any() else 0.0
    pair_count = min(rows - 1, pair_limit)
    jaccard = []
    for slot in range(pair_count):
        i = (slot * (rows - 1)) // pair_count
        left, right = index[starts_at[i]:ends_at[i]], index[starts_at[i + 1]:ends_at[i + 1]]
        if not (left.size and right.size):
            jaccard.append(float(left.size == right.size))
        else:
            overlap = np.intersect1d(left, right, assume_unique=True).size
            jaccard.append(overlap / (left.size + right.size - overlap))
    del csr, index, starts_at, ends_at
    row_mean = float(row.mean())
    col_mean = float(col.mean())
    row_std = float(row.std())
    col_std = float(col.std())
    row_sorted = np.sort(row)

    def percentile(values: np.ndarray, q: float) -> float:
        position = (values.size - 1) * q / 100
        low, high = math.floor(position), math.ceil(position)
        return float(values[low] + (position - low) * (values[high] - values[low]))

    def gini(values: np.ndarray) -> float:
        total = float(values.sum())
        if total == 0:
            return 0.0
        n = values.size
        return float((2.0 * np.dot(np.arange(1, n + 1, dtype=np.float64), values) / (n * total)) - (n + 1) / n)

    col_sorted = np.sort(col)
    adjacent = np.sort(np.asarray(jaccard, dtype=np.float64))
    if rows > 1:
        left_lengths, right_lengths = row[:-1], row[1:]
        left_std, right_std = left_lengths.std(), right_lengths.std()
        lag_corr = float(np.corrcoef(left_lengths, right_lengths)[0, 1]) if left_std and right_std else 0.0
    else:
        lag_corr = 0.0
    row_skew = float((((row - row_mean) ** 3).mean() / row_std**3)) if row_std else 0.0
    record = {
        "matrix_id": matrix_id,
        "rows": rows,
        "cols": cols,
        "nnz": effective_nnz,
        "log_rows": math.log1p(rows),
        "log_cols": math.log1p(cols),
        "log_nnz": math.log1p(effective_nnz),
        "avg_row_length": row_mean,
        "density": effective_nnz / (rows * cols),
        "aspect_ratio": rows / cols,
        "row_length_cv": row_std / row_mean if row_mean else 0.0,
        "row_length_p50": percentile(row_sorted, 50),
        "row_length_p90": percentile(row_sorted, 90),
        "row_length_p95": percentile(row_sorted, 95),
        "row_length_p99": percentile(row_sorted, 99),
        "row_length_max": float(row.max()),
        "row_length_max_over_mean": float(row.max()) / row_mean if row_mean else 0.0,
        "empty_row_fraction": float(np.count_nonzero(row == 0)) / rows,
        "row_length_gini": gini(row_sorted),
        "row_length_skewness": row_skew,
        "row_length_lag1_corr": lag_corr,
        "column_length_cv": col_std / col_mean if col_mean else 0.0,
        "column_length_p50": percentile(col_sorted, 50),
        "column_length_p95": percentile(col_sorted, 95),
        "column_length_max": float(col.max()),
        "column_length_max_over_mean": float(col.max()) / col_mean if col_mean else 0.0,
        "empty_column_fraction": float(np.count_nonzero(col == 0)) / cols,
        "diagonal_nnz_fraction": diagonal_nnz / effective_nnz if effective_nnz else 0.0,
        "mean_row_span_norm": mean_span,
        "adjacent_row_jaccard_mean": float(adjacent.mean()) if adjacent.size else 0.0,
        "adjacent_row_jaccard_p90": percentile(adjacent, 90) if adjacent.size else 0.0,
        "adjacent_pair_sample_count": int(adjacent.size),
    }
    return record



def process(spec: dict, source: Path, pair_limit: int) -> dict:
    start = time.monotonic()
    try:
        result = extract(source, spec["matrix_id"], pair_limit)
        expected = (spec.get("rows"), spec.get("cols"), spec.get("nnz"))
        observed = (result["rows"], result["cols"], result["nnz"])
        if all(value is not None for value in expected) and observed != expected:
            raise ValueError(f"Data/manifest identity mismatch: {observed} != {expected}")
        return {**result, "matrix_file": str(source), "seconds": time.monotonic() - start}
    except Exception as exc:
        return {"matrix_id": spec["matrix_id"], "matrix_file": str(source), "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priority-csv", type=Path, help="Extract frozen baseline IDs first")
    parser.add_argument("--reuse", type=Path, help="Reuse prior features if matrix ID and dimensions match")
    parser.add_argument("--max-nnz", type=int, help="Defer oversized matrices for a separate run")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pair-samples", type=int, default=512)
    args = parser.parse_args()
    if min(args.workers, args.pair_samples) < 1:
        parser.error("workers and pair samples must be positive")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    names = Counter(item["matrix_id"].rsplit("/", 1)[-1] for item in manifest)
    priority = set()
    if args.priority_csv:
        with args.priority_csv.open(newline="", encoding="utf-8-sig") as stream:
            priority = {row["matrix"] for row in csv.DictReader(stream)}
    reuse = {}
    if args.reuse:
        with args.reuse.open(newline="", encoding="utf-8-sig") as stream:
            reuse = {row["matrix_id"]: row for row in csv.DictReader(stream)}
    retained = []
    phases = ([], [], [])
    failures = []
    for item in manifest:
        matrix_id = item["matrix_id"]
        name = matrix_id.rsplit("/", 1)[-1]
        previous = reuse.get(matrix_id)
        if previous and all(int(previous[key]) == item[key] for key in ("rows", "cols", "nnz")):
            retained.append(previous)
            continue
        if args.max_nnz is not None and item["nnz"] > args.max_nnz:
            failures.append({"matrix_id": matrix_id, "matrix_file": "", "error": "Deferred by --max-nnz"})
            continue
        try:
            source = matrix_file(args.matrix_root, item, names[name] > 1)
            phase = 0 if item["matrix_id"] in priority else 1 if item["nnz"] < 50_000_000 else 2
            phases[phase].append((item, source))
        except FileNotFoundError as exc:
            failures.append({"matrix_id": item["matrix_id"], "matrix_file": "", "error": str(exc)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    started = time.monotonic()
    with args.output.open("x", newline="", encoding="utf-8") as stream, args.output.with_suffix(".failures.csv").open("x", newline="", encoding="utf-8") as errors:
        writer = csv.DictWriter(stream, fieldnames=("matrix_id", *FEATURES, "matrix_file", "seconds"))
        failed = csv.DictWriter(errors, fieldnames=("matrix_id", "matrix_file", "error"))
        writer.writeheader()
        writer.writerows(retained)
        stream.flush()
        count = len(retained)
        failed.writeheader()
        failed.writerows(failures)
        errors.flush()
        num_failed = len(failures)
        for phase, pending in enumerate(phases):
            if not pending:
                continue
            workers = min(args.workers, 3 if phase == 2 else args.workers, len(pending))
            print(f"Phase {phase + 1}: {len(pending)} matrices, {workers} workers; {count} complete, {num_failed} unavailable", flush=True)
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(process, spec, source, args.pair_samples)
                           for spec, source in sorted(pending, key=lambda task: -task[0]["nnz"])]
                for future in as_completed(futures):
                    result = future.result()
                    if "error" in result:
                        failed.writerow(result)
                        errors.flush()
                        num_failed += 1
                    else:
                        writer.writerow(result)
                        stream.flush()
                        count += 1
                    if (count + num_failed) % 100 == 0:
                        print(f"{count} extracted, {num_failed} unavailable, {time.monotonic() - started:.1f}s", flush=True)
    print(f"Complete: {count}/{len(manifest)} extracted, {num_failed} unavailable in {time.monotonic() - started:.1f}s", flush=True)
    if not count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
