#!/usr/bin/env python3
"""Collect hash-bound measurements of candidate SpMV layouts."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from extract_spmv_features import FEATURES, read_matrix_market


def padding(used, allocated):
    return round(1.0 - used / allocated, 6) if allocated else 0.0


def fixed_width(lengths, width, nnz):
    kept = int(np.minimum(lengths, width).sum())
    slots = int(lengths.size * width)
    return {"width": width, "slots": slots, "padding_fraction": padding(kept, slots),
            "remainder_fraction": round((nnz - kept) / nnz, 6) if nnz else 0.0}


def sell32(lengths, nnz, window):
    rounded = ((lengths.size + 31) // 32) * 32
    padded = np.pad(lengths, (0, rounded - lengths.size))
    if window > 32:
        bulk = rounded - rounded % window
        padded[:bulk].reshape(-1, window).sort(axis=1)
        padded[bulk:].sort()
    slots = int(padded.reshape(-1, 32).max(axis=1).sum()) * 32
    return {"slots": slots, "padding_fraction": padding(nnz, slots)}


def sampled_long_row_index_tiles(offsets, columns):
    """Estimate rebasing coverage within long rows at independent tile boundaries."""
    long_rows = np.flatnonzero(np.diff(offsets) >= 256)
    if not long_rows.size:
        return {}
    sampled_rows = long_rows[np.linspace(0, long_rows.size - 1, min(128, long_rows.size), dtype=np.int64)]
    ratios = {}
    for width in (32, 128, 256):
        tile_sizes, tile_spans = [], []
        for row in sampled_rows:
            start, end = int(offsets[row]), int(offsets[row + 1])
            tile_count = (end - start + width - 1) // width
            tiles = np.linspace(0, tile_count - 1, min(48, tile_count), dtype=np.int64)
            starts = start + tiles * width
            ends = np.minimum(starts + width, end)
            tile_sizes.extend(ends - starts)
            tile_spans.extend(columns[ends - 1] - columns[starts])
        sizes, spans = np.array(tile_sizes), np.array(tile_spans)
        work = int(sizes.sum())
        ratios[str(width)] = {"sampled_tiles": int(sizes.size), "sampled_nonzeros": work,
            "sampled_relative_index_nnz_fraction": {str(bits): round(int(sizes[spans < 2**bits].sum()) / work, 6)
                                                   for bits in (8, 16)}}
    return ratios


def column_locality(csr):
    """Measure contiguous row panels and sample adjacent row templates."""
    rows = csr.shape[0]
    columns = csr.indices
    offsets = csr.indptr
    boundaries = np.append(offsets[:-1:32], offsets[-1])
    panel_nnz = np.diff(boundaries)
    active = panel_nnz > 0
    starts = boundaries[:-1][active]
    work = panel_nnz[active]
    if starts.size:
        spans = np.maximum.reduceat(columns, starts) - np.minimum.reduceat(columns, starts)
        relative_indices = {str(bits): round(int(work[spans < 2**bits].sum()) / csr.nnz, 6)
                            for bits in (8, 16)}
        panels = np.linspace(0, starts.size - 1, min(256, starts.size), dtype=np.int64)
        sampled_work = int(work[panels].sum())
        unique_reads = sum(np.unique(columns[starts[i]:starts[i] + work[i]]).size for i in panels)
        reuse = round(sampled_work / unique_reads, 6)
    else:
        relative_indices, reuse = {"8": 0.0, "16": 0.0}, None
    panel_cache = {}
    for width in (64, 128, 256):
        boundaries = np.append(offsets[:-1:width], offsets[-1])
        panel_sizes = np.diff(boundaries)
        panels = np.flatnonzero(panel_sizes)
        sample_indices = np.linspace(0, panels.size - 1, min(192, panels.size), dtype=np.int64)
        sample = panels[sample_indices]
        if not sample.size:
            continue
        distinct = np.array([np.unique(columns[boundaries[i]:boundaries[i + 1]]).size for i in sample])
        work = panel_sizes[sample]
        panel_cache[str(width)] = {"sample_count": int(sample.size),
            "nnz_per_distinct_x": round(int(work.sum()) / int(distinct.sum()), 6),
            "p90_distinct_x": int(np.quantile(distinct, 0.9, method="higher")),
            "work_in_panels_up_to_1024_distinct_x_fraction": round(int(work[distinct <= 1024].sum()) / int(work.sum()), 6),
            "work_in_panels_up_to_8192_distinct_x_fraction": round(int(work[distinct <= 8192].sum()) / int(work.sum()), 6)}
    pair_count = min(2048, rows - 1)
    equal_columns, equal_shape, comparable = 0, 0, 0
    if pair_count > 0:
        for row in np.linspace(0, rows - 2, pair_count, dtype=np.int64):
            left = columns[offsets[row]:offsets[row + 1]]
            right = columns[offsets[row + 1]:offsets[row + 2]]
            if left.size <= 1 or left.size != right.size:
                continue
            comparable += 1
            if np.array_equal(left, right):
                equal_columns += 1
                equal_shape += 1
            elif np.array_equal(left - left[0], right - right[0]):
                equal_shape += 1
    return {"panel32_relative_index_nnz_fraction": relative_indices,
            "sampled_panel32_nnz_per_distinct_x": reuse, "sampled_x_cache_panels": panel_cache,
            "sampled_long_row_index_tiles": sampled_long_row_index_tiles(offsets, columns),
            "sampled_adjacent_pairs": max(0, pair_count), "comparable_adjacent_pairs": comparable,
            "identical_column_pairs": equal_columns, "identical_or_translated_column_pairs": equal_shape}


def row_reuse(csr, *, include_values):
    """Measure reusable row work from exact columns, offsets, and optional FP32 weights."""
    offsets, columns = csr.indptr, csr.indices
    active = np.flatnonzero(np.diff(offsets))
    exhaustive = active.size <= 200_000 and csr.nnz <= 2_000_000
    selected = active if exhaustive else active[np.linspace(0, active.size - 1,
                                                            min(4096, active.size), dtype=np.int64)]
    absolute, translated, weighted = set(), set(), set()
    work = absolute_work = translated_work = weighted_work = 0
    for row in selected:
        start, end = offsets[row:row + 2]
        count = int(end - start)
        indices = columns[start:end]
        exact = indices.tobytes()
        shape = (indices - indices[0]).tobytes()
        work += count
        if exact not in absolute:
            absolute.add(exact)
            absolute_work += count
        if shape not in translated:
            translated.add(shape)
            translated_work += count
        if include_values:
            key = exact, csr.data[start:end].astype(np.float32, copy=False).tobytes()
            if key not in weighted:
                weighted.add(key)
                weighted_work += count
    return {"scope": "full" if exhaustive else "sampled", "rows": int(selected.size), "nonzeros": work,
            "repeated_absolute_column_work_fraction": padding(absolute_work, work),
            "repeated_translated_shape_work_fraction": padding(translated_work, work),
            **({"repeated_exact_weighted_work_fraction": padding(weighted_work, work)} if include_values else {})}


def layout_stats(csr):
    rows, cols = csr.shape
    nnz = csr.nnz
    lengths = np.diff(csr.indptr)
    row_indices = np.repeat(np.arange(rows, dtype=np.int64), lengths)
    columns = csr.indices.astype(np.int64, copy=False)
    offsets, counts = np.unique(columns - row_indices, return_counts=True)
    # Separate padding beyond matrix boundaries from holes within each diagonal.
    valid_positions = np.maximum(0, np.minimum(rows, cols - offsets) - np.maximum(0, -offsets))
    largest = np.argsort(counts)[-8:][::-1]
    diagonal = {"offset_count": int(offsets.size), "full_stride_slots": int(rows * offsets.size),
                "padding_fraction": padding(nnz, rows * offsets.size),
                "within_diagonal_hole_fraction": padding(nnz, int(valid_positions.sum())),
                "top_offsets": [{"offset": int(offsets[i]), "entries": int(counts[i]),
                                 "valid_positions": int(valid_positions[i])} for i in largest],
                "top8_nnz_fraction": round(int(counts[largest].sum()) / nnz, 6) if nnz else 0.0}
    blocks = {}
    for size in (2, 4, 8, 16):
        block_cols = (cols + size - 1) // size
        occupied = np.unique((row_indices // size) * block_cols + columns // size).size
        slots = occupied * size * size
        blocks[str(size)] = {"blocks": occupied, "slots": slots, "padding_fraction": padding(nnz, slots)}
    typical_lengths, frequency = np.unique(lengths, return_counts=True)
    common = np.argsort(frequency)[-8:][::-1]
    nnz_by_length = typical_lengths.astype(np.int64) * frequency
    work_by_degree = {}
    lower = 0
    for label, upper in (("1-4", 4), ("5-16", 16), ("17-64", 64), ("65-256", 256), ("257+", int(lengths.max()))):
        selected = (typical_lengths > lower) & (typical_lengths <= upper)
        work_by_degree[label] = {"rows": int(frequency[selected].sum()),
                                 "nnz_fraction": round(int(nnz_by_length[selected].sum()) / nnz, 6) if nnz else 0.0}
        lower = upper
    return {"effective_nnz": int(nnz), "dia": diagonal, "ell": fixed_width(lengths, int(lengths.max()), nnz),
            "ell_prefix": {str(width): fixed_width(lengths, width, nnz) for width in (2, 4, 8, 16, 32)},
            "sell32": {str(window): sell32(lengths, nnz, window) for window in (32, 128, 512)},
            "bsr": blocks, "work_by_row_degree": work_by_degree, "column_locality": column_locality(csr),
            "common_row_lengths": [{"length": int(typical_lengths[i]), "rows": int(frequency[i])} for i in common],
            "index16_possible": cols <= 65536}


def collect(job):
    case, root, prior = job
    path = root / case["input_ref"]
    with path.open("rb") as stream:
        field = stream.readline().lower().split()[3].decode("ascii")
        stream.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        actual_hash = digest.hexdigest()
    if actual_hash != case["matrix_sha256"]:
        raise ValueError(f"Matrix hash mismatch: {case['matrix_id']}")
    csr = read_matrix_market(path).tocsr()
    if csr.shape != (case["rows"], case["cols"]):
        raise ValueError(f"Matrix dimensions changed: {case['matrix_id']}")
    layout = layout_stats(csr)
    layout["row_reuse"] = row_reuse(csr, include_values=field != "pattern")
    if field == "pattern":
        values = {"distribution": "synthetic_random", "source_field": field}
    else:
        # Predicates are confirmed independently from the CSR supplied to each prepare call.
        values32 = csr.data.astype(np.float32)
        vals, counts = np.unique(values32.view(np.uint32), return_counts=True)
        values = {"source_field": field, "distinct_fp32_bit_patterns": int(vals.size),
                  "plus_minus_one_fraction": round(float(np.mean(np.abs(values32) == 1)), 6) if vals.size else 0.0,
                  "largest_value_fraction": round(int(counts.max()) / csr.nnz, 6) if vals.size else 0.0}
    features = {k: float(prior[k]) for k in FEATURES if prior.get(k)}
    features.update(layout=layout, value_stats=values)
    return case["matrix_id"], {"matrix_sha256": actual_hash, "features": features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--structural-csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    prior = {}
    if args.structural_csv:
        with args.structural_csv.open(newline="", encoding="utf-8-sig") as stream:
            prior = {item["matrix_id"]: item for item in csv.DictReader(stream)}
    jobs = [(case, args.matrix_root, prior.get(case["matrix_id"], {})) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        result = dict(workers.map(collect, jobs))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"schema": 1, "rows": result}, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(f"Bound layout features for {len(result)} matrices", flush=True)


if __name__ == "__main__":
    main()
