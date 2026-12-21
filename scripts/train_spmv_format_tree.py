#!/usr/bin/env python3
"""Train a held-out SpMV format-family decision tree from measured KernelPerf results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


FEATURES = (
    "rows", "cols", "nnz", "log_rows", "log_cols", "log_nnz", "avg_row_length", "density",
    "aspect_ratio", "row_length_cv", "row_length_p50", "row_length_p90", "row_length_p95",
    "row_length_p99", "row_length_max", "row_length_max_over_mean", "empty_row_fraction",
    "row_length_gini", "row_length_skewness", "row_length_lag1_corr", "column_length_cv",
    "column_length_p50", "column_length_p95", "column_length_max", "column_length_max_over_mean",
    "empty_column_fraction", "diagonal_nnz_fraction", "mean_row_span_norm",
    "adjacent_row_jaccard_mean", "adjacent_row_jaccard_p90", "adjacent_pair_sample_count",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def family(row: dict[str, str]) -> str:
    group = (row.get("candidate_group") or row.get("method_id") or "").strip().lower()
    base = (row.get("base_format") or "").strip().lower()
    if group == "cusparse":
        return f"cusparse-{base}" if base and base != "manual-selection" else "cusparse-auto"
    if "csr5" in group:
        return "csr5"
    if "csr-adaptive" in group:
        return "csr-adaptive"
    if "alphasparse" in group:
        return "alphasparse-csr"
    if "ghost-sell" in group:
        return "ghost-sell"
    value = re.sub(r"[^a-z0-9]+", "-", group).strip("-")
    return value or re.sub(r"[^a-z0-9]+", "-", base).strip("-") or "unknown"


def load_measurements(root: Path, backend: str, dataset: str, dtype: str, operator: str):
    by_format: dict[tuple[str, str], tuple[float, str]] = {}
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No result CSV files found under {root}")
    input_rows = 0
    rejected = Counter()
    for path in csv_files:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                input_rows += 1
                if row.get("backend_id") != backend or row.get("dataset_id") != dataset:
                    rejected["scope"] += 1
                    continue
                if row.get("dtype", "").lower() != dtype or row.get("operator_id") != operator:
                    rejected["precision_or_operator"] += 1
                    continue
                if row.get("selection_role", "candidate") != "candidate":
                    rejected["rollup_row"] += 1
                    continue
                status = (row.get("status") or "").strip().lower()
                if status not in {"pass", "passed", "success", "ok", "qualified"}:
                    rejected["failed_measurement"] += 1
                    continue
                matrix_id = (row.get("matrix_id") or "").strip()
                try:
                    solve_ms = float(row.get("solve_ms", ""))
                except (TypeError, ValueError):
                    rejected["invalid_timing"] += 1
                    continue
                if not matrix_id or not math.isfinite(solve_ms) or solve_ms <= 0:
                    rejected["invalid_timing"] += 1
                    continue
                label = family(row)
                key = (matrix_id, label)
                tie = row.get("configuration_id", "")
                previous = by_format.get(key)
                if previous is None or (solve_ms, tie) < previous:
                    by_format[key] = (solve_ms, tie)
    if not by_format:
        raise SystemExit("No passing A100 SpMV candidate measurements matched the requested scope")
    times: dict[str, dict[str, float]] = {}
    for (matrix_id, label), (solve_ms, _) in by_format.items():
        times.setdefault(matrix_id, {})[label] = solve_ms
    labels = {matrix_id: min(values, key=lambda label: (values[label], label)) for matrix_id, values in times.items()}
    return times, labels, {"csv_files": len(csv_files), "raw_rows": input_rows,
                           "candidate_matrix_format_rows": len(by_format), "rejected_rows": dict(rejected),
                           "source_files": [{"path": path.relative_to(root).as_posix(), "sha256": digest(path)}
                                            for path in csv_files]}


def load_frozen_baseline(path: Path) -> tuple[dict[str, tuple[float, str, str]], dict]:
    selected: dict[str, tuple[float, int, str, str]] = {}
    raw_rows = 0
    eligible_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            raw_rows += 1
            if row.get("status") != "pass":
                continue
            try:
                if int(row.get("pass_reps", "0")) != 6 or int(float(row.get("mismatches_max", "-1"))) != 0:
                    continue
                median_us = float(row.get("median_us", ""))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(median_us) or median_us <= 0:
                continue
            matrix_id = (row.get("matrix") or "").strip()
            if not matrix_id:
                continue
            eligible_rows += 1
            winner = 0 if row.get("is_archived_winner") == "1" else 1
            config = (row.get("format", ""), row.get("config", ""))
            candidate = (median_us, winner, *config)
            if matrix_id not in selected or candidate < selected[matrix_id]:
                selected[matrix_id] = candidate
    baseline = {matrix_id: (median_us / 1000.0, fmt, config)
                for matrix_id, (median_us, _, fmt, config) in selected.items()}
    receipt = {"sha256": digest(path), "raw_rows": raw_rows, "eligible_rows": eligible_rows,
               "matrix_count": len(baseline), "selection_rule": "pass, six repetitions, zero mismatches, positive finite median_us; minimum median with archived-winner tie preference"}
    return baseline, receipt


def check_leaderboard_best(path: Path, times, backend: str, dataset: str, dtype: str, operator: str):
    """Verify the derived BEST against the same candidates used to build labels."""
    cu_best = {matrix: min(values) for matrix, families in times.items()
               if (values := [ms for name, ms in families.items() if name.startswith("cusparse-")])}
    counted = set()
    passed = set()
    configurations = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            matrix = row["matrix_id"]
            if matrix in counted or (row["backend_id"], row["dataset_id"], row["dtype"], row["operator_id"],
                                     row["method_id"], row["selection_role"]) != (
                    backend, dataset, dtype, operator, "cusparse-best", "best"):
                raise ValueError(f"invalid leaderboard BEST identity: {matrix}")
            counted.add(matrix)
            configurations.add(row["selected_from"])
            if row["status"] == "pass":
                passed.add(matrix)
                if matrix not in cu_best or not math.isclose(float(row["solve_ms"]), cu_best[matrix],
                                                              rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"leaderboard BEST disagrees with candidate family times: {matrix}")
    if passed != set(cu_best) or len(configurations) != 1:
        raise ValueError("leaderboard BEST coverage or configuration list disagrees with candidate pool")
    return {"sha256": digest(path), "matrix_count": len(counted), "passing": len(passed),
            "configuration_count": len(configurations.pop().split(","))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True,
                        help="Directory containing the unmodified KernelPerf per-candidate CSV exports")
    parser.add_argument("--baseline-csv", type=Path, required=True,
                        help="Frozen cusparse_100_configurations.csv; its exact 100 matrix IDs are held out")
    parser.add_argument("--leaderboard-best", type=Path,
                        help="Verify the same-input cuSPARSE BEST derived from the candidate exports")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", default="A100-SXM4-80GB")
    parser.add_argument("--dataset", default="suitesparse_all")
    parser.add_argument("--dtype", default="fp32")
    parser.add_argument("--operator", default="spmv.csr.fp32")
    parser.add_argument("--expected-matrices", type=int, default=2904)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    try:
        import numpy as np
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.tree import DecisionTreeClassifier, export_text
    except ImportError as exc:
        raise SystemExit("Install the optional research dependencies with: pip install -e .[research]") from exc

    with args.features.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(FEATURES) - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"Feature file is missing columns: {sorted(missing)}")
        feature_rows = {}
        for row in reader:
            values = []
            for name in FEATURES:
                try:
                    values.append(float(row[name]))
                except (TypeError, ValueError):
                    values.append(np.nan)
            feature_rows[row["matrix_id"]] = values
    baseline_times, baseline_receipt = load_frozen_baseline(args.baseline_csv)
    baseline_ids = set(baseline_times)
    times, labels, receipt = load_measurements(args.results_root, args.backend, args.dataset,
                                              args.dtype, args.operator)
    leaderboard_receipt = (check_leaderboard_best(args.leaderboard_best, times, args.backend,
                                                  args.dataset, args.dtype, args.operator)
                           if args.leaderboard_best else None)
    eligible = set(feature_rows) & set(labels)
    test_ids = sorted(baseline_ids & eligible)
    train_ids = sorted(eligible - baseline_ids)
    if not test_ids or not train_ids:
        raise SystemExit(f"Need labeled features in both train and held-out sets; train={len(train_ids)}, test={len(test_ids)}")
    x_train = np.asarray([feature_rows[matrix_id] for matrix_id in train_ids], dtype=np.float64)
    y_train = np.asarray([labels[matrix_id] for matrix_id in train_ids])
    x_test = np.asarray([feature_rows[matrix_id] for matrix_id in test_ids], dtype=np.float64)
    y_test = np.asarray([labels[matrix_id] for matrix_id in test_ids])

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("tree", DecisionTreeClassifier(class_weight="balanced", random_state=20261130)),
    ])
    counts = Counter(y_train)
    min_class_count = min(counts.values())
    if min_class_count >= 2:
        folds = min(5, min_class_count)
        search = GridSearchCV(
            pipeline,
            {"tree__max_depth": [2, 3, 4, 5, 6, 8, 10],
             "tree__min_samples_leaf": [2, 5, 10, 20, 40],
             "tree__criterion": ["gini", "entropy"],
             "tree__class_weight": [None, "balanced"]},
            scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
            cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=20261130),
            n_jobs=args.jobs,
            refit="accuracy",
        )
        search.fit(x_train, y_train)
        model = search.best_estimator_
        cv_info = {"folds": folds, "best_cv_accuracy": float(search.best_score_),
                   "selected_cv_balanced_accuracy": float(search.cv_results_["mean_test_balanced_accuracy"][search.best_index_]),
                   "best_parameters": search.best_params_}
    else:
        pipeline.set_params(tree__max_depth=5, tree__min_samples_leaf=max(2, len(train_ids) // 100))
        model = pipeline.fit(x_train, y_train)
        cv_info = {"folds": 0, "note": "CV tuning skipped because a training label has only one sample"}

    predicted = model.predict(x_test)
    majority_label = counts.most_common(1)[0][0]
    classes = sorted(set(y_test) | set(predicted))
    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        y_test, predicted, labels=classes, zero_division=0
    )
    per_class = {label: {"precision": float(per_class_precision[i]), "recall": float(per_class_recall[i]),
                         "f1": float(per_class_f1[i])} for i, label in enumerate(classes)}
    speedups, majority_speedups, oracle_speedups, regrets, same_archive_speedups = [], [], [], [], []
    prediction_rows = []
    for matrix_id, expected, actual in zip(test_ids, y_test, predicted):
        predicted_ms = times[matrix_id].get(str(actual))
        baseline_ms, baseline_format, baseline_config = baseline_times[matrix_id]
        oracle_ms = times[matrix_id][str(expected)]
        archive_cusparse_ms = min((time for label, time in times[matrix_id].items()
                                   if label.startswith("cusparse-")), default=None)
        if archive_cusparse_ms and predicted_ms:
            same_archive_speedups.append(archive_cusparse_ms / predicted_ms)
        majority_ms = times[matrix_id].get(majority_label)
        if majority_ms:
            majority_speedups.append(baseline_ms / majority_ms)
        oracle_speedups.append(baseline_ms / oracle_ms)
        speedup = baseline_ms / predicted_ms if baseline_ms and predicted_ms else None
        if speedup and math.isfinite(speedup):
            speedups.append(speedup)
            regrets.append(predicted_ms / oracle_ms)
        prediction_rows.append({"matrix_id": matrix_id, "actual_format": expected, "predicted_format": actual,
                                "prediction_correct": bool(expected == actual), "predicted_format_solve_ms": predicted_ms,
                                "fastest_format_solve_ms": oracle_ms, "archive_cusparse_best_solve_ms": archive_cusparse_ms,
                                "predicted_vs_fastest_latency_ratio": predicted_ms / oracle_ms if predicted_ms else None,
                                "speedup_vs_archive_cusparse_best": archive_cusparse_ms / predicted_ms if archive_cusparse_ms and predicted_ms else None,
                                "frozen_cusparse_best_solve_ms": baseline_ms, "baseline_format": baseline_format,
                                "baseline_config": baseline_config, "speedup_vs_frozen_cusparse_best": speedup})
    tree = model.named_steps["tree"]
    importance = sorted(({"feature": name, "importance": float(value)}
                         for name, value in zip(FEATURES, tree.feature_importances_)),
                        key=lambda row: (-row["importance"], row["feature"]))
    report = {
        "scope": {"backend": args.backend, "dataset": args.dataset, "dtype": args.dtype,
                  "operator": args.operator, "label_rule": "fastest passing measured format family per matrix; configs within family use minimum solve_ms",
                  "baseline_rule": "frozen cusparse_100_configurations.csv: status=pass, six repetitions, zero mismatches, minimum positive finite median_us, archived-winner tie preference",
                  "performance_interpretation": "oracle best measured configuration inside the predicted family per held-out matrix; an upper bound for family selection, not a fixed-config deployment score",
                  "expected_matrix_count": args.expected_matrices, "feature_rows": len(feature_rows),
                  "measured_labeled_matrices": len(eligible), "baseline_matrix_count": len(baseline_ids),
                  "baseline_holdout_tested": len(test_ids), "baseline_holdout_labeled_coverage": len(test_ids),
                  "baseline_holdout_unlabeled_matrices": len(baseline_ids) - len(test_ids),
                  "training_rows": len(train_ids), "training_coverage_of_expected": len(eligible) / args.expected_matrices},
        "measurement_ingest": receipt,
        "baseline_ingest": baseline_receipt,
        "same_workload_leaderboard_baseline": leaderboard_receipt,
        "frozen_crosscheck_caveat": "The frozen 100 uses stored symmetric coordinates; prefer same-workload leaderboard ratios.",
        "model_selection": cv_info,
        "heldout_baseline_100": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
            "majority_format": majority_label,
            "majority_format_accuracy": float(np.mean(y_test == majority_label)),
            "majority_format_speedup": float(math.exp(np.mean(np.log(majority_speedups)))) if majority_speedups else None,
            "majority_format_speedup_coverage": len(majority_speedups),
            "oracle_speedup": float(math.exp(np.mean(np.log(oracle_speedups)))),
            "geomean_latency_ratio_vs_best_measured_format": float(math.exp(np.mean(np.log(regrets)))) if regrets else None,
            "within_5pct_of_best_measured_format": sum(value <= 1.05 for value in regrets),
            "macro_f1": float(np.mean(per_class_f1)),
            "format_classes": per_class,
            "geomean_speedup_vs_frozen_cusparse_best": float(math.exp(np.mean(np.log(speedups)))) if speedups else None,
            "geomean_speedup_vs_archive_cusparse_best": float(math.exp(np.mean(np.log(same_archive_speedups)))) if same_archive_speedups else None,
            "archive_cusparse_speedup_coverage": len(same_archive_speedups),
            "speedup_coverage": len(speedups), "speedup_expected": len(baseline_ids),
            "matrices_faster_than_baseline": sum(value > 1.0 for value in speedups),
        },
        "feature_importance": importance,
        "training_format_counts": dict(sorted(counts.items())),
        "heldout_format_counts": dict(sorted(Counter(y_test).items())),
        "tree_depth": int(tree.get_depth()), "tree_leaf_count": int(tree.get_n_leaves()),
        "input_sha256": {"features": digest(args.features), "baseline_csv": digest(args.baseline_csv)},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    structure = tree.tree_
    def node(index):
        if structure.children_left[index] == structure.children_right[index]:
            return {"label": str(tree.classes_[np.argmax(structure.value[index])]),
                    "support": int(structure.n_node_samples[index])}
        return {"feature": FEATURES[structure.feature[index]], "threshold": float(structure.threshold[index]),
                "le": node(structure.children_left[index]), "gt": node(structure.children_right[index])}
    (args.output_dir / "format-tree.json").write_text(json.dumps({"schema": 1, "node": node(0)}, indent=2), encoding="utf-8")
    (args.output_dir / "tree_rules.txt").write_text(export_text(tree, feature_names=list(FEATURES), decimals=5),
                                                   encoding="utf-8")
    with (args.output_dir / "heldout_100_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(prediction_rows)
    print(json.dumps(report["heldout_baseline_100"], indent=2))


if __name__ == "__main__":
    main()
