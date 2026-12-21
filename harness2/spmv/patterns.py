"""Reduce measured matrix features to independent SpMV decision signals."""
import math
import re
import struct

from .contracts import positive, read, sha256

MAPPING_FRACTIONS = {"min_short_work", "min_long_work", "min_identical_pair_fraction", "min_relative_index_coverage"}
LAYOUT_LIMITS = {"max_padding", "max_ell_remainder", "min_dia_top8_coverage"}
LIMITS = {"short_row_p95_max", "long_tail_ratio", "local_column_span_percent", "small_dictionary_max"}


def finite(value):
    return type(value) in (float, int) and abs(value) <= 3.402823466e38 and math.isfinite(value)


def token(value, regex):
    return isinstance(value, str) and re.fullmatch(regex, value) is not None


def validate(rules):
    if not isinstance(rules, dict) or set(rules) - {"format_tree", "layout", "mapping"} != LIMITS:
        raise ValueError("Invalid patterns.json fields")
    for key in LIMITS:
        positive(rules[key], key)
    if rules["local_column_span_percent"] > 100:
        raise ValueError("local_column_span_percent cannot exceed 100")

    if "layout" in rules:
        layout = rules["layout"]
        if (not isinstance(layout, dict) or layout.keys() != LAYOUT_LIMITS
                or any(not finite(value) or not 0 <= value <= 1 for value in layout.values())):
            raise ValueError("Expected bounded layout preference thresholds")

    if "mapping" in rules:
        mapping = rules["mapping"]
        if (not isinstance(mapping, dict) or mapping.keys() != MAPPING_FRACTIONS | {"min_panel_x_reuse"}
                or any(not finite(mapping[key]) or not 0 < mapping[key] <= 1 for key in MAPPING_FRACTIONS)
                or not finite(mapping["min_panel_x_reuse"]) or mapping["min_panel_x_reuse"] < 1):
            raise ValueError("Expected bounded work and column locality thresholds")

    def node(value, level=0):
        if not isinstance(value, dict) or level > 16:
            raise ValueError("Invalid format tree node or depth")
        if value.keys() == {"label", "support"} and token(value["label"], r"[a-z][a-z0-9-]*"):
            positive(value["support"], "leaf support")
        elif (value.keys() == {"feature", "threshold", "le", "gt"}
              and token(value["feature"], r"[a-z][a-z0-9_]*") and finite(value["threshold"])):
            node(value["le"], level + 1)
            node(value["gt"], level + 1)
        else:
            raise ValueError("Invalid format tree split or leaf")

    if "format_tree" in rules:
        model = rules["format_tree"]
        if (not isinstance(model, dict) or model.keys() != {"source_sha256", "node"}
                or not token(model["source_sha256"], r"[a-f0-9]{64}")):
            raise ValueError("Invalid format tree provenance")
        node(model["node"])
    return rules


def recommendation(model, features):
    trail = []
    node = model["node"]
    while "feature" in node:
        key, threshold = node["feature"], node["threshold"]
        value = features.get(key)
        if not finite(value):
            raise ValueError(f"Missing or invalid format tree feature: {key}")
        # Match the float32 input conversion used by the fitted tree.
        value32 = struct.unpack("f", struct.pack("f", value))[0]
        branch = "le" if value32 <= threshold else "gt"
        trail.append({"feature": key, "value": value, "threshold": threshold, "branch": branch})
        node = node[branch]
    return {"format": node["label"], "training_leaf_support": node["support"], "path": trail,
            "interpretation": "Measured format-family prior; validate the generated implementation independently."}


def load_features(path, cases, model):
    if path is None:
        if model is not None:
            raise ValueError("The format tree requires hash-bound --pattern-features")
        return {}, None
    payload = read(path)
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, dict) or payload.get("schema") != 1:
        raise ValueError("Invalid pattern feature snapshot")
    selected = {}
    for case in cases:
        mid = case["matrix_id"]
        row = rows.get(mid)
        if (not isinstance(row, dict) or row.get("matrix_sha256") != case["matrix_sha256"]
                or not isinstance(row.get("features"), dict)):
            raise ValueError(f"Unbound pattern feature row: {mid}")
        selected[mid] = row["features"]
        if model is not None:
            recommendation(model, row["features"])
    return selected, sha256(path)


def classify(case, rules, features=None):
    hints = case.get("hints", {})
    p95, longest = hints.get("row_length_p95"), hints.get("max_row_nnz")
    span = hints.get("row_column_span_p50")
    values_measured = (features or {}).get("value_stats", {})
    distinct = values_measured.get("distinct_fp32_bit_patterns", hints.get("distinct_fp32"))
    if hints.get("matrix_market_field", values_measured.get("source_field")) == "pattern":
        values = "synthetic_random"
    elif distinct is None or distinct == 0:
        values = "unknown"
    elif distinct == 1:
        values = "uniform"
    else:
        values = "small_dictionary" if distinct <= rules["small_dictionary_max"] else "general"
    signals = {
        "row_length": ("unknown" if p95 is None else
                       "short_p95" if p95 <= rules["short_row_p95_max"] else "nonshort_p95"),
        "load_balance": ("unknown" if p95 is None or longest is None else
                         "heavy_tail" if longest > p95 * rules["long_tail_ratio"] else "no_heavy_tail_detected"),
        "column_span_proxy": ("unknown" if span is None else
                              "narrow" if span * 100 <= case["cols"] * rules["local_column_span_percent"] else "wide"),
        "value_distribution": values,
    }
    layout = (features or {}).get("layout")
    if layout and "layout" in rules:
        limits = rules["layout"]
        candidates = {}
        for family in ("ell_prefix", "sell32", "bsr"):
            options = [key for key, stats in layout[family].items()
                       if stats["padding_fraction"] <= limits["max_padding"]
                       and stats.get("remainder_fraction", 0) <= limits["max_ell_remainder"]]
            if options:
                candidates[family] = options
        if layout["ell"]["padding_fraction"] <= limits["max_padding"]:
            candidates["ell"] = layout["ell"]["width"]
        if layout["dia"]["padding_fraction"] <= limits["max_padding"]:
            candidates["dia"] = "full"
        elif layout["dia"]["top8_nnz_fraction"] >= limits["min_dia_top8_coverage"]:
            candidates["dia"] = "dominant_offsets_with_csr_remainder"
        signals["low_overhead_layouts"] = candidates
    if layout and "mapping" in rules and "work_by_row_degree" in layout and "column_locality" in layout:
        limits = rules["mapping"]
        work = {key: item["nnz_fraction"] for key, item in layout["work_by_row_degree"].items()}
        locality = layout["column_locality"]
        matches = locality["identical_column_pairs"] / max(1, locality["sampled_adjacent_pairs"])
        signals["mapping_candidates"] = {
            "row_work": ("mostly_short" if work["1-4"] + work["5-16"] >= limits["min_short_work"] else
                         "mostly_long" if work["65-256"] + work["257+"] >= limits["min_long_work"] else "mixed"),
            "significant_column_template_reuse": matches >= limits["min_identical_pair_fraction"],
            "significant_panel_x_reuse": ((locality["sampled_panel32_nnz_per_distinct_x"] or 0)
                                          >= limits["min_panel_x_reuse"]),
            "relative_index_bits": [int(bits) for bits, coverage in locality["panel32_relative_index_nnz_fraction"].items()
                                    if coverage >= limits["min_relative_index_coverage"]],
        }
    if "format_tree" in rules:
        signals["format_recommendation"] = recommendation(rules["format_tree"], features or {})
    return signals
