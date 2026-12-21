"""Aggregate verified generated artifacts against a frozen baseline."""
import math
import statistics


def score(task, outcomes):
    if set(outcomes) - {case["matrix_id"] for case in task.cases}:
        raise ValueError("Unexpected matrix in rollout")
    results, times = [], []
    for case in task.cases:
        mid = case["matrix_id"]
        result = {"matrix_id": mid, **outcomes.get(mid, {"status": "incomplete"})}
        if result["matrix_id"] != mid:
            raise ValueError("Matrix mismatch")
        ms = result.get("solve_ms")
        result["baseline_ms"] = float(case["baseline"]["solve_ms"])
        result["speedup"] = None
        if result.get("correct") is True and ms is not None:
            if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid timing: {mid}")
            result["speedup"] = result["baseline_ms"] / ms
            times.append(result["speedup"])
        results.append(result)
    n, correct, timed = len(results), sum(r.get("correct") is True for r in results), len(times)
    complete = all(r["status"] != "incomplete" for r in results)
    return {"status": "complete" if complete else "incomplete", "task_digest": task.fingerprint,
            "baseline": task.baseline,
            "matrix_count": n, "correct_count": correct, "timed_count": timed,
            "correctness_rate": correct / n, "timing_coverage": timed / n,
            "geomean_speedup": statistics.geometric_mean(times) if complete and timed == n else None,
            "n_passed": correct, "n_criteria": n, "all_pass": correct == n, "matrices": results}


def beats(candidate, parent):
    if candidate["task_digest"] != parent["task_digest"]:
        raise ValueError("Cannot compare different task identities")
    value, before = candidate["geomean_speedup"], parent["geomean_speedup"]
    return (candidate["status"] == parent["status"] == "complete" and candidate["all_pass"]
            and candidate["timed_count"] == candidate["matrix_count"]
            and value is not None and before is not None and value > before)
