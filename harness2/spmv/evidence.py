"""Summarize measured SpMV runs for the editor without cutting off matrices."""
from collections import Counter, defaultdict
from itertools import zip_longest

from .contracts import encode, read


def trajectory(run_dir, *, detail_budget):
    rows = read(run_dir / "score.json")["matrices"]
    summaries, groups = [], defaultdict(list)
    tool_outcomes = Counter()

    def example(kind, path, **fields):
        groups[kind].append({"kind": kind, "matrix_id": matrix_id,
                             "receipt": path.relative_to(run_dir).as_posix(), **fields})

    for row in rows:
        matrix_id = row["matrix_id"]
        folder = run_dir / "matrices" / matrix_id
        outcomes, profiles = Counter(), Counter()
        if (folder / "routing.json").is_file():
            signals = read(folder / "routing.json")
        else:
            signals = None
        tools = Counter()
        for path in sorted(folder.glob("tool-calls/*.json")):
            step = read(path)
            args = step["arguments"]
            role = args.get("role") if isinstance(args, dict) else None
            tool = role if step["tool"] == "delegate" and isinstance(role, str) else step["tool"]
            status = step["result"]["status"]
            tools[tool] += 1
            tool_outcomes[(tool, status)] += 1
            example("tool_call", path, tool=tool, status=status, remaining=step["result"]["remaining"])
        for path in sorted(folder.glob("coder-*/slot-issued.json")):
            feedback = path.with_name("feedback.json")
            if not feedback.is_file():
                outcomes["no_feedback"] += 1
                example("no_feedback", path)
                continue
            data = read(feedback)
            kind = data.get("failure_stage") or data["status"]
            if data.get("improved"):
                kind = "improved"
            outcomes[kind] += 1
            example(kind, feedback, slot=data["slot"], solve_ms=data.get("solve_ms"),
                    incumbent_ms=data.get("incumbent_ms"), error=(data.get("error") or "")[:320])
        for path in sorted(folder.glob("*/artifact-failed.json")):
            if path.parent.name.startswith(("planner-", "diagnostician-", "coordinator")):
                outcomes["aux_artifact_failed"] += 1
                example("aux_artifact_failed", path, role=path.parent.name, error=read(path)["error"][:320])
        for path in sorted(folder.glob("qualification-*/decision.json")):
            decision = read(path)
            kind = "qualification_passed" if decision["passed"] else "qualification_failed"
            outcomes[kind] += 1
            if not decision["passed"]:
                example(kind, path, source_sha256=decision["source_sha256"])
        for path in sorted(folder.rglob("profile-evidence.json")):
            profile = read(path)
            if "evidence_id" not in profile:
                profiles["unavailable"] += 1
                continue
            profiles["available"] += 1
            fields = ("Launch ID", "Metric Name", "Metric Value", "Metric Unit")
            counters = [{key: counter[key] for key in fields if key in counter}
                        for counter in profile["counters"][:6]]
            example("ncu", path, source_sha256=profile["source_sha256"],
                    evidence_id=profile["evidence_id"], counters=counters)
        summaries.append({"matrix_id": matrix_id, "signals": signals, "outcomes": dict(outcomes),
                          "profiles": dict(profiles), "tools": dict(tools)})

    # Each category gets a turn before any category gets a second example.
    priority = ("artifact_failed", "compile", "correctness", "sanitizer", "timing",
                "qualification_failed", "ncu", "improved", "aux_artifact_failed")
    order = dict.fromkeys((*priority, *sorted(groups)))
    examples, used = [], 0
    for batch in zip_longest(*(groups[kind] for kind in order)):
        for item in batch:
            if item is None:
                continue
            size = len(encode(item)) + 2
            if used + size <= detail_budget:
                examples.append(item)
                used += size
    return {"matrices": summaries, "examples": examples,
            "tool_outcomes": [{"tool": tool, "status": status, "count": count}
                              for (tool, status), count in sorted(tool_outcomes.items())],
            "examples_omitted": sum(len(items) for items in groups.values()) - len(examples)}
