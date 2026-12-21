"""Apply Harness2's sequential INV, DOM and COMPOSE stages to measured SpMV rollouts."""
from difflib import unified_diff

from .contracts import positive, role_output, write_json
from .evaluator import Pause
from .harness import CORE_FILES, owner, validate
from .scoring import beats
from .runtime import budget

PROPOSALS = {
    "inv": "Improve how the agent works: workflow, output discipline, role handoffs and use of evidence or tools. "
           "The change should still make sense outside this SpMV task. Do not add sparse matrix rules. "
           "Edit skills/spmv-workflow/SKILL.md to change when the coordinator delegates roles, "
           "profiles the incumbent, and hands evidence to workers. Use the recorded tool calls and "
           "outcomes to justify changes. Keep the workflow within the role budgets.",
    "dom": "Improve what a sparse-operator practitioner knows: row structure, mapping and load balance, "
           "memory traffic, NCU interpretation, and safe value-dependent optimizations. Use measured evidence "
           "to state where each change applies. Use skills/spmv-patterns/patterns.json for independent feature thresholds. "
           "Do not change generic workflow or memorize individual matrices.",
}
OWNERS = {
    "inv": {"system_prompt", "guardrails", "tool_guidance", "workflow", "planner", "coder", "diagnostician"},
    "dom": {"system_prompt", "format_rules", "memory"},
}
EDIT_FORMAT = ("Return files as a map of Harness paths to complete replacement text, with notes explaining "
               "each choice and citing rollout IDs. Use null to remove an optional skill; use an empty map "
               "to keep the current parent. Preserve the always-on triggers for every retained skill. "
               "Never change the task, evaluator, ABI or budgets.")


def allowed(dimension, path):
    component = owner(path)
    if component == "skills":
        return path.startswith("skills/inv-") == (dimension == "inv")
    return component in OWNERS[dimension]


def patch(harness, dimension, files, *, touched=()):
    tree = dict(harness.files)
    for path, contents in files.items():
        permitted = path in touched if dimension == "compose" else allowed(dimension, path)
        if not permitted or not owner(path):
            raise ValueError(f"Path outside {dimension.upper()} edit scope: {path}")
        if contents is None:
            if path not in tree or path in CORE_FILES:
                raise ValueError(f"Only an existing optional skill can be removed: {path}")
            del tree[path]
        else:
            tree[path] = contents
    return validate(tree)


def summarize(adapter, rollout, result, trace_limit):
    return {
        "rollout": rollout.name,
        "baseline": result["baseline"],
        **{key: result[key] for key in ("status", "correctness_rate", "timing_coverage", "geomean_speedup")},
        "matrices": [{key: row.get(key) for key in
                      ("matrix_id", "status", "speedup", "error", "failure_code", "coder_slots")}
                     for row in result["matrices"]],
        "trajectory": adapter.trajectory(rollout, obs_trunc=trace_limit),
    }


def changes(before, after):
    return {path: "".join(unified_diff(before.files.get(path, "").splitlines(keepends=True),
                                      after.files.get(path, "").splitlines(keepends=True),
                                      fromfile=f"parent/{path}", tofile=f"candidate/{path}"))
            for path in sorted(before.files.keys() | after.files.keys())
            if before.files.get(path) != after.files.get(path)}


def round_summary(report):
    branches = {key: {"rollout": value["rollout"], "speedup": value["geomean_speedup"],
                      "correctness_rate": value["correctness_rate"], "paths": sorted(value["changes"])}
                for key, value in report["branches"].items()}
    confirmation = report.get("confirmation", {})
    return {"round": report["round"], "before": report["before"], "decision": report["decision"],
            "branches": branches, "confirmation_speedup": confirmation.get("geomean_speedup"),
            "composition_notes": report["composition"]["notes"][:1000]}


class ProposalError(ValueError):
    """The editor returned an invalid artifact, rather than a transport fault."""


def edit(editor, role, folder, context):
    folder.mkdir()
    try:
        result = role_output(role, editor(role, folder, {**context, "evidence": {}}), {})
    except (SyntaxError, ValueError) as exc:
        raise ProposalError(f"Invalid {role.upper()} output: {exc}") from exc
    write_json(folder / "proposal.json", result)
    return result


def ordinary_incomplete(result):
    missing = [row for row in result["matrices"] if row["status"] == "incomplete"]
    return bool(missing) and all(row.get("failure_code") == "coder_budget_underused" for row in missing)


def search(adapter, initial, editor, dest, *, rounds=3, parent_run_id=None, continue_invalid=False,
           require_complete_rollouts=False, expected_coder_slots=None):
    positive(rounds, "rounds")
    if initial.empty:
        raise ValueError("The empty baseline is frozen")
    dest.mkdir(parents=True, exist_ok=False)
    task_id = adapter.task.id
    runtime = getattr(adapter, "runtime", None)

    def check_budget(candidate):
        if runtime is not None:
            return budget(candidate, runtime.attempts, runtime.auxiliary)
        return None

    parent, decisions, touched = initial, [], set()
    parent_path = dest / "h0"
    parent.write(parent_path)
    base_dir = adapter.execute(task_id, parent_path, parent_run_id or f"{dest.name}-h0")
    before = adapter.score(base_dir, task_id)
    base = summarize(adapter, base_dir, before, 8_000)
    on_policy = base
    write_json(dest / "base.json", base)
    if before["status"] != "complete" or before["geomean_speedup"] is None:
        write_json(dest / "paused.json", {"reason": "Parent rollout has no full-suite timing"})
        return decisions
    measured = runtime.pattern_features if runtime is not None else {}
    features = []
    for case in adapter.task.cases:
        row = {key: case[key] for key in ("matrix_id", "rows", "cols", "nnz", "hints") if key in case}
        statistics = measured.get(case["matrix_id"], {})
        for key in ("layout", "value_stats"):
            if key in statistics:
                row[key] = statistics[key]
        features.append(row)

    for index in range(1, rounds + 1):
        folder = dest / f"round-{index:02d}"
        folder.mkdir()
        report = {"round": index, "before": before["geomean_speedup"], "parent_digest": parent.fingerprint,
                  "parent_rollout": on_policy["rollout"], "branches": {}, "accepted": False}
        context = {"round": index, "task_contract": adapter.task.prompt,
                   "current_rollout": on_policy, "history": [round_summary(item) for item in decisions]}
        if runtime is not None:
            context["role_budget"] = check_budget(parent)
        if on_policy is not base:
            context["initial_score"] = {key: base[key] for key in ("rollout", "geomean_speedup", "correctness_rate")}
        stage = "inv"
        try:
            candidates = {}
            for stage, instruction in PROPOSALS.items():
                proposal_context = {
                    **context, "task": instruction + " " + EDIT_FORMAT,
                    "current_harness": {path: body for path, body in parent.files.items() if allowed(stage, path)},
                    "allowed_components": sorted(OWNERS[stage]),
                    "existing_skill_paths": sorted(path for path in parent.files if owner(path) == "skills"),
                    "skill_rule": "Use skills/inv-<name>/SKILL.md." if stage == "inv"
                    else "Use skills/<name>/SKILL.md for domain skills, without the inv- prefix.",
                    **({"matrix_features": features} if stage == "dom" else {}),
                }
                try:
                    result = edit(editor, stage, folder / stage, proposal_context)
                    candidate = patch(parent, stage, result["files"])
                    check_budget(candidate)
                    candidates[stage] = (candidate, result["notes"], None)
                except ValueError as exc:
                    if require_complete_rollouts:
                        raise Pause(f"{stage.upper()} proposal is invalid; strict mode blocks the next stage") from exc
                    if not continue_invalid:
                        raise
                    write_json(folder / stage / "rejected.json", {"reason": str(exc)})
                    candidates[stage] = (parent, "Invalid proposal; retained parent.", str(exc))

            for stage, (candidate, notes, rejection) in candidates.items():
                path = folder / stage / "harness"
                candidate.write(path)
                diff = changes(parent, candidate)
                if diff:
                    rollout = adapter.execute(task_id, path, f"{dest.name}-{index}-{stage}")
                    summary = summarize(adapter, rollout, adapter.score(rollout, task_id), 6_000)
                    evaluation = "measured"
                else:
                    summary = {key: on_policy[key] for key in ("rollout", "baseline", "status", "correctness_rate",
                                                              "timing_coverage", "geomean_speedup")}
                    evaluation = "rejected_proposal" if rejection else "reused_parent"
                report["branches"][stage] = {**summary, "evaluation": evaluation, "notes": notes,
                                              "changes": diff, "harness_digest": candidate.fingerprint,
                                              **({"rejection": rejection} if rejection else {})}
                full_slots = (expected_coder_slots is None or
                              all(row.get("coder_slots") == expected_coder_slots for row in summary.get("matrices", [])))
                complete = summary["status"] == "complete" and full_slots
                if not complete:
                    if require_complete_rollouts:
                        report["branches"][stage]["evaluation"] = "incomplete_rollout"
                        raise Pause(f"{stage.upper()} rollout must pass every matrix and use all "
                                    f"{expected_coder_slots} Coder slots per matrix")
                    if summary["status"] == "incomplete":
                        if not (continue_invalid and ordinary_incomplete(summary)):
                            raise Pause(f"{stage.upper()} rollout did not complete")
                        report["branches"][stage]["evaluation"] = "underused_budget"
                        continue
                    raise Pause(f"{stage.upper()} rollout did not use the full Coder budget")
                touched.update(diff)

            stage = "compose"
            eligible = {key: branch for key, branch in report["branches"].items()
                        if branch["evaluation"] not in {"rejected_proposal", "underused_budget"}}
            if any(branch["changes"] for branch in eligible.values()):
                composition_context = {
                    **context, "task": "Compose a single checkpoint using measured branches and prior rounds. "
                        "A branch marked reused_parent has no new experiment. Keep, revise or drop specific "
                        "changes and resolve overlap explicitly. An edit can help in combination even if its "
                        "branch did not improve alone. Cite correctness and speed evidence. " + EDIT_FORMAT,
                    "branches": eligible, "eligible_paths": sorted(touched),
                    "excluded_branches": sorted(set(report["branches"]) - set(eligible)),
                    "current_harness": {path: parent.files[path] for path in sorted(touched) if path in parent.files},
                }
                try:
                    result = edit(editor, stage, folder / stage, composition_context)
                    combined = patch(parent, stage, result["files"], touched=touched)
                    check_budget(combined)
                except ValueError as exc:
                    if require_complete_rollouts:
                        raise Pause(f"{stage.upper()} proposal is invalid; strict mode blocks the next stage") from exc
                    if not continue_invalid:
                        raise
                    write_json(folder / stage / "rejected.json", {"reason": str(exc)})
                    combined = parent
                    result = {"notes": "Invalid composition; retained parent.", "rejected": str(exc)}
            else:
                combined = parent
                result = {"notes": "No eligible changed proposal. Composition was skipped."}
            report["composition"] = {"notes": result["notes"], "changes": changes(parent, combined),
                                     "harness_digest": combined.fingerprint,
                                     **({"rejection": result["rejected"]} if "rejected" in result else {})}
            final_path = folder / "combined"
            combined.write(final_path)
            if combined.fingerprint != parent.fingerprint:
                stage = "confirmation"
                confirmation = adapter.execute(task_id, final_path, f"{dest.name}-{index}-confirmation")
                after = adapter.score(confirmation, task_id)
                report["confirmation"] = summarize(adapter, confirmation, after, 6_000)
                confirmation_full_slots = (expected_coder_slots is None or
                                           all(row.get("coder_slots") == expected_coder_slots
                                               for row in report["confirmation"].get("matrices", [])))
                if require_complete_rollouts and (after["status"] != "complete" or not confirmation_full_slots):
                    raise Pause("Confirmation rollout must pass every matrix and use the full Coder budget")
                if after["status"] == "incomplete" and not (continue_invalid and ordinary_incomplete(after)):
                    raise Pause("Confirmation rollout did not complete")
                report["accepted"] = beats(after, before)
                report["decision"] = "adopted" if report["accepted"] else "rolled_back"
                if report["accepted"]:
                    parent, before, on_policy = combined, after, report["confirmation"]
                    parent.write(dest / f"h{1 + sum(item['accepted'] for item in decisions)}")
            else:
                report["decision"] = "kept_parent"
        except (Pause, SyntaxError, ValueError) as exc:
            report.update(decision="paused", stage=stage, reason=str(exc))
            write_json(folder / "decision.json", report)
            write_json(dest / "paused.json", {"round": index, "stage": stage, "reason": str(exc)})
            break
        write_json(folder / "decision.json", report)
        decisions.append(report)
    write_json(dest / "experience.json", decisions)
    return decisions
