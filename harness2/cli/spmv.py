"""Compose the SpMV task, native OpenCode runner and trusted GPU worker."""
import argparse
import os
from pathlib import Path
import shutil
import sys

from ..benchmarks.spmv import SpmvAdapter
from ..config import env
from ..spmv.cli_runner import OpenCodeRunner
from ..spmv.contracts import ROOT, encode, load_task, name, read, write_json
from ..spmv.evaluator import A100Evaluator
from ..spmv.harness import WORKFLOW, load
from ..spmv.incumbents import load_catalog
from ..spmv.patterns import load_features
from ..spmv.runtime import DEFAULT_ATTEMPTS, DEFAULT_AUXILIARY, Runtime, budget
from ..spmv.search_policy import search


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=["spmv"], default="spmv")
    parser.add_argument("action", choices=["check", "run", "search"])
    parser.add_argument("--task", type=Path, default=ROOT / "configs/spmv/handoff25.json")
    parser.add_argument("--harness", type=Path, default=ROOT / "harnesses/spmv/h0")
    parser.add_argument("--batch-size", type=int, default=os.getenv("QIWU_MATRIX_BATCH_SIZE"))
    parser.add_argument("--pattern-features", type=Path, help="Matrix SHA-256 bound structural features")
    parser.add_argument("--opencode", default=os.getenv("QIWU_OPENCODE_BIN") or shutil.which("opencode"))
    parser.add_argument("--model", default=env("QIWU_SOLVER_MODEL", "opencode-go/deepseek-v4.1-flash"))
    parser.add_argument("--editor-model", default=env("QIWU_EDITOR_MODEL"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-id")
    parser.add_argument("--incumbent-catalog", type=Path,
                        help="Prior generated sources for a warm rollout; revalidated under the current task")
    parser.add_argument("--matrix-root", type=Path, default=os.getenv("QIWU_MATRIX_ROOT"))
    parser.add_argument("--attempts", type=int, default=int(os.getenv("QIWU_EXECUTION_ATTEMPTS", str(DEFAULT_ATTEMPTS))))
    parser.add_argument("--auxiliary", type=int, default=int(os.getenv("QIWU_AUXILIARY_SLOTS", str(DEFAULT_AUXILIARY))),
                        help="Shared Planner and Diagnostician slots per matrix")
    parser.add_argument("--complete-coder-budget", action="store_true",
                        help="Continue an early coordinator exit while Coder slots are unused")
    parser.add_argument("--resume-rollout", type=Path,
                        help="Continue only unused slots from a finished underused cold rollout")
    parser.add_argument("--extend-rollout", type=Path,
                        help="Continue a completed rollout with a larger Coder budget")
    parser.add_argument("--model-concurrency", type=int, default=int(os.getenv("QIWU_MODEL_CONCURRENCY", "25")))
    parser.add_argument("--steps", type=int, default=int(os.getenv("QIWU_OPENCODE_STEPS", "8")),
                        help="OpenCode step limit for worker and editor sessions")
    parser.add_argument("--rounds", type=int, default=3, help="Sequential INV/DOM/COMPOSE rounds")
    parser.add_argument("--continue-invalid-rounds", action="store_true",
                        help="Keep the parent for invalid editor artifacts and budget underuse")
    parser.add_argument("--require-complete-rollouts", action="store_true",
                        help="Block composition and later rounds until every matrix passes and uses all Coder slots")
    parser.add_argument("--parent-run-id", help="Reuse a completed rollout of the supplied initial Harness")
    parser.add_argument("--explain-workflow", action="store_true", help="Include the coordinator Skill in check output")
    args = parser.parse_args(argv)
    if args.explain_workflow and args.action != "check":
        parser.error("--explain-workflow is available with check")
    if args.parent_run_id is not None and args.action != "search":
        parser.error("--parent-run-id is available with search")
    task = load_task(args.task, batch_size=args.batch_size)
    harness = load(args.harness)
    if args.incumbent_catalog and (args.action != "run" or harness.empty):
        parser.error("--incumbent-catalog requires run with a nonempty Harness")
    if args.resume_rollout and args.extend_rollout:
        parser.error("--resume-rollout and --extend-rollout are mutually exclusive")
    if args.resume_rollout and (args.action != "run" or harness.empty or args.incumbent_catalog
                                or not args.complete_coder_budget):
        parser.error("--resume-rollout requires a cold run with --complete-coder-budget and a nonempty Harness")
    if args.extend_rollout and (args.action != "run" or harness.empty or args.incumbent_catalog
                                or not args.complete_coder_budget):
        parser.error("--extend-rollout requires run with --complete-coder-budget and a nonempty Harness")
    try:
        limits = budget(harness, args.attempts, args.auxiliary)
        features, features_sha = load_features(args.pattern_features, task.cases, harness.rules.get("format_tree"))
    except ValueError as exc:
        parser.error(str(exc))
    if args.action == "check":
        if args.opencode:
            OpenCodeRunner(args.opencode, args.model).preflight()
        print(encode({"task": task.id, "matrix_count": len(task.cases), "task_digest": task.fingerprint,
                      "baseline": task.baseline, "evaluation_profile": task.profile["id"],
                      "harness_digest": harness.fingerprint, "open_code_version_checked": bool(args.opencode),
                      "role_budget": limits,
                      **({"pattern_features_sha256": features_sha} if features_sha else {}),
                      **({"workflow_skill": harness.files.get(WORKFLOW)}
                         if args.explain_workflow else {})}))
        return 0
    if sys.platform != "linux" or not (args.run_id and args.matrix_root and args.opencode):
        parser.error("real runs require a Linux A100 host, --run-id, --matrix-root, and --opencode")
    runner = OpenCodeRunner(args.opencode, args.model, steps=args.steps)
    runner.preflight()
    evaluator = A100Evaluator(args.matrix_root, read(ROOT / "configs/spmv/a100-pool.json"))
    task = evaluator.preflight(task)
    try:
        incumbents, incumbent_catalog_sha = (load_catalog(args.incumbent_catalog, task)
                                             if args.incumbent_catalog else ({}, None))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(f"Invalid incumbent catalog: {exc}")
    runtime = Runtime(runner, evaluator, attempts=args.attempts, auxiliary=args.auxiliary,
                      concurrency=args.model_concurrency, pattern_features=features,
                      pattern_features_sha256=features_sha, incumbents=incumbents,
                      incumbent_catalog_sha256=incumbent_catalog_sha,
                      complete_coder_budget=args.complete_coder_budget, resume_rollout=args.resume_rollout,
                      extend_rollout=args.extend_rollout)
    adapter = SpmvAdapter(task, runtime, args.runs, base=args.harness)
    if args.action == "run":
        out = adapter.execute(task.id, args.harness, args.run_id)
        result = adapter.score(out, task.id)
        print(encode({key: result[key] for key in ("status", "baseline", "correctness_rate", "timing_coverage",
                                                   "geomean_speedup")}))
        return 0 if result["status"] == "complete" else 2
    editor_runner = OpenCodeRunner(args.opencode, args.editor_model or args.model, steps=args.steps)
    empty = load(ROOT / "harnesses/spmv/baseline-empty")

    def editor(role, dest, context):
        write_json(dest / "slot-issued.json", {"role": role, "model": editor_runner.model})
        return editor_runner(empty, role, context, None, dest)

    if args.parent_run_id is not None:
        parent = args.runs.resolve() / name(args.parent_run_id)
        if not adapter.delivered(parent):
            parser.error("--parent-run-id must identify a completed rollout")
    out = args.runs.resolve() / "search" / name(args.run_id)
    decisions = search(adapter, harness, editor, out, rounds=args.rounds, parent_run_id=args.parent_run_id,
                       continue_invalid=args.continue_invalid_rounds,
                       require_complete_rollouts=args.require_complete_rollouts,
                       expected_coder_slots=args.attempts if args.require_complete_rollouts else None)
    print(encode({"rounds_completed": len(decisions), "accepted": sum(d["accepted"] for d in decisions)}))
    return 0 if len(decisions) == args.rounds else 2


if __name__ == "__main__":
    sys.exit(main())
