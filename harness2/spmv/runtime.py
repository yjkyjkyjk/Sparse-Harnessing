"""Schedule independent matrix feedback loops with durable slot receipts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time

from .agent_tools import serve
from . import continuation
from .continuation import BudgetExtension, UnderusedRollout, measured_result
from .contracts import OutputLimit, digest, parse, positive, read, role_output, sha256, write_json
from .harness import ROLES, WORKFLOW_SKILL
from .evaluator import Pause, SEED
from .patterns import classify
from .scoring import score

DEFAULT_ATTEMPTS = 5
DEFAULT_AUXILIARY = 10


def budget(harness, attempts, auxiliary):
    positive(attempts, "attempts")
    if type(auxiliary) is not int or auxiliary < 0:
        raise ValueError("auxiliary must be nonnegative")
    return {"coder_slots": attempts, "worker_auxiliary_slots": 0 if harness.empty else auxiliary}


class ToolInputError(ValueError):
    """A coordinator request failed input checks before reaching a worker."""


def transport_failure(path):
    """Recognize a settled OpenCode connection refusal without retrying its issued slot."""
    events = Path(path) / "events.jsonl"
    if not events.is_file():
        return None
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = parse(line)
        except ValueError:
            continue
        if event.get("type") != "error":
            continue
        message = str(event.get("error", {}).get("data", {}).get("message", ""))
        if "Cannot connect to API" in message and any(token in message for token in ("ECONNREFUSED", "ETIMEDOUT")):
            return message[:1200]
    return None


class Runtime:
    def __init__(self, runner, evaluator, *, attempts=DEFAULT_ATTEMPTS, auxiliary=DEFAULT_AUXILIARY,
                 concurrency=25, seed=SEED, pattern_features=None, pattern_features_sha256=None,
                 incumbents=None, incumbent_catalog_sha256=None, complete_coder_budget=False,
                 resume_rollout=None, extend_rollout=None):
        self.runner, self.evaluator, self.seed = runner, evaluator, seed
        self.attempts = positive(attempts, "attempts")
        if type(auxiliary) is not int or auxiliary < 0:
            raise ValueError("auxiliary must be nonnegative")
        self.auxiliary = auxiliary
        self.concurrency = positive(concurrency, "model concurrency")
        self.llm = threading.BoundedSemaphore(self.concurrency)
        self.pattern_features = pattern_features or {}
        self.pattern_features_sha256 = pattern_features_sha256
        self.incumbents = incumbents or {}
        self.incumbent_catalog_sha256 = incumbent_catalog_sha256
        self.complete_coder_budget = complete_coder_budget
        if resume_rollout is not None and extend_rollout is not None:
            raise ValueError("resume_rollout and extend_rollout are mutually exclusive")
        self.resume_rollout = resume_rollout
        self.extend_rollout = extend_rollout

    def identity(self):
        catalog = ({"incumbent_catalog_sha256": self.incumbent_catalog_sha256}
                   if self.incumbent_catalog_sha256 else {})
        return {**catalog, "attempts": self.attempts, "auxiliary": self.auxiliary, "model_concurrency": self.concurrency,
                "model": getattr(self.runner, "model", None), "steps": getattr(self.runner, "steps", None),
                "coordinator_budget_exempt": True, "candidate_validation": "automatic",
                **({"complete_coder_budget": True} if self.complete_coder_budget else {}),
                "gpu_policy": getattr(self.evaluator, "policy", None),
                **({"pattern_features_sha256": self.pattern_features_sha256} if self.pattern_features_sha256 else {})}

    def execute(self, task, harness, dest):
        limits = budget(harness, self.attempts, self.auxiliary)
        stop = threading.Event()
        manifest = {"task_digest": task.fingerprint, "baseline": task.baseline,
                    "evaluation_profile": task.profile, "harness_digest": harness.fingerprint,
                    "runtime": self.identity(), "role_budget": limits}
        matrix_ids = [case["matrix_id"] for case in task.cases]
        archive = (BudgetExtension(self.extend_rollout, manifest, matrix_ids) if self.extend_rollout else
                   UnderusedRollout(self.resume_rollout, manifest, matrix_ids) if self.resume_rollout else None)
        write_json(dest / "manifest.json", manifest)
        if archive:
            inherited = {}
            for mid, row in archive.rows.items():
                counts = getattr(archive, "counts", {}).get(mid, {})
                inherited[mid] = {
                    "inherited_coder": counts.get("coder_slots", row.get("coder_slots", 0)),
                    "inherited_auxiliary": counts.get(
                        "auxiliary_slots", row.get("auxiliary_slots", row.get("planner_calls", 0)
                                                       + row.get("diagnostic_calls", 0))),
                    "archive_status": row["status"],
                }
            write_json(dest / "continuation.json", {"archive": str(archive.source),
                "mode": "budget_extension" if self.extend_rollout else "underused_resume", "matrices": inherited,
                **({"runtime_change": archive.runtime_change} if hasattr(archive, "runtime_change") else {})})
        harness.write(dest / "harness")
        started = time.monotonic()
        results = {}
        with ThreadPoolExecutor(max_workers=len(task.cases)) as pool:
            jobs = {pool.submit(self.matrix, task, harness, case, dest, stop, archive): case for case in task.cases}
            for future in as_completed(jobs):
                mid = jobs[future]["matrix_id"]
                try:
                    results[mid] = future.result()
                except Exception as exc:
                    stop.set()
                    results[mid] = {"status": "incomplete", "error": f"{type(exc).__name__}: {exc}"}
        summary = score(task, results)
        summary["elapsed_seconds"] = time.monotonic() - started
        write_json(dest / "submission.json", {mid: {k: r[k] for k in ("status", "source_sha256", "source") if k in r}
                   for mid, r in results.items()})
        write_json(dest / "score.json", summary)
        return dest

    def matrix(self, task, harness, case, run, stop, archive=None):
        dest = run / "matrices" / case["matrix_id"]
        archived = archive.restore(case["matrix_id"], dest) if archive else None
        cached_qualifications = (archive.qualification_results(case["matrix_id"])
                                 if archive is not None and hasattr(archive, "qualification_results") else {})
        if archived and archived["status"] == "qualified":
            return archived
        dest.mkdir(parents=True, exist_ok=archived is not None)
        state = {"interference_retests": 0}
        calls = dict.fromkeys(("coordinator", *ROLES), 0)
        candidates, history, evidence = {}, [], {}
        feedback_sources = {}
        active_profile, incumbent, best_eval, incumbent_ms = None, None, None, None
        profile_cache = {}
        seed_attempted = False
        key = {"task_digest": task.fingerprint, "matrix_digest": case["matrix_sha256"], "run_id": run.name}

        def publish(kind, value):
            ref = kind + ":" + digest({**key, "evidence": value})[:20]
            evidence[ref] = value
            return ref

        features = {k: case.get(k) for k in ("matrix_id", "rows", "cols", "nnz")}
        if not harness.empty:
            features["baseline_solve_ms"] = float(case["baseline"]["solve_ms"])
            features["hints"] = case.get("hints")
            measurements = self.pattern_features.get(case["matrix_id"], {})
            features["signals"] = classify(case, harness.rules, measurements)
            if measurements:
                features["measurements"] = measurements
            write_json(dest / "routing.json", features["signals"])
        feature_id = publish("features", features)

        def counts():
            return {"coder_slots": calls["coder"],
                    "auxiliary_slots": calls["planner"] + calls["diagnostician"],
                    "coordinator_calls": calls["coordinator"], "planner_calls": calls["planner"],
                    "diagnostic_calls": calls["diagnostician"]}

        def remaining():
            return {"coder_slots": self.attempts - calls["coder"],
                    "auxiliary_slots": 0 if harness.empty else self.auxiliary - counts()["auxiliary_slots"]}

        def halted():
            if stop.is_set() or (run / "STOP").exists():
                stop.set()
                raise Pause("Rollout paused")

        def ask(role, label, refs, extra, source=None, **options):
            halted()
            folder = dest / label
            folder.mkdir()
            visible = {ref: evidence[ref] for ref in refs}
            context = {"task": task.prompt, "matrix_id": case["matrix_id"], "role": role,
                       "evidence": visible, **extra}
            if not harness.empty and role in {"planner", "coder", "diagnostician"}:
                fields = ("slot", "status", "solve_ms", "incumbent_ms", "failure_stage", "improved")
                context["search_history"] = [
                    {**{field: evidence[ref][field] for field in fields},
                     "strategy": evidence[ref].get("strategy", ""),
                     "rationale": evidence[ref].get("rationale", "")[:350]}
                    for ref in history
                ]
            if source:
                context["feedback_source_sha256"] = sha256(source)
            write_json(folder / "slot-issued.json", {**key, "role": role, "slot": label})
            calls[role] += 1
            try:
                result = role_output(role, self.runner(harness, role, context, source, folder, **options), visible)
            except Pause as exc:
                if message := transport_failure(folder):
                    error = {"failure_stage": "transport", "error": message or str(exc)[:1000]}
                    write_json(folder / "artifact-failed.json", error)
                    return None, error
                stop.set()
                raise
            except (SyntaxError, ValueError) as exc:
                error = {"failure_stage": "output_limit" if isinstance(exc, OutputLimit) else "artifact",
                         "error": str(exc)[:1000]}
                write_json(folder / "artifact-failed.json", error)
                return None, error
            write_json(folder / "artifact.json", result)
            return result, None

        def profile():
            nonlocal seed_attempted, incumbent, incumbent_ms, best_eval, active_profile
            if not seed_attempted and incumbent is None:
                seed_attempted = True
                seed_build = dest / "seed"
                result = self.evaluator.evaluate(case, None, seed_build, state, stop)
                if result.get("correct") is True and result.get("solve_ms") is not None:
                    incumbent, incumbent_ms, best_eval = self.seed, result["solve_ms"], seed_build
            if best_eval is None:
                return {"status": "unavailable", "reason": "No measured incumbent"}
            source_digest = sha256(incumbent)
            if source_digest in profile_cache:
                return {**{field: value for field, value in profile_cache[source_digest].items() if field != "counters"},
                        "cached": True}
            folder = dest / "profiles" / source_digest
            result = self.evaluator.profile(case, best_eval, folder, state, stop)
            receipt = {"status": "unavailable", "source_sha256": source_digest, "incumbent_ms": incumbent_ms}
            if result.get("source_sha256") == source_digest and result.get("counters"):
                active_profile = publish("ncu", result)
                receipt.update(result, status="available", evidence_id=active_profile)
            profile_cache[source_digest] = receipt
            write_json(folder / "profile-evidence.json", receipt)
            return receipt

        def generate(refs, extra):
            nonlocal incumbent, incumbent_ms, best_eval, active_profile
            slot = calls["coder"] + 1
            label = f"coder-{slot:02d}"
            folder = dest / label
            context = {"slot": slot, **extra}
            repair = next((ref for ref in reversed(history) if ref in refs and ref in feedback_sources
                           and evidence[ref]["failure_stage"] in {"compile", "correctness", "sanitizer"}), None)
            candidate_source = feedback_sources[repair] if repair is not None and not harness.empty else None
            if candidate_source is not None:
                context["repair_source"] = {"file": "repair_candidate.cuh", "feedback_id": repair,
                                            "source_sha256": evidence[repair]["source_sha256"]}
            options = {"candidate_source": candidate_source} if candidate_source is not None else {}
            value, error = ask("coder", label, refs, context, incumbent, **options)
            outcome = {"status": "artifact_failed", "correct": False, **(error or {})}
            improved = False
            if value is not None:
                source = folder / "candidate.cuh"
                source.write_bytes(value["source"].encode())
                source_digest = sha256(source)
                evaluation = folder / "evaluation"
                if source_digest in candidates:
                    previous = candidates[source_digest]
                    outcome, evaluation = previous["result"], previous["evaluation"]
                else:
                    outcome = self.evaluator.evaluate(case, source, evaluation, state, stop)
                    if outcome.get("correct") is True and outcome.get("solve_ms") is not None:
                        candidates[source_digest] = {"result": outcome, "evaluation": evaluation, "source": source,
                                                     "source_sha256": source_digest}
                elapsed = outcome.get("solve_ms")
                if (outcome.get("correct") is True and elapsed is not None and
                        (incumbent_ms is None or elapsed < incumbent_ms)):
                    incumbent, incumbent_ms, best_eval = source, elapsed, evaluation
                    active_profile, improved = None, True
            feedback = {"slot": slot, "status": outcome["status"], "correct": outcome.get("correct") is True,
                        "solve_ms": outcome.get("solve_ms"), "incumbent_ms": incumbent_ms, "improved": improved,
                        "failure_stage": outcome.get("failure_stage"), "error": str(outcome.get("error") or "")[:1200]}
            if value is not None:
                feedback.update(source_sha256=source_digest, rationale=value["rationale"])
            if not harness.empty:
                plan = next((evidence[ref]["strategy"] for ref in refs if ref.startswith("planner:")), None)
                feedback["strategy"] = (plan or extra.get("brief", ""))[:500]
            if outcome.get("failure_stage") == "output_limit":
                feedback["next_attempt_hint"] = (
                    "No source was returned. Ask for one small change to the incumbent and emit the complete header "
                    "as soon as the relevant source is read. Avoid re-exploring alternatives in Coder."
                )
            ref = publish("feedback", feedback)
            if value is not None:
                feedback_sources[ref] = source
            history.append(ref)
            write_json(folder / "feedback.json", feedback)
            return {**feedback, "evidence_id": ref}

        def delegate(args):
            if not isinstance(args, dict) or args.keys() != {"role", "brief", "evidence_ids"}:
                raise ToolInputError("Expected role, brief and evidence_ids")
            role, brief, refs = args["role"], args["brief"], args["evidence_ids"]
            if role not in ROLES or not isinstance(brief, str) or len(brief) > 4000 or "\x00" in brief:
                raise ToolInputError("Invalid role or brief")
            if not isinstance(refs, list) or len(refs) > 12 or any(not isinstance(ref, str) or ref not in evidence for ref in refs):
                raise ToolInputError("Use only evidence IDs returned by this matrix")
            stale = [ref for ref in refs if ref.startswith("ncu:") and ref != active_profile]
            if stale:
                return {"status": "invalid_request", "error": "NCU evidence no longer matches the incumbent",
                        "stale_evidence_ids": stale, "active_ncu_evidence_id": active_profile}
            cap = "coder_slots" if role == "coder" else "auxiliary_slots"
            if remaining()[cap] <= 0:
                return {"status": "budget_exhausted", "role": role}
            refs = list(dict.fromkeys([feature_id, *([warm_ref] if warm_ref else []), *refs]))
            payload = {"brief": brief, "incumbent_solve_ms": incumbent_ms}
            if role == "coder":
                return generate(refs, payload)
            if role == "planner":
                payload["next_coder_slot"] = calls["coder"] + 1
            label = f"{role}-{calls[role] + 1:02d}"
            if role == "diagnostician":
                latest_feedback = next((ref for ref in reversed(history) if ref in refs), None)
                candidate = feedback_sources.get(latest_feedback)
                options = {}
                if candidate is not None:
                    same_as_incumbent = (incumbent is not None and
                                         evidence[latest_feedback]["source_sha256"] == sha256(incumbent))
                    payload["diagnostic_source"] = "incumbent.cuh" if same_as_incumbent else "diagnostic_candidate.cuh"
                    if not same_as_incumbent:
                        options["candidate_source"] = candidate
                value, error = ask(role, label, refs, payload, incumbent, **options)
            else:
                value, error = ask(role, label, refs, payload)
            if value is None:
                return {"status": "artifact_failed", **error}
            ref = publish(role, value)
            return {"status": "ready", "evidence_id": ref, "artifact": value}

        tool_index = 0
        failure = None
        if archived:
            calls.update(coordinator=archived["coordinator_calls"], coder=archived["coder_slots"],
                         planner=archived["planner_calls"], diagnostician=archived["diagnostic_calls"])
            state["interference_retests"] = archived["interference_retests"]
            if archived.get("last_interference_gpu"):
                state["last_interference_gpu"] = archived["last_interference_gpu"]
            state["inherited_coder_slots"] = calls["coder"]
            skips = [int(path.stem) for path in (dest / "tool-calls").glob("*.json")]
            tool_index = max(skips, default=0)
            seed_build = dest / "seed"
            seed_attempted = seed_build.exists()
            if seed_attempted and (result := measured_result(seed_build, self.seed)):
                incumbent, incumbent_ms, best_eval = self.seed, result["solve_ms"], seed_build
            for slot in range(1, calls["coder"] + 1):
                folder = dest / f"coder-{slot:02d}"
                feedback_path = folder / "feedback.json"
                if not feedback_path.is_file():
                    pending = getattr(archive, "pending_candidates", {}).get(case["matrix_id"], {}).get(folder.name)
                    source = folder / "candidate.cuh"
                    if pending is None or not source.is_file() or sha256(source) != pending["source_sha256"]:
                        raise ValueError(f"Archived Coder slot {slot} cannot be recovered from its issued output")
                    evaluation_name = "evaluation-recovery-01"
                    recovery_index = 1
                    while (folder / evaluation_name).exists():
                        recovery_index += 1
                        evaluation_name = f"evaluation-recovery-{recovery_index:02d}"
                    evaluation = folder / evaluation_name
                    outcome = self.evaluator.evaluate(case, source, evaluation, state, stop)
                    improved = (outcome.get("correct") is True and outcome.get("solve_ms") is not None
                                and (incumbent_ms is None or outcome["solve_ms"] < incumbent_ms))
                    if improved:
                        incumbent, incumbent_ms, best_eval = source, outcome["solve_ms"], evaluation
                        active_profile = None
                    feedback = {
                        "slot": slot, "status": outcome.get("status", "evaluation_failed"),
                        "correct": outcome.get("correct") is True, "solve_ms": outcome.get("solve_ms"),
                        "incumbent_ms": incumbent_ms, "improved": improved,
                        "failure_stage": outcome.get("failure_stage"),
                        "error": str(outcome.get("error") or "")[:1200],
                        "source_sha256": pending["source_sha256"], "rationale": pending["rationale"],
                        "evaluation_dir": evaluation_name,
                        "recovered_from": "issued_candidate_without_evaluation",
                    }
                    write_json(feedback_path, feedback)
                else:
                    feedback = read(feedback_path)
                ref = publish("feedback", feedback)
                history.append(ref)
                source_hash = feedback.get("source_sha256")
                if not source_hash:
                    continue
                source = folder / "candidate.cuh"
                feedback_sources[ref] = source
                if not feedback["correct"] or source_hash in candidates:
                    continue
                evaluation = continuation.evaluation_directory(folder, feedback)
                result = measured_result(evaluation, source)
                if result is None or result["solve_ms"] != feedback["solve_ms"]:
                    raise ValueError(f"Missing accepted measurement for archived Coder slot {slot}")
                candidates[source_hash] = {"result": result, "evaluation": evaluation, "source": source,
                                           "source_sha256": source_hash}
                if incumbent_ms is None or result["solve_ms"] < incumbent_ms:
                    incumbent, incumbent_ms, best_eval = source, result["solve_ms"], evaluation
            if history and evidence[history[-1]]["incumbent_ms"] != incumbent_ms:
                raise ValueError("Archived incumbent does not match the feedback ledger")
            incumbent_hash = sha256(incumbent) if incumbent else None
            for path in (dest / "profiles").glob("*/profile-evidence.json"):
                receipt = read(path)
                source_hash = path.parent.name
                if receipt.get("source_sha256") != source_hash:
                    raise ValueError("Archived profile does not match its source")
                if receipt.get("counters"):
                    profile_evidence = {key: receipt[key] for key in ("source_sha256", "gpu", "counters")}
                    receipt["evidence_id"] = publish("ncu", profile_evidence)
                    if source_hash == incumbent_hash:
                        active_profile = receipt["evidence_id"]
                profile_cache[source_hash] = receipt

        def dispatch(tool, args):
            nonlocal tool_index, failure
            try:
                halted()
                if tool == "delegate":
                    result = delegate(args)
                elif tool == "profile_incumbent" and args == {}:
                    result = profile()
                else:
                    raise ToolInputError("Unknown tool or invalid arguments")
            except Pause as exc:
                failure = exc
                stop.set()
                result = {"status": "paused", "error": str(exc)}
            except ToolInputError as exc:
                result = {"status": "invalid_request", "error": str(exc)}
            except Exception as exc:
                failure = exc
                stop.set()
                result = {"status": "paused", "error": str(exc)}
            tool_index += 1
            result.update(remaining=remaining())
            write_json(dest / "tool-calls" / f"{tool_index:03d}.json", {"tool": tool, "arguments": args, "result": result})
            return result

        # Hold one concurrency slot per active matrix, including its sequential worker calls.
        with self.llm:
            halted()
            warm = self.incumbents.get(case["matrix_id"])
            warm_ref = None
            if warm is not None and not harness.empty:
                source, expected_hash, rollout = warm
                incumbent_source = dest / "warm" / "candidate.cuh"
                incumbent_source.parent.mkdir()
                incumbent_source.write_bytes(source.read_bytes())
                if sha256(incumbent_source) != expected_hash:
                    raise Pause("An incumbent source changed after catalog validation")
                evaluation = incumbent_source.parent / "evaluation"
                result = self.evaluator.evaluate(case, incumbent_source, evaluation, state, stop)
                receipt = {"source_sha256": expected_hash, "rollout": rollout,
                           "status": result["status"], "solve_ms": result.get("solve_ms")}
                write_json(incumbent_source.parent / "receipt.json", receipt)
                if result.get("correct") is True and result.get("solve_ms") is not None:
                    incumbent, incumbent_ms, best_eval = incumbent_source, result["solve_ms"], evaluation
                    candidates[expected_hash] = {"result": result, "evaluation": evaluation,
                                                 "source": incumbent, "source_sha256": expected_hash,
                                                 "origin": "warm"}
                    warm_ref = publish("warm", receipt)
            if harness.empty:
                for _ in range(remaining()["coder_slots"]):
                    generate([feature_id, *history[-2:]], {})
            else:
                # Each tool call can wait for compilation and the shared GPU lease.
                error = None
                coordinator_transport_failures = 0
                while remaining()["coder_slots"]:
                    started_with = calls["coder"]
                    first = calls["coordinator"] == 0
                    label = "coordinator" if first else f"coordinator-cont-{calls['coordinator']:02d}"
                    refs = [feature_id, *([warm_ref] if warm_ref else [])]
                    context = {"skill": WORKFLOW_SKILL, "budget": budget(harness, self.attempts, self.auxiliary),
                               "tools": ["qiwu_delegate", "qiwu_profile_incumbent"]}
                    if self.complete_coder_budget:
                        refs.extend(history[-5:])
                        if active_profile:
                            refs.append(active_profile)
                        context["experiment_budget"] = {
                            "next_coder_slot": started_with + 1, "remaining": remaining(),
                            "incumbent_solve_ms": incumbent_ms,
                            "instruction": "Use all remaining Coder slots to measure the budget curve. Start with "
                                           "Planner for next_coder_slot. Use the measured incumbent and the latest "
                                           "feedback. Continue through suspected performance saturation."}
                    with serve(dispatch, 7200) as tools:
                        try:
                            _, error = ask("coordinator", label, refs, context, tools=tools)
                        except BaseException:
                            stop.set()
                            raise
                    if failure is not None:
                        raise failure
                    made_coder_progress = calls["coder"] > started_with
                    if error and error.get("failure_stage") == "transport" and not made_coder_progress:
                        coordinator_transport_failures += 1
                        if coordinator_transport_failures < 3:
                            continue
                    else:
                        coordinator_transport_failures = 0
                    if not self.complete_coder_budget or (not first and not made_coder_progress):
                        break
                if error is not None:
                    state["coordinator_artifact_error"] = error
                if remaining()["coder_slots"]:
                    outcome = {"status": "incomplete", "failure_code": "coder_budget_underused",
                               "error": f"Coordinator finished after {calls['coder']}/{self.attempts} Coder slots: "
                               + (error["error"] if error else "generation budget left unused")}
                    write_json(dest / "matrix-state.json", {**counts(), **state, **outcome,
                               "history": [evidence[ref] for ref in history]})
                    return {**outcome, **counts(), **state}
        write_json(dest / "matrix-state.json", {**counts(), **state, "history": [evidence[ref] for ref in history],
                                               "feedback_sha256": sha256(incumbent) if incumbent else None})
        ranked = sorted(candidates.values(), key=lambda item: item["result"]["solve_ms"])
        for position, candidate in enumerate(ranked, 1):
            halted()
            qualification = dest / f"qualification-{position:02d}"
            source_hash = candidate["source_sha256"]
            if source_hash in cached_qualifications:
                passed = cached_qualifications[source_hash]
                qualification.mkdir()
                receipt = {"passed": passed, "source_sha256": source_hash,
                           "candidate": candidate["source"].relative_to(dest).as_posix(),
                           "solve_ms": candidate["result"]["solve_ms"], "reused": True}
            else:
                passed = self.evaluator.blind(case, candidate["evaluation"], qualification, state, stop)
                receipt = {"passed": passed, "source_sha256": source_hash,
                           "candidate": candidate["source"].relative_to(dest).as_posix(),
                           "solve_ms": candidate["result"]["solve_ms"], "reused": False}
            write_json(qualification / "decision.json", receipt)
            if passed:
                return {**candidate["result"], "status": "qualified", "correct": True,
                        "source": candidate["source"].relative_to(run).as_posix(),
                        "source_sha256": candidate["source_sha256"],
                        **({"origin": candidate.get("origin", "generated")} if self.incumbents else {}),
                        **counts(), **state}
        return {"status": "no_qualified_candidate", "correct": False, **counts(), **state}
