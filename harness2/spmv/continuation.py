"""Resume settled generation slots or qualification after an interrupted rollout."""
import os
from pathlib import Path
from shutil import copytree, ignore_patterns

from .contracts import parse, read, sha256, write_json


def receipt_counts(path):
    return {role: len(list(path.glob(f"{role}-*/slot-issued.json"))) for role in ("coder", "planner", "diagnostician")}


def api_transport_failed_before_candidate(session, errors, candidate_exists):
    """Recognize a settled API connection failure without replaying its issued slot."""
    if session.get("exit_code") == 0 or candidate_exists:
        return False
    connection_errors = ("ECONNREFUSED", "ECONNRESET")
    return any("Cannot connect to API" in error and any(code in error for code in connection_errors)
               for error in errors)


class UnderusedRollout:
    """Resume a cold rollout from settled receipts without replaying paid slots."""
    def __init__(self, source, manifest, matrix_ids):
        self.source = Path(source).resolve()
        frozen = read(self.source / "manifest.json")
        result = read(self.source / "score.json")

        def controls(item):
            runtime = dict(item["runtime"])
            runtime.pop("complete_coder_budget", None)
            runtime.pop("attempts", None)
            runtime.pop("auxiliary", None)
            runtime.pop("model_concurrency", None)
            if isinstance(runtime.get("gpu_policy"), dict):
                policy = dict(runtime["gpu_policy"])
                policy.pop("authorization", None)
                policy.pop("interference_retries", None)
                policy.pop("timeout_seconds", None)
                runtime["gpu_policy"] = policy
            controls = dict(item)
            controls.pop("role_budget", None)
            controls["runtime"] = runtime
            return controls

        if controls(frozen) != controls(manifest) or frozen["runtime"].get("incumbent_catalog_sha256"):
            raise ValueError("Continuation requires the same cold rollout controls")
        old_budget, new_budget = frozen["role_budget"], manifest["role_budget"]
        old_attempts, target_attempts = old_budget["coder_slots"], new_budget["coder_slots"]
        old_auxiliary, target_auxiliary = old_budget["worker_auxiliary_slots"], new_budget["worker_auxiliary_slots"]
        if target_attempts < old_attempts or target_auxiliary < old_auxiliary:
            raise ValueError("Continuation cannot reduce the archived Coder or auxiliary budget")
        old_runtime, new_runtime = frozen["runtime"], manifest["runtime"]
        if (new_runtime.get("attempts", 0) < old_runtime.get("attempts", 0)
                or new_runtime.get("auxiliary", 0) < old_runtime.get("auxiliary", 0)):
            raise ValueError("Continuation runtime budgets cannot be reduced")
        old_concurrency = old_runtime.get("model_concurrency", 1)
        new_concurrency = new_runtime.get("model_concurrency", 1)
        if (type(old_concurrency) is not int or type(new_concurrency) is not int
                or new_concurrency < 1 or new_concurrency > old_concurrency):
            raise ValueError("Continuation may reduce, but cannot increase, model concurrency")
        self.runtime_change = {"model_concurrency": [old_concurrency, new_concurrency]}
        old_retries = (old_runtime.get("gpu_policy") or {}).get("interference_retries")
        new_retries = (new_runtime.get("gpu_policy") or {}).get("interference_retries")
        if old_retries is None and new_retries is not None or (
                old_retries is not None and new_retries is not None and new_retries < old_retries):
            raise ValueError("Continuation cannot reduce the approved GPU interference retry policy")
        old_timeout = (old_runtime.get("gpu_policy") or {}).get("timeout_seconds")
        new_timeout = (new_runtime.get("gpu_policy") or {}).get("timeout_seconds")
        if old_timeout is None and new_timeout is None:
            pass
        elif (isinstance(old_timeout, bool) or not isinstance(old_timeout, (int, float))
                or isinstance(new_timeout, bool) or not isinstance(new_timeout, (int, float))
                or new_timeout < old_timeout):
            raise ValueError("Continuation may increase, but cannot reduce, the GPU admission timeout")
        elif new_timeout != old_timeout:
            self.runtime_change["gpu_admission_timeout_seconds"] = [old_timeout, new_timeout]

        if (result.get("task_digest") != frozen["task_digest"]
                or result.get("baseline") != frozen["baseline"]):
            raise ValueError("Archived score does not match the experiment controls")
        rows = result["matrices"]
        if [row["matrix_id"] for row in rows] != matrix_ids:
            raise ValueError("Archived matrices do not match the task order")
        self.rows = {row["matrix_id"]: row for row in rows}
        self.attempts = target_attempts
        self.auxiliary = target_auxiliary
        self.qualifications = {}
        self.counts = {}
        self.lineage_run_ids = {self.source.name}
        lineage = self.source
        lineage_paths = {self.source}
        while (lineage / "continuation.json").is_file():
            relation = read(lineage / "continuation.json")
            ancestor = Path(relation["archive"]).resolve()
            ancestor_manifest = read(ancestor / "manifest.json")
            if (ancestor_manifest.get("task_digest") != frozen.get("task_digest")
                    or ancestor_manifest.get("baseline") != frozen.get("baseline")
                    or ancestor_manifest.get("harness_digest") != frozen.get("harness_digest")):
                raise ValueError("Continuation lineage changed task, baseline, or Harness identity")
            if ancestor in lineage_paths:
                raise ValueError("Continuation lineage contains a cycle")
            lineage_paths.add(ancestor)
            self.lineage_run_ids.add(ancestor.name)
            lineage = ancestor
        self.interference = {}
        self.last_interference_gpu = {}
        self.synthetic_feedback = {}
        self.pending_candidates = {}
        resumable = False

        for mid, row in self.rows.items():
            path = self.source / "matrices" / mid
            calls = receipt_counts(path)
            issued_slots = {
                role: sorted(int(p.parent.name.split("-")[1]) for p in path.glob(f"{role}-*/slot-issued.json"))
                for role in ("coder", "planner", "diagnostician")
            }
            for role, count in calls.items():
                if issued_slots[role] != list(range(1, count + 1)):
                    raise ValueError(f"Archived {role} slots are not contiguous for {mid}")
            # Sort continuation receipts by their numeric sequence. Lexicographic
            # ordering places coordinator-cont-100 before coordinator-cont-11,
            # which falsely rejects a long chain after the 99th continuation.
            def coordinator_key(receipt_path):
                label = receipt_path.parent.name
                if label == "coordinator":
                    return 0
                prefix, _, suffix = label.rpartition("-")
                return int(suffix) if prefix == "coordinator-cont" and suffix.isdigit() else float("inf")

            coordinator_paths = sorted(path.glob("coordinator*/slot-issued.json"), key=coordinator_key)
            coordinator_labels = [item.parent.name for item in coordinator_paths]
            expected_coordinators = (["coordinator", *[f"coordinator-cont-{i:02d}"
                                                          for i in range(1, len(coordinator_paths))]]
                                     if coordinator_paths else [])
            if (calls["coder"] > old_attempts
                    or calls["planner"] + calls["diagnostician"] > old_auxiliary
                    or coordinator_labels != expected_coordinators):
                raise ValueError(f"Archived paid-slot counts exceed the frozen budget or coordinator sequence for {mid}")
            for coordinator_path in coordinator_paths:
                receipt = read(coordinator_path)
                if (receipt.get("role") != "coordinator" or receipt.get("slot") != coordinator_path.parent.name
                        or receipt.get("run_id") not in self.lineage_run_ids
                        or receipt.get("task_digest") != frozen.get("task_digest")
                        or not (coordinator_path.parent / "session-result.json").is_file()):
                    raise ValueError(f"Archived coordinator session is unsettled for {mid}")
            settled_candidate_hashes = set()
            synthesized = {}
            pending_candidates = {}
            last_incumbent_ms = None
            for role, count in calls.items():
                for i in range(1, count + 1):
                    label = f"{role}-{i:02d}"
                    folder = path / label
                    issue = read(folder / "slot-issued.json")
                    if (issue.get("role"), issue.get("slot")) != (role, label) or issue.get("run_id") not in self.lineage_run_ids:
                        raise ValueError(f"Invalid archived receipt for {mid} {label}")
                    if issue.get("task_digest") != frozen.get("task_digest"):
                        raise ValueError(f"Archived slot task digest changed for {mid} {label}")
                    if not (folder / "session-result.json").is_file():
                        raise ValueError(f"Archived paid slot is unsettled for {mid} {label}")
                    if role == "coder":
                        feedback_path = folder / "feedback.json"
                        if not feedback_path.is_file():
                            session = read(folder / "session-result.json")
                            events_path = folder / "events.jsonl"
                            events = []
                            if events_path.is_file():
                                for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                                    try:
                                        events.append(parse(line))
                                    except ValueError:
                                        continue
                            errors = [event.get("error", {}).get("data", {}).get("message", "")
                                      for event in events if event.get("type") == "error"]
                            transport_failed_before_candidate = api_transport_failed_before_candidate(
                                session, errors, (folder / "candidate.cuh").exists())
                            if not transport_failed_before_candidate:
                                artifact_path = folder / "artifact.json"
                                candidate_path = folder / "candidate.cuh"
                                artifact = read(artifact_path) if artifact_path.is_file() else None
                                complete_candidate = (
                                    session.get("exit_code") == 0
                                    and isinstance(artifact, dict)
                                    and artifact.keys() == {"source", "evidence_ids", "rationale"}
                                    and isinstance(artifact.get("source"), str)
                                    and bool(artifact["source"])
                                    and isinstance(artifact.get("evidence_ids"), list)
                                    and all(isinstance(ref, str) for ref in artifact["evidence_ids"])
                                    and isinstance(artifact.get("rationale"), str)
                                    and bool(artifact["rationale"].strip())
                                    and candidate_path.is_file()
                                    and candidate_path.read_bytes() == artifact["source"].encode("utf-8")
                                )
                                if not complete_candidate:
                                    raise ValueError(f"Archived Coder slot is unsettled for {mid} {label}")
                                pending_candidates[label] = {
                                    "slot": i,
                                    "source_sha256": sha256(candidate_path),
                                    "rationale": artifact["rationale"],
                                }
                                continue
                            synthesized[label] = {
                                "slot": i, "status": "infrastructure_failed", "correct": False,
                                "solve_ms": None, "incumbent_ms": last_incumbent_ms, "improved": False,
                                "failure_stage": "transport", "error": errors[0][:1200],
                                "next_attempt_hint": "The model transport failed before returning a candidate. "
                                                     "Keep this issued slot failed and continue with the next slot.",
                                "recovered_from": "settled_api_transport_failure",
                            }
                            continue
                        feedback = read(feedback_path)
                        if feedback.get("slot") != i:
                            raise ValueError(f"Invalid archived feedback for {mid} {label}")
                        last_incumbent_ms = feedback.get("incumbent_ms", last_incumbent_ms)
                        checksum = feedback.get("source_sha256")
                        source = folder / "candidate.cuh"
                        if checksum and (not source.is_file() or sha256(source) != checksum):
                            raise ValueError(f"Archived source changed for {mid} {label}")
                        if feedback.get("correct") is True and checksum and checksum not in settled_candidate_hashes:
                            measured = measured_result(evaluation_directory(folder, feedback), source)
                            if measured is None or measured.get("solve_ms") != feedback.get("solve_ms"):
                                raise ValueError(f"Archived measured candidate is unsettled for {mid} {label}")
                            settled_candidate_hashes.add(checksum)

            for key, role in (("coder_slots", "coder"), ("planner_calls", "planner"),
                              ("diagnostic_calls", "diagnostician")):
                if key in row and row[key] != calls[role]:
                    raise ValueError(f"Archived {role} count disagrees with the score for {mid}")
            if row.get("auxiliary_slots") is not None and row["auxiliary_slots"] != (
                    calls["planner"] + calls["diagnostician"]):
                raise ValueError(f"Archived auxiliary count disagrees with the score for {mid}")

            state_path = path / "matrix-state.json"
            state = read(state_path) if state_path.is_file() else {}
            if state:
                for key, role in (("coder_slots", "coder"), ("planner_calls", "planner"),
                                  ("diagnostic_calls", "diagnostician")):
                    if key in state and state[key] != calls[role]:
                        raise ValueError(f"Archived {role} count disagrees with matrix state for {mid}")

            qualification_cache = {}
            for receipt_path in path.glob("qualification-*/decision.json"):
                receipt = read(receipt_path)
                candidate = (path / receipt.get("candidate", "")).resolve()
                if (not candidate.is_relative_to(path.resolve()) or not candidate.is_file()
                        or sha256(candidate) != receipt.get("source_sha256")
                        or type(receipt.get("passed")) is not bool):
                    raise ValueError(f"Archived qualification does not bind to a valid source for {mid}")
                qualification_cache[receipt["source_sha256"]] = receipt["passed"]
            self.qualifications[mid] = qualification_cache

            complete = row.get("status") == "qualified"
            if complete:
                if calls["coder"] != row.get("coder_slots"):
                    raise ValueError(f"Archived Coder count disagrees with qualified score for {mid}")
                source = (self.source / row["source"]).resolve()
                if not source.is_relative_to(path.resolve()) or sha256(source) != row["source_sha256"]:
                    raise ValueError(f"Archived qualified source changed for {mid}")
                if not qualification_cache.get(row["source_sha256"], False):
                    raise ValueError(f"Archived winning qualification is missing for {mid}")
            elif row.get("status") == "incomplete":
                reason = row.get("failure_code") or state.get("failure_code")
                paused_after_settled_slots = str(row.get("error", "")).startswith("Pause:")
                can_generate = calls["coder"] < target_attempts and (
                    reason in {None, "coder_budget_underused", "qualification_pending"}
                    or paused_after_settled_slots)
                has_settled_candidate = any(
                    read(folder / "feedback.json").get("correct") is True
                    and read(folder / "feedback.json").get("source_sha256")
                    for folder in path.glob("coder-*") if (folder / "feedback.json").is_file())
                can_qualify = calls["coder"] == target_attempts and has_settled_candidate and (
                    reason == "qualification_pending" or paused_after_settled_slots)
                if not (can_generate or can_qualify):
                    raise ValueError(f"Unsupported interruption in {mid}: {reason or row.get('error')}")
                unsettled_qualification = any(
                    p.exists() for p in path.glob("qualification-*") if not (p / "decision.json").is_file())
                if unsettled_qualification and not paused_after_settled_slots:
                    raise ValueError(f"Archived qualification is unsettled for {mid}")
            else:
                raise ValueError(f"Archived matrix is not resumable: {mid}")

            failure_receipts = []
            for failure_path in path.rglob("failure.json"):
                failure = read(failure_path)
                error = str(failure.get("error", ""))
                if error.startswith("Foreign GPU activity detected on GPU-"):
                    failure_receipts.append((failure_path.stat().st_mtime_ns, error))
            failure_receipts.sort()
            last_gpu = None
            if failure_receipts:
                tail = failure_receipts[-1][1].split(" on ", 1)[-1].split(":", 1)[0]
                last_gpu = tail if tail.startswith("GPU-") else None
            retry_count = state.get("interference_retests", len(failure_receipts))
            self.interference[mid] = retry_count
            self.last_interference_gpu[mid] = state.get("last_interference_gpu") or last_gpu
            self.counts[mid] = {
                "coder_slots": calls["coder"],
                "planner_calls": calls["planner"],
                "diagnostic_calls": calls["diagnostician"],
                "auxiliary_slots": calls["planner"] + calls["diagnostician"],
                "coordinator_calls": len(list(path.glob("coordinator*/slot-issued.json"))),
            }
            self.synthetic_feedback[mid] = synthesized
            self.pending_candidates[mid] = pending_candidates
            resumable |= calls["coder"] < target_attempts or row.get("status") == "incomplete"

        if not resumable:
            raise ValueError("No unused Coder slots remain in the requested continuation")

    def restore(self, mid, dest):
        row = self.rows[mid]
        counts = self.counts[mid]
        complete_at_target = row.get("status") == "qualified" and counts["coder_slots"] >= self.attempts
        # Archive files remain untouched. A complete matrix is copied for a later budget extension;
        # an active matrix gets a fresh state file and fresh qualification receipts.
        excluded = None if complete_at_target else ignore_patterns(
            "matrix-state.json", "routing.json", "qualification-*")
        copytree(self.source / "matrices" / mid, dest, copy_function=os.link, ignore=excluded)
        for label, feedback in self.synthetic_feedback.get(mid, {}).items():
            write_json(dest / label / "feedback.json", feedback)
        if complete_at_target:
            return row
        return {**row, **counts, "interference_retests": self.interference[mid],
                "last_interference_gpu": self.last_interference_gpu[mid],
                "status": "incomplete", "failure_code": "coder_budget_underused"}

    def qualification_results(self, mid):
        return self.qualifications[mid]


class BudgetExtension:
    """Continue a completed rollout with a larger per-matrix Coder budget."""
    def __init__(self, source, manifest, matrix_ids):
        self.source = Path(source).resolve()
        frozen = read(self.source / "manifest.json")
        result = read(self.source / "score.json")
        if (result.get("status") != "complete" or not result.get("all_pass")
                or result.get("timed_count") != len(matrix_ids)
                or result.get("task_digest") != frozen.get("task_digest")
                or result.get("baseline") != frozen.get("baseline")):
            raise ValueError("Budget extension requires a fully correct, timed source rollout")
        for key in ("task_digest", "baseline", "evaluation_profile", "harness_digest"):
            if frozen.get(key) != manifest.get(key):
                raise ValueError(f"Budget extension changed {key}")
        old_runtime, new_runtime = frozen["runtime"], manifest["runtime"]
        old_controls = {k: v for k, v in old_runtime.items() if k not in {"attempts", "auxiliary"}}
        new_controls = {k: v for k, v in new_runtime.items() if k not in {"attempts", "auxiliary"}}
        if old_controls != new_controls:
            raise ValueError("Budget extension changed the model, evaluator, or runtime controls")
        old_budget, new_budget = frozen["role_budget"], manifest["role_budget"]
        old_attempts = old_budget["coder_slots"]
        target_attempts = new_budget["coder_slots"]
        if (target_attempts < old_attempts
                or new_budget["worker_auxiliary_slots"] < old_budget["worker_auxiliary_slots"]):
            raise ValueError("Budget extension cannot reduce the inherited slot budgets")
        rows = result["matrices"]
        if [row["matrix_id"] for row in rows] != matrix_ids:
            raise ValueError("Archived matrices do not match the task order")
        self.rows = {row["matrix_id"]: row for row in rows}
        self.qualifications = {}
        self.target_attempts = target_attempts
        self.auxiliary = new_budget["worker_auxiliary_slots"]
        resumable = False
        for mid, row in self.rows.items():
            path = self.source / "matrices" / mid
            calls = receipt_counts(path)
            if (row.get("status") != "qualified" or calls["coder"] != row.get("coder_slots")
                    or calls["planner"] != row.get("planner_calls")
                    or calls["diagnostician"] != row.get("diagnostic_calls")
                    or calls["planner"] + calls["diagnostician"] > old_budget["worker_auxiliary_slots"]
                    or calls["coder"] > old_attempts):
                raise ValueError(f"Archived paid-slot counts do not match for {mid}")
            slots = sorted(int(p.parent.name.split("-")[1]) for p in path.glob("coder-*/slot-issued.json"))
            if slots != list(range(1, calls["coder"] + 1)):
                raise ValueError(f"Archived Coder slots are not contiguous for {mid}")
            settled_candidate_hashes = set()
            for role, count in calls.items():
                for i in range(1, count + 1):
                    label = f"{role}-{i:02d}"
                    issue = read(path / label / "slot-issued.json")
                    if (issue.get("role"), issue.get("slot"), issue.get("run_id")) != (role, label, self.source.name):
                        raise ValueError(f"Invalid archived receipt for {mid} {label}")
                    if role == "coder":
                        folder = path / label
                        feedback_path = folder / "feedback.json"
                        if not feedback_path.is_file() or not (folder / "session-result.json").is_file():
                            raise ValueError(f"Archived Coder slot is unsettled for {mid} {label}")
                        feedback = read(feedback_path)
                        if feedback.get("slot") != i:
                            raise ValueError(f"Invalid archived feedback for {mid} {label}")
                        checksum = feedback.get("source_sha256")
                        source = folder / "candidate.cuh"
                        if checksum and (not source.is_file() or sha256(source) != checksum):
                            raise ValueError(f"Archived source changed for {mid} {label}")
                        if feedback.get("correct") is True and checksum and checksum not in settled_candidate_hashes:
                            measured = measured_result(evaluation_directory(folder, feedback), source)
                            if measured is None or measured.get("solve_ms") != feedback.get("solve_ms"):
                                raise ValueError(f"Archived measured candidate is unsettled for {mid} {label}")
                            settled_candidate_hashes.add(checksum)
            source_file = (self.source / row["source"]).resolve()
            if not source_file.is_relative_to(path.resolve()) or sha256(source_file) != row.get("source_sha256"):
                raise ValueError(f"Archived qualified source changed for {mid}")
            qualification_cache = {}
            for receipt_path in path.glob("qualification-*/decision.json"):
                receipt = read(receipt_path)
                candidate = (path / receipt.get("candidate", "")).resolve()
                if (not candidate.is_relative_to(path.resolve()) or not candidate.is_file()
                        or sha256(candidate) != receipt.get("source_sha256")
                        or type(receipt.get("passed")) is not bool):
                    raise ValueError(f"Archived qualification does not bind to a valid source for {mid}")
                qualification_cache[receipt["source_sha256"]] = receipt["passed"]
            if row["source_sha256"] not in qualification_cache or not qualification_cache[row["source_sha256"]]:
                raise ValueError(f"Archived winning qualification is missing for {mid}")
            self.qualifications[mid] = qualification_cache
            resumable |= calls["coder"] < target_attempts
        if not resumable:
            raise ValueError("No unused Coder slots remain in the requested extension")

    def restore(self, mid, dest):
        row = self.rows[mid]
        calls = receipt_counts(self.source / "matrices" / mid)
        if calls["coder"] >= self.target_attempts:
            return row
        copytree(self.source / "matrices" / mid, dest, copy_function=os.link,
                 ignore=ignore_patterns("matrix-state.json", "routing.json", "qualification-*"))
        return {**row, "status": "incomplete", "failure_code": "coder_budget_underused"}

    def qualification_results(self, mid):
        return self.qualifications[mid]



def evaluation_directory(folder, feedback):
    name = feedback.get("evaluation_dir", "evaluation")
    if not isinstance(name, str) or Path(name).name != name or not name.startswith("evaluation"):
        raise ValueError("Invalid archived evaluation directory")
    return folder / name

def measured_result(evaluation, source):
    passed = []
    for receipt in (evaluation / "gpu").glob("attempt-*/original/result.json"):
        result = read(receipt)
        if not (receipt.parents[1] / "failure.json").exists() and result.get("correct") is True:
            passed.append({"status": result["status"], "correct": True, "solve_ms": result["latency_ms"],
                           "source_sha256": sha256(source), "preprocess_ms": result.get("preprocess_ms"),
                           "gpu": result.get("gpu"), "receipt": str(receipt)})
    if len(passed) > 1:
        raise ValueError(f"Multiple accepted measurements: {evaluation}")
    return next(iter(passed), None)
