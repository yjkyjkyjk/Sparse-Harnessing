from contextlib import nullcontext
from pathlib import Path
import hashlib
import os
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch as mock_patch
from urllib.request import Request, urlopen

from harness2.benchmarks.spmv import SpmvAdapter
from harness2.spmv import agent_tools, gpu, gpu_pool
from harness2.spmv.continuation import api_transport_failed_before_candidate
from harness2.spmv.contracts import (ROOT, OutputLimit, Task, encode, load_task, parse, read, role_output,
                                     sha256, write_json)
from harness2.spmv.evaluator import A100Evaluator, Pause, SEED, with_matrix_field
from harness2.spmv.evidence import trajectory
from harness2.spmv.harness import PATTERNS, WORKFLOW, load, materialise
from harness2.spmv.patterns import classify, load_features
from harness2.spmv.runtime import Runtime, budget
from harness2.spmv.scoring import score
from harness2.spmv.search_policy import patch, search


def tool(tools, name, **arguments):
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": name, "arguments": arguments}}
    request = Request(tools["url"], data=encode(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=3) as response:
        return parse(parse(response.read())["result"]["content"][0]["text"])


def delegate(tools, role, *refs):
    return tool(tools, "delegate", role=role, brief="Use the supplied evidence", evidence_ids=list(refs))


class FixtureEvaluator:
    def evaluate(self, case, source, dest, state, stop):
        dest.mkdir()
        return {"status": "passed", "correct": True, "solve_ms": 1.0 if source else 10.0}

    def profile(self, case, evaluation, dest, state, stop):
        return {"source_sha256": "stale", "counters": ["Must not reach a role"]}

    def blind(self, case, evaluation, dest, state, stop):
        return True


class SearchAdapter:
    def __init__(self, task, durations, coder_slots=None):
        self.task, self.durations, self.events, self.trees = task, durations, [], {}
        self.coder_slots = coder_slots or {}

    def execute(self, task_id, path, label):
        self.events.append(f"run:{label}")
        self.trees[label] = load(path).files
        return Path(label)

    def trajectory(self, path, *, obs_trunc):
        return f"fixture trace for {path.name}"

    def score(self, path, task_id):
        duration = self.durations[path.name]
        outcomes = {row["matrix_id"]: {"status": "qualified", "correct": True, "solve_ms": duration}
                    for row in self.task.cases} if duration is not None else {}
        result = score(self.task, outcomes)
        for row in result["matrices"]:
            row["coder_slots"] = self.coder_slots.get((path.name, row["matrix_id"]), 10)
        return result


class SpmvTest(unittest.TestCase):
    def test_api_connection_resets_settle_issued_slot_without_candidate(self):
        session = {"exit_code": 1, "completed_model_steps": 0, "usage_events": []}
        for code in ("ECONNREFUSED", "ECONNRESET"):
            with self.subTest(code=code):
                error = f"Cannot connect to API: {code}: connection closed"
                self.assertTrue(api_transport_failed_before_candidate(session, [error], False))
                self.assertFalse(api_transport_failed_before_candidate(session, [error], True))
        self.assertFalse(api_transport_failed_before_candidate(
            {**session, "exit_code": 0}, ["Cannot connect to API: ECONNRESET"], False))

    @classmethod
    def setUpClass(cls):
        cls.task = load_task(ROOT / "configs/spmv/handoff25.json")
        cls.base = ROOT / "harnesses/spmv/h0"
        cls.empty = ROOT / "harnesses/spmv/baseline-empty"
        cls.small = Task("smoke", cls.task.prompt, cls.task.cases[:2], cls.task.profile, "test-two-cases",
                         cls.task.baseline)

    def test_editor_output_limit_can_be_disabled_explicitly(self):
        payload = {"files": {"LongTermMEMORY.md": "x" * 24_001}, "notes": "y" * 4_001}
        with mock_patch.dict(os.environ, {"QIWU_EDITOR_OUTPUT_UNBOUNDED": "1"}):
            self.assertEqual(role_output("inv", payload, {}), payload)
        with mock_patch.dict(os.environ, {"QIWU_EDITOR_OUTPUT_UNBOUNDED": ""}, clear=False):
            with self.assertRaises(ValueError):
                role_output("inv", payload, {})

    def test_mcp_stream_sends_heartbeats_until_the_final_receipt(self):
        release = threading.Event()
        calls = []

        def dispatch(name, arguments):
            calls.append((name, arguments))
            if not release.wait(3):
                raise AssertionError("Client did not receive the heartbeats")
            return {"status": "passed", "remaining": {"coder_slots": 4}}

        payload = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                   "params": {"name": "delegate", "arguments": {"role": "coder"}}}
        with mock_patch.object(agent_tools, "HEARTBEAT_SECONDS", 0.01), agent_tools.serve(dispatch, 3) as tools:
            request = Request(tools["url"], data=encode(payload).encode(),
                              headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
            try:
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(response.headers.get_content_type(), "text/event-stream")
                    for _ in range(2):
                        self.assertEqual(response.readline(), b": keepalive\n")
                        self.assertEqual(response.readline(), b"\n")
                    release.set()
                    data = next(line[6:] for line in response if line.startswith(b"data: "))
            finally:
                release.set()
        self.assertEqual(calls, [("delegate", {"role": "coder"})])
        receipt = parse(data)
        self.assertEqual(receipt["id"], 7)
        self.assertEqual(parse(receipt["result"]["content"][0]["text"]),
                         {"status": "passed", "remaining": {"coder_slots": 4}})

    def test_default_kernelperf_baseline_scores_every_matrix(self):
        self.assertEqual(self.task.baseline["id"], "kernelperf-a100-fp32-expanded-cusparse-best-handoff25")
        self.assertEqual(self.task.baseline["symmetry"], "expanded")
        self.assertEqual(len(self.task.baseline["selected_from"].split(",")), 37)
        outcome = {row["matrix_id"]: {"status": "qualified", "correct": True, "solve_ms": 0.01}
                   for row in self.task.cases}
        result = score(self.task, outcome)
        by_id = {row["matrix_id"]: row for row in result["matrices"]}
        self.assertEqual(result["baseline"], self.task.baseline)
        self.assertEqual(result["timed_count"], 25)
        self.assertAlmostEqual(by_id["Janna/Geo_1438"]["speedup"], 34.5139193535)
        self.assertAlmostEqual(by_id["Watson/chem_master1"]["speedup"], 0.419839993119)

    def test_random_pattern_weights_replace_archived_value_hints_only_for_pattern_files(self):
        case = next(row for row in self.task.cases if row["matrix_id"] == "SNAP/email-EuAll")
        rules = load(self.base).rules
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.mtx"
            for field in ("pattern", "real"):
                path.write_text(f"%%MatrixMarket matrix coordinate {field} general\n", encoding="ascii")
                actual = with_matrix_field(case, path)
                signals = classify(actual, rules)
                self.assertEqual(signals["load_balance"], "heavy_tail")
                self.assertEqual(signals["value_distribution"], "synthetic_random" if field == "pattern" else "uniform")
                self.assertEqual("distinct_fp32" in actual["hints"], field == "real")
                self.assertEqual("binary" in actual["hints"], field == "real")
        self.assertEqual(case["hints"]["distinct_fp32"], 1)

    def test_suite_and_missing_scores(self):
        self.assertEqual(len(self.task.cases), 25)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            load_task(ROOT / "configs/spmv/handoff25.json", batch_size=24)
        a, b = self.small.cases
        partial = score(self.small, {a["matrix_id"]: {"status": "qualified", "correct": True, "solve_ms": 1.0},
                                     b["matrix_id"]: {"status": "qualified", "correct": True}})
        self.assertEqual(partial["correctness_rate"], 1.0)
        self.assertEqual(partial["timing_coverage"], 0.5)
        self.assertIsNone(partial["geomean_speedup"])

    def test_learned_recommendation_is_bound_to_matrix_and_reaches_solver(self):
        case = self.task.cases[0]
        mid = case["matrix_id"]
        task = Task.create("one", self.task.prompt, [case], self.task.profile, self.task.baseline)
        base = load(self.base)
        rules = {**base.rules, "format_tree": {"source_sha256": "a" * 64, "node": {
            "feature": "row_length_cv", "threshold": 0.25,
            "le": {"label": "cusparse-sell", "support": 8}, "gt": {"label": "csr5", "support": 2}}}}
        harness = patch(base, "dom", {PATTERNS: encode(rules)})
        roles = []
        layout = {
            "ell": {"width": 16, "padding_fraction": 0.6},
            "ell_prefix": {"4": {"padding_fraction": 0.2, "remainder_fraction": 0.1},
                           "8": {"padding_fraction": 0.5, "remainder_fraction": 0.02}},
            "sell32": {"128": {"padding_fraction": 0.15}},
            "bsr": {"2": {"padding_fraction": 0.7}},
            "dia": {"padding_fraction": 0.9, "top8_nnz_fraction": 0.7},
            "work_by_row_degree": {key: {"nnz_fraction": fraction} for key, fraction in
                                   (("1-4", 0.1), ("5-16", 0.1), ("17-64", 0.15), ("65-256", 0.6), ("257+", 0.05))},
            "column_locality": {"sampled_panel32_nnz_per_distinct_x": 4.7, "sampled_adjacent_pairs": 20,
                                "identical_column_pairs": 12, "panel32_relative_index_nnz_fraction": {"8": 0.2, "16": 0.9}},
        }

        def runner(_harness, role, context, _source, _dest, **options):
            roles.append(role)
            evidence = next(iter(context["evidence"].values()))
            rec = evidence["signals"]["format_recommendation"]
            self.assertEqual(rec["format"], "cusparse-sell")
            self.assertEqual(rec["path"][0]["branch"], "le")
            self.assertEqual(evidence["signals"]["low_overhead_layouts"], {
                "sell32": ["128"], "ell_prefix": ["4"], "dia": "dominant_offsets_with_csr_remainder"})
            self.assertEqual(evidence["measurements"]["layout"], layout)
            self.assertEqual(evidence["signals"]["value_distribution"], "small_dictionary")
            self.assertEqual(evidence["signals"]["mapping_candidates"], {"row_work": "mostly_long",
                "significant_column_template_reuse": True, "significant_panel_x_reuse": True, "relative_index_bits": [16]})
            if role == "coordinator":
                delegate(options["tools"], "planner")
                delegate(options["tools"], "coder")
                return {"summary": "Done"}
            if role == "planner":
                self.assertEqual(context["next_coder_slot"], 1)
                self.assertGreater(evidence["baseline_solve_ms"], 0)
                return {"strategy": "Use SELL32", "assumptions": ["Measured padding"],
                        "fallback": "Use CSR", "evidence_ids": []}
            return {"source": "// fixture", "rationale": "fixture", "evidence_ids": []}

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row = {"matrix_sha256": "0" * 64, "features": {"row_length_cv": 0.25, "layout": layout,
                   "value_stats": {"source_field": "real", "distinct_fp32_bit_patterns": 17}}}
            write_json(root / "bad.json", {"schema": 1, "rows": {mid: row}})
            with self.assertRaisesRegex(ValueError, "Unbound pattern feature row"):
                load_features(root / "bad.json", task.cases, harness.rules["format_tree"])
            row["matrix_sha256"] = case["matrix_sha256"]
            write_json(root / "good.json", {"schema": 1, "rows": {mid: row}})
            features, checksum = load_features(root / "good.json", task.cases, harness.rules["format_tree"])
            runtime = Runtime(runner, FixtureEvaluator(), attempts=1, pattern_features=features,
                              pattern_features_sha256=checksum)
            out = runtime.execute(task, harness, root / "run")
            self.assertEqual(roles, ["coordinator", "planner", "coder"])
            self.assertEqual(read(out / "manifest.json")["runtime"]["pattern_features_sha256"], checksum)
            self.assertEqual(read(out / "matrices" / mid / "routing.json")["format_recommendation"]["format"],
                             "cusparse-sell")

    def test_materialisation_and_edit_scope(self):
        harness = load(self.base)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            self.assertIsNone(materialise(load(self.empty), "coder", dest / "empty"))
            self.assertEqual(list((dest / "empty").iterdir()), [])
            self.assertIn("rationale", materialise(harness, "coder", dest / "h0"))
            for path in (PATTERNS, WORKFLOW):
                self.assertTrue((dest / "h0/.opencode" / path).is_file())
                self.assertEqual((dest / "h0/.opencode" / path).read_text(encoding="utf-8"), harness.files[path])
        for dimension, path in (("inv", PATTERNS), ("dom", WORKFLOW), ("dom", "guardrails.md"),
                                ("inv", "workflow.json"), ("compose", "guardrails.md")):
            with self.assertRaisesRegex(ValueError, "edit scope"):
                patch(harness, dimension, {path: "Changed"})
        with self.assertRaisesRegex(ValueError, "optional skill"):
            patch(harness, "inv", {WORKFLOW: None})
        self.assertIn("spmv-workflow", patch(harness, "inv", {WORKFLOW: harness.files[WORKFLOW]}).files[WORKFLOW])

    def test_coordinator_controls_order_and_stale_ncu_is_denied(self):
        task = Task.create("one", self.task.prompt, self.task.cases[:1], self.task.profile, self.task.baseline)
        roles = []
        qualified = []

        class ProfileFixture(FixtureEvaluator):
            def profile(self, case, evaluation, dest, state, stop):
                return {"source_sha256": sha256(SEED), "counters": [{"Metric Name": "fixture"}]}

            def blind(self, case, evaluation, dest, state, stop):
                qualified.append(evaluation.parent.name)
                return True

        def runner(harness, role, context, source, dest, **options):
            roles.append(role)
            if role == "coordinator":
                tools = options["tools"]
                first = tool(tools, "profile_incumbent")
                self.assertEqual(first["status"], "available")
                self.assertEqual(first["remaining"]["auxiliary_slots"], 2)
                self.assertTrue(tool(tools, "profile_incumbent")["cached"])
                plan = delegate(tools, "planner", first["evidence_id"])
                result = delegate(tools, "coder", plan["evidence_id"], first["evidence_id"])
                self.assertTrue(result["improved"])
                self.assertNotIn("source", result)
                self.assertEqual(delegate(tools, "coder", first["evidence_id"])["status"], "invalid_request")
                diagnosis = delegate(tools, "diagnostician")
                self.assertEqual(diagnosis["status"], "ready")
                self.assertEqual(diagnosis["remaining"]["auxiliary_slots"], 0)
                self.assertEqual(delegate(tools, "diagnostician")["status"], "budget_exhausted")
                self.assertEqual(delegate(tools, "coder", result["evidence_id"])["status"], "passed")
                self.assertEqual(delegate(tools, "coder")["status"], "budget_exhausted")
                return {"summary": "Long summary. " * 200}
            if role == "diagnostician":
                return {"hypothesis": "A fixture", "next_change": "Keep CSR", "check": "Retest",
                        "profile": False, "evidence_ids": []}
            if role == "planner":
                self.assertIsNone(source)
                return {"strategy": "CSR", "assumptions": [], "fallback": "Retry", "evidence_ids": []}
            self.assertEqual(any(ref.startswith("ncu:") for ref in context["evidence"]), context["slot"] == 1)
            return {"source": "// fixture", "rationale": "Fixture", "evidence_ids": []}

        with tempfile.TemporaryDirectory() as d:
            out = Runtime(runner, ProfileFixture(), attempts=2, auxiliary=2).execute(task, load(self.base), Path(d) / "run")
            score_row = read(out / "score.json")["matrices"][0]
            self.assertEqual(score_row["status"], "qualified", score_row)
            self.assertEqual((score_row["coder_slots"], score_row["auxiliary_slots"]), (2, 2))
            self.assertEqual(score_row["coordinator_calls"], 1)
            self.assertEqual(roles, ["coordinator", "planner", "coder", "diagnostician", "coder"])
            self.assertEqual(qualified, ["coder-01"])
            self.assertIn({"tool": "coder", "status": "invalid_request", "count": 1},
                          trajectory(out, detail_budget=0)["tool_outcomes"])

    def test_warm_incumbent_must_pass_blind_check(self):
        task = Task.create("one", self.task.prompt, self.task.cases[:1], self.task.profile, self.task.baseline)
        matrix = task.cases[0]["matrix_id"]

        class RejectWarmQualification(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                return {**result, "solve_ms": 0.5 if source.parent.name == "warm" else 1.0}

            def blind(self, case, evaluation, dest, state, stop):
                return evaluation.parent.name != "warm"

        def runner(harness, role, context, source, dest, **options):
            if role == "coordinator":
                delegate(options["tools"], "coder")
                return {"summary": "Done"}
            self.assertEqual(source.parent.name, "warm")
            return {"source": "// new", "rationale": "Fixture", "evidence_ids": []}

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = path / "archived.cuh"
            source.write_text("// archived", encoding="utf-8")
            run = Runtime(runner, RejectWarmQualification(), attempts=1,
                          incumbents={matrix: (source, sha256(source), "previous")})
            out = run.execute(task, load(self.base), path / "run")
            row = read(out / "score.json")["matrices"][0]
            self.assertEqual((row["origin"], row["solve_ms"], row["coder_slots"]), ("generated", 1.0, 1))

    def test_diagnosis_gets_the_source_of_selected_failed_feedback(self):
        task = Task.create("one", self.task.prompt, self.task.cases[:1], self.task.profile, self.task.baseline)

        class RejectCandidate(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                if source:
                    return {"status": "validation_failed", "correct": False, "failure_stage": "correctness"}
                return super().evaluate(case, source, dest, state, stop)

        def runner(harness, role, context, source, dest, **options):
            if role == "coordinator":
                tools = options["tools"]
                tool(tools, "profile_incumbent")
                first = delegate(tools, "coder")
                second = delegate(tools, "coder", first["evidence_id"])
                self.assertFalse(first["correct"])
                self.assertNotEqual(first["source_sha256"], second["source_sha256"])
                self.assertEqual(delegate(tools, "diagnostician", first["evidence_id"])["status"], "ready")
                return {"summary": "Done"}
            if role == "coder":
                if context["slot"] == 2:
                    selected = options["candidate_source"]
                    self.assertEqual(selected.read_text(encoding="utf-8"), "// slot 1")
                    self.assertEqual(context["repair_source"]["file"], "repair_candidate.cuh")
                    self.assertEqual(context["repair_source"]["source_sha256"], sha256(selected))
                return {"source": f"// slot {context['slot']}", "rationale": "Fixture", "evidence_ids": []}
            self.assertEqual(context["diagnostic_source"], "diagnostic_candidate.cuh")
            self.assertEqual(source, SEED)
            selected = options["candidate_source"]
            self.assertEqual(selected.read_text(encoding="utf-8"), "// slot 1")
            self.assertTrue(any(row.get("source_sha256") == sha256(selected) for row in context["evidence"].values()))
            return {"hypothesis": "Coverage", "next_change": "Repair", "check": "Revalidate",
                    "profile": False, "evidence_ids": []}

        with tempfile.TemporaryDirectory() as d:
            result = Runtime(runner, RejectCandidate(), attempts=2).execute(task, load(self.base), Path(d) / "run")
            row = read(result / "score.json")["matrices"][0]
            self.assertEqual(row["status"], "no_qualified_candidate", row)
            self.assertEqual(row["diagnostic_calls"], 1)

    def test_early_coordinator_finish_cannot_pass_as_completed(self):
        task = Task.create("one", self.task.prompt, self.task.cases[:1], self.task.profile, self.task.baseline)
        def runner(harness, role, context, source, dest, **options):
            self.assertEqual(role, "coordinator")
            self.assertEqual(delegate(options["tools"], "planner")["status"], "budget_exhausted")
            return {"summary": "Finished without generating"}
        with tempfile.TemporaryDirectory() as d:
            out = Runtime(runner, FixtureEvaluator(), attempts=1, auxiliary=0).execute(task, load(self.base),
                                                                                      Path(d) / "run")
            row = read(out / "score.json")["matrices"][0]
            self.assertEqual(row["status"], "incomplete")
            self.assertIn("generation budget left unused", row["error"])

    def test_role_failures_preserve_other_matrices_and_later_valid_candidates(self):
        early, full = (case["matrix_id"] for case in self.small.cases)

        def runner(harness, role, context, source, dest, **options):
            if role == "coordinator":
                if context["matrix_id"] == early:
                    raise ValueError("No final JSON")
                tools = options["tools"]
                first = delegate(tools, "coder")
                self.assertEqual(first["failure_stage"], "output_limit")
                self.assertIn("one small change", first["next_attempt_hint"])
                self.assertEqual(delegate(tools, "coder", first["evidence_id"])["status"], "passed")
                raise ValueError("Missing final summary")
            if context["slot"] == 1:
                raise OutputLimit("No source")
            self.assertTrue(any(item.get("failure_stage") == "output_limit" for item in context["evidence"].values()))
            return {"source": "// fixture", "rationale": "Fixture", "evidence_ids": []}

        with tempfile.TemporaryDirectory() as d:
            out = Runtime(runner, FixtureEvaluator(), attempts=2, concurrency=1).execute(
                self.small, load(self.base), Path(d) / "run")
            result = read(out / "score.json")
            by_matrix = {row["matrix_id"]: row for row in result["matrices"]}
            self.assertEqual(by_matrix[early]["status"], "incomplete")
            self.assertEqual(by_matrix[full]["status"], "qualified")
            self.assertEqual(by_matrix[full]["coordinator_artifact_error"]["error"], "Missing final summary")
            self.assertIsNone(result["geomean_speedup"])

    def test_transport_failure_does_not_issue_next_slot(self):
        def runner(harness, role, context, source, dest):
            self.assertNotIn("hints", next(iter(context["evidence"].values())))
            self.assertIsNone(source)
            raise Pause("Fixture disconnect")

        with tempfile.TemporaryDirectory() as d:
            adapter = SpmvAdapter(self.small, Runtime(runner, FixtureEvaluator(), concurrency=1), Path(d), self.empty)
            out = adapter.execute(self.small.id, None, "disconnected")
            self.assertEqual(adapter.score(out, self.small.id)["status"], "incomplete")
            self.assertEqual(len(list(out.glob("matrices/*/*/*/slot-issued.json"))), 1)

    def test_generated_source_reaches_correctness_without_review_and_skips_timing_on_failure(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        device = {"uuid": policy["devices"]["0"]}
        source_bytes = SEED.read_bytes() + b"\n// Generated fixture\n"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            candidate = root / "candidate.cuh"
            candidate.write_bytes(source_bytes)
            matrix = root / "matrix.mtx"
            matrix.write_bytes(b"%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 1\n")
            case = {"matrix_id": "fixture/matrix", "input_ref": matrix.name, "matrix_sha256": sha256(matrix),
                    "rows": 1, "cols": 1}
            nvcc = root / "nvcc"
            nvcc.write_bytes(b"compiler fixture")
            evaluator = A100Evaluator(root, policy)

            def run_with_fixture_lease(case, dest, state, stop, work):
                return work(dest / "attempt-01", device["uuid"])

            def command(args, env, dest, **kwargs):
                if args[0] == str(nvcc):
                    Path(args[args.index("-o") + 1]).write_bytes(b"compiled fixture")
                    return {"returncode": 0, "elapsed_seconds": 0.0}
                self.assertEqual(dest.name, "varying-x-0")
                return {"returncode": 1}

            output = root / "evaluation"
            with (mock_patch.object(evaluator, "with_lease", side_effect=run_with_fixture_lease),
                  mock_patch.object(gpu, "device_lock", return_value=nullcontext(device)),
                  mock_patch.object(gpu, "NVCC", str(nvcc)),
                  mock_patch.object(gpu.subprocess, "check_output", return_value="release 12.2"),
                  mock_patch.object(gpu, "command", side_effect=command) as measured):
                result = evaluator.evaluate(case, candidate, output, {}, threading.Event())
            self.assertEqual(result["status"], "validation_failed")
            self.assertEqual(result["failure_stage"], "correctness")
            self.assertFalse(result["correct"])
            self.assertIsNone(result["solve_ms"])
            self.assertEqual(result["source_sha256"], sha256(candidate))
            self.assertEqual([call.args[2].name for call in measured.call_args_list],
                             ["benchmark-compile", "probe-compile", "profile-compile", "varying-x-0"])

    def test_cuda_platform_failure_pauses_before_candidate_work(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        stop = threading.Event()
        state = {"interference_retests": 0}
        with tempfile.TemporaryDirectory() as d:
            evaluator = A100Evaluator(d, policy)
            with (mock_patch.object(gpu_pool, "lease", return_value=nullcontext({"uuid": policy["devices"]["0"]})),
                  mock_patch.object(gpu, "require_cuda", side_effect=RuntimeError("cuInit returned 802")),
                  mock_patch.object(evaluator, "matrix") as candidate_work):
                with self.assertRaisesRegex(Pause, "GPU platform health check failed.*802"):
                    evaluator.with_lease(self.small.cases[0], Path(d) / "gpu", state, stop, candidate_work)
                candidate_work.assert_not_called()
            self.assertTrue(stop.is_set())
            self.assertEqual(state["interference_retests"], 0)
            receipt = read(Path(d) / "gpu/attempt-01/failure.json")
            self.assertIn("cuInit returned 802", receipt["error"])

    def test_interference_retries_preserve_failures_and_prefer_another_card(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        devices = policy["devices"]
        inventory = {"devices": [
            {"index": index, "uuid": uuid, "name": "A100-SXM4-80GB", "mig": "Disabled",
             "utilization_percent": 0, "memory_used_mib": 0, "has_compute_process": index not in {"0", "1"}}
            for index, uuid in devices.items()
        ]}
        error = RuntimeError("Foreign GPU activity detected on GPU-test")
        stop, state = threading.Event(), {}
        with (tempfile.TemporaryDirectory() as d,
              mock_patch.object(gpu_pool, "snapshot", return_value=inventory),
              mock_patch.object(gpu, "device_lock", side_effect=lambda i: nullcontext({"uuid": devices[i]})) as lock,
              mock_patch.object(gpu, "require_cuda")):
            evaluator = A100Evaluator(d, policy)
            target = Path(d) / "uncapped"
            work = Mock(side_effect=[error] * 5 + [{"status": "passed"}])
            self.assertEqual(evaluator.with_lease(self.small.cases[0], target, state, stop, work)["status"], "passed")
            self.assertEqual(state["interference_retests"], 5)
            self.assertEqual(len(list(target.glob("attempt-*/failure.json"))), 5)
            self.assertEqual([call.args[0] for call in lock.call_args_list], ["0", "1"] * 3)

            target = Path(d) / "capped"
            evaluator = A100Evaluator(d, {**policy, "interference_retries": 1})
            work = Mock(side_effect=error)
            with self.assertRaisesRegex(Pause, "cumulative interference retest cap"):
                evaluator.with_lease(self.small.cases[0], target, {}, stop, work)
            self.assertEqual(work.call_count, 2)

            work = Mock(side_effect=ValueError("Unrelated evaluation failure"))
            with self.assertRaisesRegex(ValueError, "Unrelated evaluation failure"):
                evaluator.with_lease(self.small.cases[0], Path(d) / "other-error", {}, stop, work)
            work.assert_called_once()

    def test_gpu_admission_leases_on_first_idle_observation(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        inventory = {"devices": [
            {"index": index, "uuid": uuid, "name": "A100-SXM4-80GB", "mig": "Disabled",
             "utilization_percent": 0, "memory_used_mib": 0, "has_compute_process": index != "1"}
            for index, uuid in policy["devices"].items()
        ]}
        identity = {"uuid": policy["devices"]["1"]}
        with (tempfile.TemporaryDirectory() as d, mock_patch.object(gpu_pool, "snapshot", return_value=inventory) as snapshot,
              mock_patch.object(gpu, "device_lock", return_value=nullcontext(identity)) as lock,
              mock_patch.object(gpu_pool.time, "sleep") as sleep):
            for job in ("seed", "candidate"):
                out = Path(d) / job
                with gpu_pool.lease(policy, out) as leased:
                    self.assertEqual(leased["index"], "1")
                self.assertEqual(read(out / "status.json")["status"], "leased")
            self.assertEqual(snapshot.call_count, 2)
            self.assertEqual([call.args for call in lock.call_args_list], [("1",), ("1",)])
            sleep.assert_not_called()

    def test_gpu_admission_polls_only_while_all_devices_are_busy(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        all_busy = {"devices": [
            {"index": index, "uuid": uuid, "name": "A100-SXM4-80GB", "mig": "Disabled",
             "utilization_percent": 0, "memory_used_mib": 0, "has_compute_process": True}
            for index, uuid in policy["devices"].items()
        ]}
        one_idle = {"devices": [{**device, "has_compute_process": device["index"] != "2"}
                                for device in all_busy["devices"]]}
        with (tempfile.TemporaryDirectory() as d, mock_patch.object(gpu_pool, "snapshot", side_effect=[all_busy, one_idle]),
              mock_patch.object(gpu, "device_lock", return_value=nullcontext({"uuid": policy["devices"]["2"]})) as lock,
              mock_patch.object(gpu_pool.time, "sleep") as sleep):
            with gpu_pool.lease(policy, Path(d) / "candidate") as leased:
                self.assertEqual(leased["index"], "2")
            sleep.assert_called_once_with(policy["poll_seconds"])
            lock.assert_called_once_with("2")

    def test_gpu_admission_does_not_rescan_after_cancellation(self):
        policy = read(ROOT / "configs/spmv/a100-pool.json")
        stop = threading.Event()
        stop.set()
        with tempfile.TemporaryDirectory() as d, mock_patch.object(gpu_pool, "snapshot") as snapshot:
            out = Path(d) / "lease"
            with self.assertRaisesRegex(InterruptedError, "cancelled"):
                with gpu_pool.lease(policy, out, stop=stop):
                    self.fail("Cancelled queue acquired a GPU")
            snapshot.assert_not_called()
            self.assertEqual(read(out / "status.json")["status"], "cancelled")
            self.assertFalse((out / "lease.json").exists())

    def test_continue_archived_slots_without_replaying_paid_workers(self):
        profiled = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

            def profile(self, case, evaluation, dest, state, stop):
                profiled.append(case["matrix_id"])
                return {"source_sha256": sha256(evaluation.parent / "candidate.cuh"),
                        "gpu": "fixture", "counters": [{"Metric Name": "fixture"}]}

        generated = []

        def runner(harness, role, context, incumbent, dest, **options):
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                return {"source": "// generated once", "evidence_ids": [], "rationale": "Fixture"}
            plan = context.get("experiment_budget")
            prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
            if plan:
                self.assertEqual(plan["incumbent_solve_ms"], 1.0)
                self.assertEqual(len(prior), plan["next_coder_slot"] - 1)
                restored = tool(options["tools"], "profile_incumbent")
                self.assertEqual(restored["status"], "available", restored)
                self.assertTrue(restored["cached"])
                self.assertIn(restored["evidence_id"], context["evidence"])
            repeat = 3 if context["matrix_id"] == self.small.cases[0]["matrix_id"] else 1
            for _ in range(repeat):
                delegate(options["tools"], "coder", *prior)
            if not plan and repeat == 1:
                self.assertEqual(tool(options["tools"], "profile_incumbent")["status"], "available")
            return {"summary": "End of fixture session"}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            evaluator = ReceiptEvaluator()
            archived = Runtime(runner, evaluator, attempts=3).execute(self.small, harness, root / "old")
            self.assertEqual(read(archived / "score.json")["status"], "incomplete")
            self.assertEqual(len(generated), 4)
            # Ancestor and child runs can have the same run ID in distinct archive directories.
            ancestor = root / "reconciled" / archived.name
            ancestor.mkdir(parents=True)
            write_json(ancestor / "manifest.json", read(archived / "manifest.json"))
            write_json(archived / "continuation.json", {"archive": str(ancestor)})
            runtime = Runtime(runner, evaluator, attempts=3, complete_coder_budget=True, resume_rollout=archived)
            rollout = runtime.execute(self.small, harness, root / "new")
            self.assertTrue(read(rollout / "score.json")["all_pass"])
            self.assertTrue(read(rollout / "manifest.json")["runtime"]["complete_coder_budget"])
            for case in self.small.cases:
                mid = case["matrix_id"]
                self.assertEqual([i for matrix, i in generated if matrix == mid], [1, 2, 3])
            mid = self.small.cases[1]["matrix_id"]
            previous = archived / "matrices" / mid
            resumed = rollout / "matrices" / mid
            self.assertEqual(read(previous / "matrix-state.json")["coder_slots"], 1)
            self.assertEqual(read(resumed / "matrix-state.json")["coder_slots"], 3)
            self.assertEqual(read(resumed / "coordinator-cont-02/slot-issued.json")["role"], "coordinator")
            self.assertEqual(read(previous / "coder-01/feedback.json"), read(resumed / "coder-01/feedback.json"))
            self.assertFalse((previous / "coder-02").exists())
            self.assertEqual(profiled, [mid])

    def test_continue_settled_slots_after_a_gpu_pause_without_matrix_state(self):
        generated = []

        class ReceiptEvaluator(FixtureEvaluator):
            def __init__(self, timeout):
                self.policy = {"timeout_seconds": timeout, "interference_retries": None,
                               "authorization": "fixture"}

            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        paused_matrix = self.small.cases[0]["matrix_id"]

        def runner(harness, role, context, incumbent, dest, **options):
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "planner":
                return {"strategy": "Keep the tested CSR row mapping.", "assumptions": [],
                        "fallback": "Use the generic CSR path.", "evidence_ids": []}
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                return {"source": f"// candidate {context.get('slot')}", "evidence_ids": [],
                        "rationale": "Continue from settled feedback."}
            if role != "coordinator":
                raise AssertionError(f"Unexpected role {role}")
            plan = context.get("experiment_budget")
            prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
            self.assertEqual(len(prior), plan["next_coder_slot"] - 1)
            budget_total = context["budget"]["coder_slots"]
            max_new = plan["remaining"]["coder_slots"]
            if budget_total == 2 and context["matrix_id"] == paused_matrix:
                max_new = min(max_new, 1)
            if budget_total == 2 and context["matrix_id"] == paused_matrix and plan["next_coder_slot"] > 1:
                max_new = 0
            for _ in range(max_new):
                planned = delegate(options["tools"], "planner", *prior)
                coder = delegate(options["tools"], "coder", *prior, planned["evidence_id"])
                if coder.get("evidence_id"):
                    prior.append(coder["evidence_id"])
            return {"summary": "Continue from persisted matrix receipts."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            old = Runtime(runner, ReceiptEvaluator(7200), attempts=2, auxiliary=4, concurrency=8,
                          complete_coder_budget=True).execute(self.small, harness, root / "old")
            old_score = read(old / "score.json")
            first = old / "matrices" / paused_matrix
            first_row = next(row for row in old_score["matrices"] if row["matrix_id"] == paused_matrix)
            self.assertEqual(first_row["status"], "incomplete")
            self.assertEqual(len(list(first.glob("coder-*/slot-issued.json"))), 1)
            (first / "matrix-state.json").unlink()
            first_row["error"] = "Pause: Rollout paused during GPU admission"
            first_row.pop("failure_code", None)
            (old / "score.json").write_text(encode(old_score) + "\n", encoding="utf-8")

            generated.clear()
            with self.assertRaisesRegex(ValueError, "may reduce, but cannot increase, model concurrency"):
                Runtime(runner, ReceiptEvaluator(86400), attempts=3, auxiliary=6, concurrency=9,
                        complete_coder_budget=True, resume_rollout=old).execute(
                            self.small, harness, root / "invalid-concurrency")
            with self.assertRaisesRegex(ValueError, "may increase, but cannot reduce, the GPU admission timeout"):
                Runtime(runner, ReceiptEvaluator(3600), attempts=3, auxiliary=6, concurrency=4,
                        complete_coder_budget=True, resume_rollout=old).execute(
                            self.small, harness, root / "invalid-timeout")
            resumed = Runtime(runner, ReceiptEvaluator(86400), attempts=3, auxiliary=6, concurrency=4,
                              complete_coder_budget=True, resume_rollout=old).execute(
                                  self.small, harness, root / "resumed")
            self.assertEqual(read(resumed / "continuation.json")["runtime_change"],
                             {"model_concurrency": [8, 4], "gpu_admission_timeout_seconds": [7200, 86400]})
            self.assertTrue(read(resumed / "score.json")["all_pass"])
            self.assertEqual([slot for matrix, slot in generated if matrix == paused_matrix], [2, 3])
            for case in self.small.cases:
                mid = case["matrix_id"]
                self.assertEqual(read(resumed / "matrices" / mid / "matrix-state.json")["coder_slots"], 3)
                self.assertEqual(read(resumed / "matrices" / mid / "coder-01/feedback.json"),
                                 read(old / "matrices" / mid / "coder-01/feedback.json"))
            inherited = read(resumed / "continuation.json")["matrices"]
            self.assertEqual(inherited[paused_matrix]["inherited_coder"], 1)
            self.assertEqual(inherited[paused_matrix]["inherited_auxiliary"], 1)

    def test_resume_settled_coder_budget_after_rollout_pause_for_qualification(self):
        generated = []
        blind_checks = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

            def blind(self, case, evaluation, dest, state, stop):
                blind_checks.append(case["matrix_id"])
                return super().blind(case, evaluation, dest, state, stop)

        def runner(harness, role, context, incumbent, dest, **options):
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                return {"source": f"// candidate {context['slot']}", "evidence_ids": [],
                        "rationale": "Reuse measured candidates during qualification recovery."}
            plan = context.get("experiment_budget")
            prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
            for _ in range(plan["remaining"]["coder_slots"]):
                result = delegate(options["tools"], "coder", *prior)
                if result.get("evidence_id"):
                    prior.append(result["evidence_id"])
            return {"summary": "All configured Coder slots settled."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            old = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                          complete_coder_budget=True).execute(self.small, harness, root / "old")
            self.assertTrue(read(old / "score.json")["all_pass"])
            old_slots = list(generated)
            self.assertEqual(len(old_slots), 2 * len(self.small.cases))
            old_score = read(old / "score.json")
            for index, row in enumerate(old_score["matrices"]):
                mid = row["matrix_id"]
                matrix = old / "matrices" / mid
                for item in matrix.glob("qualification-*"):
                    if item.is_dir():
                        import shutil
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                if index == 0:
                    partial = matrix / "qualification-01"
                    (partial / "compile").mkdir(parents=True)
                    (partial / "compile" / "record.json").write_text("{}\n", encoding="utf-8")
                row["status"] = "incomplete"
                row["error"] = "Pause: Rollout paused after all Coder slots settled"
                row.pop("failure_code", None)
            (old / "score.json").write_text(encode(old_score) + "\n", encoding="utf-8")

            generated.clear()
            resumed = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                              complete_coder_budget=True, resume_rollout=old).execute(
                                  self.small, harness, root / "resumed")
            self.assertTrue(read(resumed / "score.json")["all_pass"])
            self.assertEqual(generated, [])
            self.assertEqual(len(blind_checks), 2 * len(self.small.cases))
            self.assertEqual(read(resumed / "manifest.json")["role_budget"]["coder_slots"],
                             read(old / "manifest.json")["role_budget"]["coder_slots"])
            for case in self.small.cases:
                mid = case["matrix_id"]
                matrix = resumed / "matrices" / mid
                self.assertEqual(len(list(matrix.glob("coder-*/slot-issued.json"))), 2)
                self.assertEqual(read(matrix / "matrix-state.json")["coder_slots"], 2)
                self.assertTrue(read(matrix / "qualification-01/decision.json")["passed"])

    def test_resume_archived_coder_transport_failure_without_replaying_issued_slot(self):
        generated = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        def runner(harness, role, context, incumbent, dest, **options):
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                return {"source": f"// candidate {context['slot']}", "evidence_ids": [],
                        "rationale": "Fixture candidate."}
            if role == "planner":
                return {"strategy": "Keep a compact CSR mapping.", "assumptions": [],
                        "fallback": "Use the incumbent CSR mapping.", "evidence_ids": []}
            plan = context.get("experiment_budget")
            prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
            for _ in range(plan["remaining"]["coder_slots"]):
                strategy = delegate(options["tools"], "planner", *prior)
                result = delegate(options["tools"], "coder", *prior, strategy["evidence_id"])
                if result.get("evidence_id"):
                    prior.append(result["evidence_id"])
            return {"summary": "Completed all fixture Coder slots."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            evaluator = ReceiptEvaluator()
            old = Runtime(runner, evaluator, attempts=2, auxiliary=4,
                          complete_coder_budget=True).execute(self.small, harness, root / "old")
            self.assertTrue(read(old / "score.json")["all_pass"])
            failed_matrix = self.small.cases[0]["matrix_id"]
            failed = old / "matrices" / failed_matrix / "coder-01"
            failed.joinpath("feedback.json").unlink()
            failed.joinpath("candidate.cuh").unlink()
            failed.joinpath("session-result.json").write_text(
                encode({"exit_code": 1, "completed_model_steps": 0, "usage_events": []}) + "\n",
                encoding="utf-8")
            failed.joinpath("events.jsonl").write_text(
                encode({"type": "error", "error": {"name": "APIError", "data": {
                    "message": "Cannot connect to API: ECONNREFUSED"}}}) + "\n", encoding="utf-8")
            for qualification in (old / "matrices" / failed_matrix).glob("qualification-*"):
                import shutil
                shutil.rmtree(qualification)
            score = read(old / "score.json")
            for row in score["matrices"]:
                row.update(status="incomplete", error="Pause: rollout stopped after transport failure")
            (old / "score.json").write_text(encode(score) + "\n", encoding="utf-8")

            generated.clear()
            resumed = Runtime(runner, evaluator, attempts=2, auxiliary=4,
                              complete_coder_budget=True, resume_rollout=old).execute(
                                  self.small, harness, root / "resumed")
            self.assertTrue(read(resumed / "score.json")["all_pass"])
            self.assertEqual(generated, [])
            matrix = resumed / "matrices" / failed_matrix
            receipt = read(matrix / "coder-01/feedback.json")
            self.assertEqual(receipt["status"], "infrastructure_failed")
            self.assertEqual(receipt["failure_stage"], "transport")
            self.assertIn("ECONNREFUSED", receipt["error"])
            self.assertFalse((old / "matrices" / failed_matrix / "coder-01/feedback.json").exists())
            self.assertEqual(len(list(matrix.glob("coder-*/slot-issued.json"))), 2)
            self.assertEqual(read(matrix / "matrix-state.json")["coder_slots"], 2)

    def test_resume_paused_matrix_before_its_first_coordinator(self):
        generated = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        def runner(harness, role, context, incumbent, dest, **options):
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                return {"source": f"// candidate {context['slot']}", "evidence_ids": [],
                        "rationale": "Resume this matrix's fresh budget."}
            if role == "planner":
                return {"strategy": "Use CSR.", "assumptions": [],
                        "fallback": "Use CSR.", "evidence_ids": []}
            plan = context.get("experiment_budget")
            prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
            for _ in range(plan["remaining"]["coder_slots"]):
                strategy = delegate(options["tools"], "planner", *prior)
                result = delegate(options["tools"], "coder", *prior, strategy["evidence_id"])
                if result.get("evidence_id"):
                    prior.append(result["evidence_id"])
            return {"summary": "Completed fresh matrix budget."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            old = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                          complete_coder_budget=True).execute(self.small, harness, root / "old")
            old_score = read(old / "score.json")
            fresh = self.small.cases[0]["matrix_id"]
            row = next(item for item in old_score["matrices"] if item["matrix_id"] == fresh)
            row.update(status="incomplete", error="Pause: rollout stopped before first coordinator")
            for key in ("coder_slots", "planner_calls", "diagnostic_calls", "auxiliary_slots", "source",
                        "source_sha256", "solve_ms", "speedup", "correct"):
                row.pop(key, None)
            import shutil
            shutil.rmtree(old / "matrices" / fresh)
            (old / "matrices" / fresh).mkdir(parents=True)
            (old / "score.json").write_text(encode(old_score) + "\n", encoding="utf-8")
            generated.clear()

            resumed = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                              complete_coder_budget=True, resume_rollout=old).execute(
                                  self.small, harness, root / "resumed")
            self.assertTrue(read(resumed / "score.json")["all_pass"])
            self.assertEqual([slot for matrix, slot in generated if matrix == fresh], [1, 2])
            self.assertEqual(read(resumed / "matrices" / fresh / "matrix-state.json")["coder_slots"], 2)

    def test_worker_transport_failure_consumes_issued_slot_without_stopping_other_matrices(self):
        generated = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        def runner(harness, role, context, incumbent, dest, **options):
            if role == "coder":
                slot = context["slot"]
                generated.append((context["matrix_id"], slot))
                if context["matrix_id"] == self.small.cases[0]["matrix_id"] and slot == 1:
                    write_json(dest / "session-result.json", {"exit_code": 1, "completed_model_steps": 0})
                    (dest / "events.jsonl").write_text(
                        encode({"type": "error", "error": {"name": "APIError", "data": {
                            "message": "Cannot connect to API: ECONNREFUSED"}}}) + "\n", encoding="utf-8")
                    raise Pause("OpenCode failed or event stream is incomplete")
                write_json(dest / "session-result.json", {"exit_code": 0})
                return {"source": f"// candidate {slot}", "evidence_ids": [],
                        "rationale": "Fixture candidate after a settled transport failure."}
            write_json(dest / "session-result.json", {"exit_code": 0})
            if role == "planner":
                return {"strategy": "Use CSR.", "assumptions": [], "fallback": "Use CSR.", "evidence_ids": []}
            if role == "coordinator":
                plan = context["experiment_budget"]
                prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
                for _ in range(plan["remaining"]["coder_slots"]):
                    strategy = delegate(options["tools"], "planner", *prior)
                    plan_refs = [strategy["evidence_id"]] if strategy.get("evidence_id") else []
                    coder = delegate(options["tools"], "coder", *prior, *plan_refs)
                    if coder.get("evidence_id"):
                        prior.append(coder["evidence_id"])
                return {"summary": "Used every Coder slot; transport failure remains recorded."}
            raise AssertionError(f"Unexpected role: {role}")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            result = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                             complete_coder_budget=True).execute(self.small, harness, root / "run")
            score = read(result / "score.json")
            if not score["all_pass"]:
                debug = {}
                for case in self.small.cases:
                    matrix = result / "matrices" / case["matrix_id"]
                    debug[case["matrix_id"]] = {"slots": [p.parent.name for p in matrix.glob("coder-*/slot-issued.json")],
                        "feedback": [read(p) for p in matrix.glob("coder-*/feedback.json")],
                        "tool_calls": [read(p) for p in matrix.glob("tool-calls/*.json")]}
                self.fail((score, generated, debug))
            self.assertEqual(len(generated), 4)
            mid = self.small.cases[0]["matrix_id"]
            feedback = read(result / "matrices" / mid / "coder-01/feedback.json")
            self.assertFalse(feedback["correct"])
            self.assertEqual(feedback["failure_stage"], "transport")
            self.assertEqual([item["coder_slots"] for item in score["matrices"]], [2, 2])

    def test_resume_issued_candidate_without_replaying_its_model_slot(self):
        generated = []

        class ReceiptEvaluator(FixtureEvaluator):
            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        def runner(harness, role, context, incumbent, dest, **options):
            self.assertEqual(role, "coder")
            slot = context["slot"]
            generated.append((context["matrix_id"], slot))
            write_json(dest / "session-result.json", {"exit_code": 0})
            return {"source": f"// candidate {slot}", "evidence_ids": [],
                    "rationale": "Use the already issued source and continue."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.empty)
            old = Runtime(runner, ReceiptEvaluator(), attempts=1).execute(
                self.small, harness, root / "old")
            pending_mid = self.small.cases[0]["matrix_id"]
            pending_slot = old / "matrices" / pending_mid / "coder-01"
            source_hash = sha256(pending_slot / "candidate.cuh")
            (pending_slot / "feedback.json").unlink()
            import shutil
            shutil.rmtree(pending_slot / "evaluation")
            generated.clear()

            resumed = Runtime(runner, ReceiptEvaluator(), attempts=2, resume_rollout=old).execute(
                self.small, harness, root / "resumed")
            self.assertTrue(read(resumed / "score.json")["all_pass"])
            self.assertEqual(generated, [(case["matrix_id"], 2) for case in self.small.cases])
            recovered = resumed / "matrices" / pending_mid / "coder-01"
            self.assertEqual(sha256(recovered / "candidate.cuh"), source_hash)
            feedback = read(recovered / "feedback.json")
            self.assertEqual(feedback["recovered_from"], "issued_candidate_without_evaluation")
            self.assertEqual(feedback["evaluation_dir"], "evaluation-recovery-01")
            self.assertTrue(feedback["correct"])
            self.assertTrue((recovered / "evaluation-recovery-01/gpu/attempt-01/original/result.json").is_file())
            self.assertFalse((pending_slot / "feedback.json").exists())
            self.assertEqual(read(resumed / "matrices" / pending_mid / "matrix-state.json")["coder_slots"], 2)

    def test_extend_completed_rollout_with_five_more_coder_slots(self):
        generated = []
        blind_checks = []

        class ReceiptEvaluator(FixtureEvaluator):
            def blind(self, case, evaluation, dest, state, stop):
                blind_checks.append(case["matrix_id"])
                return super().blind(case, evaluation, dest, state, stop)

            def evaluate(self, case, source, dest, state, stop):
                result = super().evaluate(case, source, dest, state, stop)
                write_json(dest / "gpu/attempt-01/original/result.json",
                           {**result, "latency_ms": result["solve_ms"]})
                return result

        def runner(harness, role, context, incumbent, dest, **options):
            if role == "coder":
                generated.append((context["matrix_id"], context["slot"]))
                write_json(dest / "session-result.json", {"exit_code": 0})
                return {"source": f"// candidate {context['slot']}", "evidence_ids": [],
                        "rationale": "Continue the measured search."}
            plan = context.get("experiment_budget")
            if plan:
                prior = [ref for ref in context["evidence"] if ref.startswith("feedback:")]
                self.assertEqual(len(prior), plan["next_coder_slot"] - 1)
                for _ in range(plan["remaining"]["coder_slots"]):
                    result = delegate(options["tools"], "coder", *prior)
                    if result.get("evidence_id"):
                        prior.append(result["evidence_id"])
            return {"summary": "Completed the requested Coder budget."}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            harness = load(self.base)
            old = Runtime(runner, ReceiptEvaluator(), attempts=2, auxiliary=4,
                          complete_coder_budget=True).execute(self.small, harness, root / "old")
            self.assertTrue(read(old / "score.json")["all_pass"])
            generated.clear()
            new = Runtime(runner, ReceiptEvaluator(), attempts=3, auxiliary=6,
                          complete_coder_budget=True, extend_rollout=old).execute(
                              self.small, harness, root / "new")
            self.assertTrue(read(new / "score.json")["all_pass"], read(new / "score.json"))
            self.assertEqual(read(new / "continuation.json")["mode"], "budget_extension")
            self.assertEqual(len(blind_checks), 2, "re-use qualified sources without repeating blind GPU checks")
            for case in self.small.cases:
                mid = case["matrix_id"]
                self.assertEqual([slot for matrix, slot in generated if matrix == mid], [3])
                self.assertEqual(read(new / "matrices" / mid / "matrix-state.json")["coder_slots"], 3)
                self.assertEqual(read(new / "matrices" / mid / "coder-01/feedback.json"),
                                 read(old / "matrices" / mid / "coder-01/feedback.json"))
                self.assertFalse((old / "matrices" / mid / "coder-03").exists())

    def test_auxiliary_budget_only_covers_workers(self):
        with self.assertRaisesRegex(ValueError, "auxiliary must be nonnegative"):
            budget(load(self.base), 5, -1)
        self.assertEqual(budget(load(self.base), 5, 0), {"coder_slots": 5, "worker_auxiliary_slots": 0})
        self.assertEqual(budget(load(self.base), 5, 10), {"coder_slots": 5, "worker_auxiliary_slots": 10})
        self.assertEqual(budget(load(self.empty), 5, 10), {"coder_slots": 5, "worker_auxiliary_slots": 0})

    def test_trajectory_budget_keeps_every_matrix_and_diverse_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = score(self.task, {})
            write_json(root / "score.json", rows)
            first, last = (rows["matrices"][index]["matrix_id"] for index in (0, -1))
            for slot in range(1, 6):
                folder = root / "matrices" / first / f"coder-{slot:02d}"
                write_json(folder / "slot-issued.json", {})
                write_json(folder / "feedback.json", {"slot": slot, "status": "artifact_failed", "error": "x" * 600})
            folder = root / "matrices" / last
            write_json(folder / "seed-profile/profile-evidence.json", {"phase": "seed", "evidence_id": "ncu:test",
                       "source_sha256": "fixture", "counters": [{"Metric Name": "test", "Metric Value": "1"}]})
            adapter = SpmvAdapter(self.task, Runtime(None, None), root)
            result = adapter.trajectory(root, obs_trunc=800)
            self.assertEqual(len(result["matrices"]), 25)
            self.assertEqual(result["matrices"][0]["outcomes"], {"artifact_failed": 5})
            self.assertEqual(result["matrices"][-1]["profiles"], {"available": 1})
            self.assertEqual([(item["kind"], item["matrix_id"]) for item in result["examples"]],
                             [("artifact_failed", first), ("ncu", last)])
            self.assertEqual(adapter.trajectory(root, obs_trunc=0)["matrices"], result["matrices"])

    def test_search_rolls_back_unconfirmed_gain(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2, "search-1-inv": 1,
                                             "search-1-dom": 1, "search-1-confirmation": 3})

        def editor(role, dest, context):
            adapter.events.append(f"edit:{role}")
            if role == "compose":
                self.assertEqual(set(context["branches"]), {"inv", "dom"})
                self.assertIn("search-1-dom", context["branches"]["dom"]["trajectory"])
            content = {"inv": "Check artifacts before submission.\n",
                       "dom": "Group long rows when evidence supports it.\n",
                       "compose": "Check artifacts and group long rows only when justified.\n"}
            return {"files": {"systemprompt.md": content[role]}, "notes": "Evidence from the fixture rollouts."}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            results = search(adapter, load(self.base), editor, out, rounds=1)
            self.assertEqual(adapter.events, ["run:search-h0", "edit:inv", "edit:dom", "run:search-1-inv",
                                              "run:search-1-dom", "edit:compose", "run:search-1-confirmation"])
            self.assertEqual(results[0]["decision"], "rolled_back")
            self.assertFalse(results[0]["accepted"])
            self.assertFalse((out / "h1").exists())

    def test_search_can_adopt_combination_without_individual_gains(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2, "search-1-inv": 3, "search-1-dom": 3,
                                             "search-1-confirmation": 1, "search-2-inv": 1, "search-2-dom": 1})
        before = load(self.base).files
        inv = {WORKFLOW: before[WORKFLOW] + "\nReuse a useful plan across attempts.\n",
               "systemprompt.md": before["systemprompt.md"] + "\nUse measured feedback.\n",
               "guardrails.md": before["guardrails.md"] + "\nCheck output shape.\n"}
        dom = {"LongTermMEMORY.md": "Check load balance for long-tailed rows.\n"}

        def editor(role, dest, context):
            if context["round"] == 2:
                self.assertIn(role, {"inv", "dom"})
                self.assertEqual(context["current_rollout"]["rollout"], "search-1-confirmation")
                self.assertEqual(context["history"][0]["decision"], "adopted")
                files = {"systemprompt.md": inv["systemprompt.md"]} if role == "inv" else {}
                return {"files": files, "notes": "Keep confirmed checkpoint."}
            files = {"inv": inv, "dom": dom, "compose": {**inv, **dom}}[role]
            return {"files": files, "notes": "Check the measured effect of these edits."}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            results = search(adapter, load(self.base), editor, out, rounds=2)
            self.assertEqual(adapter.trees["search-1-inv"], {**before, **inv})
            self.assertEqual(adapter.trees["search-1-dom"], {**before, **dom})
            self.assertEqual(load(out / "h1").files, {**before, **inv, **dom})
            self.assertEqual([result["decision"] for result in results], ["adopted", "kept_parent"])
            self.assertFalse(any(key.startswith("search-2-") for key in adapter.trees))
            self.assertEqual({branch["evaluation"] for branch in results[1]["branches"].values()}, {"reused_parent"})

    def test_incomplete_branch_stops_before_composition(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2, "search-1-inv": 1, "search-1-dom": None})

        def editor(role, dest, context):
            self.assertIn(role, {"inv", "dom"})
            return {"files": {"systemprompt.md": f"Test a {role.upper()} change.\n"}, "notes": "Measure the edit."}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            self.assertEqual(search(adapter, load(self.base), editor, out, rounds=1), [])
            decision = read(out / "round-01/decision.json")
            self.assertEqual((decision["decision"], decision["stage"]), ("paused", "dom"))
            self.assertEqual(decision["branches"]["inv"]["status"], "complete")


    def test_search_requires_all_coder_slots_before_composition(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2, "search-1-inv": 1, "search-1-dom": 1},
                                coder_slots={("search-1-dom", self.small.cases[0]["matrix_id"]): 8})

        def editor(role, dest, context):
            if role == "compose":
                self.fail("composition must wait until every matrix uses the full Coder budget")
            return {"files": {"systemprompt.md": f"Test a {role.upper()} change.\n"}, "notes": "Measure the edit."}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            self.assertEqual(search(adapter, load(self.base), editor, out, rounds=2,
                                    require_complete_rollouts=True, expected_coder_slots=10), [])
            decision = read(out / "round-01/decision.json")
            self.assertEqual((decision["decision"], decision["stage"]), ("paused", "dom"))
            self.assertEqual(decision["branches"]["inv"]["evaluation"], "measured")
            self.assertEqual(decision["branches"]["dom"]["evaluation"], "incomplete_rollout")
            self.assertFalse((out / "round-02").exists())

    def test_strict_search_pauses_on_invalid_branch_proposal(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2})

        def editor(role, dest, context):
            raise ValueError("archived proposal did not validate")

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            self.assertEqual(search(adapter, load(self.base), editor, out, rounds=2,
                                    continue_invalid=True, require_complete_rollouts=True,
                                    expected_coder_slots=10), [])
            decision = read(out / "round-01/decision.json")
            self.assertEqual((decision["decision"], decision["stage"]), ("paused", "inv"))
            self.assertFalse((out / "round-02").exists())

    def test_long_search_rejects_bad_editor_output_but_allows_next_round(self):
        adapter = SearchAdapter(self.small, {"search-h0": 2, "search-1-dom": 1})

        def editor(role, dest, context):
            if context["round"] == 2:
                self.assertEqual(context["history"][0]["decision"], "kept_parent")
                return {"files": {}, "notes": "Keep the evaluated parent."}
            if role == "inv":
                return {"unexpected": True}
            if role == "dom":
                return {"files": {"LongTermMEMORY.md": "Test a measured layout.\n"}, "notes": "Test the layout."}
            self.assertEqual(context["excluded_branches"], ["inv"])
            return {"files": {"../outside": "invalid"}, "notes": "Invalid path."}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "search"
            results = search(adapter, load(self.base), editor, out, rounds=2, continue_invalid=True)
            self.assertEqual([result["decision"] for result in results], ["kept_parent", "kept_parent"])
            self.assertEqual(results[0]["branches"]["inv"]["evaluation"], "rejected_proposal")
            self.assertEqual(results[0]["branches"]["dom"]["evaluation"], "measured")
            self.assertIn("rejection", results[0]["composition"])
            self.assertEqual(len(read(out / "experience.json")), 2)
