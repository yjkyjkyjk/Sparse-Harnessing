"""Trusted A100 evaluation port; model workspaces never contain this state."""
from itertools import count
from pathlib import Path
import shutil
import threading

from . import gpu, gpu_pool
from .contracts import ROOT, Task, encode, read, sha256, within, write_json

ASSETS = ROOT / "benchmarks/spmv/evaluator_assets"
ABI = ASSETS / "sources/original/experiments/round4/harness/candidate_api.cuh"
SEED = ABI.with_name("candidate.cuh")
PROFILE = ROOT / "configs/spmv/a100-fp32-v2.json"
MATRIX_LOAD = "        const auto matrix = load_matrix_market<QiwuSpmvScalar>(matrix_path);"
WEIGHTS = '''        auto matrix = load_matrix_market<QiwuSpmvScalar>(matrix_path);
        const char* mode = std::getenv("QIWU_WEIGHT_MODE");
        if (!mode) throw std::runtime_error("Missing weight mode");
        for (size_t i = 0; i < matrix.values.size(); ++i) {
            const uint32_t code = static_cast<uint32_t>(i * 40503u + 19723u) & 1023u;
            matrix.values[i] = mode[0] == 'c' ? -0.75f :
                (static_cast<int>(code) - 511.5f) / 256.0f;
        }'''


class Pause(RuntimeError):
    pass


def foreign(error):
    return str(error).startswith("Foreign GPU activity detected on GPU-")


def with_matrix_field(case, path):
    with path.open("rb") as matrix:
        header = matrix.readline(1024).split()
    if not header or header[0] != b"%%MatrixMarket" or len(header) < 5:
        raise ValueError(f"Invalid Matrix Market header: {case['matrix_id']}")
    object_type, layout, field, _ = (token.lower() for token in header[1:5])
    if (object_type, layout) != (b"matrix", b"coordinate") or field not in {b"real", b"integer", b"pattern", b"complex"}:
        raise ValueError(f"Unsupported Matrix Market header: {case['matrix_id']}")
    field = field.decode("ascii")
    hints = {**case.get("hints", {}), "matrix_market_field": field}
    if field == "pattern":
        # Archived value statistics describe the old implicit weights.
        hints.pop("binary", None)
        hints.pop("distinct_fp32", None)
    return {**case, "hints": hints}


class A100Evaluator:
    def __init__(self, matrix_root, policy):
        gpu_pool.validate_policy(policy)
        self.matrix_root = Path(matrix_root)
        self.policy = policy
        self.lock = threading.Lock()
        self.compile_slots = threading.BoundedSemaphore(3)

    def preflight(self, task):
        if task.profile != read(PROFILE):
            raise ValueError("Unsupported evaluation profile")
        missing = [tool for tool in ("nvidia-smi", gpu.NVCC, gpu.NCU, gpu.SANITIZER) if not shutil.which(tool)]
        if missing:
            raise ValueError("Missing evaluator executables: " + ", ".join(missing))
        inventory = gpu_pool.snapshot()
        devices = {device["index"]: device for device in inventory["devices"]}
        for index, uuid in self.policy["devices"].items():
            device = devices.get(index, {})
            if (device.get("uuid") != uuid or "A100-SXM4-80GB" not in device.get("name", "")
                    or device.get("mig") != "Disabled"):
                raise ValueError(f"Expected a full pinned A100-SXM4-80GB at device index {index}")
        gpu.require_cuda()
        print(encode({"status": "gpu_preflight", "observed_unix": inventory["observed_unix"],
                      "idle_indices": gpu_pool.idle_devices(inventory, self.policy)}), flush=True)
        cases = []
        for case in task.cases:
            path = within(self.matrix_root, case["input_ref"])
            if sha256(path) != case["matrix_sha256"]:
                raise ValueError(f"Matrix digest mismatch: {case['matrix_id']}")
            cases.append(with_matrix_field(case, path))
        return Task.create(task.id, task.prompt, cases, task.profile, task.baseline)

    def with_lease(self, case, dest, state, stop, work):
        def verify_platform():
            try:
                gpu.require_cuda()
            except (OSError, RuntimeError) as exc:
                stop.set()
                raise Pause(f"GPU platform health check failed: {exc}") from exc

        cap = self.policy.get("interference_retries", 0)
        avoid_uuid = state.get("last_interference_gpu")
        with self.lock:
            for index in count(1):
                if stop.is_set():
                    raise Pause("Rollout paused")
                attempt = dest / f"attempt-{index:02d}"
                attempt.mkdir(parents=True, exist_ok=False)
                identity = None
                try:
                    with gpu_pool.lease(self.policy, attempt / "lease", stop=stop,
                                        avoid_uuid=avoid_uuid) as identity:
                        verify_platform()
                        result = work(attempt, identity["uuid"])
                        if isinstance(result, dict) and result.get("status") == "validation_failed":
                            verify_platform()
                        return result
                except (OSError, RuntimeError, ValueError) as exc:
                    write_json(attempt / "failure.json", {"error": str(exc), "matrix_id": case["matrix_id"]})
                    if isinstance(exc, TimeoutError) and not (attempt / "lease" / "lease.json").is_file():
                        stop.set()
                        raise Pause(str(exc)) from exc
                    if isinstance(exc, InterruptedError) and stop.is_set():
                        raise Pause("Rollout paused during GPU admission") from exc
                    if not foreign(exc):
                        raise
                    retests = state.get("interference_retests", 0)
                    if cap is not None and retests >= cap:
                        raise Pause("The matrix exhausted its cumulative interference retest cap") from exc
                    state["interference_retests"] = retests + 1
                    if identity is not None:
                        avoid_uuid = state["last_interference_gpu"] = identity["uuid"]

    def matrix(self, case):
        return {**case, "matrix_path": str(within(self.matrix_root, case["input_ref"]))}

    def evaluate(self, case, source, dest, state, stop):
        with self.compile_slots:
            if stop.is_set():
                raise Pause("Rollout paused")
            build = gpu.build(ASSETS, dest / "build", candidate=source)
        failed = [kind for kind, item in build["builds"].items() if not item["ok"]]
        if failed:
            stderr = dest / "build" / f"{failed[0]}-compile" / "stderr.txt"
            message = stderr.read_text(encoding="utf-8", errors="replace").strip() if stderr.is_file() else ""
            message = message.replace(f"{dest / 'build' / 'bundle'}/", "")
            return {"status": "compile_failed", "correct": False, "failure_stage": "compile",
                    "error": "Failed builds: " + ", ".join(failed) + (f"\n{message[:900]}" if message else "")}

        def work(attempt, uuid):
            result = gpu.evaluate(dest / "build", self.matrix(case), attempt / "original", uuid)
            if foreign(result.get("error")):
                raise RuntimeError(result["error"])
            return {"status": result["status"], "correct": result.get("correct", False),
                    "source_sha256": build["source_sha256"], "solve_ms": result.get("latency_ms"),
                    "preprocess_ms": result.get("preprocess_ms"), "gpu": result.get("gpu"),
                    "receipt": str(attempt / "original/result.json"), "error": result.get("error"),
                    "failure_stage": result.get("failure_stage")}

        return self.with_lease(case, dest / "gpu", state, stop, work)

    def profile(self, case, evaluation, dest, state, stop):
        def work(attempt, uuid):
            result = gpu.profile(evaluation / "build", self.matrix(case), attempt / "ncu", uuid)
            return {"source_sha256": result["source_sha256"], "gpu": uuid,
                    "counters": result["measured_counter_rows"][:40]}

        try:
            return self.with_lease(case, dest, state, stop, work)
        except (OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, Pause):
                raise
            return {"status": "unavailable"}

    def blind(self, case, evaluation, dest, state, stop):
        build = evaluation / "build"
        gpu.verify_build(build)
        if sha256(within(self.matrix_root, case["input_ref"])) != case["matrix_sha256"]:
            raise Pause("Blind check input changed")
        dest.mkdir()
        bundle = build / "bundle"
        probe = (bundle / "harness/varying_x_probe.cu").read_text(encoding="utf-8")
        if probe.count(MATRIX_LOAD) != 1:
            raise ValueError("Missing weighted probe anchor")
        path, binary = dest / "weighted.cu", dest / "weighted"
        path.write_text(probe.replace(MATRIX_LOAD, WEIGHTS), encoding="utf-8")
        args = [gpu.NVCC, "-O3", "-std=c++17", "-arch=sm_80", "-rdc=true",
                "-I", str(bundle / "harness/include"), "-I", str(bundle / "sources/original"),
                str(path), str(bundle / "sources/original/experiments/round4/harness/qiwu_wrapper.cu"),
                "-lcusparse", "-o", str(binary)]
        env = gpu.environment(self.matrix(case), "")
        if gpu.command(args, env, dest / "compile")["returncode"]:
            raise Pause("Weighted evaluator compilation failed")

        def work(attempt, uuid):
            env = gpu.environment(self.matrix(case), uuid)
            checks = []
            for mode in ("constant", "mixed"):
                for seed in range(3):
                    folder = attempt / f"{mode}-{seed}"
                    result = gpu.command([str(binary)], {**env, "QIWU_WEIGHT_MODE": mode,
                                         "DIAGNOSTIC_X_CASE": str(seed)}, folder, uuid=uuid)
                    if not result["returncode"]:
                        try:
                            gpu.measurement(folder / "stdout.txt")
                            checks.append(True)
                            continue
                        except ValueError:
                            pass
                    checks.append(False)
            write_json(attempt / "blind.json", {"checks": checks, "gpu": uuid})
            return all(checks)

        return self.with_lease(case, dest / "gpu", state, stop, work)
