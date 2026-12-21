"""Linux A100 build, guarded evaluation and separately bracketed NCU evidence."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

from .contracts import sha256, write_json

NVCC = "/usr/local/cuda-12.2/bin/nvcc"
NCU = "/usr/local/cuda-12.2/bin/ncu"
SANITIZER = "/usr/local/cuda-12.2/bin/compute-sanitizer"
_device_leases = threading.local()
METRICS = {
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg",
    "launch__waves_per_multiprocessor",
    "launch__registers_per_thread",
    "launch__grid_size",
    "launch__block_size",
}


def profile_source(original: str) -> str:
    anchor = '        stage = "solve";'
    if original.count(anchor) != 1:
        raise ValueError("The trusted warmup/solve boundary changed")
    bracket = '''        qiwu_spmv_check_cuda(cudaProfilerStart(), "start diagnostic range");
        qiwu_spmv_solve(storage, &context, stream);
        qiwu_spmv_check_cuda(cudaStreamSynchronize(stream), "diagnostic execute synchronize");
        qiwu_spmv_check_cuda(cudaProfilerStop(), "stop diagnostic range");
'''
    return '#include <cuda_profiler_api.h>\n' + original.replace(anchor, bracket + anchor)


def environment(case: dict, uuid: str) -> dict:
    result = {key: value for key, value in os.environ.items()
              if not key.startswith("KERNELPERF_") and key not in {"LD_PRELOAD", "LD_AUDIT", "DIAGNOSTIC_X_CASE"}
              and not any(marker in key.upper() for marker in ("API_KEY", "APIKEY", "SECRET", "TOKEN"))}
    result.update(CUDA_VISIBLE_DEVICES=uuid, KERNELPERF_MATRIX_PATH=case["matrix_path"],
                  KERNELPERF_MATRIX_ROWS=str(case["rows"]), KERNELPERF_MATRIX_COLS=str(case["cols"]),
                  KERNELPERF_WARMUP="5", KERNELPERF_ITERATIONS="20",
                  KERNELPERF_VALIDATION_SAFETY_FACTOR="4.0")
    result["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.2/lib64" + (":" + result["LD_LIBRARY_PATH"] if result.get("LD_LIBRARY_PATH") else "")
    return result


def require_cuda() -> None:
    """Check the driver without creating a compute context or launching a kernel."""
    probe = '''import ctypes
driver = ctypes.CDLL("libcuda.so.1")
status = driver.cuInit(0)
if status:
    description = ctypes.c_char_p()
    driver.cuGetErrorName(status, ctypes.byref(description))
    name = description.value.decode("ascii") if description.value else "unknown"
    raise SystemExit(f"cuInit returned {status} ({name})")
'''
    try:
        result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("A100 CUDA initialization probe timed out") from exc
    if result.returncode:
        detail = result.stderr.strip().splitlines()[-1:] or [f"probe exit {result.returncode}"]
        raise RuntimeError(f"A100 CUDA initialization failed: {detail[0]}")


def gpu_info(device: str) -> dict:
    output = subprocess.check_output(["nvidia-smi", "-i", device,
        "--query-gpu=uuid,name,driver_version,memory.total,mig.mode.current", "--format=csv,noheader,nounits"], text=True, timeout=20)
    fields = [part.strip() for part in output.strip().split(",")]
    if len(fields) != 5 or "A100-SXM4-80GB" not in fields[1] or fields[4] != "Disabled":
        raise RuntimeError("A full, MIG-disabled A100-SXM4-80GB is required")
    return dict(zip(("uuid", "name", "driver", "memory_MiB", "mig"), fields))


def guard(uuid: str, process_group: int | None = None):
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True, timeout=20)
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) == 2 and fields[0] == uuid:
            try:
                own = process_group is not None and os.getpgid(int(fields[1])) == process_group
            except ProcessLookupError:
                continue
            if not own:
                raise RuntimeError("Foreign GPU activity detected on " + uuid + ": pid=" + fields[1] +
                                   "; only this experiment may be stopped")


@contextmanager
def device_lock(device: str):
    import fcntl
    identity = gpu_info(device)
    held = getattr(_device_leases, "held", None)
    if held is None:
        held = _device_leases.held = {}
    if identity["uuid"] in held:
        guard(identity["uuid"])
        yield held[identity["uuid"]]
        return
    with open("/tmp/spmv-a100-handoff-" + identity["uuid"] + ".lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard(identity["uuid"])
        utilization = subprocess.check_output(["nvidia-smi", "-i", identity["uuid"],
            "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        if not utilization.isdigit() or int(utilization) > 5:
            raise RuntimeError("The selected A100 is not idle")
        held[identity["uuid"]] = identity
        try:
            yield identity
        finally:
            del held[identity["uuid"]]


def command(args: list[str], env: dict, destination: Path, *, uuid=None, timeout=600) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    if uuid:
        guard(uuid)
    started = time.monotonic()
    record = {"command": args, "started_unix": time.time()}
    process = None
    with (destination / "stdout.txt").open("x", encoding="utf-8") as stdout, (destination / "stderr.txt").open("x", encoding="utf-8") as stderr:
        try:
            process = subprocess.Popen(args, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            while process.poll() is None:
                if uuid:
                    guard(uuid, process.pid)
                if time.monotonic() - started > timeout:
                    raise TimeoutError("The guarded command exceeded its timeout")
                time.sleep(0.25)
            if uuid:
                guard(uuid)
            record["returncode"] = process.returncode
        except BaseException as error:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            record.update(error_type=type(error).__name__, error=str(error), returncode=process.returncode if process else None)
            raise
        finally:
            record.update(elapsed_seconds=time.monotonic() - started, finished_unix=time.time())
            write_json(destination / "record.json", record)
    return record


def measurement(path: Path) -> dict:
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "runtime_ms" in value:
            if value.get("valid") is False:
                metadata = value.get("metadata")
                mismatches = metadata.get("mismatch_count") if isinstance(metadata, dict) else None
                detail = f" ({mismatches} mismatched rows)" if type(mismatches) is int and mismatches >= 0 else ""
                raise ValueError(f"The numerical correctness check failed{detail}")
            if (value.get("valid") is not True or value.get("status") != "ok" or
                    not isinstance(value["runtime_ms"], (int, float)) or
                    not math.isfinite(value["runtime_ms"]) or value["runtime_ms"] <= 0):
                raise ValueError("The evaluator did not return a valid positive solve measurement")
            return value
    raise ValueError("The evaluator did not emit a solve measurement")


def build(assets: Path, destination: Path, *, candidate: Path | None = None) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    bundle = destination / "bundle"
    shutil.copytree(assets, bundle)
    header = bundle / "sources/original/experiments/round4/harness/candidate.cuh"
    if candidate is not None:
        shutil.copyfile(candidate, header)
    version = subprocess.check_output([NVCC, "--version"], text=True, timeout=20)
    if "release 12.2" not in version:
        raise ValueError("The agreed CUDA 12.2 compiler is unavailable")
    original = bundle / "harness/benchmark.cu"
    profiling = bundle / "harness/profile-benchmark.cu"
    profiling.write_text(profile_source(original.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    records = {}
    env = {key: value for key, value in os.environ.items() if not any(marker in key.upper() for marker in ("API_KEY", "APIKEY", "TOKEN", "SECRET"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    for kind, source in (("benchmark", original), ("probe", bundle / "harness/varying_x_probe.cu"), ("profile", profiling)):
        binary = destination / kind
        args = [NVCC, "-O3", "-std=c++17", "-arch=sm_80", "-rdc=true", "-I", str(bundle / "harness/include"),
                "-I", str(bundle / "sources/original"), str(source),
                str(bundle / "sources/original/experiments/round4/harness/qiwu_wrapper.cu"), "-lcusparse", "-o", str(binary)]
        result = command(args, env, destination / (kind + "-compile"))
        records[kind] = {"path": str(binary), "ok": result["returncode"] == 0 and binary.exists(),
                         "sha256": sha256(binary) if binary.exists() else None, "elapsed_seconds": result["elapsed_seconds"]}
    record = {"builds": records, "source_sha256": sha256(header), "nvcc_version": version,
              "nvcc_sha256": sha256(Path(NVCC)), "precision": "fp32", "arch": "sm_80",
              "measurement_source_sha256": sha256(original),
              "profiling_source_sha256": sha256(profiling),
              "source_pins": {p.relative_to(bundle).as_posix(): sha256(p) for p in bundle.rglob("*") if p.is_file()}}
    write_json(destination / "build.json", record)
    return record


def verify_build(directory: Path) -> dict:
    record = json.loads((directory / "build.json").read_text(encoding="utf-8"))
    for relative, expected in record["source_pins"].items():
        if sha256(directory / "bundle" / relative) != expected:
            raise ValueError("A compiled source input changed")
    for item in record["builds"].values():
        if not item["ok"] or sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("A required compiled artifact is missing or changed")
    return record


def evaluate(directory: Path, case: dict, destination: Path, device: str) -> dict:
    record = verify_build(directory)
    if sha256(Path(case["matrix_path"])) != case["matrix_sha256"]:
        raise ValueError("The matrix differs from the frozen task input")
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {"status": "validation_failed", "matrix_id": case["matrix_id"], "source_sha256": record["source_sha256"]}
    stage = "device"
    try:
        with device_lock(device) as identity:
            result["gpu"] = identity
            env = environment(case, identity["uuid"])
            probe = record["builds"]["probe"]["path"]
            stage = "correctness"
            for index in range(3):
                folder = destination / f"varying-x-{index}"
                completed = command([probe], {**env, "DIAGNOSTIC_X_CASE": str(index)}, folder, uuid=identity["uuid"])
                if completed["returncode"]:
                    raise ValueError("The changed-vector evaluator failed")
                measurement(folder / "stdout.txt")
            stage = "sanitizer"
            for name in ("memcheck", "synccheck"):
                folder = destination / name
                completed = command([SANITIZER, "--tool", name, "--launch-timeout", "300",
                                     "--error-exitcode", "86", probe],
                                    {**env, "DIAGNOSTIC_X_CASE": "0"}, folder, uuid=identity["uuid"])
                if completed["returncode"]:
                    raise ValueError("Compute Sanitizer reported a failure")
                measurement(folder / "stdout.txt")
            repetitions = []
            result["correct"] = True
            stage = "timing"
            for index in range(6):
                folder = destination / f"timing-{index}"
                completed = command([record["builds"]["benchmark"]["path"]], env, folder, uuid=identity["uuid"])
                if completed["returncode"]:
                    raise ValueError("The official timing evaluator failed")
                repetitions.append(measurement(folder / "stdout.txt"))
            latency = statistics.median(value["runtime_ms"] for value in repetitions)
            result.update(status="passed", latency_ms=latency,
                          preprocess_ms=statistics.median(value["preprocess_ms"] for value in repetitions),
                          repetition_ms=[value["runtime_ms"] for value in repetitions], repetitions=repetitions)
    except Exception as error:
        result.update(failure_stage=stage, error_type=type(error).__name__, error=str(error))
    result["elapsed_seconds"] = time.monotonic() - started
    write_json(destination / "result.json", result)
    return result


def parse_counters(text: str, metrics: set[str]) -> tuple[list[dict], list[dict]]:
    rows = list(csv.reader(io.StringIO(text)))
    start = next(index for index, row in enumerate(rows) if "ID" in row and "Kernel Name" in row)
    header = rows[start]
    tidy = "Metric Name" in header
    units = None if tidy else rows[start + 1]
    selected, issues = [], []
    for cells in rows[start + (1 if tidy else 2):]:
        if len(cells) != len(header):
            continue
        record = dict(zip(header, cells))
        if not record["ID"].isdigit():
            continue
        entries = [(record.get("Metric Name"), record.get("Metric Unit"), record.get("Metric Value"))] if tidy else [
            (name, units[index], cells[index]) for index, name in enumerate(header) if name in metrics]
        for name, unit, value in entries:
            if name not in metrics or not value:
                continue
            row = {"Kernel Name": record["Kernel Name"] + " [launch " + record["ID"] + "]",
                   "Kernel Symbol": record["Kernel Name"], "Launch ID": record["ID"],
                   "Metric Name": name, "Metric Unit": unit, "Metric Value": value}
            try:
                number = float(value.replace(",", ""))
                valid = math.isfinite(number) and (unit != "%" or 0 <= number <= 100)
            except ValueError:
                valid = False
            (selected if valid else issues).append(row)
    if not selected:
        raise ValueError("NCU did not provide usable selected metrics")
    return selected, issues


def profile(directory: Path, case: dict, destination: Path, device: str) -> dict:
    record = verify_build(directory)
    if sha256(Path(case["matrix_path"])) != case["matrix_sha256"]:
        raise ValueError("The matrix differs from the frozen task input")
    destination.mkdir(parents=True, exist_ok=False)
    with device_lock(device) as identity:
        args = [NCU, "--target-processes", "application-only", "--replay-mode", "kernel", "--profile-from-start", "off",
                "--set", "basic", "--clock-control", "none", "--cache-control", "none", "--csv", "--page", "raw",
                "--print-kernel-base", "function", "--log-file", str(destination / "metrics.csv"),
                "--export", str(destination / "counters"), record["builds"]["profile"]["path"]]
        completed = command(args, environment(case, identity["uuid"]), destination / "command", uuid=identity["uuid"])
        if completed["returncode"]:
            raise RuntimeError("The bracketed NCU diagnostic failed")
    selected, issues = parse_counters((destination / "metrics.csv").read_text(encoding="utf-8"), METRICS)
    result = {"source_sha256": record["source_sha256"], "matrix_id": case["matrix_id"],
              "matrix_sha256": case["matrix_sha256"],
              "hardware_counters_available": True, "measured_counter_rows": selected,
              "unreliable_counter_rows": issues, "raw_metrics_sha256": sha256(destination / "metrics.csv"),
              "sampling_conditions": "All kernels in one complete execute after five warmups, bracketed by CUDA Profiler API in a separate diagnostic executable. Kernel replay; no clock lock or cache flush. Uninstrumented official timing is separate.",
              "kernel_identity": "Kernel symbols retain an explicit launch ID so repeated symbols are not merged.",
              "elapsed_seconds": completed["elapsed_seconds"], "gpu": identity}
    write_json(destination / "diagnostic.json", result)
    return result
