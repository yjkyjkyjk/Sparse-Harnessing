"""Lease an idle full A100 for one complete evaluation and profiling job."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import time

from . import gpu
from .contracts import write_json


def validate_policy(policy: dict) -> None:
    devices = policy.get("devices", {})
    if (policy.get("device") != "auto" or set(devices) != {str(i) for i in range(8)}
            or len(set(devices.values())) != 8
            or any(not isinstance(value, str) or not value.startswith("GPU-") for value in devices.values())
            or policy.get("concurrency") != 1):
        raise ValueError("The automatic policy must pin eight distinct GPU UUIDs and one GPU job")
    for name in ("poll_seconds", "timeout_seconds"):
        if (isinstance(policy.get(name), bool) or not isinstance(policy.get(name), (int, float))
                or not math.isfinite(policy[name]) or policy[name] <= 0):
            raise ValueError("The GPU pool needs positive polling and timeout limits")
    if policy.get("max_utilization_percent") != 5 or policy.get("max_memory_used_mib") != 1024:
        raise ValueError("The idle admission thresholds must remain at 5 percent and 1024 MiB")
    retries = policy.get("interference_retries", 0)
    if retries is not None and (type(retries) is not int or retries < 0):
        raise ValueError("The interference retest cap must be a nonnegative integer or null")


def snapshot() -> dict:
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,mig.mode.current,utilization.gpu,memory.used",
                                   "--format=csv,noheader,nounits"], text=True, timeout=20)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                         "--format=csv,noheader,nounits"], text=True, timeout=20)
    busy = {row[0].strip() for row in csv.reader(io.StringIO(processes)) if len(row) == 2}
    devices = []
    for row in csv.reader(io.StringIO(raw)):
        if len(row) != 6:
            raise ValueError("Unexpected nvidia-smi device inventory")
        index, uuid, name, mig, utilization, memory = [value.strip() for value in row]
        devices.append({"index": index, "uuid": uuid, "name": name, "mig": mig,
                        "utilization_percent": int(utilization) if utilization.isdigit() else None,
                        "memory_used_mib": int(memory) if memory.isdigit() else None,
                        "has_compute_process": uuid in busy})
    return {"observed_unix": time.time(), "devices": devices}


def idle_devices(observed: dict, policy: dict) -> list[str]:
    indexed = {device["index"]: device for device in observed["devices"]}
    idle = []
    for index, expected_uuid in policy["devices"].items():
        device = indexed.get(index)
        if device is None or device["uuid"] != expected_uuid:
            raise ValueError("The frozen GPU pool identity changed at index " + index)
        if ("A100-SXM4-80GB" in device["name"] and device["mig"] == "Disabled"
                and device["has_compute_process"] is False
                and device["utilization_percent"] is not None
                and device["utilization_percent"] <= policy["max_utilization_percent"]
                and device["memory_used_mib"] is not None
                and device["memory_used_mib"] <= policy["max_memory_used_mib"]):
            idle.append(index)
    return sorted(idle, key=int)


@contextmanager
def lease(policy: dict, destination: Path, *, stop=None, avoid_uuid=None):
    """Hold the existing device lock across correctness, timing and NCU."""
    validate_policy(policy)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    last_notice = float("-inf")

    def record(status, **values):
        event = {"unix": time.time(), "status": status,
                 "queue_wait_seconds": time.monotonic() - started, **values}
        temporary = destination / "status.tmp"
        temporary.write_text(json.dumps(event, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination / "status.json")
        with (destination / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    def wait_for_next_sample():
        if stop is None:
            time.sleep(policy["poll_seconds"])
        else:
            stop.wait(policy["poll_seconds"])

    while True:
        if stop is not None and stop.is_set():
            record("cancelled")
            raise InterruptedError("GPU admission cancelled")
        try:
            observed = snapshot()
        except subprocess.TimeoutExpired as error:
            record("inventory_unavailable", error_type=type(error).__name__, error=str(error))
            if time.monotonic() - started >= policy["timeout_seconds"]:
                record("timed_out", reason="inventory_unavailable")
                raise TimeoutError("GPU inventory remained unavailable until the admission deadline") from error
            wait_for_next_sample()
            continue
        now = time.monotonic()
        idle = idle_devices(observed, policy)
        for index in sorted(idle, key=lambda i: policy["devices"][i] == avoid_uuid):
            if stop is not None and stop.is_set():
                record("cancelled")
                raise InterruptedError("GPU admission cancelled")
            stack = ExitStack()
            try:
                identity = stack.enter_context(gpu.device_lock(index))
            except (RuntimeError, BlockingIOError):
                stack.close()
                continue
            try:
                if identity["uuid"] != policy["devices"][index]:
                    raise ValueError("GPU identity changed while acquiring its lease")
                identity.update(index=index, queue_wait_seconds=time.monotonic() - started)
                write_json(destination / "lease.json", identity)
                record("leased", gpu=identity)
                yield identity
            finally:
                stack.close()
            return
        if now - started >= policy["timeout_seconds"]:
            record("timed_out", last_inventory=observed)
            raise TimeoutError("No idle A100 could be leased before the admission deadline")
        if now - last_notice >= 30:
            record("waiting_for_idle_gpu", idle_indices=idle, inventory=observed)
            last_notice = now
        wait_for_next_sample()
