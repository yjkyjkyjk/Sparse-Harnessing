"""Task inputs, fingerprints and role output contracts."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
BASELINE = {"method_id": "cusparse-best", "backend_id": "A100-SXM4-80GB", "operator_id": "spmv.csr.fp32",
            "dtype": "fp32", "dataset_id": "suitesparse_all"}


class OutputLimit(ValueError):
    """The model exhausted its output limit before returning an artifact."""


def parse(raw):
    def unique(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("Duplicate JSON key")
        return value

    def invalid(token):
        raise ValueError(f"Non-finite JSON value: {token}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def read(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def encode(value, *, indent=None):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=indent)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value, *, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encode(value, indent=indent) + "\n")


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value.endswith("."):
        raise ValueError("Invalid identifier")
    return value


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def within(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    resolved = (root / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("Path escapes its root")
    return resolved


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    cases: tuple[dict, ...]
    profile: dict
    fingerprint: str
    baseline: dict

    @classmethod
    def create(cls, task_id, prompt, cases, profile, baseline):
        cases = tuple(cases)
        identity = {"id": task_id, "prompt": prompt, "cases": cases, "profile": profile, "baseline": baseline}
        return cls(task_id, prompt, cases, profile, digest(identity), baseline)


def load_baseline(path):
    snapshot = read(path)
    metadata = {"id": path.stem, "snapshot_sha256": sha256(path)}
    published = isinstance(snapshot, dict) and snapshot.get("schema") == "kernelperf-best-v1"
    sweep = isinstance(snapshot, dict) and not published
    if published:
        if (any(snapshot.get(key) != value for key, value in BASELINE.items()) or
                not re.fullmatch(r"[a-f0-9]{64}", snapshot.get("source_sha256", "")) or
                not re.fullmatch(r"[a-f0-9]{40}", snapshot.get("source_revision", "")) or
                snapshot.get("timing") != "solve_ms" or snapshot.get("symmetry") != "expanded"):
            raise ValueError("Invalid KernelPerf cuSPARSE-best snapshot")
        metadata.update({key: value for key, value in snapshot.items() if key not in {"rows", "id", "snapshot_sha256"}})
    if sweep:
        if (snapshot.get("schema") != "cusparse-sweep-v1" or
                not re.fullmatch(r"[a-f0-9]{64}", snapshot.get("source_sha256", ""))):
            raise ValueError("Invalid cuSPARSE sweep snapshot")
        metadata.update({key: snapshot[key] for key in ("source_file", "source_sha256", "missing_provenance")})
    entries = snapshot["rows"] if sweep or published else snapshot
    rows = {}
    for entry in entries:
        mid = entry["matrix_id"]
        if mid in rows:
            raise ValueError(f"Duplicate baseline: {mid}")
        if sweep:
            latency = entry["reported_median_us"]
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
                raise ValueError(f"Invalid cuSPARSE median: {mid}")
            rows[mid] = {"solve_ms": latency / 1_000}
        else:
            if published:
                entry = {**entry, **BASELINE, "selected_from": snapshot["selected_from"]}
            if any(entry.get(k) != v for k, v in BASELINE.items()) or entry.get("status") not in {"pass", "passed"}:
                raise ValueError(f"Mismatched baseline: {mid}")
            latency = entry["solve_ms"]
            if (not entry.get("submission_id") or not entry.get("selected_from") or
                    isinstance(latency, bool) or not math.isfinite(float(latency)) or float(latency) <= 0):
                raise ValueError(f"Invalid solve baseline: {mid}")
            rows[mid] = entry
    return metadata, rows


def load_task(config, *, root=ROOT, batch_size=None):
    cfg = read(config)
    if cfg["operator_id"] != BASELINE["operator_id"] or cfg["target"] != BASELINE["backend_id"]:
        raise ValueError("Only the A100 FP32 profile is configured")
    values = read(within(root, cfg["matrix_manifest"]))
    baseline, rows = load_baseline(within(root, cfg["baseline_snapshot"]))
    profile = read(within(root, cfg["evaluation_profile"]))
    description = within(root, cfg["description"]).read_text(encoding="utf-8")
    width = batch_size if batch_size is not None else cfg.get("batch_size")
    if width is None:
        width = int(os.getenv("QIWU_MATRIX_BATCH_SIZE", "25"))
    if positive(width, "batch_size") != len(values):
        raise ValueError("batch_size must equal the length of the explicit matrix list")
    cases, seen = [], set()
    for value in values:
        mid = value["matrix_id"]
        if len(mid.split("/")) != 2 or not all(name(part) for part in mid.split("/")) or mid in seen or mid not in rows:
            raise ValueError(f"Invalid or duplicate matrix or missing baseline: {mid}")
        if not re.fullmatch(r"[a-f0-9]{64}", value["matrix_sha256"]):
            raise ValueError(f"Invalid matrix hash: {mid}")
        for key in ("rows", "cols", "nnz"):
            shape = positive(value[key], key)
            if key in rows[mid] and shape != int(rows[mid][key]):
                raise ValueError(f"Baseline shape mismatch: {mid}")
        cases.append({**value, "baseline": rows[mid]})
        seen.add(mid)
    return Task.create(name(cfg["task_id"]), description, cases, profile, baseline)


EDITOR_ROLES = {"inv", "dom", "compose"}
FIELDS = {"coordinator": {"summary"}, "planner": {"strategy", "assumptions", "fallback", "evidence_ids"},
          "coder": {"source", "evidence_ids", "rationale"},
          "diagnostician": {"hypothesis", "next_change", "check", "profile", "evidence_ids"},
          **{role: {"files", "notes"} for role in EDITOR_ROLES}}


def role_format(role):
    if role in EDITOR_ROLES:
        return '{"files": {"relative/path": "complete replacement or null"}, "notes": "decision rationale"}'
    shape = {field: "nonempty string" for field in sorted(FIELDS[role])}
    if "evidence_ids" in shape:
        shape["evidence_ids"] = []
    if role == "planner":
        shape["assumptions"] = ["each assumption is a nonempty string"]
    if role == "diagnostician":
        shape["profile"] = False
    return encode(shape) + ("\nKeep strategy within 4,096 characters and fallback within 2,000 characters."
                            if role == "planner" else "")


def editor_output_unbounded():
    return os.getenv("QIWU_EDITOR_OUTPUT_UNBOUNDED", "").lower() in {"1", "true", "yes"}


def role_output(role, value, visible):
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object for {role}")
    expected = FIELDS[role]
    if value.keys() != expected:
        missing = sorted(expected - value.keys())
        extra = sorted(str(key)[:80] for key in value.keys() - expected)[:12]
        raise ValueError(f"Unexpected {role} fields (missing={missing}, extra={extra})")
    if role in EDITOR_ROLES:
        files, notes = value["files"], value["notes"]
        unbounded = editor_output_unbounded()

        def valid_file_text(text):
            return (text is None or isinstance(text, str) and bool(text.strip()) and
                    (unbounded or len(text.strip()) <= 24_000) and "\x00" not in text)

        if not isinstance(files, dict) or not all(
            isinstance(path, str) and 0 < len(path) <= 200 and
            valid_file_text(text)
            for path, text in files.items()
        ):
            raise ValueError("Expected edited paths and complete text")
        if not isinstance(notes, str) or not notes.strip() or (
                not unbounded and len(notes.strip()) > 4_000) or "\x00" in notes:
            raise ValueError("Expected nonempty decision notes")
        return value
    refs = value.get("evidence_ids", [])
    if (not isinstance(refs, list) or len(refs) > 12 or
            any(not isinstance(ref, str) or ref not in visible for ref in refs) or len(refs) != len(set(refs))):
        raise ValueError("Unknown, repeated or invalid evidence ID")
    for field, body in value.items():
        if field == "evidence_ids" or (field == "profile" and type(body) is bool):
            continue
        if role == "planner" and field == "assumptions" and isinstance(body, list):
            if (len(body) > 12 or
                    any(not isinstance(line, str) or not line.strip() or "\x00" in line for line in body) or
                    sum(len(line) for line in body) > 2_000):
                raise ValueError("Invalid planner field: assumptions")
            continue
        if field == "profile" or not isinstance(body, str) or not body.strip() or "\x00" in body:
            raise ValueError(f"Invalid {role} field: {field}")
        limit = {"source": 128_000, "strategy": 4_096}.get(field, 2_000)
        if role != "coordinator" and len(body.strip()) > limit:
            raise ValueError(f"Invalid {role} field: {field}")
    return value
