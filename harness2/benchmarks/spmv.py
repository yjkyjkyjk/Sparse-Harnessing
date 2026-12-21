"""BenchmarkAdapter for fixed SpMV suites and host-owned measurements."""
from pathlib import Path

from ..core.spec import BenchPrompts, BenchSpec, ChannelSpec
from ..spmv.contracts import ROOT, name, read
from ..spmv.evidence import trajectory
from ..spmv.harness import SUBSTRATE, load, validate
from ..spmv.scoring import score


class SpmvAdapter:
    substrate = SUBSTRATE

    def __init__(self, task, runtime, runs_root: Path, base=None):
        self.task, self.runtime = task, runtime
        self.base = base or ROOT / "harnesses/spmv/h0"
        channel = ChannelSpec("opencode", getattr(runtime.runner, "model", "") or "")
        self.spec = BenchSpec("spmv", Path(runs_root).resolve(), "workspace_agents_md",
                              BenchPrompts(work="Generate fast and correct SpMV operators"),
                              {"proposer": channel, "selector": channel}, allow_subagents=True)

    def require_task(self, task_id):
        if task_id != self.task.id:
            raise ValueError(f"Unknown task: {task_id}")

    def tasks(self, split="all"):
        return [self.task.id] if split in {"all", "development"} else []

    def domain_of(self, task_id):
        self.require_task(task_id)
        return "spmv.csr.fp32/A100-SXM4-80GB"

    def task_prompt(self, task_id):
        self.require_task(task_id)
        return self.task.prompt

    def task_files(self, task_id):
        self.require_task(task_id)
        return None

    def base_harness(self):
        return self.base

    def validate_tree(self, tree):
        validate(tree)

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        self.require_task(task_id)
        dest = self.spec.runs_root / name(run_id)
        harness = load(harness_dir or self.base)
        if dest.exists():
            info = read(dest / "manifest.json")
            if (info["task_digest"] != self.task.fingerprint or info["harness_digest"] != harness.fingerprint
                    or info["runtime"] != self.runtime.identity()):
                raise ValueError("An existing run has different immutable inputs")
            if (dest / "score.json").is_file():
                return dest
            raise ValueError("Unfinished output is preserved; its issued slots cannot be replayed")
        return self.runtime.execute(self.task, harness, dest)

    def delivered(self, run_dir):
        return (run_dir / "submission.json").is_file() and read(run_dir / "score.json")["status"] == "complete"

    def score(self, run_dir, task_id):
        self.require_task(task_id)
        result = read(run_dir / "score.json")
        if result["task_digest"] != self.task.fingerprint:
            raise ValueError("Score belongs to a different task")
        calculated = score(self.task, {r["matrix_id"]: r for r in result["matrices"]})
        if any(result.get(key) != value for key, value in calculated.items()):
            raise ValueError("Score does not match its matrix outcomes")
        return result

    def trajectory(self, run_dir, *, obs_trunc=10000):
        return trajectory(run_dir, detail_budget=obs_trunc)

    def deliverable_files(self, run_dir):
        return {r["source"]: (run_dir / r["source"]).read_text(encoding="utf-8")
                for r in read(run_dir / "submission.json").values() if r.get("source")}

    def deliverable_text(self, run_dir):
        return "\n".join(self.deliverable_files(run_dir).values())
