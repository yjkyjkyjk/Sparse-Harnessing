"""Read and materialise the Harness2-compatible OpenCode component tree."""
from dataclasses import dataclass
from pathlib import Path
import re

from ..core import tree as ht
from ..substrate.opencode import OpencodeSubstrate
from .contracts import digest, parse
from .patterns import validate as validate_patterns

SUBSTRATE = OpencodeSubstrate()
SURFACE = SUBSTRATE.surface()
ROLES = ("planner", "coder", "diagnostician")
WORKFLOW_SKILL = "spmv-workflow"
WORKFLOW = f"skills/{WORKFLOW_SKILL}/SKILL.md"
PATTERNS = "skills/spmv-patterns/patterns.json"
EMPTY = "baseline-empty.json"
SHARED_INSTRUCTIONS = ("systemprompt.md", "guardrails.md")
ROLE_INSTRUCTIONS = {
    "coordinator": ("tool_descriptions/tool_guidance.md",),
    "planner": ("LongTermMEMORY.md",),
    "coder": ("LongTermMEMORY.md",),
    "diagnostician": (),
}
CORE_FILES = {*SURFACE.always_on, WORKFLOW, PATTERNS,
              *(f"sub_agents/{role}/AGENT.md" for role in ROLES)}


def owner(relative):
    if relative in SURFACE.always_on:
        return dict(zip(SURFACE.always_on, ("system_prompt", "guardrails", "memory", "tool_guidance")))[relative]
    if relative == WORKFLOW:
        return "workflow"
    if relative == PATTERNS:
        return "format_rules"
    if re.fullmatch(r"sub_agents/(planner|coder|diagnostician)/AGENT\.md", relative):
        return relative.split("/")[1]
    if re.fullmatch(r"skills/[a-z0-9_-]+/SKILL\.md", relative):
        return "skills"
    return None


@dataclass(frozen=True)
class Harness:
    files: dict
    rules: dict
    empty: bool = False

    @property
    def fingerprint(self):
        return digest(self.files)

    def write(self, target):
        target.mkdir(parents=True, exist_ok=False)
        for rel, text in self.files.items():
            file = target / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")


def validate(files):
    if files.keys() == {EMPTY} and parse(files[EMPTY]) == {"mode": "empty"}:
        return Harness(files, {}, True)
    if CORE_FILES - files.keys() or any(not owner(key) for key in files):
        raise ValueError("Missing or unowned Harness files")
    ht.validate(SURFACE, {k: v for k, v in files.items() if k != PATTERNS}, allow_subagents=True)
    rules = validate_patterns(parse(files[PATTERNS]))
    return Harness(files, rules)


def load(root):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Harness symlinks are not allowed")
    files = {}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Harness symlinks are not allowed")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8")
    return validate(files)


def materialise(harness, role, work):
    work.mkdir(parents=True, exist_ok=False)
    if harness.empty:
        return None
    role_path = f"sub_agents/{role}/AGENT.md"
    body = (f"Load the {WORKFLOW_SKILL} skill and coordinate this matrix using its instructions."
            if role == "coordinator" else harness.files[role_path].split("---", 2)[2].strip())
    paths = (*SHARED_INSTRUCTIONS, *ROLE_INSTRUCTIONS[role])
    parts = [harness.files[path].strip() for path in paths]
    (work / "AGENTS.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    for rel, content in harness.files.items():
        if rel.startswith("skills/"):
            p = work / ".opencode" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    return body
