"""Load previously generated SpMV sources for a separately labeled warm rollout."""

from .contracts import read, sha256, within


def load_catalog(path, task):
    asset = path.resolve()
    document = read(asset)
    if document.get("task_digest") != task.fingerprint:
        raise ValueError("Incumbent catalog belongs to a different task")
    known = {case["matrix_id"] for case in task.cases}
    candidates = {}
    for row in document["candidates"]:
        matrix = row["matrix_id"]
        if matrix not in known or matrix in candidates:
            raise ValueError(f"Unexpected incumbent catalog entry: {matrix}")
        source = within(asset.parent, row["source"])
        if source.suffix != ".cuh" or sha256(source) != row["source_sha256"]:
            raise ValueError(f"Incumbent source hash mismatch: {matrix}")
        candidates[matrix] = (source, row["source_sha256"], row["rollout"])
    return candidates, sha256(asset)
