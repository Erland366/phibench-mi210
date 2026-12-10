#!/usr/bin/env python3
"""fetch_task.py NAME... : download Phi-Bench task packages at the pinned dataset revision.

    uv run --with huggingface_hub python scripts/solver/fetch_task.py wro-causal-delivery-vclock-coupled

Writes $SOLVER_HOME/upstream/3bcefac/NAME (SOLVER_HOME: $WORK/phibench-apptainer, see scripts/solver/lib.sh) (the package: task.toml, instruction.md, environment/, tests/, solution/)
and NAME.files (its file list). The task's folder in the dataset (tasks/<bench>/NAME) comes from the vendored
catalog. Refuses a NAME not in the catalog, or one already downloaded. The dataset is public: no login is used.
Executable bits are not kept (an HTTP download drops them); the scripts here run every task file with bash or sh.
"""
import json
import os
import shutil
import sys
import tempfile


REPO = "faibench-Frontier-Infra-Bench/faibench_Frontier_Infra_Bench"
REVISION = "3bcefac184b72ebf4d9cbf12fd543fd0d9aa232d"
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG = os.path.join(REPO_DIR, "src/phibench_mi210/templates/vendored/upstream_task_catalog.jsonl")
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
from phibench_mi210.roots import expand  # noqa: E402


def main(names):
    from huggingface_hub import snapshot_download

    bench = {}
    for line in open(CATALOG):
        if line.strip():
            row = json.loads(line)
            bench[row["task_dir"]] = row["bench"]
    dest_root = f"{expand('$WORK')}/phibench-apptainer/upstream/3bcefac"
    os.makedirs(dest_root, exist_ok=True)
    for name in names:
        if name not in bench:
            sys.exit(f"{name} is not in {CATALOG}")
        dest = f"{dest_root}/{name}"
        if os.path.exists(dest):
            sys.exit(f"{dest} exists")
        prefix = f"tasks/{bench[name]}/{name}"
        with tempfile.TemporaryDirectory(dir=dest_root) as tmp:
            snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=[f"{prefix}/**"],
                              local_dir=tmp, token=False)
            src = f"{tmp}/{prefix}"
            if not os.path.isfile(f"{src}/environment/Dockerfile"):
                sys.exit(f"{REPO}@{REVISION[:7]}:{prefix} has no environment/Dockerfile")
            shutil.move(src, dest)
        files = sorted(os.path.relpath(os.path.join(d, f), dest) for d, _, fs in os.walk(dest) for f in fs)
        files = [f for f in files if not f.startswith(".cache/")]
        shutil.rmtree(f"{dest}/.cache", ignore_errors=True)
        with open(f"{dest}.files", "w") as fh:
            fh.write("\n".join(files) + "\n")
        print(f"{name}: {len(files)} files in {dest}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
