"""Run vendored_copy.py in the image of one sample task of each repository of a SWE dataset.

    PYTHONPATH=src python run_vendored_check.py TASKS_DIR SPLIT_FILE [--only owner/name ...]
        [--out result.jsonl] [--exclusions vendored_copies.json --source swesmith-py] [--min-free-gb 1050]

Per repository the sample is the task first in the order of sha256("<seed>:<task id>") (the order of
agent_harness_lab.training.selection). The image is built from the task's own `environment/Dockerfile` (what
`agentlab images` starts from), the check runs with no network, and the image is removed afterwards, together
with the base image if this run pulled it. Prints one JSON line per repository; with --exclusions it also
writes the flagged repositories and their reasons under `--source` in that file (other sources are
kept). Exits 1 if any repository is flagged, 2 if free space on /var/lib/docker would drop below
--min-free-gb.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from agent_harness_lab.dataset.splits import SplitFile
from agent_harness_lab.training.selection import repository_of

HERE = Path(__file__).resolve().parent
INNER = "source /opt/miniconda3/bin/activate; conda activate testbed; python /vendored_copy.py"


def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, **kwargs)  # type: ignore[call-overload]  # noqa: S603


def free_gb(path: str = "/var/lib/docker") -> float:
    return shutil.disk_usage(path).free / 1e9


def samples(tasks: Path, split: SplitFile, seed: int) -> dict[str, str]:
    """repository -> the first task (in sha256 order) that has an environment, over train and validation."""
    repositories = sorted({*split.train.repositories, *split.validation.repositories})
    by_repo: dict[str, list[str]] = {}
    for task_id in [*split.train.task_ids, *split.validation.task_ids]:
        by_repo.setdefault(repository_of(task_id, repositories), []).append(task_id)
    chosen = {}
    for repo, ids in sorted(by_repo.items()):
        ordered = sorted(ids, key=lambda t: hashlib.sha256(f"{seed}:{t}".encode()).hexdigest())
        for task_id in ordered:
            if (tasks / task_id / "environment" / "Dockerfile").is_file():
                chosen[repo] = task_id
                break
    return chosen


def base_image(task: Path) -> str:
    match = re.search(r"^FROM\s+(\S+)", (task / "environment" / "Dockerfile").read_text(), re.MULTILINE)
    return match.group(1) if match else ""


def have(image: str) -> bool:
    return bool(image) and bool(run(["docker", "images", "-q", image]).stdout.strip())


def check_repo(tasks: Path, repo: str, task_id: str) -> dict[str, object]:
    task = tasks / task_id
    base = base_image(task)
    pulled = not have(base)
    tag = "swe-vcheck/" + hashlib.sha256(task_id.encode()).hexdigest()[:20]
    out: dict[str, object] = {"repository": repo, "task": task_id, "base_image": base}
    try:
        built = run(["docker", "build", "-q", "-t", tag, str(task / "environment")])
        if built.returncode:
            return {
                **out,
                "flagged": True,
                "reasons": ["build failed: " + built.stderr[-300:]],
                "error": True,
            }
        done = run(
            [
                "docker", "run", "--rm", "--network", "none", "--entrypoint", "bash",
                "-v", f"{task.resolve()}:/task:ro",
                "-v", f"{HERE / 'vendored_copy.py'}:/vendored_copy.py:ro",
                "-v", f"{HERE / 'leak_check.py'}:/leak_check.py:ro",
                tag, "-c", INNER,
            ]
        )  # fmt: skip
        try:
            result: dict[str, object] = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            return {
                **out,
                "flagged": True,
                "reasons": ["no result: " + (done.stderr or done.stdout)[-300:]],
                "error": True,
            }
        return {**out, **result}
    finally:
        run(["docker", "rmi", tag])
        if pulled and base:
            run(["docker", "rmi", base])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("split_file", type=Path)
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exclusions", type=Path, help="JSON file to write the flagged repositories to")
    parser.add_argument("--source", help="key in --exclusions (swegym or swesmith-py)")
    parser.add_argument("--min-free-gb", type=float, default=1050.0)
    args = parser.parse_args()
    chosen = samples(args.tasks, SplitFile.read(args.split_file), args.seed)
    if args.only:
        chosen = {r: t for r, t in chosen.items() if r in args.only}
    rows: list[dict[str, object]] = []
    for repo, task_id in chosen.items():
        if free_gb() < args.min_free_gb:
            print(f"stop: free space {free_gb():.0f} GB < {args.min_free_gb:.0f} GB", file=sys.stderr)
            return 2
        row = check_repo(args.tasks, repo, task_id)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if args.out:
            args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    flagged = [r for r in rows if r.get("flagged")]
    print(
        f"{len(rows) - len(flagged)}/{len(rows)} repositories have no copy of their package outside /testbed"
    )
    if args.exclusions and args.source:
        data = json.loads(args.exclusions.read_text()) if args.exclusions.exists() else {}
        data[args.source] = {
            str(r["repository"]): {"task": r["task"], "reasons": r["reasons"]}
            for r in flagged
            if not r.get("error")
        }
        args.exclusions.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
