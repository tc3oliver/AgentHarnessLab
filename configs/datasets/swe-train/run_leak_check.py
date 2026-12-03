"""Run leak_check.py in the image of each task, as the agent would see it.

    python run_leak_check.py TASKS_DIR [names ...] [--image TEMPLATE | --agentlab-harness pi] [--keep]

For each task directory it builds `environment/Dockerfile` (or uses an existing image when --image is a
template with `{task}`), mounts the task read-only and runs leak_check.py. Exits 1 if any task leaks.
Images it builds are named `swe-leak/<task>` and removed afterwards unless --keep is given. With
--agentlab-harness it checks the image `agentlab images` built for that harness (what a prebuilt run uses).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INNER = os.environ.get(
    "SWE_TRAIN_INNER", "source /opt/miniconda3/bin/activate; conda activate testbed; python /leak_check.py"
)  # the shell line that runs the check in the image; SWE-rebench images need another (docs/DATASETS.md)


def run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False)  # noqa: S603


def agentlab_image(task: str, harness: str) -> str | None:
    """The newest `agentlab images` image of a task for a harness."""
    listing = run(["docker", "images", "--format", "{{.CreatedAt}}|{{.Repository}}:{{.Tag}}"]).stdout
    prefix = f"agentlab/task-{re.sub('[^a-z0-9]+', '-', task.lower()).strip('-')}:{harness}-"
    pairs = (line.split("|", 1) for line in listing.splitlines())
    found = sorted((p for p in pairs if p[1].startswith(prefix)), reverse=True)
    return found[0][1] if found else None


def check_task(task: Path, image: str | None, keep: bool) -> dict[str, object]:
    tag = image or f"swe-leak/{task.name[:100]}"
    if image is None:
        built = run(["docker", "build", "-q", "-t", tag, str(task / "environment")])
        if built.returncode:
            return {"task": task.name, "ok": False, "problems": ["build failed: " + built.stderr[-300:]]}
    done = run(
        [
            "docker", "run", "--rm", "--entrypoint", "bash",
            "-v", f"{task.resolve()}:/task:ro", "-v", f"{HERE / 'leak_check.py'}:/leak_check.py:ro",
            tag, "-c", INNER,
        ]
    )  # fmt: skip
    if image is None and not keep:
        run(["docker", "rmi", tag])
    try:
        result: dict[str, object] = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        result = {"ok": False, "problems": ["no result: " + (done.stderr or done.stdout)[-300:]]}
    result["task"] = task.name
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--image", help="existing image name template with {task}; nothing is built")
    parser.add_argument(
        "--agentlab-harness", help="check the `agentlab images` image of this harness instead"
    )
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    names = args.names or sorted(p.name for p in args.tasks.iterdir() if (p / "environment").is_dir())
    failed = 0
    for name in names:
        image = args.image.format(task=name) if args.image else None
        if args.agentlab_harness:
            image = agentlab_image(name, args.agentlab_harness)
            if image is None:
                failed += 1
                print(json.dumps({"task": name, "ok": False, "problems": ["no agentlab image"]}), flush=True)
                continue
        result = check_task(args.tasks / name, image, args.keep)
        failed += not result["ok"]
        print(json.dumps({k: result[k] for k in ("task", "ok", "problems") if k in result}), flush=True)
    print(f"{len(names) - failed}/{len(names)} tasks pass the leak check")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
