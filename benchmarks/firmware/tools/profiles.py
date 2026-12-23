"""Derive the `quick` and `smoke` profiles of the firmware-bmc catalog entry from the task specs.

    python profiles.py            # prints the profile lists as YAML

Rule (model-independent, from the task specs only): group the tasks by (repository, difficulty_estimate).
Within a group order the ids by sha256("agentlab-quick-v1:" + id) and keep the first ceil(3/4 * group size).
`quick` is the union, listed in that same hash order; `smoke` is its first three. The result never depends on
any model's result, and adding a task only changes the groups it joins.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import yaml

TASKS = Path(__file__).resolve().parents[1] / "tasks"
SALT = "agentlab-quick-v1:"
SMOKE = 3
# the bios benchmarks (edk2, coreboot, U-Boot, Zephyr) keep their own profiles
BOOT_FIRMWARE = ("edk2__", "coreboot__", "u-boot__", "zephyrproject-rtos__")


def key(task_id: str) -> str:
    return hashlib.sha256((SALT + task_id).encode()).hexdigest()


def derive(tasks_dir: Path = TASKS) -> tuple[list[str], list[str]]:
    groups: dict[tuple[str, str], list[str]] = {}
    specs = [p for p in tasks_dir.glob("*/task.yaml") if not p.parent.name.startswith(BOOT_FIRMWARE)]
    for spec in sorted(specs):
        meta = yaml.safe_load(spec.read_text())
        groups.setdefault((meta["source"]["repo"], meta["difficulty_estimate"]), []).append(meta["id"])
    chosen: list[str] = []
    for ids in groups.values():
        ordered = sorted(ids, key=key)
        chosen += ordered[: math.ceil(len(ordered) * 3 / 4)]
    quick = sorted(chosen, key=key)
    return quick[:SMOKE], quick


if __name__ == "__main__":
    smoke, quick = derive()
    yaml.safe_dump({"smoke": smoke, "quick": quick}, sys.stdout, default_flow_style=None, width=120)
