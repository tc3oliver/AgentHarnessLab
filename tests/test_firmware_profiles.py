"""The Zephyr catalog profiles follow the rules in benchmarks/firmware/README.md."""

import hashlib
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks/firmware/tasks"
CATALOG = ROOT / "benchmarks/catalog/firmware-zephyr.yaml"
CANDIDATES = ROOT / "benchmarks/firmware/zephyr-candidates.tsv"


def _tasks() -> list[tuple[str, str, str]]:
    """(task id, gold commit, area) in sha256 order of the gold commit id."""
    found = []
    for path in TASKS.glob("zephyrproject-rtos__zephyr-*/task.yaml"):
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))
        first_dir = meta["tests"]["test_dirs"][0]
        found.append((meta["id"], meta["source"]["gold_commit"], first_dir.split("/")[1]))
    return sorted(found, key=lambda t: hashlib.sha256(t[1].encode()).hexdigest())


def _quick(tasks: list[tuple[str, str, str]], per_area: int = 2, limit: int = 20) -> list[str]:
    taken: Counter[str] = Counter()
    quick = []
    for task_id, _, area in tasks:
        if len(quick) < limit and taken[area] < per_area:
            taken[area] += 1
            quick.append(task_id)
    return quick


def test_profiles_follow_the_readme_rules() -> None:
    tasks = _tasks()
    profiles = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["profiles"]
    quick = _quick(tasks)
    assert len(tasks) >= 20
    assert profiles["quick"] == quick
    assert profiles["smoke"] == quick[:2]
    assert profiles["full"] == "all"


def test_area_is_taken_from_the_first_test_directory() -> None:
    areas = {task_id[-8:]: area for task_id, _, area in _tasks()}
    assert areas["461bdacc"] == "boards"
    assert areas["236a852f"] == "drivers"


def test_candidates_tsv_lists_exactly_the_built_tasks_in_rank_order() -> None:
    rows = [line.split("\t") for line in CANDIDATES.read_text(encoding="utf-8").splitlines()[1:]]
    built = [row[1] for row in rows if row[3] == "built"]
    ids = [task_id for task_id, _, _ in _tasks()]
    assert [f"zephyrproject-rtos__zephyr-{commit[:8]}" for commit in built] == ids
    assert [int(row[0]) for row in rows] == list(range(len(rows)))
