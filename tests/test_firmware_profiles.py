"""The firmware catalog profiles follow the rules in benchmarks/firmware/README.md."""

import hashlib
import importlib.util
import math
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks/firmware/tasks"
BOOT_FIRMWARE = ("edk2__", "coreboot__", "u-boot__", "zephyrproject-rtos__")


def load_profiles():
    spec = importlib.util.spec_from_file_location(
        "fw_profiles", ROOT / "benchmarks/firmware/tools/profiles.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_quick():
    """The rule written out again here, independent of tools/profiles.py."""
    groups: dict[tuple[str, str], list[str]] = {}
    for spec in TASKS.glob("*/task.yaml"):
        if spec.parent.name.startswith(BOOT_FIRMWARE):
            continue
        meta = yaml.safe_load(spec.read_text())
        groups.setdefault((meta["source"]["repo"], meta["difficulty_estimate"]), []).append(meta["id"])

    def key(task_id: str) -> str:
        return hashlib.sha256(f"agentlab-quick-v1:{task_id}".encode()).hexdigest()

    picked = []
    for ids in groups.values():
        picked += sorted(ids, key=key)[: math.ceil(0.75 * len(ids))]
    return sorted(picked, key=key)


def test_catalog_profiles_follow_the_documented_rule():
    entry = yaml.safe_load((ROOT / "benchmarks/catalog/firmware-bmc.yaml").read_text())
    quick = expected_quick()
    assert entry["profiles"]["quick"] == quick  # same members in the same hash order
    assert entry["profiles"]["smoke"] == quick[:3]
    assert entry["profiles"]["full"] == "all"
    assert load_profiles().derive() == (quick[:3], quick)


def test_every_task_is_in_a_known_tier_and_every_group_keeps_three_quarters():
    quick = set(expected_quick())
    sizes: dict[tuple[str, str], list[int]] = {}
    for spec in TASKS.glob("*/task.yaml"):
        if spec.parent.name.startswith(BOOT_FIRMWARE):
            continue
        meta = yaml.safe_load(spec.read_text())
        assert meta["difficulty_estimate"] in ("easy", "medium", "hard")
        sizes.setdefault((meta["source"]["repo"], meta["difficulty_estimate"]), []).append(
            int(meta["id"] in quick)
        )
    for kept in sizes.values():
        assert sum(kept) == math.ceil(0.75 * len(kept))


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


def test_boot_firmware_profiles_use_existing_tasks_and_nest():
    for name, prefix in (
        ("firmware-bios", "edk2__"),
        ("firmware-coreboot", "coreboot__"),
        ("firmware-uboot", "u-boot__"),
        ("firmware-zephyr", "zephyrproject-rtos__"),
    ):
        entry = yaml.safe_load((ROOT / f"benchmarks/catalog/{name}.yaml").read_text())
        on_disk = {p.parent.name for p in TASKS.glob(f"{prefix}*/task.yaml")}
        smoke, quick = entry["profiles"]["smoke"], entry["profiles"]["quick"]
        assert entry["profiles"]["full"] == "all"
        assert set(quick) <= on_disk, name
        assert len(set(quick)) == len(quick) and set(smoke) <= set(quick), name
