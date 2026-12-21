import hashlib
import importlib.util
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks/firmware/tasks"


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
        meta = yaml.safe_load(spec.read_text())
        assert meta["difficulty_estimate"] in ("easy", "medium", "hard")
        sizes.setdefault((meta["source"]["repo"], meta["difficulty_estimate"]), []).append(
            int(meta["id"] in quick)
        )
    for kept in sizes.values():
        assert sum(kept) == math.ceil(0.75 * len(kept))
