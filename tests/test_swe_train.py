"""SWE-Gym and SWE-smith-py training configs (configs/datasets/swe-train, docs/DATASETS.md)."""

import importlib.util
import json
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
from conftest import ROOT, make_task

from agent_harness_lab.core.config import DatasetConfig, load_dataset_config
from agent_harness_lab.dataset.audit import audit
from agent_harness_lab.dataset.loaders import LocalDataset, tasks_hash
from agent_harness_lab.dataset.splits import split_by_repository

DIR = ROOT / "configs/datasets/swe-train"
SWE_BENCH_PRO = {
    "NodeBB/NodeBB",
    "ansible/ansible",
    "element-hq/element-web",
    "flipt-io/flipt",
    "future-architect/vuls",
    "gravitational/teleport",
    "internetarchive/openlibrary",
    "navidrome/navidrome",
    "protonmail/webclients",
    "qutebrowser/qutebrowser",
    "tutao/tutanota",
}
NAMES = ["swegym", "swesmith-py"]
DATA = Path("/data3/users/oliver/experiments/agentlab/datasets/out-full")


def prepare() -> ModuleType:
    spec = importlib.util.spec_from_file_location("swe_train_prepare", DIR / "prepare.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exclusions() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = json.loads((DIR / "exclusions.json").read_text())["groups"]
    return groups


def licences() -> dict[str, tuple[str, str, str]]:
    """repository -> (licence at HEAD, class, licence at the task commits)."""
    rows = [line.split("\t") for line in (DIR / "repo-licenses.tsv").read_text().splitlines()]
    return {r[0]: (r[1], r[2], r[3]) for r in rows if not r[0].startswith("#")}


def test_all_swe_bench_pro_repositories_are_excluded() -> None:
    assert {r.lower() for r in exclusions()["swe_bench_pro"]} == {r.lower() for r in SWE_BENCH_PRO}


def test_every_devbench_repository_is_excluded() -> None:
    used = set()
    for toml in (ROOT / "benchmarks/devbench/tasks").glob("*/task.toml"):
        used.add(tomllib.loads(toml.read_text())["metadata"]["repository"].lower())
    assert len(used) == 6
    assert used <= {r.lower() for r in exclusions()["devbench"]}


def test_terminal_bench_repository_in_the_data_is_excluded() -> None:
    assert "bottlepy/bottle" in {r.lower() for r in exclusions()["terminal_bench_2_1"]}


def test_exclusion_groups_do_not_overlap_and_prepare_reads_them() -> None:
    flat = [r.lower() for repos in exclusions().values() for r in repos]
    assert len(flat) == len(set(flat))
    assert set(prepare().excluded_repositories()) == set(flat)


def test_copyleft_repositories_are_exactly_the_flagged_ones() -> None:
    table = licences()
    flagged = {r for r, (_, cls, _) in table.items() if cls == "copyleft"}
    assert flagged == set(exclusions()["copyleft"])
    gpl = {r for r, (head, _, commit) in table.items() if "GPL" in head or "GPL" in commit}
    assert gpl == flagged  # includes chardet: 0BSD at HEAD, LGPL at the task commit
    assert not set(exclusions()["swe_bench_pro"]) & set(table)  # no test repository is a training source


def test_every_repository_has_a_licence_entry() -> None:
    table = licences()
    assert len(table) == 132
    assert all(head != "NONE" and commit and "UNCLASS" not in commit for head, _, commit in table.values())


def test_repository_of() -> None:
    repository_of = prepare().repository_of
    assert repository_of("swesmith/pallets__click.fde47b4b") == "pallets/click"
    assert repository_of("swesmith/seatgeek__thefuzz.8a05a3ee") == "seatgeek/thefuzz"
    assert repository_of("getmoto/moto") == "getmoto/moto"


def test_sample_takes_one_task_per_repository_deterministically() -> None:
    """Not covered in CI: pandas is not a project dependency, so this is skipped there."""
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "instance_id": [f"{r}-{i}" for r in "abcdefg" for i in range(3)],
            "repository": [r for r in "abcdefg" for _ in range(3)],
        }
    )
    picked = prepare().pick_sample(frame, 4)
    assert picked == prepare().pick_sample(frame, 4)
    assert len({i[0] for i in picked}) == 4


@pytest.mark.parametrize("name", NAMES)
def test_configs_are_pinned_licensed_and_train_only(name: str) -> None:
    full = load_dataset_config(ROOT / f"configs/datasets/{name}-train.yaml")
    sample = load_dataset_config(ROOT / f"configs/datasets/{name}-train-sample.yaml")
    for config in (full, sample):
        assert config.split == "train" and config.license == "MIT" and config.tasks_hash
        assert config.source.type == "local" and not config.redistributable
    assert full.task_names is None and sample.task_names is not None and len(sample.task_names) == 5
    assert full.tasks_hash != sample.tasks_hash
    assert full.source == sample.source


def test_pinned_revisions_are_full_commits() -> None:
    revisions = json.loads((DIR / "exclusions.json").read_text())["revisions"]
    assert set(revisions) == set(NAMES)
    assert all(len(sha) == 40 for sha in revisions.values())
    for name in NAMES:
        text = (ROOT / f"configs/datasets/{name}-train.yaml").read_text()
        assert revisions[name][:12] in text


def test_same_seed_puts_a_shared_repository_on_the_same_side(tmp_path: Path) -> None:
    """SWE-Gym and SWE-smith-py both contain dask/dask, pandas and others; one seed keeps them together."""
    sides = []
    for name, own in {"a": "x", "b": "y"}.items():
        root = tmp_path / name
        repos = ["dask/dask", "pandas-dev/pandas", "getmoto/moto", "python/mypy"] + [
            f"{own}/r{i}" for i in range(20)
        ]
        for i, repo in enumerate(repos):
            make_task(root, f"t{i}", repository=repo, body=f"{name} {i}")
        config = DatasetConfig.model_validate(
            {"name": name, "source": {"type": "local", "path": str(root)}, "split": "train"}
        )
        split = split_by_repository(LocalDataset().load(config), 0.5, 20261202)
        sides.append({r for r in split.validation.repositories if "/" in r and not r.startswith(own)})
    assert sides[0] == sides[1]


@pytest.mark.skipif(not DATA.is_dir(), reason="generated task directories are not on this machine")
@pytest.mark.parametrize("name", NAMES)
def test_generated_samples_match_their_pinned_hash_and_have_no_excluded_repository(name: str) -> None:
    config = load_dataset_config(ROOT / f"configs/datasets/{name}-train-sample.yaml")
    loaded = LocalDataset().load(config)  # raises if the hash differs
    assert tasks_hash(loaded.tasks) == config.tasks_hash and len(loaded.tasks) == 5
    banned = set(prepare().excluded_repositories())
    assert all(t.repository and t.repository.lower() not in banned for t in loaded.tasks)
    devbench = load_dataset_config(ROOT / "configs/datasets/devbench.yaml")
    devbench = devbench.model_copy(
        update={
            "source": devbench.source.model_copy(update={"path": str(ROOT / "benchmarks/devbench/tasks")})
        }
    )
    report = audit([loaded], [LocalDataset().load(devbench)])
    assert not report.leaked and report.repository_check_complete
