"""`agentlab benchmark prepare`: generated tasks come from declared steps and must match the pins."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agent_harness_lab.benchmark.build import select
from agent_harness_lab.benchmark.prepare import prepare
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.errors import ConfigError

ROOT = Path(__file__).resolve().parents[1]
STEP = (
    "prepare:\n"
    "  - repo: https://example.invalid/org/upstream.git\n"
    "    generator: tools/gen.py\n"
    "    tasks: specs/t-*\n"
)


def _catalog(tmp_path: Path, *, with_prepare: bool = True) -> Catalog:
    (tmp_path / "configs/datasets").mkdir(parents=True)
    (tmp_path / "benchmarks/catalog").mkdir(parents=True)
    (tmp_path / "benchmarks/suites").mkdir(parents=True)
    (tmp_path / "benchmarks/domains.yaml").write_text((ROOT / "benchmarks/domains.yaml").read_text())
    (tmp_path / "configs/datasets/gen.yaml").write_text(
        "name: gen\nversion: '1'\nsource: {type: local, path: generated/tasks}\n"
        "split: validation\nlicense: MIT\n"
    )
    (tmp_path / "benchmarks/catalog/gen.yaml").write_text(
        "name: gen\ntitle: g\ndomain: bmc\ncoverage: direct\nlevel: agent\nstatus: available\n"
        "verification: v\ndataset: configs/datasets/gen.yaml\nlicense: MIT\nprofiles: {quick: all}\n"
        + (STEP if with_prepare else "")
    )
    (tmp_path / "benchmarks/suites/s.yaml").write_text(
        "name: s\nversion: 1\ndescription: d\nmembers: [gen]\n"
    )
    for name in ("t-b", "t-a"):
        (tmp_path / "specs" / name).mkdir(parents=True)
    return Catalog(tmp_path / "benchmarks")


class Recorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], check: bool) -> None:
        assert check
        self.calls.append(cmd)
        if cmd[:2] == ["git", "clone"]:
            (Path(cmd[-1]) / ".git").mkdir(parents=True)


def test_prepare_clones_once_and_runs_the_generator_per_spec_in_order(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    run = Recorder()
    done = prepare(catalog.benchmarks["gen"], Path("cache"), run=run)
    assert done.tasks == 2 and done.out == Path("generated/tasks")
    assert run.calls[0] == [
        "git",
        "clone",
        "--quiet",
        "https://example.invalid/org/upstream.git",
        "cache/upstream",
    ]
    gens = run.calls[1:]
    assert [c[2] for c in gens] == ["specs/t-a", "specs/t-b"]
    assert all(c[0] == sys.executable and c[1] == "tools/gen.py" for c in gens)
    assert all(c[3:] == ["--clone", "cache/upstream", "--out", "generated/tasks"] for c in gens)


def test_an_existing_clone_is_reused(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cache/upstream/.git").mkdir(parents=True)
    run = Recorder()
    prepare(catalog.benchmarks["gen"], Path("cache"), run=run)
    assert not any(c[0] == "git" for c in run.calls)


def test_no_matching_spec_is_an_error(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    for name in ("t-a", "t-b"):
        (tmp_path / "specs" / name).rmdir()
    with pytest.raises(ConfigError, match="no task specs match"):
        prepare(catalog.benchmarks["gen"], Path("cache"), run=Recorder())


def test_a_benchmark_without_steps_has_nothing_to_prepare(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path, with_prepare=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="nothing to prepare"):
        prepare(catalog.benchmarks["gen"], Path("cache"), run=Recorder())


def test_the_skip_reason_names_the_prepare_command(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match=r"agentlab benchmark prepare --suite s"):
        select(catalog, "s", "quick")


def test_the_shipped_bmc_entry_declares_its_steps(monkeypatch):
    monkeypatch.chdir(ROOT)
    entry = Catalog(Path("benchmarks")).benchmarks["firmware-bmc"]
    assert entry.prepare, "firmware-bmc tasks are generated, so the entry must say how"
    for step in entry.prepare:
        assert Path(step.generator).is_file()
        assert sorted(Path().glob(step.tasks)), step.tasks
