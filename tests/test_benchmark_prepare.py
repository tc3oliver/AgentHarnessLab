"""`agentlab benchmark prepare`: generated tasks come from declared steps and must match the pins."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness_lab.benchmark.build import select
from agent_harness_lab.benchmark.prepare import Prepared, clone_dir, prepare
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.errors import ConfigError

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://example.invalid/org/upstream.git"
CLONE = "cache/example.invalid/org/upstream"
STEP = f"prepare:\n  - repo: {REPO}\n    generator: tools/gen.py\n    tasks: specs/t-*\n"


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
    """Stands in for subprocess.run: records commands, fakes git, can fail one command."""

    def __init__(self, origin: str = REPO, fail: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.origin = origin
        self.fail = fail

    def __call__(self, cmd: list[str], check: bool, **_: object) -> SimpleNamespace:
        assert check
        self.calls.append(cmd)
        if self.fail and self.fail in cmd:
            raise subprocess.CalledProcessError(3, cmd)
        if cmd[:2] == ["git", "clone"]:
            (Path(cmd[-1]) / ".git").mkdir(parents=True)
        return SimpleNamespace(stdout=self.origin + "\n" if "get-url" in cmd else "abc\n")


def test_prepare_clones_once_and_runs_the_generator_per_spec_in_order(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    run = Recorder()
    done = prepare(catalog.benchmarks["gen"], Path("cache"), run=run)
    assert done.tasks == 2 and done.out == Path("generated/tasks")
    assert run.calls[0] == ["git", "clone", "--quiet", "--", REPO, CLONE]
    gens = run.calls[1:]
    assert [c[2] for c in gens] == ["specs/t-a", "specs/t-b"]
    assert all(c[0] == sys.executable and c[1] == "tools/gen.py" for c in gens)
    assert all(c[3:] == ["--clone", CLONE, "--out", "generated/tasks"] for c in gens)


def test_an_existing_clone_of_the_same_repo_is_reused(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / CLONE / ".git").mkdir(parents=True)
    run = Recorder()
    prepare(catalog.benchmarks["gen"], Path("cache"), run=run)
    assert not any(c[:2] == ["git", "clone"] for c in run.calls)


def test_repos_with_the_same_name_get_separate_clones():
    assert clone_dir(Path("c"), "https://github.com/a/zephyr") != clone_dir(
        Path("c"), "https://github.com/b/zephyr"
    )
    assert clone_dir(Path("c"), "git@github.com:a/zephyr.git") == Path("c/github.com/a/zephyr")
    assert clone_dir(Path("c"), "https://h/../../x") == Path("c/h/x")


def test_a_clone_of_another_repo_is_refused(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / CLONE / ".git").mkdir(parents=True)
    with pytest.raises(ConfigError, match="is a clone of https://elsewhere"):
        prepare(catalog.benchmarks["gen"], Path("cache"), run=Recorder(origin="https://elsewhere/x.git"))


def test_a_half_finished_clone_is_refused(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / CLONE).mkdir(parents=True)
    with pytest.raises(ConfigError, match="not a complete clone"):
        prepare(catalog.benchmarks["gen"], Path("cache"), run=Recorder(fail="rev-parse"))


def test_a_failing_generator_is_a_config_error_not_a_traceback(tmp_path, monkeypatch):
    catalog = _catalog(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match=r"exit code 3: .*tools/gen\.py specs/t-a"):
        prepare(catalog.benchmarks["gen"], Path("cache"), run=Recorder(fail="tools/gen.py"))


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


def _cli(tmp_path, monkeypatch, pins: str, found: dict[str, str]):
    from typer.testing import CliRunner

    from agent_harness_lab import cli

    catalog = _catalog(tmp_path)
    entry_file = tmp_path / "benchmarks/catalog/gen.yaml"
    entry_file.write_text(entry_file.read_text() + pins)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "prepare", lambda entry, cache, root=None: Prepared(entry.name, Path("generated/tasks"), 2)
    )
    monkeypatch.setattr(cli, "profile_hashes", lambda entry, root=None: found)
    del catalog
    return CliRunner().invoke(cli.app, ["benchmark", "prepare", "--suite", "s"])


def test_cli_accepts_generated_tasks_that_match_the_pins(tmp_path, monkeypatch):
    done = _cli(tmp_path, monkeypatch, "hashes: {quick: 'sha256:aa'}\n", {"quick": "sha256:aa"})
    assert done.exit_code == 0, done.output
    assert "matches the pinned hashes (quick)" in done.output


def test_cli_refuses_generated_tasks_that_differ_from_the_pins(tmp_path, monkeypatch):
    done = _cli(tmp_path, monkeypatch, "hashes: {quick: 'sha256:aa'}\n", {"quick": "sha256:bb"})
    assert done.exit_code != 0
    assert isinstance(done.exception, ConfigError) and "pinned sha256:aa, got sha256:bb" in str(
        done.exception
    )


def test_cli_refuses_a_profile_without_a_pin(tmp_path, monkeypatch):
    done = _cli(tmp_path, monkeypatch, "", {"quick": "sha256:aa"})
    assert done.exit_code != 0
    assert isinstance(done.exception, ConfigError) and "no pinned hash" in str(done.exception)


def test_task_globs_and_generator_are_relative_to_the_repository_root_not_the_cwd(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    catalog = _catalog(repo)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    run = Recorder()
    done = prepare(catalog.benchmarks["gen"], Path("cache"), run=run, root=catalog.root.parent)
    assert done.tasks == 2 and done.out == repo / "generated/tasks"
    gens = run.calls[1:]
    assert [c[2] for c in gens] == [str(repo / "specs/t-a"), str(repo / "specs/t-b")]
    assert all(c[1] == str(repo / "tools/gen.py") for c in gens)
