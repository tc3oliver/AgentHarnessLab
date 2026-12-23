import dataclasses
import json
from pathlib import Path

import pytest
from conftest import ROOT
from pydantic import ValidationError
from typer.testing import CliRunner

from agent_harness_lab.benchmark import build as build_module
from agent_harness_lab.benchmark.build import build_config, dataset_data, harness_config, select
from agent_harness_lab.benchmark.spec import PROFILES, Catalog
from agent_harness_lab.cli import app
from agent_harness_lab.core.config import DatasetConfig, EvalConfig
from agent_harness_lab.core.manifest import BenchmarkInfo, Manifest, new_manifest
from agent_harness_lab.core.registry import DATASETS
from agent_harness_lab.errors import ConfigError


@pytest.fixture
def catalog() -> Catalog:
    return Catalog(ROOT / "benchmarks")


def test_suites_expand_without_duplicates(catalog: Catalog) -> None:
    names = [b.name for b in catalog.expand("all")]
    assert len(names) == len(set(names))
    assert {"devbench", "firmware-bios", "firmware-bmc"} <= set(names)


def test_planned_benchmark_is_skipped_with_a_reason_not_dropped(catalog: Catalog) -> None:
    selection = select(catalog, "all", "quick")
    assert "firmware-bios" not in [b.name for b in selection.included]
    assert {s.benchmark for s in selection.skipped} >= {"firmware-bios"}
    assert selection.info().skipped


def test_nothing_runnable_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "catalog").mkdir()
    (tmp_path / "suites").mkdir()
    (tmp_path / "domains.yaml").write_text("domains: [{id: d, title: D}]\n")
    (tmp_path / "catalog" / "p.yaml").write_text(
        "name: p\ntitle: P\ndomain: d\ncoverage: proxy\nlevel: agent\nstatus: planned\nverification: x\n"
    )
    (tmp_path / "suites" / "s.yaml").write_text("name: s\nversion: 1\ndescription: d\nmembers: [p]\n")
    with pytest.raises(ConfigError, match="nothing to run"):
        select(Catalog(tmp_path), "s", "quick")


def test_unknown_profile_and_suite(catalog: Catalog) -> None:
    with pytest.raises(ConfigError, match="unknown profile"):
        select(catalog, "general-coding", "huge")
    with pytest.raises(ConfigError, match="unknown suite"):
        select(catalog, "nope", "quick")


def test_quick_profile_is_a_fixed_subset(catalog: Catalog) -> None:
    quick = catalog.benchmarks["devbench"].profiles["quick"]
    assert isinstance(quick, list) and len(quick) == len(set(quick)) == 10
    on_disk = {p.name for p in (ROOT / "benchmarks/devbench/tasks").iterdir()}
    assert set(quick) < on_disk


def test_build_config_pins_tasks_and_marks_unpinned_model(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    config = build_config(
        select(catalog, "swebench-multilingual-only", "quick"),
        name="t",
        model="some-model",
        base_url="http://127.0.0.1:9/v1",
        agent_base_url="http://172.17.0.1:9/v1",
        harnesses=["pi-reference"],
    )
    assert config.model.revision is None and config.model.revision_unpinned
    assert config.datasets[0].task_names == catalog.benchmarks["swebench-multilingual"].profiles["quick"]
    assert config.runner.type == "harbor" and config.runner.sandbox_network == "inference_only"
    assert config.runner.verifier_prep == "uv-offline" and not config.runner.declared_images


def _config(catalog: Catalog, suite: str):  # type: ignore[no-untyped-def]
    return build_config(
        select(catalog, suite, "quick"),
        name="t",
        model="m",
        base_url="http://127.0.0.1:9/v1",
        agent_base_url=None,
        harnesses=["pi-reference"],
    )


def test_a_benchmark_declares_its_network_and_a_mixed_selection_is_refused(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    tb = _config(catalog, "terminal-bench-only")
    assert tb.runner.sandbox_network == "open" and tb.runner.declared_images
    assert _config(catalog, "general-coding").runner.sandbox_network == "inference_only"
    open_sel = select(catalog, "terminal-bench-only", "quick")
    closed_sel = select(catalog, "general-coding", "quick")
    mixed = dataclasses.replace(open_sel, included=[*closed_sel.included, *open_sel.included])
    with pytest.raises(ConfigError, match=r"different sandbox networks.*terminal-bench-2.1"):
        build_config(
            mixed,
            name="t",
            model="m",
            base_url="http://127.0.0.1:9/v1",
            agent_base_url=None,
            harnesses=["pi-reference"],
        )


# suite/profile pairs that legitimately select nothing: the only member has no such profile
EXPECTED_EMPTY = {("pipeline-check", "quick"), ("pipeline-check", "full")}


@pytest.fixture
def generated_tasks_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generated task dirs (gitignored) are absent on an unprepared checkout. Entries with `prepare` steps
    count as generated, and so does a missing directory under a `generated` folder (Web-Bench); every other
    entry keeps the real check, so a missing committed dataset still fails."""
    real = build_module._missing_local_source

    def missing(entry: object, root: Path = Path()) -> str | None:
        path = real(entry, root)  # type: ignore[arg-type]
        return None if getattr(entry, "prepare", None) or (path and "/generated" in path) else path

    monkeypatch.setattr(build_module, "_missing_local_source", missing)


def test_every_suite_and_profile_builds_a_config(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch, generated_tasks_present: None
) -> None:
    """A suite that cannot run (mixed networks, missing dataset, unknown task) fails here, not for a user."""
    monkeypatch.chdir(ROOT)
    built = planned_only = 0
    empty: set[tuple[str, str]] = set()
    for suite in sorted(catalog.suites):
        if all(b.status != "available" for b in catalog.expand(suite)):
            planned_only += len(PROFILES)  # every member is planned: nothing can run yet
            continue
        for profile in PROFILES:
            try:
                selection = select(catalog, suite, profile)
            except ConfigError as err:
                assert "nothing to run" in str(err) and (suite, profile) in EXPECTED_EMPTY, (
                    f"{suite}/{profile}: {err}"
                )
                empty.add((suite, profile))
                continue
            config = build_config(
                selection,
                name="t",
                model="m",
                base_url="http://127.0.0.1:9/v1",
                agent_base_url=None,
                harnesses=["pi-reference"],
            )
            assert config.datasets, f"{suite}/{profile}"
            built += 1
    assert empty == EXPECTED_EMPTY
    assert built == len(catalog.suites) * len(PROFILES) - planned_only - len(EXPECTED_EMPTY)


def test_catalog_rejects_a_misnamed_entry(tmp_path: Path) -> None:
    (tmp_path / "catalog").mkdir()
    (tmp_path / "domains.yaml").write_text("domains: [{id: d, title: D}]\n")
    (tmp_path / "catalog" / "a.yaml").write_text(
        "name: b\ntitle: B\ndomain: d\ncoverage: proxy\nlevel: agent\nstatus: planned\nverification: x\n"
    )
    with pytest.raises(ConfigError, match="must match the file name"):
        Catalog(tmp_path)


def test_local_profiles_are_pinned_by_hash(catalog: Catalog, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Quick profile whose task content changes must fail to load, not run a different benchmark."""
    monkeypatch.chdir(ROOT)
    entry = catalog.benchmarks["devbench"]
    assert set(entry.hashes) == set(entry.profiles)
    for profile in entry.profiles:
        config = DatasetConfig.model_validate(dataset_data(entry, profile))
        assert DATASETS.get(config.source.type)().load(config).tasks  # raises on a hash mismatch
    broken = DatasetConfig.model_validate(
        {**dataset_data(entry, "quick"), "tasks_hash": "sha256:" + "0" * 64}
    )
    with pytest.raises(ConfigError):
        DATASETS.get(broken.source.type)().load(broken)


def test_suite_goes_into_the_manifest_and_comparability(
    catalog: Catalog, generated_tasks_present: None
) -> None:
    info = select(catalog, "all", "quick").info()
    assert info.suite == "all" and "devbench" in info.benchmarks
    available = {b.name for b in catalog.expand("all") if b.status == "available" and "quick" in b.profiles}
    assert available <= set(info.benchmarks) | set(info.skipped)  # nothing dropped silently
    assert all(info.skipped.values())  # every skip has a reason


def test_local_dataset_not_generated_is_skipped_with_a_reason(tmp_path, monkeypatch):
    (tmp_path / "configs/datasets").mkdir(parents=True)
    (tmp_path / "benchmarks/catalog").mkdir(parents=True)
    (tmp_path / "benchmarks/suites").mkdir(parents=True)
    (tmp_path / "benchmarks/domains.yaml").write_text((Path("benchmarks/domains.yaml")).read_text())
    (tmp_path / "configs/datasets/gen.yaml").write_text(
        "name: gen\nversion: '1'\nsource: {type: local, path: generated/tasks}\n"
        "split: validation\nlicense: MIT\n"
    )
    (tmp_path / "benchmarks/catalog/gen.yaml").write_text(
        "name: gen\ntitle: g\ndomain: bmc\ncoverage: direct\nlevel: agent\n"
        "status: available\nverification: v\n"
        "dataset: configs/datasets/gen.yaml\nlicense: MIT\nprofiles: {quick: all}\n"
    )
    suite = "name: s\nversion: 1\ndescription: d\nmembers: [gen]\n"
    (tmp_path / "benchmarks/suites/s.yaml").write_text(suite)
    monkeypatch.chdir(tmp_path)
    catalog = Catalog(Path("benchmarks"))
    with pytest.raises(ConfigError, match="tasks not generated"):
        select(catalog, "s", "quick")


def _manifest_for(config: EvalConfig, **over: object) -> Manifest:
    base = {"suite": "s", "suite_version": 1, "profile": "quick", "benchmarks": ["a"]}
    return new_manifest(
        config, [], 1, simulated=False, runtime={}, benchmark=BenchmarkInfo.model_validate({**base, **over})
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("profile", "full"), ("suite_version", 2), ("benchmarks", ["a", "b"]), ("suite", "t")],
)
def test_comparability_differs_with_the_selection(config: EvalConfig, field: str, value: object) -> None:
    assert _manifest_for(config).comparability() != _manifest_for(config, **{field: value}).comparability()


def test_skipped_members_do_not_affect_comparability(config: EvalConfig) -> None:
    a, b = _manifest_for(config), _manifest_for(config, skipped={"x": "planned: no tasks yet"})
    assert a.comparability() == b.comparability()


def test_catalog_paths_resolve_against_the_catalog_not_the_cwd(
    catalog: Catalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    entry = catalog.benchmarks["smoke-tasks"]
    with pytest.raises(ConfigError, match="not found"):
        dataset_data(entry, "smoke")
    assert dataset_data(entry, "smoke", root=ROOT)["name"] == "smoke"
    assert harness_config("pi", ROOT)["name"] == "pi"
    with pytest.raises(ConfigError, match="unknown harness"):
        harness_config("pi")


def test_old_manifests_load_and_unknown_fields_are_refused(config: EvalConfig) -> None:
    data = json.loads(new_manifest(config, [], 1, simulated=False, runtime={}).model_dump_json())
    data.pop("benchmark")
    assert Manifest.model_validate(data).benchmark is None
    with pytest.raises(ValidationError):
        Manifest.model_validate({**data, "from_the_future": 1})


def test_dry_run_prints_the_plan_and_a_model_path_gives_a_valid_name() -> None:
    result = CliRunner().invoke(
        app,
        ["benchmark", "run", "--suite", "pipeline-check", "--profile", "smoke", "--model", "/models/x",
         "--base-url", "http://h:1/v1", "--harness", "pi", "--dry-run"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "pipeline-check v1, profile smoke: smoke-tasks" in result.output


def test_missing_generated_tasks_are_looked_up_from_the_repository_root_not_the_cwd(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "configs/datasets").mkdir(parents=True)
    (repo / "benchmarks/catalog").mkdir(parents=True)
    (repo / "benchmarks/suites").mkdir(parents=True)
    (repo / "benchmarks/domains.yaml").write_text(Path("benchmarks/domains.yaml").read_text())
    (repo / "configs/datasets/gen.yaml").write_text(
        "name: gen\nversion: '1'\nsource: {type: local, path: generated/tasks}\n"
        "split: validation\nlicense: MIT\n"
    )
    (repo / "benchmarks/catalog/gen.yaml").write_text(
        "name: gen\ntitle: g\ndomain: bmc\ncoverage: direct\nlevel: agent\n"
        "status: available\nverification: v\ndataset: configs/datasets/gen.yaml\n"
        "license: MIT\nprofiles: {quick: all}\n"
    )
    (repo / "benchmarks/suites/s.yaml").write_text("name: s\nversion: 1\ndescription: d\nmembers: [gen]\n")
    catalog = Catalog(repo / "benchmarks")
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "generated/tasks").mkdir(
        parents=True
    )  # a directory of the same name under the cwd must not count
    monkeypatch.chdir(elsewhere)
    with pytest.raises(ConfigError, match="tasks not generated"):
        select(catalog, "s", "quick")
    (repo / "generated/tasks").mkdir(parents=True)
    assert [b.name for b in select(catalog, "s", "quick").included] == ["gen"]
