from pathlib import Path

import pytest
from conftest import ROOT

from agent_harness_lab.benchmark.build import build_config, dataset_data, select
from agent_harness_lab.benchmark.spec import Catalog
from agent_harness_lab.core.config import DatasetConfig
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
    assert "terminal-bench-2.1" not in [b.name for b in selection.included]
    assert {s.benchmark for s in selection.skipped} >= {"terminal-bench-2.1"}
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
        select(catalog, "general-coding", "quick"),
        name="t",
        model="some-model",
        base_url="http://127.0.0.1:9/v1",
        agent_base_url="http://172.17.0.1:9/v1",
        harnesses=["pi-reference"],
    )
    assert config.model.revision is None and config.model.revision_unpinned
    assert config.datasets[0].task_names == catalog.benchmarks["devbench"].profiles["quick"]
    assert config.runner.type == "harbor" and config.runner.sandbox_network == "inference_only"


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


def test_suite_goes_into_the_manifest_and_comparability(catalog: Catalog) -> None:
    info = select(catalog, "all", "quick").info()
    assert info.suite == "all" and "terminal-bench-2.1" in info.skipped and "devbench" in info.benchmarks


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
