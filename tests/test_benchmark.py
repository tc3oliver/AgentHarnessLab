from pathlib import Path

import pytest
from conftest import ROOT

from agent_harness_lab.benchmark.build import build_config, select
from agent_harness_lab.benchmark.spec import Catalog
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
    assert {s.benchmark for s in selection.skipped} >= {"firmware-bios", "firmware-bmc", "terminal-bench-2.1"}
    assert selection.record()["skipped"]


def test_nothing_runnable_is_an_error(catalog: Catalog) -> None:
    with pytest.raises(ConfigError, match="nothing to run"):
        select(catalog, "firmware", "quick")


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
