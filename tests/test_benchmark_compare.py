from pathlib import Path
from typing import Any

import pytest
from conftest import eval_dict, trial
from typer.testing import CliRunner

from agent_harness_lab.benchmark.guard import verdict
from agent_harness_lab.benchmark.history import history, resolve_run
from agent_harness_lab.benchmark.report import render_extras
from agent_harness_lab.cli import app
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.manifest import BenchmarkInfo, DatasetInfo, Manifest, new_manifest
from agent_harness_lab.core.results import TrialResult
from agent_harness_lab.errors import RunError
from agent_harness_lab.evaluation.compare import compare
from agent_harness_lab.reporting.failures import classify_failure, failure_counts
from agent_harness_lab.reporting.writers import RESULTS_FILE


def info(**over: Any) -> BenchmarkInfo:
    return BenchmarkInfo(suite="s", suite_version=1, profile="quick", benchmarks=["d"], **over)


def manifest(config: EvalConfig, name: str, bench: BenchmarkInfo | None = None, **over: Any) -> Manifest:
    m = new_manifest(config, [], 3, simulated=False, runtime={}, benchmark=bench)
    return m.model_copy(update={"name": name, "status": "completed", "n_recorded": 3, **over})


def real(task: str, outcome: str = "solved", **over: Any) -> TrialResult:
    return trial(task, outcome, simulated=False, **over)


def save(root: Path, m: Manifest, results: list[TrialResult]) -> Path:
    d = root / m.name
    d.mkdir(parents=True)
    m.write(d)
    (d / RESULTS_FILE).write_text("".join(r.model_dump_json() + "\n" for r in results))
    return d


@pytest.fixture
def results() -> list[TrialResult]:
    return [real("t0"), real("t1", "failed"), real("t2", "timeout")]


def test_matching_runs_are_comparable(config: EvalConfig) -> None:
    v = verdict(manifest(config, "a", info()), manifest(config, "b", info()))
    assert v.comparable and not v.differences and v.mode == "unlabelled"


def test_every_difference_is_named_with_its_category(tasks: Path, tmp_path: Path, config: EvalConfig) -> None:
    other = EvalConfig.model_validate(
        eval_dict(
            tasks,
            tmp_path,
            harnesses=[{"name": "pi", "version": "2.0.0"}],
            inference={"backend": "mock", "sampling": {"temperature": 0.5}},
        )
    )
    a = manifest(config, "a", info())
    b = manifest(other, "b", BenchmarkInfo(suite="t", suite_version=2, profile="full", benchmarks=["e"]))
    cats = {d.category for d in verdict(a, b).differences}
    assert {"suite", "profile", "benchmarks", "harness", "config"} <= cats
    assert not verdict(a, b).comparable


def test_a_changed_task_list_is_a_tasks_hash_difference(config: EvalConfig) -> None:
    def ds(h: str) -> list[DatasetInfo]:
        return [
            DatasetInfo(
                name="d", split="smoke", revision="r", license=None, n_tasks=3, tasks_hash=f"sha256:{h}"
            )
        ]

    a = manifest(config, "a", info(), datasets=ds("a" * 64))
    b = manifest(config, "b", info(), datasets=ds("b" * 64))
    found = verdict(a, b).differences
    assert [d.category for d in found] == ["tasks_hash"] and found[0].key == "d"


def test_controlled_and_native_never_mix_and_native_may_differ_in_sampling(
    tasks: Path, tmp_path: Path, config: EvalConfig
) -> None:
    other = EvalConfig.model_validate(
        eval_dict(tasks, tmp_path, inference={"backend": "mock", "sampling": {"temperature": 0.7}})
    )
    native_a, native_b = (manifest(c, n, info(mode="native")) for c, n in ((config, "a"), (other, "b")))
    v = verdict(native_a, native_b)
    assert v.comparable and v.mode == "native" and v.differences  # shown, but expected
    controlled = verdict(
        manifest(config, "a", info(mode="controlled")), manifest(other, "b", info(mode="controlled"))
    )
    assert not controlled.comparable
    mixed = verdict(
        manifest(config, "a", info(mode="controlled")), manifest(config, "b", info(mode="native"))
    )
    assert not mixed.comparable and mixed.mode == "mixed"
    assert not verdict(manifest(config, "a", info(mode="native")), manifest(config, "b", info())).comparable


def test_failure_classes_follow_the_recorded_outcome() -> None:
    kinds = (
        "solved",
        "failed",
        "timeout",
        "budget_exhausted",
        "agent_error",
        "infra_error",
        "verifier_error",
    )
    names = {o: classify_failure(real("t", o, error="e")) for o in kinds}
    assert names == {
        "solved": None,
        "failed": "Model",
        "timeout": "Timeout",
        "budget_exhausted": "Resource",
        "agent_error": "Harness",
        "infra_error": "Infra",
        "verifier_error": "Invalid",
    }
    counts = failure_counts([real("a", "failed"), real("b", "failed"), real("c")])
    assert counts["Model"] == 2 and counts["Tool"] == 0 and counts["unclassified"] == 0


def test_extras_report_intervals_and_na_without_common_tasks(
    config: EvalConfig, results: list[TrialResult]
) -> None:
    a, b = manifest(config, "a"), manifest(config, "b")
    cand = [real("t0", "failed"), real("t1"), real("t2", "timeout")]
    cmp = compare(a, results, b, cand)
    text = render_extras(verdict(a, b), cmp, results, cand)
    assert "Wilson" in text and "bootstrap" in text and "Timeout" in text
    disjoint = [real("z0"), real("z1"), real("z2")]
    text = render_extras(verdict(a, b), compare(a, results, b, disjoint), results, disjoint)
    assert "Intervals" in text


def test_history_lists_filters_and_resolves_names(
    tmp_path: Path, config: EvalConfig, results: list[TrialResult]
) -> None:
    save(tmp_path, manifest(config, "old", info()), results)
    save(
        tmp_path,
        manifest(
            config, "other", BenchmarkInfo(suite="x", suite_version=1, profile="smoke", benchmarks=["d"])
        ),
        results,
    )
    (tmp_path / "junk").mkdir()
    rows = history(tmp_path, suite="s", profile="quick")
    assert [r.name for r in rows] == ["old"]
    assert (
        rows[0].solve_rate == pytest.approx(1 / 3)
        and rows[0].manifest_hash == manifest(config, "old").config_hash
    )
    assert len(history(tmp_path)) == 2 and history(tmp_path, model="nope") == []
    assert resolve_run("old", tmp_path) == tmp_path / "old"
    with pytest.raises(RunError, match="not a run directory"):
        resolve_run("missing", tmp_path)


def test_cli_compares_against_a_historical_run_and_refuses_a_mismatch(
    tmp_path: Path, config: EvalConfig, tasks: Path, results: list[TrialResult]
) -> None:
    save(tmp_path, manifest(config, "old", info()), results)
    save(tmp_path, manifest(config, "new", info()), results)
    odd = EvalConfig.model_validate(
        eval_dict(tasks, tmp_path, inference={"backend": "mock", "sampling": {"temperature": 0.9}})
    )
    save(tmp_path, manifest(odd, "odd", info()), results)
    cli = CliRunner()
    ok = cli.invoke(
        app, ["compare", "old", "new", "--runs", str(tmp_path), "--jsonl", str(tmp_path / "o.jsonl")]
    )
    assert ok.exit_code == 0, ok.output
    assert "Comparison mode" in ok.output and "Failure classes" in ok.output
    assert (tmp_path / "o.jsonl").read_text().splitlines()[0].startswith('{"type": "comparison"')
    bad = cli.invoke(app, ["compare", "old", "odd", "--runs", str(tmp_path)])
    assert bad.exit_code != 0 and "not comparable" in str(bad.exception) and "sampling" in str(bad.exception)
    forced = cli.invoke(app, ["compare", "old", "odd", "--runs", str(tmp_path), "--allow-mismatch"])
    assert forced.exit_code == 0 and "NOT comparable" in forced.output
    hist = cli.invoke(app, ["benchmark", "history", "--runs", str(tmp_path), "--suite", "s"])
    assert hist.exit_code == 0 and "old" in hist.output and "33.3% of 3" in hist.output
