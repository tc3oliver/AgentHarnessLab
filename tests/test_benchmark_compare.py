import json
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
    assert counts["Model"] == 2 and counts["Tool"] is None and counts["unclassified"] == 0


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
    assert rows[0].n_verifier_errors == 0 and rows[0].strict_solve_rate == pytest.approx(1 / 3)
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


def test_a_difference_names_only_what_changed(tasks: Path, tmp_path: Path, config: EvalConfig) -> None:
    other = EvalConfig.model_validate(
        eval_dict(
            tasks,
            tmp_path,
            harnesses=[{"name": "pi", "version": "2.0.0"}, {"name": "opencode", "version": "1.0.0"}],
            inference={"backend": "mock", "sampling": {"temperature": 0.5}},
        )
    )
    found = {d.key: d for d in verdict(manifest(config, "a"), manifest(other, "b")).differences}
    assert "temperature" in found["sampling"].candidate and "top_p" not in found["sampling"].candidate
    assert "2.0.0" in found["harnesses"].candidate and "opencode" not in found["harnesses"].candidate


def test_resolve_run_prefers_the_runs_dir_and_refuses_an_ambiguous_name(
    tmp_path: Path, config: EvalConfig, results: list[TrialResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    runs, cwd = tmp_path / "runs", tmp_path / "cwd"
    cwd.mkdir()
    save(runs, manifest(config, "x"), results)
    monkeypatch.chdir(cwd)
    assert resolve_run("x", runs) == runs / "x"
    save(cwd, manifest(config, "x"), results)
    with pytest.raises(RunError, match="ambiguous"):
        resolve_run("x", runs)
    assert resolve_run(str(runs / "x"), runs) == runs / "x"


def test_history_names_the_directory_and_warns_about_unreadable_runs(
    tmp_path: Path, config: EvalConfig, results: list[TrialResult]
) -> None:
    save(tmp_path, manifest(config, "ok"), results)
    (tmp_path / "ok").rename(tmp_path / "renamed")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "manifest.json").write_text("{")
    save(tmp_path, manifest(config, "norows"), results)
    (tmp_path / "norows" / RESULTS_FILE).unlink()
    warnings: list[str] = []
    rows = history(tmp_path, warn=warnings.append)
    assert sorted(r.name for r in rows) == ["norows", "renamed"]
    assert any("skipped bad" in w for w in warnings) and any("norows" in w for w in warnings)


def test_unknown_outcome_is_unclassified() -> None:
    odd = real("t", "failed").model_copy(update={"outcome": "something_new"})
    assert classify_failure(odd) == "unclassified" and failure_counts([odd])["unclassified"] == 1


def test_jsonl_lines_parse_and_allow_mismatch_is_visible_in_the_report(
    tmp_path: Path, config: EvalConfig, tasks: Path, results: list[TrialResult]
) -> None:
    save(tmp_path, manifest(config, "old", info()), results)
    odd = EvalConfig.model_validate(
        eval_dict(tasks, tmp_path, inference={"backend": "mock", "sampling": {"temperature": 0.9}})
    )
    save(tmp_path, manifest(odd, "odd", info()), results)
    out, lines = tmp_path / "r.md", tmp_path / "r.jsonl"
    cli = CliRunner().invoke(
        app,
        [
            "compare",
            "old",
            "odd",
            "--runs",
            str(tmp_path),
            "--allow-mismatch",
            "-o",
            str(out),
            "--jsonl",
            str(lines),
        ],
    )
    assert cli.exit_code == 0, cli.output
    assert out.read_text().startswith("> **NOT directly comparable.**") and "temperature" in out.read_text()
    records = [json.loads(line) for line in lines.read_text().splitlines()]
    assert records[0]["type"] == "comparison" and records[0]["comparable"] is False
    assert {r["type"] for r in records} <= {"comparison", "cell", "pair"} and len(records) > 1
    assert all(f["Tool"] is None and f["Model"] is not None for f in records[0]["failures"].values())
    assert "N/A" in out.read_text()


def test_a_manifest_without_mode_loads_as_unlabelled(config: EvalConfig) -> None:
    data = json.loads(manifest(config, "a", info()).model_dump_json())
    del data["benchmark"]["mode"]
    old = Manifest.model_validate(data)
    assert old.benchmark is not None and old.benchmark.mode is None
    assert verdict(old, manifest(config, "b", info())).comparable


@pytest.mark.parametrize(
    "harness", [{"name": "pi", "version": "1.5.2"}, {"name": "opencode", "version": "1.6.0"}]
)
def test_a_different_harness_name_or_version_is_not_comparable(
    tasks: Path, tmp_path: Path, config: EvalConfig, harness: dict[str, str]
) -> None:
    base = EvalConfig.model_validate(
        eval_dict(tasks, tmp_path, harnesses=[{"name": "pi", "version": "1.6.0"}])
    )
    other = EvalConfig.model_validate(eval_dict(tasks, tmp_path, harnesses=[harness]))
    v = verdict(manifest(base, "a", info()), manifest(other, "b", info()))
    assert not v.comparable and {d.category for d in v.blocking} == {"harness"}


def test_open_and_inference_only_runs_are_not_comparable_and_the_report_says_which(
    tasks: Path, tmp_path: Path
) -> None:
    from agent_harness_lab.reporting.writers import render_run

    def cfg(mode: str) -> EvalConfig:
        return EvalConfig.model_validate(
            eval_dict(
                tasks,
                tmp_path,
                inference={"backend": "openai_compatible", "base_url": "http://h:1/v1"},
                model={"id": "m", "revision_unpinned": True},
                runner={"type": "harbor", "version": "0.27.0", "sandbox_network": mode},
            )
        )

    a, b = manifest(cfg("open"), "a", info()), manifest(cfg("inference_only"), "b", info())
    v = verdict(a, b)
    assert not v.comparable and any("sandbox_network" in d.base + d.candidate for d in v.blocking)
    assert "Sandbox network: **open**" in render_run(a, [])
    assert "Sandbox network: inference_only" in render_run(b, [])


def test_history_strict_rate_counts_a_verifier_error_as_a_failure(tmp_path: Path, config: EvalConfig) -> None:
    rows = [real("t0"), real("t1", "failed"), real("t2", "verifier_error", error="no marker")]
    save(tmp_path, manifest(config, "v", info()), rows)
    row = history(tmp_path)[0]
    assert (row.solve_rate, row.n_verifier_errors, row.strict_solve_rate) == (0.5, 1, pytest.approx(1 / 3))
