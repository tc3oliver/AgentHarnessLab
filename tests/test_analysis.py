"""Comparison analysis: the paired bootstrap of the devbench runs, per-condition summaries, GPU-seconds."""

import json
import math
import os
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from conftest import trial
from typer.testing import CliRunner

from agent_harness_lab.cli import app
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.manifest import Manifest, new_manifest
from agent_harness_lab.core.results import TrialResult
from agent_harness_lab.errors import ComparisonError
from agent_harness_lab.evaluation import analysis as an
from agent_harness_lab.reporting.writers import ResultWriter, render_analysis

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def reference(d: list[float]) -> tuple[float, float, float]:
    """The method of the devbench `paired.py`, written out: 10,000 resamples, seed 0, indices 249 and 9749."""
    rng = random.Random(0)  # noqa: S311
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    return sum(d) / len(d), boots[249], boots[9749]


def real(task: str, outcome: str = "solved", **over: object) -> TrialResult:
    return trial(task, outcome, simulated=False, dataset=over.pop("dataset", "d"), **over)  # type: ignore[arg-type]


def make_run(
    config: EvalConfig,
    label: str,
    results: list[TrialResult],
    start: float = 0,
    end: float | None = 100,
    status: str = "completed",
) -> an.Run:
    manifest = new_manifest(config, [], len(results), simulated=False, runtime={}).model_copy(
        update={
            "name": label,
            "status": status,
            "created_at": T0 + timedelta(seconds=start),
            "finished_at": None if end is None else T0 + timedelta(seconds=end),
            "n_recorded": len(results),
        }
    )
    return an.Run(label, manifest, results)


def test_the_bootstrap_is_the_devbench_method() -> None:
    for d in ([0.3, 0.0, 0.5, 0.9, 0.4, 0.0, 0.2, 0.6, 0.0, 0.1], [1.0, -0.5, 0.25], [0.1] * 4):
        assert an.paired_bootstrap(d) == reference(d)
    with pytest.raises(ComparisonError):
        an.paired_bootstrap([])


def test_percentile_and_wilson() -> None:
    assert an.percentile([], 0.5) is None and an.percentile([4.0], 0.95) == 4.0
    assert an.percentile([1, 2, 3, 4], 0.5) == 2.5 and an.percentile([1, 2, 3, 4], 0.95) == pytest.approx(
        3.85
    )
    low, high = an.wilson(7, 24) or (0, 0)
    assert (round(low, 3), round(high, 3)) == (0.149, 0.492)  # 7 of 24
    assert an.wilson(0, 0) is None
    assert an.wilson(0, 10) == (0.0, pytest.approx(0.2775, abs=1e-3))


def test_gpu_seconds_alone_and_shared(config: EvalConfig) -> None:
    a = make_run(config, "a", [], 0, 100)
    b = make_run(config, "b", [], 50, 200)
    open_run = make_run(config, "c", [], 0, None, status="failed")
    assert an.gpu_seconds([a, b], 2, False) == {0: 200.0, 1: 300.0}
    # shared: 0-50 a alone (50), 50-100 a and b (25 each), 100-200 b alone (100); two GPUs double it
    shared = an.gpu_seconds([a, b], 1, True)
    assert shared == {0: pytest.approx(75.0), 1: pytest.approx(125.0)}
    assert sum(an.gpu_seconds([a, b], 1, True).values()) == pytest.approx(200.0)  # type: ignore[arg-type]
    assert (
        an.gpu_seconds([a, open_run], 1, True)[1] is None and an.gpu_seconds([open_run], 1, False)[0] is None
    )


def test_cells_count_errors_apart_and_report_unknown_as_unknown(config: EvalConfig) -> None:
    results = [
        real("a", "solved", latency_s=10, input_tokens=100, output_tokens=10, tool_calls=4, model_calls=5),
        real("b", "failed", latency_s=30, input_tokens=300, output_tokens=30, tool_calls=8, model_calls=9),
        real(
            "c", "timeout", latency_s=1800, input_tokens=500, output_tokens=50, tool_calls=12, model_calls=13
        ),
        real("d", "infra_error"),
        real("e", "verifier_error", error="x"),
    ]
    out = an.analyze([make_run(config, "base", results, 0, 100)], gpus=2)
    (cell,) = out.cells
    assert (cell.n_trials, cell.n_graded, cell.n_infra_errors, cell.n_verifier_errors) == (5, 3, 1, 1)
    assert (cell.n_solved, cell.n_timeouts) == (1, 1) and cell.solve_rate == pytest.approx(1 / 3)
    assert (cell.latency_median_s, cell.input_tokens_median, cell.tool_calls_median) == (30, 300, 8)
    assert cell.latency_p95_s == pytest.approx(1623.0) and cell.model_calls_median == 9
    assert cell.cost_per_solved_usd is None and cell.n_unknown_cost == 5
    assert cell.gpu_s == 200.0 and cell.gpu_s_per_solved == 200.0  # 100 s on 2 GPUs, one solved
    costly = [real("a", "solved", cost_usd=0.5), real("b", "failed", cost_usd=1.5)]
    assert an.analyze([make_run(config, "base", costly)]).cells[0].cost_per_solved_usd == 2.0


def test_strata_are_never_pooled_and_runs_of_one_label_share_the_condition(config: EvalConfig) -> None:
    a = make_run(config, "base", [real("t1", dataset="A"), real("t2", "failed", dataset="A")], 0, 100)
    b = make_run(config, "base", [real("u1", "failed", dataset="B")], 0, 100)
    out = an.analyze([a, b], gpus=1, shared=True)
    assert [(c.condition, c.dataset, c.n_graded, c.n_solved) for c in out.cells] == [
        ("base", "A", 2, 1),
        ("base", "B", 1, 0),
    ]
    # two concurrent runs share one GPU: 50 s each, split over their trials
    assert [c.gpu_s for c in out.cells] == [pytest.approx(50.0), pytest.approx(50.0)]
    assert out.cells[0].gpu_s_per_solved == pytest.approx(50.0) and out.cells[1].gpu_s_per_solved is None


def test_pairs_use_tasks_both_graded_with_the_same_hash(config: EvalConfig) -> None:
    base = [real(f"t{i}", "failed" if i < 6 else "solved") for i in range(10)]
    candidate = [real(f"t{i}", "solved") for i in range(10)]
    candidate[9] = real("t9", "solved", task_hash="other")  # changed task: not the same task
    candidate.append(real("t10", "solved"))  # only on one side
    candidate[0] = real("t0", "infra_error")  # not graded: dropped
    out = an.analyze(
        [make_run(config, "base", base), make_run(config, "cand", candidate)], pairs=[("base", "cand")]
    )
    (pair,) = out.pairs
    assert pair.n_tasks == 8 and pair.n_dropped == 3
    assert pair.mean_difference == pytest.approx(5 / 8) and (pair.candidate_better, pair.base_better) == (
        5,
        0,
    )
    assert pair.sign_test_p == pytest.approx(2 * (1 / 32))
    differences = [1.0 if i < 6 else 0.0 for i in range(1, 9)]
    assert (pair.mean_difference, pair.ci_low, pair.ci_high) == pytest.approx(reference(differences))
    with pytest.raises(ComparisonError, match="no run is labelled"):
        an.analyze([make_run(config, "base", base)], pairs=[("base", "x")])


def test_all_attempts_or_the_first(config: EvalConfig) -> None:
    base = [
        real("a", "failed"),
        real("a", "solved", attempt=2),
        real("b", "failed"),
        real("b", "failed", attempt=2),
    ]
    candidate = [
        real("a", "solved"),
        real("a", "solved", attempt=2),
        real("b", "solved"),
        real("b", "failed", attempt=2),
    ]
    runs = [make_run(config, "base", base), make_run(config, "cand", candidate)]
    every = an.analyze(runs, pairs=[("base", "cand")]).pairs[0]
    first = an.analyze(runs, pairs=[("base", "cand")], attempts="first")
    assert (every.base_rate, every.candidate_rate) == (0.25, 0.75)
    assert (first.pairs[0].base_rate, first.pairs[0].candidate_rate) == (0.0, 1.0)
    assert [c.n_trials for c in first.cells] == [2, 2]  # the cells follow the same attempt filter


def test_a_simulated_run_is_refused(config: EvalConfig) -> None:
    run = make_run(config, "x", [real("a")])
    simulated = an.Run("x", run.manifest.model_copy(update={"simulated": True}), run.results)
    with pytest.raises(ComparisonError, match="simulated"):
        an.analyze([simulated])
    with pytest.raises(ComparisonError, match="no run"):
        an.analyze([])


def test_monitor_windows_count_requests_started_inside_the_run(config: EvalConfig, tmp_path: Path) -> None:
    start = T0.timestamp()
    rows = [
        {"path": "/v1/chat/completions", "start": start + 10, "end": start + 14, "prompt_tokens": 100,
         "completion_tokens": 10, "in_flight_at_start": 3},
        {"path": "/v1/chat/completions", "start": start + 20, "end": start + 30, "prompt_tokens": 50,
         "completion_tokens": 5, "in_flight_at_start": 5},
        {"path": "/v1/chat/completions", "start": start + 500, "end": start + 501, "prompt_tokens": 9},
        {"path": "/v1/models", "start": start + 11, "end": start + 12},
        {"path": "/v1/chat/completions", "start": start + 40, "end": None},
    ]  # fmt: skip
    path = tmp_path / "requests.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    (window,) = an.analyze([make_run(config, "base", [real("a")], 0, 100)], monitor=path).windows
    assert (window.n_requests, window.prompt_tokens, window.completion_tokens) == (2, 150, 15)
    assert window.request_median_s == 7.0 and window.in_flight_median == 4.0


def test_the_command_reads_run_directories_and_writes_text_and_json(
    config: EvalConfig, tmp_path: Path
) -> None:
    base = make_run(config, "base", [real(f"t{i}", "failed" if i < 3 else "solved") for i in range(4)])
    cand = make_run(config, "cand", [real(f"t{i}") for i in range(4)])
    for run in (base, cand):
        directory = tmp_path / run.label
        directory.mkdir()
        (directory / "manifest.json").write_text(run.manifest.model_dump_json())
        with ResultWriter(directory / "results.jsonl") as writer:
            for result in run.results:
                writer.write(result)
    out_json = tmp_path / "a.json"
    result = CliRunner().invoke(
        app,
        ["analyze", f"base={tmp_path / 'base'}", f"cand={tmp_path / 'cand'}", "--pair", "base:cand",
         "--json", str(out_json), "--output", str(tmp_path / "a.txt")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "+0.750" in result.output and "Wilson 95%" in result.output
    data = json.loads(out_json.read_text())
    assert data["pairs"][0]["n_tasks"] == 4 and (tmp_path / "a.txt").read_text().startswith("# Analysis")
    assert render_analysis(an.Analysis.model_validate(data)).startswith("# Analysis (all attempts; 1 GPU)")
    bad = CliRunner().invoke(app, ["analyze", str(tmp_path / "base"), "--attempts", "some"])
    assert bad.exit_code != 0
    assert math.isclose(data["cells"][1]["solve_rate"], 1.0) or math.isclose(
        data["cells"][0]["solve_rate"], 1.0
    )


HARD_R6 = Path(os.environ.get("AGENTLAB_EXPERIMENTS_DIR", "/nonexistent")) / "devbench/runs"


@pytest.mark.skipif(
    not (HARD_R6 / "hard-r6-adapter/results.jsonl").exists(), reason="the hard-r6 runs are not here"
)
def test_hard_r6_h1_is_reproduced() -> None:
    from agent_harness_lab.reporting.writers import read_results

    runs = [
        an.Run(label, Manifest.read(HARD_R6 / name), read_results(HARD_R6 / name))
        for label, name in (("base", "hard-r6"), ("adapter", "hard-r6-adapter"))
    ]
    (pair,) = an.analyze(runs, pairs=[("base", "adapter")]).pairs
    assert (round(pair.mean_difference, 3), round(pair.ci_low, 3), round(pair.ci_high, 3)) == (
        0.27,
        0.11,
        0.45,
    )
    assert round(pair.sign_test_p, 3) == 0.031 and (pair.candidate_better, pair.base_better, pair.ties) == (
        6,
        0,
        4,
    )
