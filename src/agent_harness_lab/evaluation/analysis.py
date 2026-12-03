"""Analysis of two or more runs: solve rate, tokens, tool calls, latency, GPU-seconds per solved task,
and paired differences with a bootstrap interval and a sign test.

A *condition* is a label; runs with the same label pool (a base condition run on stratum A and on
stratum B is one condition with two run directories). Numbers are always per condition **and
dataset**: strata are never pooled. A run that did not complete (`failed`, `running`) is analysed
too; its status is reported, because a stopped run has fewer trials and a wall time that ends where
it was stopped.

The paired method is the one used for the devbench runs: per-task solve rate (all graded trials of
the task, or the first attempts), difference candidate minus base over the tasks both have,
percentile bootstrap over tasks (10,000 resamples, seed 0, 2.5 and 97.5 percent) and the exact two-
sided sign test on tasks that differ.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from math import sqrt
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel

from agent_harness_lab.core.manifest import Manifest
from agent_harness_lab.core.results import Outcome, TrialResult
from agent_harness_lab.errors import ComparisonError
from agent_harness_lab.evaluation.compare import sign_test

RESAMPLES = 10_000
SEED = 0
Attempts = Literal["all", "first"]


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear interpolation between order statistics; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def wilson(solved: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson 95 percent interval of a proportion."""
    if n == 0:
        return None
    p = solved / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap(differences: Sequence[float]) -> tuple[float, float, float]:
    """Mean of the differences and its percentile interval over tasks (10,000 resamples, seed 0)."""
    n = len(differences)
    if n == 0:
        raise ComparisonError("no task in common")
    rng = random.Random(SEED)  # noqa: S311
    means = sorted(sum(rng.choice(differences) for _ in differences) / n for _ in range(RESAMPLES))
    low = means[round(RESAMPLES * 0.025) - 1]
    high = means[round(RESAMPLES * 0.975) - 1]
    return sum(differences) / n, low, high


@dataclass(frozen=True)
class Run:
    """One run directory, with the condition label it counts for."""

    label: str
    manifest: Manifest
    results: list[TrialResult]


class RunInfo(BaseModel):
    label: str
    name: str
    status: str
    n_trials: int
    start: datetime
    end: datetime | None
    wall_s: float | None
    gpu_s: float | None
    """GPU-seconds charged to this run: wall time times GPUs, shared over concurrent runs with --shared."""


class Cell(BaseModel):
    condition: str
    dataset: str
    harness: str
    n_tasks: int
    n_trials: int
    n_graded: int
    n_infra_errors: int
    n_verifier_errors: int
    n_timeouts: int
    n_solved: int
    solve_rate: float | None
    wilson_low: float | None
    wilson_high: float | None
    latency_median_s: float | None
    latency_p95_s: float | None
    input_tokens_median: float | None
    output_tokens_median: float | None
    tool_calls_median: float | None
    model_calls_median: float | None
    n_unknown_cost: int
    cost_per_solved_usd: float | None
    gpu_s: float | None
    gpu_s_per_solved: float | None


class Pair(BaseModel):
    base: str
    candidate: str
    dataset: str
    harness: str
    n_tasks: int
    n_dropped: int
    """Tasks graded on one side only, or whose task hash differs."""
    base_rate: float
    candidate_rate: float
    mean_difference: float
    ci_low: float
    ci_high: float
    candidate_better: int
    base_better: int
    ties: int
    sign_test_p: float


class Window(BaseModel):
    """Completion requests the monitoring proxy saw between the start and the end of a run."""

    run: str
    n_requests: int
    prompt_tokens: int
    completion_tokens: int
    request_median_s: float | None
    request_p95_s: float | None
    in_flight_median: float | None


class Analysis(BaseModel):
    attempts: Attempts
    gpus: int
    shared: bool
    runs: list[RunInfo]
    cells: list[Cell]
    pairs: list[Pair]
    windows: list[Window]


def _wall(manifest: Manifest) -> float | None:
    if manifest.finished_at is None:
        return None
    return (manifest.finished_at - manifest.created_at).total_seconds()


def gpu_seconds(runs: Sequence[Run], gpus: int, shared: bool) -> dict[int, float | None]:
    """GPU-seconds charged to each run, by index. Alone: wall time times GPUs. Shared: runs that overlap in
    time split the GPUs, so k concurrent runs are charged 1/k each (the sum is the GPU time used)."""
    spans = [
        (
            r.manifest.created_at.timestamp(),
            r.manifest.finished_at.timestamp() if r.manifest.finished_at else None,
        )
        for r in runs
    ]
    if not shared:
        return {i: None if end is None else (end - start) * gpus for i, (start, end) in enumerate(spans)}
    known = [(i, start, end) for i, (start, end) in enumerate(spans) if end is not None]
    edges = sorted({t for _, start, end in known for t in (start, end) if end is not None})
    charged: dict[int, float | None] = dict.fromkeys(range(len(runs)))
    for i, _, _ in known:
        charged[i] = 0.0
    for left, right in pairwise(edges):
        active = [i for i, start, end in known if end is not None and start <= left and right <= end]
        for i in active:
            charged[i] = (charged[i] or 0.0) + (right - left) * gpus / len(active)
    return charged


def _median(values: Iterable[float | int | None]) -> float | None:
    known = [float(v) for v in values if v is not None]
    return float(median(known)) if known else None


def _cell(
    condition: str,
    dataset: str,
    harness: str,
    results: Sequence[TrialResult],
    gpu_s: float | None,
) -> Cell:
    graded = [t for t in results if t.outcome.graded]
    solved = sum(t.outcome is Outcome.SOLVED for t in graded)
    interval = wilson(solved, len(graded))
    costs = [t.cost_usd for t in results]
    unknown_cost = sum(c is None for c in costs)
    latencies = [t.latency_s for t in graded if t.latency_s is not None]
    return Cell(
        condition=condition,
        dataset=dataset,
        harness=harness,
        n_tasks=len({t.task_id for t in results}),
        n_trials=len(results),
        n_graded=len(graded),
        n_infra_errors=sum(t.outcome is Outcome.INFRA_ERROR for t in results),
        n_verifier_errors=sum(t.outcome is Outcome.VERIFIER_ERROR for t in results),
        n_timeouts=sum(t.outcome is Outcome.TIMEOUT for t in results),
        n_solved=solved,
        solve_rate=solved / len(graded) if graded else None,
        wilson_low=interval[0] if interval else None,
        wilson_high=interval[1] if interval else None,
        latency_median_s=percentile(latencies, 0.5),
        latency_p95_s=percentile(latencies, 0.95),
        input_tokens_median=_median(t.input_tokens for t in graded),
        output_tokens_median=_median(t.output_tokens for t in graded),
        tool_calls_median=_median(t.tool_calls for t in graded),
        model_calls_median=_median(t.model_calls for t in graded),
        n_unknown_cost=unknown_cost,
        cost_per_solved_usd=(
            sum(c for c in costs if c is not None) / solved if solved and not unknown_cost else None
        ),
        gpu_s=gpu_s,
        gpu_s_per_solved=gpu_s / solved if gpu_s is not None and solved else None,
    )


def task_rates(results: Iterable[TrialResult], attempts: Attempts) -> tuple[dict[str, float], dict[str, str]]:
    """Per-task solve rate over graded trials (all attempts, or the first), and each task's hash."""
    solved: dict[str, int] = defaultdict(int)
    graded: dict[str, int] = defaultdict(int)
    hashes: dict[str, str] = {}
    for r in results:
        if not r.outcome.graded or (attempts == "first" and r.attempt != 1):
            continue
        graded[r.task_id] += 1
        solved[r.task_id] += r.outcome is Outcome.SOLVED
        hashes[r.task_id] = r.task_hash
    return {t: solved[t] / n for t, n in graded.items()}, hashes


def pair_cell(
    base: str, candidate: str, dataset: str, harness: str,
    base_results: Sequence[TrialResult], candidate_results: Sequence[TrialResult], attempts: Attempts,
) -> Pair:  # fmt: skip
    a, a_hash = task_rates(base_results, attempts)
    b, b_hash = task_rates(candidate_results, attempts)
    tasks = sorted(t for t in a.keys() & b.keys() if a_hash[t] == b_hash[t])
    if not tasks:
        raise ComparisonError(f"{base} and {candidate} have no graded task in common on {dataset}")
    differences = [b[t] - a[t] for t in tasks]
    mean, low, high = paired_bootstrap(differences)
    better = sum(d > 0 for d in differences)
    worse = sum(d < 0 for d in differences)
    return Pair(
        base=base,
        candidate=candidate,
        dataset=dataset,
        harness=harness,
        n_tasks=len(tasks),
        n_dropped=len(a.keys() | b.keys()) - len(tasks),
        base_rate=sum(a[t] for t in tasks) / len(tasks),
        candidate_rate=sum(b[t] for t in tasks) / len(tasks),
        mean_difference=mean,
        ci_low=low,
        ci_high=high,
        candidate_better=better,
        base_better=worse,
        ties=len(tasks) - better - worse,
        sign_test_p=sign_test(better, worse),
    )


def read_monitor(path: Path, runs: Sequence[Run]) -> list[Window]:
    """Per run, the chat-completion requests that started inside the run's window. Runs that share a server
    and overlap in time see each other's requests: the counts are for the server, not for one condition."""
    requests = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("path") == "/v1/chat/completions" and row.get("end") is not None:
                requests.append(row)
    windows = []
    for run in runs:
        start = run.manifest.created_at.timestamp()
        end = run.manifest.finished_at.timestamp() if run.manifest.finished_at else None
        if end is None:
            continue
        inside = [r for r in requests if start <= r["start"] <= end]
        windows.append(
            Window(
                run=f"{run.label}:{run.manifest.name}",
                n_requests=len(inside),
                prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in inside),
                completion_tokens=sum(r.get("completion_tokens") or 0 for r in inside),
                request_median_s=_median(r["end"] - r["start"] for r in inside),
                request_p95_s=percentile([r["end"] - r["start"] for r in inside], 0.95),
                in_flight_median=_median(r.get("in_flight_at_start") for r in inside),
            )
        )
    return windows


def analyze(
    runs: Sequence[Run],
    pairs: Sequence[tuple[str, str]] = (),
    *,
    gpus: int = 1,
    shared: bool = False,
    attempts: Attempts = "all",
    harness: str | None = None,
    monitor: Path | None = None,
) -> Analysis:
    if not runs:
        raise ComparisonError("no run to analyse")
    if any(r.manifest.simulated for r in runs):
        raise ComparisonError("a simulated run says nothing about a model")
    charged = gpu_seconds(runs, gpus, shared)
    infos = []
    trials: dict[tuple[str, str, str], list[TrialResult]] = defaultdict(list)
    gpu: dict[tuple[str, str, str], float | None] = defaultdict(float)
    for index, run in enumerate(runs):
        m = run.manifest
        infos.append(
            RunInfo(
                label=run.label,
                name=m.name,
                status=m.status,
                n_trials=len(run.results),
                start=m.created_at,
                end=m.finished_at,
                wall_s=_wall(m),
                gpu_s=charged[index],
            )
        )
        selected = [
            r
            for r in run.results
            if (harness is None or r.harness == harness) and (attempts == "all" or r.attempt == 1)
        ]
        for result in selected:
            key = (run.label, result.dataset, result.harness)
            trials[key].append(result)
            # a run's GPU-seconds are shared out over its trials, so a cell is charged for the trials it holds
            share = charged[index]
            gpu[key] = (
                None if gpu[key] is None or share is None else (gpu[key] or 0.0) + share / len(selected)
            )
    cells = [_cell(*key, rows, gpu[key]) for key, rows in sorted(trials.items())]
    by_label: dict[str, dict[tuple[str, str], list[TrialResult]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for result in run.results:
            if harness is None or result.harness == harness:
                by_label[run.label][(result.dataset, result.harness)].append(result)
    paired = []
    for base, candidate in pairs:
        for label in (base, candidate):
            if label not in by_label:
                raise ComparisonError(f"no run is labelled '{label}'")
        for dataset, name in sorted(by_label[base].keys() & by_label[candidate].keys()):
            paired.append(
                pair_cell(
                    base,
                    candidate,
                    dataset,
                    name,
                    by_label[base][(dataset, name)],
                    by_label[candidate][(dataset, name)],
                    attempts,
                )
            )
    return Analysis(
        attempts=attempts,
        gpus=gpus,
        shared=shared,
        runs=infos,
        cells=cells,
        pairs=paired,
        windows=read_monitor(monitor, runs) if monitor else [],
    )
