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
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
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
from agent_harness_lab.monitoring.perf import token_counts, without_usage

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
    strict_solve_rate: float | None
    """Solved over graded trials plus verifier errors: every verifier error counted as a failure."""
    wilson_low: float | None
    wilson_high: float | None
    latency_median_s: float | None
    latency_p95_s: float | None
    input_tokens_median: float | None
    output_tokens_median: float | None
    tool_calls_median: float | None
    model_calls_median: float | None
    n_tasks_ungraded: int
    ungraded: dict[str, str]
    """Tasks with no graded trial (all attempts, or the first): task id to `errors` (every trial an infra or
    verifier error) or `first_attempt_ungraded`. A valid comparison has none."""
    n_unknown_cost: int
    cost_per_solved_usd: float | None
    gpu_s: float | None
    gpu_s_per_solved: float | None


class Pair(BaseModel):
    base: str
    candidate: str
    dataset: str
    harness: str
    repository: str | None
    n_tasks: int
    n_dropped: int
    """Tasks left out: ungraded on a side, on one side only, or with a different task hash."""
    n_ungraded_base: int
    n_ungraded_candidate: int
    """Tasks of that side with no graded trial (every trial an infra or verifier error, or, with the first
    attempts, no graded first attempt)."""
    dropped: dict[str, str]
    """Each left-out task with the reason."""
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
    prompt_tokens: int | None
    completion_tokens: int | None
    """Unknown when a request in the window has no count (`n_without_usage` says how many)."""
    n_without_usage: int = 0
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
    notes: list[str]


def _wall(manifest: Manifest) -> float | None:
    if manifest.finished_at is None:
        return None
    return (manifest.finished_at - manifest.created_at).total_seconds()


def gpu_seconds(runs: Sequence[Run], gpus: int, shared: bool) -> dict[int, float | None]:
    """GPU-seconds charged to each run, by index. Alone: wall time times GPUs, unknown for a run with no end.

    Shared: the runs that overlap in time are taken to share the same GPUs, so k concurrent runs are charged
    1/k each (the sum is the GPU time used). A run with no end time (still running, or killed without a
    manifest update) counts as running until the latest end time in the set; with no end at all, all are
    unknown.
    """
    spans = [
        (
            r.manifest.created_at.timestamp(),
            r.manifest.finished_at.timestamp() if r.manifest.finished_at else None,
        )
        for r in runs
    ]
    if not shared:
        return {i: None if end is None else (end - start) * gpus for i, (start, end) in enumerate(spans)}
    ends = [end for _, end in spans if end is not None]
    if not ends:
        return dict.fromkeys(range(len(runs)))
    latest = max(ends)
    # a run with no end that started after every other run ended has no known overlap: its time is unknown
    unknown = {i for i, (start, end) in enumerate(spans) if end is None and start >= latest}
    known = [
        (i, start, latest if end is None else end) for i, (start, end) in enumerate(spans) if i not in unknown
    ]
    edges = sorted({t for _, start, end in known for t in (start, end)})
    charged: dict[int, float | None] = {i: 0.0 for i, _, _ in known}
    charged.update(dict.fromkeys(unknown))
    for left, right in pairwise(edges):
        active = [i for i, start, end in known if start <= left and right <= end]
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
    ungraded: Mapping[str, str],
) -> Cell:
    graded = [t for t in results if t.outcome.graded]
    solved = sum(t.outcome is Outcome.SOLVED for t in graded)
    interval = wilson(solved, len(graded))
    verifier_errors = sum(t.outcome is Outcome.VERIFIER_ERROR for t in results)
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
        strict_solve_rate=solved / (len(graded) + verifier_errors) if graded or verifier_errors else None,
        wilson_low=interval[0] if interval else None,
        wilson_high=interval[1] if interval else None,
        latency_median_s=percentile(latencies, 0.5),
        latency_p95_s=percentile(latencies, 0.95),
        input_tokens_median=_median(t.input_tokens for t in graded),
        output_tokens_median=_median(t.output_tokens for t in graded),
        tool_calls_median=_median(t.tool_calls for t in graded),
        model_calls_median=_median(t.model_calls for t in graded),
        n_tasks_ungraded=len(ungraded),
        ungraded=dict(ungraded),
        n_unknown_cost=unknown_cost,
        cost_per_solved_usd=(
            sum(c for c in costs if c is not None) / solved if solved and not unknown_cost else None
        ),
        gpu_s=gpu_s,
        gpu_s_per_solved=gpu_s / solved if gpu_s is not None and solved else None,
    )


Ungraded = Literal["errors", "first_attempt_ungraded"]


def task_rates(
    results: Iterable[TrialResult], attempts: Attempts
) -> tuple[dict[str, float], dict[str, str], dict[str, Ungraded]]:
    """Per-task solve rate over graded trials (all attempts, or the first), each task's hash, and the tasks
    with no rate and why: `errors` (every trial is an infra or verifier error) or, with the first attempts,
    `first_attempt_ungraded` (graded on a later attempt only, or its first attempt is not graded)."""
    solved: dict[str, int] = defaultdict(int)
    graded: dict[str, int] = defaultdict(int)
    hashes: dict[str, str] = {}
    seen: set[str] = set()
    graded_any: set[str] = set()
    for r in results:
        seen.add(r.task_id)
        hashes[r.task_id] = r.task_hash
        if r.outcome.graded:
            graded_any.add(r.task_id)
        if not r.outcome.graded or (attempts == "first" and r.attempt != 1):
            continue
        graded[r.task_id] += 1
        solved[r.task_id] += r.outcome is Outcome.SOLVED
    ungraded: dict[str, Ungraded] = {
        t: "first_attempt_ungraded" if t in graded_any else "errors" for t in sorted(seen - graded.keys())
    }
    return {t: solved[t] / n for t, n in graded.items()}, hashes, ungraded


_REPOSITORY = re.compile(r"^(?P<owner>.+?)__(?P<name>.+?)-(?:[0-9a-f]{8}-|\d+$)")


def repository_of(task_id: str) -> str:
    """`owner/name` of a task id: `owner__name-1234` (SWE-Gym), `owner__name-0123abcd-bug__id` (SWE-smith)."""
    match = _REPOSITORY.match(task_id)
    return f"{match['owner']}/{match['name']}" if match else "(unknown)"


def pair_cell(
    base: str, candidate: str, dataset: str, harness: str,
    base_results: Sequence[TrialResult], candidate_results: Sequence[TrialResult], attempts: Attempts,
    repository: str | None = None,
) -> Pair:  # fmt: skip
    a, a_hash, a_ungraded = task_rates(base_results, attempts)
    b, b_hash, b_ungraded = task_rates(candidate_results, attempts)
    tasks = sorted(t for t in a.keys() & b.keys() if a_hash[t] == b_hash[t])
    where = dataset + (f" / {repository}" if repository else "")
    if not tasks:
        raise ComparisonError(f"{base} and {candidate} have no graded task in common on {where}")
    dropped: dict[str, str] = {}
    for t in sorted(a.keys() | b.keys() | a_ungraded.keys() | b_ungraded.keys()):
        if t in tasks:
            continue
        reasons = []
        if t in a_ungraded:
            reasons.append(f"{base} ungraded ({a_ungraded[t]})")
        if t in b_ungraded:
            reasons.append(f"{candidate} ungraded ({b_ungraded[t]})")
        if not reasons:
            if t in a and t in b:
                reasons.append("task hash differs")
            else:
                reasons.append(f"only on {base if t in a else candidate}")
        dropped[t] = "; ".join(reasons)
    differences = [b[t] - a[t] for t in tasks]
    mean, low, high = paired_bootstrap(differences)
    better = sum(d > 0 for d in differences)
    worse = sum(d < 0 for d in differences)
    return Pair(
        base=base,
        candidate=candidate,
        dataset=dataset,
        harness=harness,
        repository=repository,
        n_tasks=len(tasks),
        n_dropped=len(dropped),
        n_ungraded_base=len(a_ungraded),
        n_ungraded_candidate=len(b_ungraded),
        dropped=dropped,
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
        prompt = token_counts(inside, "prompt_tokens")
        completion = token_counts(inside, "completion_tokens")
        windows.append(
            Window(
                run=f"{run.label}:{run.manifest.name}",
                n_requests=len(inside),
                prompt_tokens=None if prompt is None else sum(prompt),
                completion_tokens=None if completion is None else sum(completion),
                n_without_usage=without_usage(inside),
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
    by_repository: bool = False,
) -> Analysis:
    if not runs:
        raise ComparisonError("no run to analyse")
    if any(r.manifest.simulated for r in runs):
        raise ComparisonError("a simulated run says nothing about a model")
    charged = gpu_seconds(runs, gpus, shared)
    notes = []
    if shared:
        latest = max((r.manifest.finished_at for r in runs if r.manifest.finished_at), default=None)
        for open_run in (x for x in runs if x.manifest.finished_at is None):
            name = f"{open_run.label}:{open_run.manifest.name}"
            if latest is None or open_run.manifest.created_at >= latest:
                notes.append(f"{name} has no end time and no run overlaps it: its GPU time is unknown")
            else:
                notes.append(f"{name} has no end time: counted as running until the latest end of the set")
    infos = []
    trials: dict[tuple[str, str, str], list[TrialResult]] = defaultdict(list)
    everything: dict[tuple[str, str, str], list[TrialResult]] = defaultdict(list)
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
        for result in run.results:
            if harness is not None and result.harness != harness:
                continue
            key = (run.label, result.dataset, result.harness)
            everything[key].append(result)
            if attempts == "all" or result.attempt == 1:
                trials[key].append(result)
                # a run's GPU-seconds go to its trials equally: a cell is charged for the trials it holds,
                # whatever filter is on: trials left out keep their share, so the cost per solved is honest
                share = charged[index]
                gpu[key] = (
                    None
                    if gpu[key] is None or share is None
                    else (gpu[key] or 0.0) + share / len(run.results)
                )
    for key, rows in everything.items():
        seen: set[tuple[str, int]] = set()
        for r in rows:
            if (r.task_id, r.attempt) in seen:
                raise ComparisonError(
                    f"{key[0]}: {key[1]} / {key[2]}: task {r.task_id} attempt {r.attempt} "
                    "is in more than one run"
                )
            seen.add((r.task_id, r.attempt))
    cells = [
        _cell(*key, rows, gpu[key], task_rates(everything[key], attempts)[2])
        for key, rows in sorted(trials.items())
    ]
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
            a_rows, b_rows = by_label[base][(dataset, name)], by_label[candidate][(dataset, name)]
            if not by_repository:
                paired.append(pair_cell(base, candidate, dataset, name, a_rows, b_rows, attempts))
                continue
            for repo in sorted({repository_of(r.task_id) for r in a_rows + b_rows}):
                a_repo = [r for r in a_rows if repository_of(r.task_id) == repo]
                b_repo = [r for r in b_rows if repository_of(r.task_id) == repo]
                try:
                    paired.append(pair_cell(base, candidate, dataset, name, a_repo, b_repo, attempts, repo))
                except ComparisonError as error:
                    notes.append(str(error))
    return Analysis(
        attempts=attempts,
        gpus=gpus,
        shared=shared,
        runs=infos,
        cells=cells,
        pairs=paired,
        windows=read_monitor(monitor, runs) if monitor else [],
        notes=notes,
    )
