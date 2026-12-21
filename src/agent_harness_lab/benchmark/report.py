"""What `agentlab compare` adds to the paired table: comparability, confidence intervals, failure classes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from agent_harness_lab.benchmark.guard import Verdict, explain
from agent_harness_lab.core.results import TrialResult
from agent_harness_lab.errors import ComparisonError
from agent_harness_lab.evaluation.analysis import Pair, pair_cell, wilson
from agent_harness_lab.evaluation.compare import Comparison
from agent_harness_lab.reporting.failures import CLASSES, failure_counts
from agent_harness_lab.reporting.writers import _table


def pairs_with_intervals(
    comparison: Comparison, base: Sequence[TrialResult], candidate: Sequence[TrialResult]
) -> list[Pair]:
    """Per dataset and harness over first attempts: paired difference with a bootstrap interval over tasks."""
    out = []
    for cell in comparison.cells:

        def of(rs: Sequence[TrialResult], c: object = cell) -> list[TrialResult]:
            return [r for r in rs if (r.dataset, r.harness) == (c.dataset, c.harness)]  # type: ignore[attr-defined]

        try:
            out.append(
                pair_cell(
                    comparison.base,
                    comparison.candidate,
                    cell.dataset,
                    cell.harness,
                    of(base),
                    of(candidate),
                    "first",
                )
            )
        except ComparisonError:
            continue  # no task in common: the table already shows n/a
    return out


def _ci(value: tuple[float, float] | None) -> str:
    return "n/a" if value is None else f"{value[0]:.1%}-{value[1]:.1%}"


def render_extras(
    verdict: Verdict,
    comparison: Comparison,
    base: Sequence[TrialResult],
    candidate: Sequence[TrialResult],
) -> str:
    lines = [f"## Comparison mode: {verdict.mode}", ""]
    if verdict.differences:
        lines += ["Differences between the runs:", explain(verdict), ""]
    else:
        lines += ["The runs match on benchmark, suite, profile, tasks, harness and configuration.", ""]
    pairs = pairs_with_intervals(comparison, base, candidate)
    rows = []
    for p in pairs:
        n = p.n_tasks
        rows.append(
            [
                p.dataset, p.harness, n,
                f"{p.base_rate:.1%} ({_ci(wilson(round(p.base_rate * n), n))})",
                f"{p.candidate_rate:.1%} ({_ci(wilson(round(p.candidate_rate * n), n))})",
                f"{p.mean_difference:+.1%} ({p.ci_low:+.1%} to {p.ci_high:+.1%})",
            ]
        )  # fmt: skip
    lines += [
        "## Intervals (first attempts, paired tasks)",
        "",
        *_table(
            [
                "Dataset",
                "Harness",
                "Tasks",
                "Base (Wilson 95%)",
                "Candidate (Wilson 95%)",
                "Difference (bootstrap 95%)",
            ],
            rows,
        ),
        "",
        "Rates are per-task means over the paired tasks, so the Wilson interval is approximate when "
        "tasks have several attempts. `n/a`: no graded task in common.",
        "",
        "## Failure classes (all trials)",
        "",
        *_table(
            ["Run", *CLASSES],
            [
                [name, *("N/A" if v is None else v for v in failure_counts(rs).values())]
                for name, rs in ((comparison.base, base), (comparison.candidate, candidate))
            ],
        ),
        "",
        "Classes come from the recorded outcome. `Tool` is N/A (no field separates a tool "
        "failure); `unclassified` is an outcome this table does not know.",
        "",
    ]
    return "\n".join(lines)


def write_jsonl(
    path: Path,
    verdict: Verdict,
    comparison: Comparison,
    base: Sequence[TrialResult],
    candidate: Sequence[TrialResult],
) -> None:
    records = [
        {"type": "comparison", "base": comparison.base, "candidate": comparison.candidate,
         "mode": verdict.mode, "comparable": verdict.comparable,
         "differences": [d.model_dump() for d in verdict.differences],
         "failures": {
             comparison.base: failure_counts(base),
             comparison.candidate: failure_counts(candidate),
         }},
        *({"type": "cell", **c.model_dump()} for c in comparison.cells),
        *({"type": "pair", **p.model_dump()} for p in pairs_with_intervals(comparison, base, candidate)),
    ]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
