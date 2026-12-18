"""Failure classes from the recorded outcome of each trial. Nothing is guessed from error text.

The outcome already says who failed: the verifier rejected the work (Model), the harness process failed
(Harness), the sandbox or provider failed (Infra), the verifier itself failed (Invalid), time ran out
(Timeout) or a budget did (Resource). No recorded field separates a failing tool from the rest, so `Tool`
is not assigned and is None (not available), never 0; an outcome this table does not know is `unclassified`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from agent_harness_lab.core.results import Outcome, TrialResult

CLASSES = ("Model", "Harness", "Tool", "Infra", "Invalid", "Timeout", "Resource", "unclassified")
UNAVAILABLE = frozenset({"Tool"})  # no recorded field can detect it
_BY_OUTCOME = {
    Outcome.FAILED: "Model",
    Outcome.AGENT_ERROR: "Harness",
    Outcome.INFRA_ERROR: "Infra",
    Outcome.VERIFIER_ERROR: "Invalid",
    Outcome.TIMEOUT: "Timeout",
    Outcome.BUDGET_EXHAUSTED: "Resource",
}


def classify_failure(result: TrialResult) -> str | None:
    """None for a solved trial."""
    if result.outcome is Outcome.SOLVED:
        return None
    return _BY_OUTCOME.get(result.outcome, "unclassified")


def failure_counts(results: Sequence[TrialResult]) -> dict[str, int | None]:
    counts = Counter(c for r in results if (c := classify_failure(r)) is not None)
    return {name: None if name in UNAVAILABLE else counts.get(name, 0) for name in CLASSES}
