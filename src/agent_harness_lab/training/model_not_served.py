"""Records, per rollout, that the engine answered 404 "the model X does not exist" to the capture proxy.

OpenEnv's capture proxy logs a failed model call as `upstream error [<session id>]: upstream returned 404:
The model `X` does not exist. ...` (logger `intercept`) and counts it in its own session state, but nothing
of it reaches the rollout's result: the agent gives up and the capture check reports `turn_mismatch`.
`scripts/rl/serve_openenv.py` attaches `NotServedLog` to that logger and `annotate`s each finished rollout,
so that its findings say which model the engine did not serve (`grpo.not_served_finding`). The ledger
(`grpo.LedgeredSession`) needs that record before it calls a rollout stale. Standard library only.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

from agent_harness_lab.training.grpo import not_served_finding

LOGGER = "intercept"
PATTERN = re.compile(
    r"upstream error \[(?P<session>[^\]]+)\]: upstream returned 404: "
    r"The model `(?P<model>[^`]+)` does not exist"
)
MAX_SESSIONS = 10_000
"""Sessions that never finish are not collected otherwise; the oldest are dropped past this many."""


class NotServedLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self._seen: dict[str, list[str]] = {}
        self._guard = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        match = PATTERN.search(record.getMessage())
        if match is None:
            return
        with self._guard:
            models = self._seen.setdefault(match["session"], [])
            if match["model"] not in models:
                models.append(match["model"])
            while len(self._seen) > MAX_SESSIONS:
                self._seen.pop(next(iter(self._seen)))

    def annotate(self, result: Any) -> list[str]:
        """One finding per model this rollout's session got a 404 for; returns the models."""
        with self._guard:
            models = self._seen.pop(str(getattr(result, "session_id", "")), [])
        for model in models:
            result.findings.append(not_served_finding(model))
        return models


def install(logger: logging.Logger | None = None) -> NotServedLog:
    handler = NotServedLog()
    (logger or logging.getLogger(LOGGER)).addHandler(handler)
    return handler
