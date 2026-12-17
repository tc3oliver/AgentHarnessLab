"""The record of the engine's 404 for a model it does not serve, per rollout."""

import logging
from types import SimpleNamespace

from agent_harness_lab.training import grpo
from agent_harness_lab.training import model_not_served as mns

LINE = (
    "upstream error [{sid}]: upstream returned 404: "
    "The model `{model}` does not exist. Valid aliases: Qwen/Qwen4-35B-A3B."
)


def emit(logger: logging.Logger, sid: str, model: str) -> None:
    logger.warning(LINE.format(sid=sid, model=model))


def make() -> tuple[logging.Logger, mns.NotServedLog]:
    logger = logging.getLogger("test-intercept")
    logger.handlers.clear()
    logger.propagate = False
    return logger, mns.install(logger)


def test_a_rollout_gets_one_finding_per_model_its_session_was_refused() -> None:
    logger, handler = make()
    for _ in range(4):  # Pi's retries
        emit(logger, "sA", "trl-policy-v4")
    emit(logger, "sA", "trl-policy-v3")
    emit(logger, "sB", "trl-policy-v4")
    result = SimpleNamespace(session_id="sA", findings=["[WARN] other"])
    assert handler.annotate(result) == ["trl-policy-v4", "trl-policy-v3"]
    assert result.findings == [
        "[WARN] other",
        grpo.not_served_finding("trl-policy-v4"),
        grpo.not_served_finding("trl-policy-v3"),
    ]
    assert grpo.not_served_models(result.findings) == ["trl-policy-v4", "trl-policy-v3"]
    assert grpo.not_served_models(["[WARN] other", "[WARN] model_not_served: garbled"]) == []
    assert handler.annotate(result) == []  # taken once
    other = SimpleNamespace(session_id="sB", findings=[])
    assert handler.annotate(other) == ["trl-policy-v4"]


def test_other_upstream_errors_and_other_sessions_leave_no_finding() -> None:
    logger, handler = make()
    logger.warning("upstream error [sA]: upstream returned 400: maximum context length")
    logger.warning("upstream error [sA]: upstream returned 502: bad gateway")
    logger.info(LINE.format(sid="sA", model="m"))  # below WARNING
    result = SimpleNamespace(session_id="sA", findings=[])
    assert handler.annotate(result) == [] and result.findings == []
    assert handler.annotate(SimpleNamespace(session_id="unknown", findings=[])) == []


def test_unfinished_sessions_do_not_grow_the_record_without_bound(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(mns, "MAX_SESSIONS", 3)
    logger, handler = make()
    for n in range(5):
        emit(logger, f"s{n}", "trl-policy-v4")
    assert handler.annotate(SimpleNamespace(session_id="s0", findings=[])) == []  # dropped
    assert handler.annotate(SimpleNamespace(session_id="s4", findings=[])) == ["trl-policy-v4"]
