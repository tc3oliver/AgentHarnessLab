"""OpenCode v2 in the OpenEnv path: seam, training tool policy, multi-root capture check."""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from agent_harness_lab.training import opencode_v2 as oc


@dataclass(frozen=True)
class FakeSeam:
    """The fields of OpenEnv's `Seam` that `make_seam` sets."""

    name: str
    dialect: str
    model_fmt: str = "{model}"
    env: dict[str, str] = field(default_factory=dict)
    agent_env: dict[str, str] = field(default_factory=dict)
    kwargs: Any = None
    import_path: str | None = None
    training_kwargs: dict[str, Any] = field(default_factory=dict)
    status: str = "untested"
    notes: str = ""


def conversation(role: str, n_turns: int, root: str = "r") -> SimpleNamespace:
    return SimpleNamespace(root_id=root, role=role, n_turns=n_turns)


def result(*conversations: SimpleNamespace, rollout_type: str = "train", ok: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        rollout_type=rollout_type, ok=ok, error=None, findings=[], conversations=list(conversations)
    )


def test_the_training_policy_denies_delegation_questions_and_web() -> None:
    assert oc.deny_policies() == [
        {"action": "tool.use", "resource": f"{tool}:*", "effect": "deny"}
        for tool in ("task", "question", "webfetch", "websearch")
    ]


def test_the_seam_points_the_agent_at_the_capture_proxy_under_a_provider_that_is_not_openai() -> None:
    seam = oc.make_seam(FakeSeam, "intercepted")
    assert seam.name == "opencode-v2" and seam.dialect == "openai_chat"
    # No inotify: the variables reach the agent in the sandbox (`agent_env`), not the server environment.
    assert seam.agent_env == {
        "OPENCODE_DISABLE_FILEWATCHER": "1",
        "OPENCODE_FILEWATCHER_DISABLE": "1",
    }
    assert seam.env == {}
    assert seam.model_fmt.format(model="Qwen/Qwen3.8-27B") == "intercepted/Qwen/Qwen3.8-27B"
    block = seam.kwargs("http://172.17.0.1:8300", "session-1", "Qwen/Qwen3.8-27B")["opencode_config"][
        "provider"
    ]
    assert list(block) == ["intercepted"]  # never `openai`: Harbor would forward the grader's key
    assert block["intercepted"]["options"] == {
        "baseURL": "http://172.17.0.1:8300/v1",
        "apiKey": "session-1",
        "timeout": 600_000,
    }
    assert "Qwen/Qwen3.8-27B" in block["intercepted"]["models"]
    assert seam.training_kwargs == {
        "opencode_config": {
            "policies": oc.deny_policies(),
            "compaction": {
                "auto": False,
                "prune": False,
            },  # a compaction would start a second conversation root
            "agent": {"title": {"disable": True}},  # and so would the title request
        }
    }
    assert seam.status == "untested"  # not claimed to work until a real rollout has run


def test_a_title_call_is_fine_but_a_second_agent_root_is_rejected() -> None:
    title = result(conversation("agent", 12, "a"), conversation("auxiliary", 1, "t"))
    assert oc.reject_multi_root(title, "opencode-v2") is None
    assert title.ok and title.findings == [] and title.error is None

    compacted = result(
        conversation("agent", 8, "a"), conversation("agent", 5, "b"), conversation("auxiliary", 1, "t")
    )
    reason = oc.reject_multi_root(compacted, "opencode-v2")
    assert (
        reason
        and "2 agent conversation roots" in reason
        and "8, 5 turns" in reason
        and "1 auxiliary" in reason
    )
    assert not compacted.ok and compacted.error == reason
    # The marker OpenEnv's own training contract refuses: `to_training_trace` raises on any "[FATAL"
    # finding, and the trainer then drops a rollout whose exit code was non-zero as unscorable.
    assert compacted.findings == [f"{oc.MULTI_ROOT_FINDING} {reason}"] and "[FATAL" in compacted.findings[0]


def test_only_opencode_train_rollouts_that_are_still_ok_are_checked() -> None:
    two = lambda **kw: result(conversation("agent", 3, "a"), conversation("agent", 3, "b"), **kw)  # noqa: E731
    for harness in ("pi", "terminus-2", ""):  # the Pi path is unchanged
        unchanged = two()
        assert oc.reject_multi_root(unchanged, harness) is None and unchanged.ok and unchanged.findings == []
    assert (
        oc.reject_multi_root(two(rollout_type="eval"), "opencode-v2") is None
    )  # nothing is trained from an eval rollout
    failed = two(ok=False)
    assert (
        oc.reject_multi_root(failed, "opencode-v2") is None and failed.findings == []
    )  # already failed: no second reason
    assert oc.reject_multi_root(two(), "opencode") is not None  # v1 too
    one = result(conversation("agent", 3), conversation("discarded", 2, "x"))
    assert oc.reject_multi_root(one, "opencode-v2") is None  # a discarded retry is not a second thread


def test_the_seam_is_registered_only_on_request_and_replaces_an_existing_one() -> None:
    logs: list[str] = []
    registry: dict[str, Any] = {"pi": FakeSeam("pi", "openai_chat")}
    assert oc.register(registry, FakeSeam, "intercepted", {}, logs.append) is False
    assert oc.register(registry, FakeSeam, "intercepted", {"ENABLE_OPENCODE_V2": "0"}, logs.append) is False
    assert "opencode-v2" not in registry and "not registered" in logs[-1]
    assert oc.register(registry, FakeSeam, "intercepted", {"ENABLE_OPENCODE_V2": "1"}, logs.append) is True
    assert registry["opencode-v2"].training_kwargs["opencode_config"]["policies"] == oc.deny_policies()
    # A seam of that name shipped by a later OpenEnv is replaced (the deny policy must win), and it is logged.
    upstream = FakeSeam("opencode-v2", "openai_chat", status="validated")
    registry["opencode-v2"] = upstream
    assert oc.register(registry, FakeSeam, "intercepted", {"ENABLE_OPENCODE_V2": "1"}, logs.append) is True
    assert registry["opencode-v2"] is not upstream and "replacing the seam OpenEnv ships" in logs[-1]
    assert "status=validated" in logs[-1]


def test_the_startup_line_says_which_seam_serves_a_harness() -> None:
    line = oc.describe("opencode-v2", oc.make_seam(FakeSeam, "intercepted"))
    assert line.startswith("harness opencode-v2 -> seam opencode-v2 status=untested")
    assert (
        "training_deny_policies=True" in line and "opencode_v2" in line
    )  # the config comes from this module
    plain = oc.describe("pi", FakeSeam("pi", "openai_chat"))
    assert "training_deny_policies=False" in plain and "kwargs_from=-" in plain


def test_with_openenv_installed_the_real_models_refuse_to_train_a_rejected_rollout() -> None:
    models = pytest.importorskip("openenv.harbor.models")
    contract = pytest.importorskip("openenv.harbor.contract")
    seams = pytest.importorskip("openenv.harbor.seams")
    real = models.HarborRolloutResult(
        harness="opencode-v2",
        conversations=[models.HarborConversation(root_id=r, role="agent", n_turns=3) for r in ("a", "b")],
    )
    assert oc.reject_multi_root(real, "opencode-v2") and not real.ok
    with pytest.raises(ValueError, match="fatal validation findings"):
        contract.to_training_trace(real)
    # Against OpenEnv's own v1 seam: the same model name and provider block, plus the v2 deny policies.
    v2 = oc.make_seam(seams.Seam, seams.OPENCODE_PROVIDER)
    ask = {"base_url": "http://x:1", "session": "s", "model": "Qwen/Qwen3.8-27B", "training": True}
    name, kwargs, env, proc = v2.resolve(**ask)
    name1, kwargs1, env1, proc1 = seams.SEAMS["opencode"].resolve(**ask)
    assert (name, env, proc) == (name1, env1, proc1) and name.startswith("intercepted/")
    assert kwargs["opencode_config"]["provider"] == kwargs1["opencode_config"]["provider"]
    assert kwargs["opencode_config"]["policies"] == oc.deny_policies()
    assert "policies" not in kwargs1["opencode_config"]  # v1 uses `tools` instead


def test_a_fatal_finding_never_leaves_a_rollout_ok() -> None:
    fatal = result(conversation("agent", 1))
    fatal.findings.append("[FATAL] no_turns: the intercept saw no model calls")
    assert oc.fatal_means_not_ok(fatal) is True and fatal.ok is False and "no_turns" in (fatal.error or "")
    warned = result(conversation("agent", 1))
    warned.findings.append("[WARN] multiple_roots: 2 roots across 3 turns")
    assert oc.fatal_means_not_ok(warned) is False and warned.ok is True  # a warning does not
    failed = result(conversation("agent", 1), ok=False)
    failed.findings.append("[FATAL] x")
    failed.error = "already failed"
    assert oc.fatal_means_not_ok(failed) is False and failed.error == "already failed"


def test_the_server_applies_the_fatal_check_to_every_harness_not_only_opencode() -> None:
    import ast
    from pathlib import Path

    # a Pi result is judged like any other: unchanged without a FATAL, not ok with one
    pi = result(conversation("agent", 2))
    assert oc.fatal_means_not_ok(pi) is False and pi.ok is True and pi.error is None
    pi.findings.append("[FATAL] turn_mismatch: per-call completion tokens differ")
    assert oc.fatal_means_not_ok(pi) is True and pi.ok is False and "turn_mismatch" in (pi.error or "")
    # and serve_openenv.py calls it for every rollout: not under a condition on the harness
    source = (Path(__file__).resolve().parents[1] / "scripts/rl/serve_openenv.py").read_text()
    tree = ast.parse(source)
    wrapper = next(
        n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "run_rollout"
    )
    calls = [
        n
        for n in ast.walk(wrapper)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "fatal_means_not_ok"
    ]
    assert len(calls) == 1
    # no `if` on the harness encloses the call (the multi-root check is a separate, harness-checked function)
    enclosing = [n for n in ast.walk(wrapper) if isinstance(n, ast.If) and calls[0] in list(ast.walk(n))]
    assert all("harness" not in ast.dump(n.test) for n in enclosing)
