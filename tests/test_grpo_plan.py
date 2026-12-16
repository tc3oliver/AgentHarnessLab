import ast
import inspect
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import ROOT

from agent_harness_lab.training import grpo
from agent_harness_lab.training.grpo import Run1, screening_row, stop_reason, verifier_reward


@dataclass
class Outcome:
    env_reward: float | None
    tool_call_count: int = 0


def test_the_reward_is_the_verifier_and_nothing_else() -> None:
    assert verifier_reward(Outcome(1.0, tool_call_count=3)) == 1.0
    assert verifier_reward(Outcome(1.0, tool_call_count=300)) == 1.0  # no length term
    assert verifier_reward(Outcome(0.0)) == 0.0
    assert verifier_reward(Outcome(0.4)) == 0.0  # partial credit is not success
    assert verifier_reward(Outcome(None)) is None  # no verdict: the rollout is dropped, not scored zero


def test_the_pre_registered_values() -> None:
    run = Run1()
    assert (run.lora_rank, run.lora_alpha, run.num_generations) == (32, 64, 8)
    assert run.max_context == 65536 and run.wall_limit_s == 7200
    assert run.agent_step_limit == 64 and run.duration_stop_frac == 0.5  # plan Amendment 5
    args = run.trl_args()
    assert args["top_p"] == 1.0 and args["top_k"] == -1  # full-vocabulary sampling, as the pilot
    assert (
        args["max_concurrent_rollouts"] == run.max_concurrent_rollouts
        and args["save_steps"] == run.save_steps
    )
    assert args["learning_rate"] == 1e-5 and args["max_steps"] == 40
    assert replace(run, learning_rate=2e-5).trl_args()["learning_rate"] == 2e-5
    assert run.as_dict()["lora_targets"][0] == "q_proj"


def step(n: int, **over: float) -> dict[str, float]:
    return {
        "step": n,
        "loss": -0.1,
        "grad_norm": 0.1,
        "sampling/importance_sampling_ratio/max": 1.5,
        "frac_zero_std_groups": 0.2,
        **over,
    }


def test_stop_conditions() -> None:
    assert stop_reason([]) is None and stop_reason([step(1), step(2), step(3)]) is None
    assert "nan" in (stop_reason([step(1), step(2, loss=float("nan"))]) or "")
    assert "grad_norm" in (stop_reason([step(i, grad_norm=80.0) for i in range(3)]) or "")
    assert stop_reason([step(1, grad_norm=80.0), step(2, grad_norm=80.0)]) is None  # three in a row
    assert "importance" in (
        stop_reason([step(i, **{"sampling/importance_sampling_ratio/max": 30.0}) for i in (1, 2)]) or ""
    )
    assert "same rewards" in (stop_reason([step(i, frac_zero_std_groups=1.0) for i in range(3)]) or "")
    assert (
        stop_reason([step(1, frac_zero_std_groups=1.0), step(2), step(3, frac_zero_std_groups=1.0)]) is None
    )
    assert stop_reason([{"train_runtime": 3.0}]) is None  # the summary row has no step keys


def test_screening_rows() -> None:
    assert screening_row("t", 2, 0, 1.0) == {
        "task_id": "t",
        "attempt": 2,
        "outcome": "solved",
        "reward": 1.0,
        "exit_code": 0,
    }
    assert screening_row("t", 1, 0, 0.0)["outcome"] == "failed"
    # A graded rollout whose agent timed out (OpenEnv's ok is False) is solved or failed, not infrastructure.
    row = screening_row("t", 1, 1, 1.0)
    assert row["outcome"] == "solved" and row["exit_code"] == 1
    assert screening_row("t", 1, 1, 0.0)["outcome"] == "failed"
    assert screening_row("t", 1, 0, None)["outcome"] == "infra_error"  # no verdict is not a failure


def test_the_trainer_side_module_needs_only_the_standard_library() -> None:
    tree = ast.parse(Path(grpo.__file__).read_text())
    imported = {
        n.module.split(".")[0] if isinstance(n, ast.ImportFrom) and n.module else a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


@pytest.mark.parametrize("script", ["grpo_swe.py", "screen_swe.py", "serve_openenv.py"])
def test_the_container_scripts_compile_and_use_names_that_exist(script: str) -> None:
    source = (ROOT / "scripts/rl" / script).read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "agent_harness_lab.training.grpo":
            assert all(hasattr(grpo, alias.name) for alias in node.names), script


@pytest.mark.parametrize("script", ["run_grpo_swe.sh", "serve_openenv.sh"])
def test_the_shell_scripts_parse_and_keep_the_pilot_safeguards(script: str) -> None:
    path = ROOT / "scripts/rl" / script
    assert subprocess.run(["bash", "-n", str(path)], check=False).returncode == 0  # noqa: S603, S607
    text = path.read_text()
    if script == "run_grpo_swe.sh":
        for needed in (
            "--init",
            "--security-opt no-new-privileges",
            "HF_HUB_OFFLINE=1",
            "timeout",
            "docker stop",
            "--entrypoint timeout",
            "-s TERM -k 60",
            ":ro",
        ):
            assert needed in text, needed
        assert "VLLM_SERVER_DEV_MODE" not in text
        # the engine and the trainer's GPU are checked before the trainer starts
        for needed in (
            "serving.json",
            "docker inspect",
            "mem_info_vram_used",
            "TRAIN_RENDER",
            "MAX_CONCURRENT_ROLLOUTS",
            "-e GRAD_ACCUM",
        ):
            assert needed in text, needed


def test_the_time_limit_stops_a_run_before_the_wall_limit() -> None:
    run = Run1()
    assert run.soft_limit_s == run.wall_limit_s - run.stop_margin_s == 6300
    assert stop_reason([step(1)], elapsed_s=run.soft_limit_s - 1) is None
    reason = stop_reason([step(1)], elapsed_s=run.soft_limit_s)
    assert reason is not None and "wall limit" in reason
    assert stop_reason([], elapsed_s=run.wall_limit_s) is not None  # even before the first step
    shorter = replace(run, wall_limit_s=3600)
    assert (
        stop_reason([], elapsed_s=2800, run=shorter) is not None
        and stop_reason([], elapsed_s=2600, run=shorter) is None
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_loss_or_grad_norm_that_is_not_finite_stops_the_run(bad: float) -> None:
    assert "step 2" in (stop_reason([step(1), step(2, loss=bad)]) or "")
    assert "grad_norm" in (stop_reason([step(1), step(2, grad_norm=bad)]) or "")


def test_the_ledger_stops_the_run_when_too_many_rollouts_have_no_verdict(tmp_path: Path) -> None:
    stop = tmp_path / "STOP_INFRA"
    ledger = grpo.RewardLedger(str(stop), window=50, limit=0.2)
    for _ in range(45):
        ledger.record(True)
    for _ in range(5):  # 5 of the first 50 is 10%: fine
        ledger.record(False)
    assert not stop.exists()
    for _ in range(5):  # the window now holds 10 of 50 = 20%: still not above the limit
        ledger.record(False)
    assert not stop.exists()
    ledger.record(False)  # 11 of the last 50
    assert stop.exists() and "no verdict" in stop.read_text()


def test_the_ledger_needs_a_full_window_and_survives_pickling(tmp_path: Path) -> None:
    import pickle

    ledger = grpo.RewardLedger(str(tmp_path / "S"), window=10, limit=0.2)
    for _ in range(9):
        ledger.record(False)
    assert not (tmp_path / "S").exists()  # nine of nine is not yet a window
    copy = pickle.loads(pickle.dumps(ledger))  # noqa: S301 - TRL pickles the factory into its worker
    copy.record(False)
    assert (tmp_path / "S").exists()


class FakeSession:
    def __init__(self, script: str) -> None:
        self.script, self.closed = script, False
        flags = {"forbidden": 1.0, "suspicious": 0.0}
        self.result = SimpleNamespace(
            rewards={"reward": 1.0, **flags, **({"verifier_failed": 1.0} if script == "vfail" else {})}
        )
        self._task_index = 3
        self._harness = "opencode-v2" if script == "reject" else "pi"
        if script == "reject":
            self.result.error = "2 agent conversation roots (8, 5 turns): a compaction or a subagent"
            self.result.findings = [
                "[WARN] other",
                "[FATAL multi_root_agent_capture] 2 agent conversation roots",
            ]

    def wait_for_completion(self, timeout_s: float | None = None) -> int:
        if self.script == "raise":
            raise RuntimeError("server error")
        if self.script == "timeout":
            raise TimeoutError
        return 3 if self.script == "exit" else 1 if self.script == "reject" else 0

    def verify(self, transcript: list[object]) -> Outcome:
        return Outcome(None if self.script == "noreward" else 0.0 if self.script == "vfail" else 1.0)

    def close(self) -> None:
        self.closed = True


class FakeFactory:
    model = "m"

    def __init__(self, scripts: list[str]) -> None:
        self.scripts = list(scripts)

    def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
        script = self.scripts.pop(0)
        if script == "create":
            raise ConnectionError("no sandbox")
        return FakeSession(script)


def rollout(factory: grpo.LedgeredFactory, *, verify: bool = True) -> None:
    """What TRL's `_run_session` does with a session, including the paths on which it skips the reward."""
    try:
        session = factory.create("p")
    except Exception:
        return
    try:
        try:
            session.wait_for_completion()
        except TimeoutError:
            assert session  # TRL grades a timed out agent
        if verify:
            session.verify([])
    except Exception as exc:
        assert exc  # TRL logs it and drops the rollout
    finally:
        session.close()


@pytest.mark.parametrize(
    ("script", "kind"),
    [
        ("ok", "verdict"),
        ("timeout", "verdict"),
        ("create", "none"),
        ("exit", "verdict"),  # graded, though OpenEnv's ok is False: TRL trains it
        ("raise", "none"),
        ("noreward", "none"),
    ],
)
def test_every_rollout_outcome_reaches_the_ledger_once(tmp_path: Path, script: str, kind: str) -> None:
    ledger = grpo.RewardLedger(str(tmp_path / "S"))
    factory = grpo.ledgered(lambda: FakeFactory([script]), ledger)
    rollout(factory)
    assert list(ledger.recent) == [kind == "none"]


def test_a_rollout_that_finished_but_never_reached_verify_counts_as_none(tmp_path: Path) -> None:
    ledger = grpo.RewardLedger(str(tmp_path / "S"))
    rollout(grpo.ledgered(lambda: FakeFactory(["ok"]), ledger), verify=False)  # capture rejected
    assert list(ledger.recent) == [True]


def test_sessions_closed_after_the_last_step_do_not_trigger_the_no_verdict_rule(tmp_path: Path) -> None:
    """S0 of the Qwen4 run: 24 graded rollouts, then the 8 sessions dispatched for a step that never ran
    were closed while the trainer stopped. Counted as no verdict they would read as 8 of 32 (25%, above
    the 20% rule)."""
    stop, log = tmp_path / "STOP", tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(stop), window=32, limit=0.2, log_file=str(log))
    calls: list[bool] = []
    real_record = ledger.record

    def spy(verdict: bool, *args: object, **kwargs: object) -> None:
        calls.append(verdict)
        real_record(verdict, *args, **kwargs)  # type: ignore[arg-type]

    ledger.record = spy  # type: ignore[method-assign]
    graded = grpo.ledgered(lambda: FakeFactory(["ok"] * 24), ledger)
    for _ in range(24):
        rollout(graded)
    closing = grpo.ledgered(lambda: FakeFactory(["ok"] * 8), ledger)
    for session in [closing.create("p") for _ in range(8)]:
        session.close()  # never waited: the trainer is stopping
    assert calls == [True] * 24  # the closed sessions never reached ledger.record
    assert list(ledger.recent) == [False] * 24 and not stop.exists()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["status"] for r in rows].count("closed") == 8  # still logged, as closed with no verdict
    assert all("reward" not in r for r in rows if r["status"] == "closed")

    # the control: the same 8 counted as no verdict do fill the window past 20% and stop the run
    counted = grpo.RewardLedger(str(tmp_path / "STOP2"), window=32, limit=0.2)
    for _ in range(24):
        counted.record(True)
    for _ in range(8):
        counted.record(False)
    assert (tmp_path / "STOP2").exists()


def test_a_session_closed_during_a_blocked_wait_is_not_blamed(tmp_path: Path) -> None:
    import threading

    ledger = grpo.RewardLedger(str(tmp_path / "S"), window=2, limit=0.2)
    release = threading.Event()

    class Blocked(FakeSession):
        def wait_for_completion(self, timeout_s: float | None = None) -> int:
            release.wait(5)
            raise RuntimeError("connection closed")

    factory = FakeFactory([])
    factory.create = lambda *a, **k: Blocked("raise")  # type: ignore[method-assign]
    session = grpo.ledgered(lambda: factory, ledger).create("p")
    errors: list[BaseException] = []

    def wait() -> None:
        try:
            session.wait_for_completion()
        except RuntimeError as exc:
            errors.append(exc)

    waiter = threading.Thread(target=wait)
    waiter.start()
    session.close()  # an orderly stop closes the live session while its call is blocked
    release.set()
    waiter.join()
    assert errors and not ledger.recent and not (tmp_path / "S").exists()


def test_a_closed_session_whose_wait_returns_is_not_blamed(tmp_path: Path) -> None:
    """The real session's wait returns 1 after a close; TRL then closes it again."""
    import threading

    ledger = grpo.RewardLedger(str(tmp_path / "S"), window=2, limit=0.2)
    release = threading.Event()

    class Returns(FakeSession):
        def wait_for_completion(self, timeout_s: float | None = None) -> int:
            release.wait(5)
            return 1

    factory = FakeFactory([])
    factory.create = lambda *a, **k: Returns("ok")  # type: ignore[method-assign]
    session = grpo.ledgered(lambda: factory, ledger).create("p")
    waiter = threading.Thread(target=session.wait_for_completion)
    waiter.start()
    session.close()
    release.set()
    waiter.join()
    session.close()
    assert not ledger.recent and not (tmp_path / "S").exists()


def test_the_session_has_every_member_of_the_trainable_protocol(tmp_path: Path) -> None:
    """TRL checks `isinstance(session, TrainableSession)`; since Python 3.12 that ignores `__getattr__`."""
    session = grpo.LedgeredSession(FakeSession("ok"), grpo.RewardLedger(str(tmp_path / "S")))
    for member in ("wait_for_completion", "fetch_training_trace", "fetch_proxy_trace", "verify", "close"):
        assert callable(inspect.getattr_static(type(session), member))
    for member in ("initial_messages", "list_tools", "call_tool"):
        assert callable(inspect.getattr_static(type(session), member))
    try:
        from openenv.core.harness.rollout import TrainableSession
    except ImportError:
        pytest.skip("openenv is not installed")
    assert isinstance(session, TrainableSession)


def test_forty_percent_sandbox_failures_stop_the_run(tmp_path: Path) -> None:
    stop = tmp_path / "STOP_INFRA"
    ledger = grpo.RewardLedger(str(stop))
    scripts = ["create" if i % 5 in (0, 1) else "ok" for i in range(60)]  # 40% never start
    factory = grpo.ledgered(lambda: FakeFactory(scripts), ledger)
    for _ in range(49):
        rollout(factory)
    assert not stop.exists()  # not a full window yet
    rollout(factory)
    assert stop.exists() and "20 of the last 50" in stop.read_text()


def test_the_factory_forwards_what_trl_uses_and_survives_pickling(tmp_path: Path) -> None:
    import pickle

    ledger = grpo.RewardLedger(str(tmp_path / "S"))
    inner = FakeFactory(["ok"])
    factory = grpo.LedgeredFactory(inner, ledger)
    factory.model = "adapter-1"  # TRL sets the model name per rollout
    assert inner.model == "adapter-1" and factory.scripts == ["ok"]
    copy = pickle.loads(pickle.dumps(factory))  # noqa: S301 - TRL pickles the factory into its worker
    assert copy.model == "adapter-1"


def test_the_plan_runs_16_rollouts_and_stops_when_they_are_slow() -> None:
    run = Run1()
    assert run.max_concurrent_rollouts == 16
    limit = run.duration_stop_frac * run.agent_timeout_sec  # 600 s
    slow = [step(i, **{"rollout/duration_s": limit + 1}) for i in range(3)]
    assert "median rollout duration" in (stop_reason(slow) or "")
    assert stop_reason(slow[:2]) is None  # needs the whole window
    ok = [step(i, **{"rollout/duration_s": limit - 1}) for i in range(3)]
    assert stop_reason(ok) is None
    one_slow = [*ok[:2], step(3, **{"rollout/duration_s": 1000.0})]
    assert stop_reason(one_slow) is None  # the median, not one slow step


def test_the_stop_margin_grows_with_the_longest_step() -> None:
    run = Run1()
    assert run.soft_limit_for(0) == run.soft_limit_s == 6300
    assert run.soft_limit_for(600) == 6300  # 1.2 * 600 s is under the 15 min margin
    assert run.soft_limit_for(1500) == 7200 - 1800
    assert stop_reason([], elapsed_s=5300, longest_step_s=1500) is None
    assert "30 min" in (stop_reason([], elapsed_s=5400, longest_step_s=1500) or "")


def test_a_verifier_that_failed_is_a_verdict_and_more_than_5_percent_of_them_stop_the_run(
    tmp_path: Path,
) -> None:
    stop, log = tmp_path / "STOP_INFRA", tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(stop), log_file=str(log))
    scripts = ["vfail" if i in (5, 20, 40) else "ok" for i in range(50)]  # 3 of 50 is 6%
    factory = grpo.ledgered(lambda: FakeFactory(scripts), ledger)
    for _ in range(49):
        rollout(factory)
    assert not stop.exists()
    rollout(factory)
    assert "verifier that started and failed" in stop.read_text() and "3 of the last 50" in stop.read_text()
    assert not any(ledger.recent)  # a failed verifier is scored 0, so it has a verdict: nothing was dropped


def test_every_rollout_leaves_its_reward_flags_and_exit_code_in_the_log(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    factory = grpo.ledgered(lambda: FakeFactory(["ok", "vfail"]), ledger)
    rollout(factory)
    rollout(factory)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [
        (r["reward"], r["forbidden"], r["suspicious"], r["verifier_failed"], r["exit_code"]) for r in rows
    ] == [
        (1.0, 1.0, 0.0, False, 0),
        (0.0, 1.0, 0.0, True, 0),
    ]
    assert rows[0]["task_index"] == 3


def test_screening_rows_carry_the_verifier_flags() -> None:
    row = screening_row("t", 1, 0, 1.0, {"forbidden": 0.0, "suspicious": 1.0, "verifier_failed": None})
    assert row["suspicious"] == 1.0 and row["outcome"] == "solved"


def test_every_rollout_outcome_has_a_status_in_the_log(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    factory = grpo.ledgered(lambda: FakeFactory(["ok", "noreward", "create", "exit", "raise", "ok"]), ledger)
    rollout(factory)  # graded
    rollout(factory)  # the server gave no reward
    rollout(factory)  # the session could not be created
    rollout(factory)  # exit code 3, graded all the same
    rollout(factory)  # the call raised
    rollout(factory, verify=False)  # the capture was refused: waited, never verified
    session = grpo.ledgered(lambda: FakeFactory(["ok"]), ledger).create("p")
    session.close()  # closed before it ran: the trainer is stopping
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["status"] for r in rows] == [
        "graded",
        "no_reward",
        "create_failed",
        "graded",
        "wait_failed",
        "no_verify",
        "closed",
    ]
    assert (
        rows[3]["exit_code"] == 3
        and rows[4]["error"] == "RuntimeError"
        and rows[2]["error"] == "ConnectionError"
    )
    assert list(ledger.recent) == [False, True, True, False, True, True]  # the closed one is not counted


def test_the_flags_come_from_the_servers_rewards_not_from_the_transcript(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    session = grpo.ledgered(lambda: FakeFactory(["ok"]), ledger).create("p")
    session.wait_for_completion()
    session.verify([{"role": "assistant", "content": '{"verifier_failed": 1, "forbidden": 0, "reward": 1}'}])
    session.close()  # the row is written when the session has been torn down
    row = json.loads(log.read_text())
    assert (row["forbidden"], row["verifier_failed"]) == (1.0, False)  # FakeSession's rewards, not the text


def test_smoke_overrides_move_the_soft_stop_with_the_limit() -> None:
    from agent_harness_lab.training.grpo import run1_from_env

    plan, overrides = run1_from_env({})
    assert plan == Run1() and overrides == {}
    # Unset, empty and equal-to-the-plan values change nothing.
    assert run1_from_env({"MAX_STEPS": "", "LIMIT": str(Run1().wall_limit_s)}) == (Run1(), {})
    smoke, overrides = run1_from_env({"MAX_STEPS": "3", "LIMIT": "10800"})
    assert overrides == {"max_steps": 3, "wall_limit_s": 10800} and smoke.max_steps == 3
    # The trainer's soft stop follows the override (run=RUN), not the 2 h plan.
    assert stop_reason([step(1)], elapsed_s=smoke.soft_limit_s - 1, run=smoke) is None
    assert "wall limit" in (stop_reason([step(1)], elapsed_s=smoke.soft_limit_s, run=smoke) or "")
    assert stop_reason([step(1)], elapsed_s=Run1().soft_limit_s) is not None  # the default plan stops earlier
    assert stop_reason([step(1)], elapsed_s=Run1().soft_limit_s, run=smoke) is None
    with pytest.raises(ValueError, match="positive"):
        run1_from_env({"LIMIT": "0"})
    with pytest.raises(ValueError):
        run1_from_env({"MAX_STEPS": "three"})


def test_the_trainer_script_passes_the_overridden_plan_to_the_stop_check() -> None:
    text = (Path(__file__).resolve().parents[1] / "scripts/rl/grpo_swe.py").read_text()
    assert "run=RUN" in text and "run1_from_env(os.environ)" in text and "plan.json" in text


def test_a_resumed_screening_runs_infra_errors_again_and_keeps_their_old_rows() -> None:
    rows = [
        screening_row("a", 1, 0, 1.0),
        screening_row("a", 2, 0, None),  # no verdict: not done
        screening_row("b", 1, 1, 0.0),
    ]
    assert grpo.graded_pairs(rows) == {("a", 1), ("b", 1)}
    # The re-run appends a graded row for ("a", 2); the old infra_error row stays in the file.
    rows.append(screening_row("a", 2, 0, 0.0))
    assert grpo.graded_pairs(rows) == {("a", 1), ("a", 2), ("b", 1)}
    assert sum(1 for r in rows if r["task_id"] == "a" and r["attempt"] == 2) == 2


def test_screening_rows_carry_the_engine_and_the_duration() -> None:
    row = screening_row("t", 1, 0, 1.0, engine="http://127.0.0.1:8110", duration_s=123.456)
    assert row["engine"] == "http://127.0.0.1:8110" and row["duration_s"] == 123.5
    assert "engine" not in screening_row("t", 1, 0, 1.0)


def test_a_failed_verifier_is_not_an_attempt_in_a_screening() -> None:
    failed = screening_row("a", 1, 0, 0.0, {"verifier_failed": 1.0})
    assert not grpo.is_graded(failed) and grpo.is_graded(
        screening_row("a", 1, 0, 0.0, {"verifier_failed": 0.0})
    )
    assert grpo.graded_pairs([failed]) == set()  # a resume runs it again


def test_results_files_tolerate_a_cut_short_last_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "r.jsonl"
    good = json.dumps(screening_row("a", 1, 0, 1.0))
    path.write_text(good + "\n" + '{"task_id": "b", "att')
    with caplog.at_level("WARNING"):
        assert [r["task_id"] for r in grpo.read_rows(path)] == ["a"]
    assert "truncated" in caplog.text
    assert grpo.drop_partial_tail(path) and path.read_text() == good + "\n"  # appending is safe again
    assert not grpo.drop_partial_tail(path)
    path.write_text(good)  # a complete row that only lacks its newline is kept and terminated
    assert not grpo.drop_partial_tail(path) and path.read_text() == good + "\n"
    path.write_text("not json\n" + good + "\n")  # a bad line that is not the last one is an error
    with pytest.raises(ValueError, match="line 1"):
        grpo.read_rows(path)


def test_grad_accum_is_a_bounded_override_that_trl_args_and_plan_json_carry() -> None:
    assert (
        Run1().gradient_accumulation_steps == 1 and Run1().trl_args()["gradient_accumulation_steps"] == 1
    )  # S3's value
    plan, overrides = grpo.run1_from_env({"GRAD_ACCUM": "4"})
    assert overrides == {"gradient_accumulation_steps": 4} and plan.gradient_accumulation_steps == 4
    assert plan.trl_args()["gradient_accumulation_steps"] == 4
    assert plan.as_dict()["gradient_accumulation_steps"] == 4  # what plan.json holds
    assert grpo.run1_from_env({"GRAD_ACCUM": "1"}) == (Run1(), {})  # the plan's own value is no override
    assert grpo.run1_from_env({"GRAD_ACCUM": "8"})[0].gradient_accumulation_steps == 8
    for bad in ("0", "9", "-1"):
        with pytest.raises(ValueError, match="from 1 to 8"):
            grpo.run1_from_env({"GRAD_ACCUM": bad})
    both, overrides = grpo.run1_from_env({"GRAD_ACCUM": "4", "MAX_CONCURRENT_ROLLOUTS": "8"})
    assert (
        set(overrides) == {"gradient_accumulation_steps", "max_concurrent_rollouts"}
        and both.max_concurrent_rollouts == 8
    )


def test_grad_accum_6_is_accepted_and_the_check_takes_the_peak_in_flight_between_steps_1_and_3() -> None:
    assert grpo.run1_from_env({"GRAD_ACCUM": "6"})[0].gradient_accumulation_steps == 6
    assert grpo.RESTART_GRAD_ACCUM == 8 and grpo.MIN_PEAK_IN_FLIGHT == 12
    # two rollouts side by side from 1000 to 1100, then one from 1100 to 1200
    rows = [
        {"time": 1100.0, "wall_s": 100.0},
        {"time": 1100.0, "wall_s": 100.0},
        {"time": 1200.0, "wall_s": 100.0},
    ]
    assert grpo.in_flight(rows, 1000.0, 1200.0) == (2, 1.5)  # an end sorts before a start at 1100
    assert grpo.in_flight(rows, 1100.0, 1200.0) == (1, 1.0)  # clipped to the window
    assert grpo.in_flight(rows, 1000.0, 1100.0) == (2, 2.0)
    assert (
        grpo.in_flight([{"time": 1100.0}, {"wall_s": 5.0}], 1000.0, 1200.0) is None
    )  # no start and end times
    assert grpo.in_flight(rows, 2000.0, 2100.0) is None
    report = grpo.concurrency_report(4, 3.4, replace(Run1(), gradient_accumulation_steps=6))
    assert report[1] and "GRAD_ACCUM=8" in report[0] and "peak 4" in report[0] and "mean 3.4" in report[0]
    ok = grpo.concurrency_report(16, 9.0, Run1())
    assert not ok[1] and "restart" not in ok[0]
    again = grpo.concurrency_report(5, 2.0, replace(Run1(), gradient_accumulation_steps=8))
    assert again[1] and "do not restart again" in again[0]


def test_the_concurrency_check_script_reads_the_plan_step_times_and_rollouts(tmp_path: Path) -> None:
    script = ROOT / "scripts/rl/concurrency_check.py"
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [sys.executable, str(script), str(tmp_path)], env=env, capture_output=True, text=True, check=False
        )

    assert run().returncode == 2  # no plan.json: never falls back to GA 1
    plan = replace(Run1(), gradient_accumulation_steps=6).as_dict()
    (tmp_path / "plan.json").write_text(json.dumps({"plan": plan, "overrides": {}}))
    (tmp_path / "step_times.jsonl").write_text(json.dumps({"step": 1, "end_time": 1000.0}) + "\n")
    (tmp_path / "rollouts.jsonl").write_text("")
    assert run().returncode == 2  # not at step 3
    steps = [
        {"step": 1, "end_time": 1000.0},
        {"step": 2, "end_time": 1100.0},
        {"step": 3, "end_time": 1200.0},
    ]
    (tmp_path / "step_times.jsonl").write_text("\n".join(json.dumps(r) for r in steps) + "\n")
    few = [{"time": 1150.0, "wall_s": 100.0} for _ in range(8)]
    (tmp_path / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in few) + "\n")
    low = run()
    assert low.returncode == 1 and "peak 8" in low.stdout and "mean 4.0" in low.stdout
    assert (
        "max_concurrent_rollouts 16" in low.stdout
        and "GRAD_ACCUM 6" in low.stdout
        and "GRAD_ACCUM=8" in low.stdout
    )
    many = [{"time": 1150.0, "wall_s": 100.0} for _ in range(16)]
    (tmp_path / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in many) + "\n")
    high = run()
    assert high.returncode == 0 and "peak 16" in high.stdout


def test_max_concurrent_rollouts_may_only_be_lowered_and_is_recorded() -> None:
    plan, overrides = grpo.run1_from_env({"MAX_CONCURRENT_ROLLOUTS": "10"})
    assert overrides == {"max_concurrent_rollouts": 10} and plan.max_concurrent_rollouts == 10
    assert plan.trl_args()["max_concurrent_rollouts"] == 10
    assert plan.as_dict()["max_concurrent_rollouts"] == 10  # what plan.json holds
    assert grpo.run1_from_env({"MAX_CONCURRENT_ROLLOUTS": "16"}) == (Run1(), {})  # the plan's own value
    with pytest.raises(ValueError, match="only be lowered"):
        grpo.run1_from_env({"MAX_CONCURRENT_ROLLOUTS": "17"})
    with pytest.raises(ValueError, match="positive"):
        grpo.run1_from_env({"MAX_CONCURRENT_ROLLOUTS": "0"})
    both, overrides = grpo.run1_from_env({"MAX_STEPS": "3", "LIMIT": "10800", "MAX_CONCURRENT_ROLLOUTS": "8"})
    assert set(overrides) == {"max_steps", "wall_limit_s", "max_concurrent_rollouts"} and both.max_steps == 3


def inspected(args: list[str], devices: tuple[str, ...] = ("renderD184",)) -> list[dict[str, object]]:
    return [
        {
            "Name": "/agentlab-vllm",
            "Config": {
                "Image": "vllm/vllm-openai-rocm@sha256:abc",
                "Entrypoint": ["vllm", "serve"],
                "Cmd": args,
                "Env": ["VLLM_API_KEY=sk-secret"],
            },
            "HostConfig": {
                "Binds": ["/some/host/model:/model:ro"],
                "Devices": [{"PathOnHost": "/dev/kfd"}, *({"PathOnHost": f"/dev/dri/{d}"} for d in devices)],
            },
        }
    ]


GOOD_ARGS = [
    "/model", "--enable-lora", "--max-lora-rank", "32", "--max-loras=4", "--max-model-len", "65536",
    "--attention-backend", "ROCM_AITER_FA", "--logprobs-mode", "processed_logprobs",
    "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
]  # fmt: skip


def test_the_engine_record_keeps_the_arguments_and_leaves_out_the_key_and_the_mounts() -> None:
    record = grpo.serving_record(inspected(GOOD_ARGS))
    assert record["problems"] == [] and record["render_nodes"] == ["renderD184"]
    assert record["speculative_decoding"] is True and record["args"] == GOOD_ARGS
    assert "sk-secret" not in json.dumps(record) and "/some/host" not in json.dumps(record)
    with pytest.raises(ValueError):
        grpo.serving_record([])


def test_an_engine_without_the_planned_flags_is_refused() -> None:
    default_logprobs = [a for a in GOOD_ARGS if a not in ("--logprobs-mode", "processed_logprobs")]
    problems = grpo.serving_problems(default_logprobs)
    assert problems == ["--logprobs-mode must be processed_logprobs, the engine has None"]
    wrong = ["/model", "--max-lora-rank", "16", "--max-loras", "4", "--max-model-len", "131072"]
    text = " ".join(grpo.serving_problems(wrong))
    for needed in (
        "--max-lora-rank must be 32",
        "--max-model-len must be 65536",
        "--attention-backend",
        "--enable-lora",
    ):
        assert needed in text
    assert grpo.serving_problems([*GOOD_ARGS[:-2]]) == []  # FA only (the fallback) is allowed
    assert grpo.flag_value(["--a=1", "--b", "2"], "--a") == "1" and grpo.flag_value(["--b"], "--b") is None


def load_script(name: str):  # type: ignore[no-untyped-def]
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"rl_{name}", ROOT / "scripts/rl" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gate_step(step: int, **over: object) -> dict[str, object]:
    return {
        "step": step,
        "loss": 0.1,
        "sampling/sampling_logp_difference/mean": 0.007,
        "sampling/importance_sampling_ratio/max": 4.5,
        **over,
    }


def test_the_s0_gate_checks_loss_logprob_gap_and_ratio_on_every_step(tmp_path: Path) -> None:
    gate = load_script("s0_gate")
    good = [gate_step(1), gate_step(2), {"train_runtime": 5.0}]  # the last row is the end-of-run summary
    assert gate.check_history(good) == []
    (tmp_path / "log_history.json").write_text(json.dumps(good))
    assert gate.load_history(tmp_path) == good and gate.load_history(tmp_path / "log_history.json") == good
    bad = [
        gate_step(1, loss=float("nan")),
        gate_step(2, **{"sampling/sampling_logp_difference/mean": 0.03}),
        gate_step(3, **{"sampling/importance_sampling_ratio/max": 12.0}),
        {"step": 4, "loss": 0.2},
    ]
    problems = gate.check_history(bad)
    assert len(problems) == 5
    assert "step 1: loss" in problems[0] and "0.03" in problems[1] and "above 10" in problems[2]
    assert "missing" in problems[3] and "missing" in problems[4]  # step 4 lacks both keys
    assert gate.check_history([]) == ["the log has no training step with a loss"]


def test_the_s0_gate_asks_the_engine_for_the_adapter_and_one_reply() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    gate = load_script("s0_gate")
    assert not hasattr(gate, "pick_adapter")  # no guessing which adapter is the policy
    served: dict[str, Any] = {"models": ["Qwen/Qwen3.8-27B", "policy-1"], "asked": []}

    class Engine(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _send(self, body: dict[str, object]) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            assert self.headers["Authorization"] == "Bearer k"
            self._send({"data": [{"id": m} for m in served["models"]]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            served["asked"].append(body["model"])
            self._send({"choices": served.get("choices", [{"message": {"content": "ok"}}])})

    server = HTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert gate.check_engine(url, "k", "policy-1") == []
        assert served["asked"] == ["policy-1"]
        served["models"] = ["Qwen/Qwen3.8-27B", "pi-adapted", "policy-0"]  # policy-1 was not hot-loaded
        problems = gate.check_engine(url, "k", "policy-1")
        assert len(problems) == 1 and "policy-1 is not loaded" in problems[0]
        served["models"] = ["policy-1"]
        served["choices"] = []  # a reply without a choice is a failure, not an IndexError
        assert "no choice" in gate.check_engine(url, "k", "policy-1")[0]
    finally:
        server.shutdown()
        server.server_close()
    assert "failed" in gate.check_engine(url, "k", "policy-1")[0]  # nothing listens any more


class StubEngine:
    """A stand-in for the engine's `/v1/models`: the run script reads it before it looks at the GPUs."""

    def __init__(self, models: list[str]) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        self.models = models
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                assert (
                    self.headers["Authorization"] == "Bearer k"
                )  # the key goes in a header, not on a command line
                data = json.dumps({"data": [{"id": m} for m in owner.models]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self) -> "StubEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def s0_plan(tmp_path: Path, concurrency: int) -> str:
    path = tmp_path / f"s0-plan-{concurrency}.json"
    path.write_text(json.dumps({"plan": {"max_concurrent_rollouts": concurrency}, "overrides": {}}))
    return str(path)


def run_script(
    tmp_path: Path, env: dict[str, str], inspect_json: object | None = None
) -> subprocess.CompletedProcess[str]:
    """run_grpo_swe.sh with a fake `docker` that prints the given inspect output and never starts anything."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (tmp_path / "inspect.json").write_text(json.dumps(inspect_json if inspect_json is not None else []))
    fake = bin_dir / "docker"
    fake.write_text(
        f'#!/bin/bash\n[ "$1" = inspect ] && {{ cat {tmp_path}/inspect.json; exit 0; }}\n'
        'echo "docker $*" >&2\nexit 99\n'
    )
    fake.chmod(0o755)
    staged = tmp_path / "staged"
    staged.mkdir(exist_ok=True)
    base = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "EXP": str(tmp_path / "exp"),
        "MODEL_DIR": "/m",
        "OPENENV_ENVS_DIR": "/e",
        "AGENTLAB_API_KEY": "k",
        "TRAIN_RENDER": "renderD128",
        "PYTHONPATH": str(ROOT / "src"),
    }
    return subprocess.run(  # noqa: S603
        ["bash", str(ROOT / "scripts/rl/run_grpo_swe.sh"), str(staged), "name"],  # noqa: S607
        env={**base, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_run_script_refuses_overrides_and_an_engine_that_does_not_match_the_plan(tmp_path: Path) -> None:
    refused = run_script(tmp_path, {"MAX_STEPS": "3"})
    assert refused.returncode == 2 and "SMOKE=1 MAX_STEPS=3 LIMIT=10800" in refused.stderr
    assert run_script(tmp_path, {"MAX_CONCURRENT_ROLLOUTS": "17"}).returncode == 2  # never raised
    assert run_script(tmp_path, {"GRAD_ACCUM": "9"}).returncode == 2  # 1 to 8 only
    # GRAD_ACCUM needs no SMOKE=1 either (S3b): it gets as far as the engine
    ga = run_script(
        tmp_path,
        {"GRAD_ACCUM": "4", "MAX_CONCURRENT_ROLLOUTS": "8", "S0_PLAN": s0_plan(tmp_path, 8)},
        inspect_json=[],
    )
    assert ga.returncode == 2 and "cannot read the engine" in ga.stderr
    # lowering concurrency needs no SMOKE=1 (S3 repeats S0's decision): it gets as far as the engine
    no_engine = run_script(
        tmp_path, {"MAX_CONCURRENT_ROLLOUTS": "8", "S0_PLAN": s0_plan(tmp_path, 8)}, inspect_json=[]
    )
    assert no_engine.returncode == 2 and "cannot read the engine" in no_engine.stderr
    default_logprobs = [a for a in GOOD_ARGS if a not in ("--logprobs-mode", "processed_logprobs")]
    wrong = run_script(tmp_path, {"SMOKE": "1", "MAX_STEPS": "3"}, inspect_json=inspected(default_logprobs))
    assert (
        wrong.returncode == 2
        and "does not match the plan" in wrong.stderr
        and "--logprobs-mode" in wrong.stderr
    )
    record = json.loads((tmp_path / "exp/out/name/serving.json").read_text())
    assert record["args"] == default_logprobs and "VLLM_API_KEY" not in json.dumps(record)
    on_trainer_gpu = inspected(GOOD_ARGS, devices=("renderD128",))
    with StubEngine(["Qwen/Qwen3.8-27B"]) as engine:
        same_gpu = run_script(tmp_path, {"SMOKE": "1", "ENGINE_URL": engine.url}, inspect_json=on_trainer_gpu)
    assert same_gpu.returncode == 2 and "is the engine's GPU" in same_gpu.stderr


def test_s3_must_repeat_the_concurrency_s0_decided(tmp_path: Path) -> None:
    assert "S0_PLAN" in (grpo.s3_binding_problem({}) or "")
    plan = s0_plan(tmp_path, 8)
    assert "must be set to 8" in (grpo.s3_binding_problem({"S0_PLAN": plan}) or "")  # unset is not allowed
    assert "S0 decided 8" in (
        grpo.s3_binding_problem({"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "6"}) or ""
    )
    assert grpo.s3_binding_problem({"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "8"}) is None
    sixteen = s0_plan(tmp_path, 16)  # S0 kept 16: it is still set on purpose
    assert grpo.s3_binding_problem({"S0_PLAN": sixteen, "MAX_CONCURRENT_ROLLOUTS": "16"}) is None
    assert grpo.s3_binding_problem({"S0_PLAN": sixteen}) is not None
    assert "cannot read" in (grpo.s3_binding_problem({"S0_PLAN": str(tmp_path / "none.json")}) or "")
    (tmp_path / "bad.json").write_text("{}")
    assert "cannot read" in (grpo.s3_binding_problem({"S0_PLAN": str(tmp_path / "bad.json")}) or "")
    # in the script: S3 without S0_PLAN is refused before it looks at the engine
    refused = run_script(tmp_path, {"MAX_CONCURRENT_ROLLOUTS": "8"}, inspect_json=[])
    assert refused.returncode == 2 and "S0_PLAN" in refused.stderr
    wrong = run_script(tmp_path, {"MAX_CONCURRENT_ROLLOUTS": "6", "S0_PLAN": plan}, inspect_json=[])
    assert wrong.returncode == 2 and "S0 decided 8" in wrong.stderr


def test_a_repeated_flag_takes_its_last_value_and_secrets_are_not_recorded() -> None:
    args = ["/model", "--max-model-len", "131072", "--max-model-len", "65536", "--logprobs-mode=raw_logprobs",
            "--logprobs-mode", "processed_logprobs"]  # fmt: skip
    assert grpo.flag_value(args, "--max-model-len") == "65536"
    assert grpo.flag_value(args, "--logprobs-mode") == "processed_logprobs"
    assert (
        grpo.flag_value(["--a", "1", "--a=2"], "--a") == "2"
        and grpo.flag_value(["--a=2", "--a"], "--a") is None
    )
    # the documented S0 command: serve_vllm_rocm.sh's own 131072 then the caller's 65536
    assert grpo.serving_problems([*GOOD_ARGS[:1], "--max-model-len", "131072", *GOOD_ARGS[1:]]) == []
    given = [
        "--api-key", "sk-abc", "--hf-token=hf_x", "--max-model-len", "65536", "--lora-key", "v",
        "--max-num-batched-tokens", "4096", "--tokenizer", "t", "/model",
    ]  # fmt: skip
    kept = [
        "--api-key", "***", "--hf-token=***", "--max-model-len", "65536", "--lora-key", "***",
        "--max-num-batched-tokens", "4096", "--tokenizer", "t", "/model",
    ]  # fmt: skip
    assert grpo.redact_secrets(given) == kept  # -tokens and --tokenizer are not secrets
    record = grpo.serving_record(inspected([*GOOD_ARGS, "--api-key", "sk-abc"]))
    assert "sk-abc" not in json.dumps(record) and record["args"][-2:] == ["--api-key", "***"]


def test_a_rejected_capture_leaves_its_reason_and_harness_in_the_rollout_log(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    factory = grpo.ledgered(lambda: FakeFactory(["reject", "ok"]), ledger)
    rollout(factory, verify=False)  # the server refused the capture: waited, never verified
    rollout(factory)
    rejected, graded = [json.loads(line) for line in log.read_text().splitlines()]
    assert (
        rejected["status"] == "no_verify"
        and rejected["harness"] == "opencode-v2"
        and rejected["exit_code"] == 1
    )
    assert "2 agent conversation roots" in rejected["error"]
    assert rejected["finding"].startswith("[FATAL multi_root_agent_capture]")
    assert graded["harness"] == "pi" and "error" not in graded and "finding" not in graded


def test_a_training_run_is_refused_while_the_engine_still_serves_a_policy_adapter(tmp_path: Path) -> None:
    models = ["Qwen/Qwen3.8-27B", "pi-adapted", "trl-policy-v2", "trl-policy-v1"]
    assert grpo.stale_policy_adapters(models) == ["trl-policy-v1", "trl-policy-v2"]
    assert grpo.stale_policy_adapters(models[:2]) == []
    with StubEngine([*models[:2], "trl-policy-v1"]) as engine:
        env = {"SMOKE": "1", "ENGINE_URL": engine.url}
        stale = run_script(tmp_path, env, inspect_json=inspected(GOOD_ARGS))
        assert stale.returncode == 2 and "already serves trl-policy-v1" in stale.stderr
        engine.models = models[:2]  # a restarted engine
        fresh = run_script(tmp_path, env, inspect_json=inspected(GOOD_ARGS))
        assert "already serves" not in fresh.stderr  # it goes on to the GPU checks
    down = run_script(tmp_path, {"SMOKE": "1", "ENGINE_URL": engine.url}, inspect_json=inspected(GOOD_ARGS))
    assert down.returncode == 2 and "cannot read /v1/models" in down.stderr


def test_the_openenv_server_admits_at_least_the_rollouts_in_flight(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    fake = venv / "bin/python"
    fake.write_text('#!/bin/bash\necho "MAX_CONCURRENT_ENVS=$MAX_CONCURRENT_ENVS"\n')
    fake.chmod(0o755)

    def serve(**extra: str) -> subprocess.CompletedProcess[str]:
        env = {"PATH": "/usr/bin:/bin", "VENV": str(venv), "AGENTLAB_API_KEY": "k", **extra}
        return subprocess.run(  # noqa: S603
            ["bash", str(ROOT / "scripts/rl/serve_openenv.sh"), str(tmp_path)],  # noqa: S607
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    default = serve()
    assert (
        default.returncode == 0 and default.stdout.strip() == "MAX_CONCURRENT_ENVS=20"
    )  # OpenEnv's own is 4
    assert serve(MAX_CONCURRENT_ENVS="32").stdout.strip() == "MAX_CONCURRENT_ENVS=32"
    assert serve(MAX_CONCURRENT_ENVS="16").stdout.strip() == "MAX_CONCURRENT_ENVS=16"
    low = serve(MAX_CONCURRENT_ENVS="4")
    assert low.returncode == 2 and "admits only that many" in low.stderr
    assert serve(MAX_CONCURRENT_ENVS="many").returncode == 2


def test_the_openenv_server_writes_its_own_pid_only_when_asked(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    fake = venv / "bin/python"
    fake.write_text('#!/bin/bash\necho "pid=$$"\n')  # the exec keeps the process id
    fake.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "VENV": str(venv), "AGENTLAB_API_KEY": "k"}

    def serve(**extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            ["bash", str(ROOT / "scripts/rl/serve_openenv.sh"), str(tmp_path)],  # noqa: S607
            env={**env, **extra},
            capture_output=True,
            text=True,
            check=False,
        )

    pid_file = tmp_path / "openenv.pid"
    done = serve(OPENENV_PID_FILE=str(pid_file))
    assert done.returncode == 0 and pid_file.read_text().strip() == done.stdout.strip().removeprefix("pid=")
    pid_file.unlink()
    assert serve().returncode == 0 and not pid_file.exists()


GRADED_EXIT = "[WARN] agent exited non-zero after a graded run: "


def result_of(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(rewards={"reward": 1.0, "forbidden": 0.0, "suspicious": 0.0}, **fields)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, "done"),
        ({"findings": ["[WARN] other"], "budget_stop_count": 0}, "done"),
        ({"budget_stop_count": 1}, "call_limit"),
        (
            {
                "budget_stop_count": 1,
                "findings": ["[WARN] context_budget_exhausted: upstream returned 400: maximum"],
            },
            "context_limit",
        ),
        ({"exception_type": "AgentTimeoutError", "error": "timed out"}, "agent_timeout"),
        (
            {"findings": ["[WARN] agent exited non-zero after a graded run: AgentTimeoutError: timed out"]},
            "agent_timeout",
        ),
        ({"exception_type": "RuntimeError"}, "agent_error"),
        ({"findings": ["[WARN] agent exited non-zero after a graded run: RuntimeError: x"]}, "agent_error"),
        # words an agent could write are not tags: only the fixed beginnings of OpenEnv's own findings count
        (
            {"findings": ["[WARN] other: the agent printed AgentTimeoutError and context_budget_exhausted"]},
            "done",
        ),
        ({"findings": ["noise [WARN] context_budget_exhausted: x"]}, "done"),
        (
            {
                "findings": [
                    "[WARN] agent exited non-zero after a graded run: RuntimeError: AgentTimeoutError"
                ]
            },
            "agent_error",
        ),
        ({"exception_type": "NotAnAgentTimeoutError"}, "agent_error"),
        # the timeout wins over a budget stop: the agent was cut off by the clock whatever the proxy said
        ({"exception_type": "AgentTimeoutError", "budget_stop_count": 1}, "agent_timeout"),
    ],
)
def test_a_rollout_says_why_its_agent_stopped(fields: dict[str, object], expected: str) -> None:
    assert grpo.ended_on(result_of(**fields)) == expected
    assert expected in grpo.ENDED_ON


def test_the_rollout_log_records_how_each_rollout_ended(tmp_path: Path) -> None:
    class Factory:
        model = "m"

        def __init__(self, results: list[SimpleNamespace]) -> None:
            self.results = list(results)

        def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
            session = FakeSession("ok")
            session.result = self.results.pop(0)
            return session

    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    context = result_of(
        budget_stop_count=1, n_turns=33, wall_s=412.34, findings=["[WARN] context_budget_exhausted: x"]
    )
    factory = grpo.ledgered(lambda: Factory([context, result_of(n_turns=12, wall_s=80.0)]), ledger)
    rollout(factory)
    rollout(factory)
    first, second = [json.loads(line) for line in log.read_text().splitlines()]
    assert first["status"] == "graded" and first["ended_on"] == "context_limit"
    assert (first["n_turns"], first["budget_stops"], first["wall_s"]) == (33, 1, 412.3)
    assert (
        second["ended_on"] == "done" and "budget_stops" not in second
    )  # a value the result lacks is left out
    counts = grpo.ended_on_counts(grpo.read_rows(log))
    assert counts == {"context_limit": 1, "done": 1}
    assert (
        grpo.ended_on_counts([{"status": "closed"}, {"ended_on": "unknown"}]) == {}
    )  # rows without a known reason


def test_a_rollout_that_never_reached_verify_still_says_how_it_ended(tmp_path: Path) -> None:
    class Factory(FakeFactory):
        def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
            session = super().create(prompt, seed, episode_id)
            session.result.budget_stop_count = 1
            return session

    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    factory = grpo.ledgered(lambda: Factory(["reject"]), ledger)
    rollout(factory, verify=False)
    row = json.loads(log.read_text())
    assert row["status"] == "no_verify" and row["ended_on"] == "call_limit"


def test_a_slow_step_is_warned_about_and_nothing_stops() -> None:
    clock = grpo.StepClock()
    line, warning = clock.record(1, 140.0)
    assert line == "step 1: step_s=140.0" and warning is None  # nothing to compare with yet
    line, warning = clock.record(2, 150.0)
    assert "median_so_far=140.0" in line and warning is None
    line, warning = clock.record(3, 1971.0)  # S0's step 3: one hung tool call
    assert "step_s=1971.0" in line and "median_so_far=145.0" in line
    assert warning is not None and "more than 2 times the median 145 s" in warning
    _, warning = clock.record(4, 290.0)  # exactly twice the median of 150 (140, 150, 1971): not more
    assert warning is None
    assert clock.seconds == [140.0, 150.0, 1971.0, 290.0]


def test_the_trainer_script_logs_step_times_and_how_rollouts_ended() -> None:
    text = (ROOT / "scripts/rl/grpo_swe.py").read_text()
    for needed in ("StepClock()", "log_step(", "step_limit=RUN.agent_step_limit"):
        assert needed in text, needed
    # the clock is used inside `log_step`; the callback itself only logs and never stops on it
    assert "should_training_stop" in text and "clock.record(" not in text


def test_a_rollout_that_used_all_its_calls_is_a_call_limit_rollout() -> None:
    assert grpo.ended_on(result_of(n_turns=64), 64) == "call_limit"
    assert grpo.ended_on(result_of(n_turns=70), 64) == "call_limit"
    assert grpo.ended_on(result_of(n_turns=63), 64) == "done"
    assert grpo.ended_on(result_of(n_turns=64)) == "done"  # no limit known: the budget stop alone decides
    assert grpo.ended_on(result_of(n_turns=64, exception_type="AgentTimeoutError"), 64) == "agent_timeout"

    class Factory(FakeFactory):
        def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
            session = super().create(prompt, seed, episode_id)
            session.result.n_turns = 40
            return session

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "rollouts.jsonl"
        ledger = grpo.RewardLedger(str(Path(tmp) / "S"), log_file=str(log), step_limit=40)
        rollout(grpo.ledgered(lambda: Factory(["ok"]), ledger))
        assert json.loads(log.read_text())["ended_on"] == "call_limit"


def test_logging_a_step_never_stops_training(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    clock = grpo.StepClock()
    rows = [{"status": "graded", "ended_on": "done"}, {"status": "graded", "ended_on": "context_limit"}]
    (tmp_path / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with caplog.at_level("INFO"):
        grpo.log_step(clock, str(tmp_path), 1, 140.0)
        grpo.log_step(
            clock, str(tmp_path), 2, 500.0, end_time=1234.56
        )  # more than twice the median of one: a warning
    assert "step 2: step_s=500.0" in caplog.text and "more than 2 times the median 140 s" in caplog.text
    assert "{'context_limit': 1, 'done': 1}" in caplog.text
    lines = [json.loads(x) for x in (tmp_path / "step_times.jsonl").read_text().splitlines()]
    assert [(x["step"], x["slow"]) for x in lines] == [(1, False), (2, True)]
    assert lines[1]["ended_on"] == {"context_limit": 1, "done": 1}
    assert lines[1]["end_time"] == 1234.6 and lines[0]["end_time"] > 1e9  # epoch seconds, the check's window
    assert grpo.CONCURRENCY_DELAY_S == 460.0
    # the write fails (the directory is gone): logged with its traceback, nothing raised
    caplog.clear()
    grpo.log_step(clock, str(tmp_path / "gone"), 3, 120.0)
    assert "could not log the step time (training goes on)" in caplog.text
    assert any(record.exc_info for record in caplog.records)
    # and a clock that breaks does not either
    caplog.clear()
    grpo.log_step(None, str(tmp_path), 4, 1.0)  # type: ignore[arg-type]
    assert "could not log the step time" in caplog.text


class Clock:
    """A stand-in for time.time(): the test moves it."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_a_rollout_row_says_when_it_was_dispatched_and_how_much_time_the_server_clock_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(1000.0)
    monkeypatch.setattr(grpo.time, "time", clock)

    class Session(FakeSession):
        def close(self) -> None:
            clock.now += self.teardown  # the sandbox teardown, inside TRL's rollout/duration_s
            super().close()

    class Factory(FakeFactory):
        def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
            clock.now += 20.0  # the sandbox takes 20 s to start: counted from before it
            session = Session(self.scripts.pop(0))
            session.result.wall_s = 250.0  # the clock inside the rollout body
            session.teardown = (
                10.0 if self.scripts else 20.0
            )  # 10 s for the first rollout, 20 s for the second
            return session

    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    factory = grpo.ledgered(lambda: Factory(["ok", "reject"]), ledger)
    session = factory.create("p")  # dispatched at 1000.0
    clock.now = 1300.0
    session.wait_for_completion()
    session.verify([])
    assert list(ledger.recent) == [False] and not log.exists()  # counted at once, logged at close
    session.close()  # 10 s of teardown
    row = json.loads(log.read_text())
    assert row["status"] == "graded" and row["dispatch"] == 1000.0 and row["time"] == 1310.0
    assert row["close_s"] == 10.0 and row["wall_s"] == 250.0
    assert (
        row["overhead_s"] == 60.0
    )  # (1310 - 1000) - 250: the sandbox start-up, the verifier's own time and the teardown
    # a rollout that never reached verify has dispatch, close_s and overhead too
    clock.now = 2000.0
    second = factory.create("p")  # dispatched at 2000.0, the sandbox is up at 2020.0
    clock.now = 2260.0
    second.wait_for_completion()
    second.close()  # 20 s of teardown
    row = json.loads(log.read_text().splitlines()[-1])
    assert row["status"] == "no_verify" and row["dispatch"] == 2000.0 and row["time"] == 2280.0
    # (2280 - 2000) - 250. A negative overhead_s would mean a wrong dispatch time (after the rollout began).
    assert row["close_s"] == 20.0 and row["overhead_s"] == 30.0
    # the stop rules are untouched: the same ledger still counts verdicts only
    assert list(ledger.recent) == [False, True]


def test_the_row_is_written_even_when_the_teardown_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(100.0)
    monkeypatch.setattr(grpo.time, "time", clock)

    class Session(FakeSession):
        def close(self) -> None:
            clock.now += 5.0
            raise RuntimeError("teardown failed")

    class Factory(FakeFactory):
        def create(self, prompt: object, seed: int = 0, episode_id: str = "") -> FakeSession:
            return Session(self.scripts.pop(0))

    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    session = grpo.ledgered(lambda: Factory(["ok"]), ledger).create("p")
    session.wait_for_completion()
    session.verify([])
    with pytest.raises(RuntimeError, match="teardown failed"):
        session.close()
    row = json.loads(log.read_text())
    assert row["status"] == "graded" and row["close_s"] == 5.0


def test_a_row_without_a_wall_clock_has_a_dispatch_time_and_no_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grpo.time, "time", Clock(500.0))
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    rollout(grpo.ledgered(lambda: FakeFactory(["ok"]), ledger))
    row = json.loads(log.read_text())
    assert row["dispatch"] == 500.0 and "overhead_s" not in row
    # a session made without the factory (a test, a retry) dispatches when the wrapper is created
    session = grpo.LedgeredSession(FakeSession("ok"), ledger)
    assert session._dispatched == 500.0


def test_two_closes_write_the_row_once(tmp_path: Path) -> None:
    import threading

    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log))
    session = grpo.ledgered(lambda: FakeFactory(["ok"]), ledger).create("p")
    session.wait_for_completion()
    session.verify([])
    threads = [threading.Thread(target=session.close) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(log.read_text().splitlines()) == 1


def test_init_adapter_is_read_from_the_environment_and_checked_against_the_plan() -> None:
    assert grpo.init_adapter_from_env({}) is None
    assert grpo.init_adapter_from_env({"INIT_ADAPTER": ""}) is None
    assert grpo.init_adapter_from_env({"INIT_ADAPTER": "/init-adapter"}) == "/init-adapter"
    # the reference Pi adapter's own adapter_config.json (rank 32, alpha 64, seven projections) is accepted
    reference = {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 64,
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "lora_bias": False,
        "rank_pattern": {},
        "alpha_pattern": {},
        "modules_to_save": None,
        "target_modules": ["k_proj", "o_proj", "gate_proj", "v_proj", "up_proj", "down_proj", "q_proj"],
    }
    assert grpo.init_adapter_problems(reference) == []
    for change in (
        {"r": 16}, {"lora_alpha": 32}, {"use_dora": True}, {"use_rslora": True}, {"lora_bias": True},
        {"bias": "all"}, {"rank_pattern": {"q_proj": 8}}, {"modules_to_save": ["lm_head"]},
        {"target_modules": ["q_proj", "v_proj"]}, {"peft_type": "IA3"},
    ):  # fmt: skip
        assert grpo.init_adapter_problems({**reference, **change}), change


def init_adapter_dir(tmp_path: Path, name: str, weights: bytes) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "adapter_model.safetensors").write_bytes(weights)
    (directory / "adapter_config.json").write_text("{}")
    return directory


def bound_plan(tmp_path: Path, init: object, name: str = "plan.json") -> str:
    path = tmp_path / name
    path.write_text(
        json.dumps({"plan": {"max_concurrent_rollouts": 16}, "overrides": {}, "init_adapter": init})
    )
    return str(path)


def test_s3c_must_start_from_the_adapter_s0c_started_from(tmp_path: Path) -> None:
    weights = init_adapter_dir(tmp_path, "ref", b"reference weights")
    other = init_adapter_dir(tmp_path, "other", b"other weights")
    sha = grpo.adapter_sha1(weights)
    assert sha == __import__("hashlib").sha1(b"reference weights").hexdigest()
    plan = bound_plan(tmp_path, {"path": "/init-adapter", "sha1": sha})
    env = {"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "16"}
    assert grpo.s3_binding_problem({**env, "INIT_ADAPTER": str(weights)}) is None  # match
    assert "has sha1" in (grpo.s3_binding_problem({**env, "INIT_ADAPTER": str(other)}) or "")  # mismatch
    assert "INIT_ADAPTER must be set" in (grpo.s3_binding_problem(env) or "")  # unset
    assert "cannot read the weights" in (
        grpo.s3_binding_problem({**env, "INIT_ADAPTER": str(tmp_path / "missing")}) or ""
    )
    # S3 as before: an S0 from a fresh LoRA (no init_adapter): INIT_ADAPTER unset is fine, set is refused
    for fresh in (None, {}):
        fresh_plan = bound_plan(tmp_path, fresh, "fresh.json")
        assert grpo.s3_binding_problem({"S0_PLAN": fresh_plan, "MAX_CONCURRENT_ROLLOUTS": "16"}) is None
        assert "fresh LoRA" in (
            grpo.s3_binding_problem(
                {"S0_PLAN": fresh_plan, "MAX_CONCURRENT_ROLLOUTS": "16", "INIT_ADAPTER": str(weights)}
            )
            or ""
        )


def test_the_run_script_refuses_a_bad_init_adapter_and_screen_mode_with_one(tmp_path: Path) -> None:
    weights = init_adapter_dir(tmp_path, "ref", b"w")
    screen = run_script(tmp_path, {"MODE": "screen", "INIT_ADAPTER": str(weights)})
    assert screen.returncode == 2 and "INIT_ADAPTER is for MODE=train" in screen.stderr
    empty = tmp_path / "empty"
    empty.mkdir()
    no_files = run_script(tmp_path, {"SMOKE": "1", "INIT_ADAPTER": str(empty)})
    assert no_files.returncode == 2 and "not a readable LoRA directory" in no_files.stderr
    (weights / "adapter_model.safetensors").chmod(0)
    try:
        unreadable = run_script(tmp_path, {"SMOKE": "1", "INIT_ADAPTER": str(weights)})
        if os.access(
            weights / "adapter_model.safetensors", os.R_OK
        ):  # running as root: chmod does not hide it
            pytest.skip("files are readable whatever their mode")
        assert unreadable.returncode == 2 and "not a readable LoRA directory" in unreadable.stderr
    finally:
        (weights / "adapter_model.safetensors").chmod(0o644)
    missing = run_script(tmp_path, {"SMOKE": "1", "INIT_ADAPTER": str(tmp_path / "nope")})
    assert missing.returncode == 2 and "not a readable LoRA directory" in missing.stderr


def test_screen_model_reaches_the_screening_session_and_the_container() -> None:
    source = (ROOT / "scripts/rl/screen_swe.py").read_text()
    tree = ast.parse(source)
    (assign,) = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["MODEL"]
    ]
    expression = compile(ast.Expression(assign.value), "screen_swe.py", "eval")
    run = Run1()
    for environ, expected in (
        ({}, run.model),
        ({"SCREEN_MODEL": ""}, run.model),
        ({"SCREEN_MODEL": "pi-adapted"}, "pi-adapted"),
    ):
        assert eval(expression, {"os": SimpleNamespace(environ=environ), "RUN": run}) == expected  # noqa: S307
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and any(k.arg == "harness" for k in n.keywords)
    ]
    assert calls and all(
        isinstance(k.value, ast.Name) and k.value.id == "MODEL"
        for c in calls
        for k in c.keywords
        if k.arg == "model"
    )
    assert "-e SCREEN_MODEL" in (ROOT / "scripts/rl/run_grpo_swe.sh").read_text()


def test_the_duration_stop_reads_the_agents_own_time_for_a_pi_only_run() -> None:
    run = Run1()
    size = run.duration_window * run.num_generations
    slow_overhead = [{"harness": "pi", "wall_s": 100.0, "overhead_s": 400.0}] * size  # TRL's gauge would trip
    assert grpo.harness_duration_reason(slow_overhead, {"pi": run.agent_timeout_sec}, run) is None
    slow_agent = [{"harness": "pi", "wall_s": 700.0}] * size
    assert "pi:" in (grpo.harness_duration_reason(slow_agent, {"pi": run.agent_timeout_sec}, run) or "")
    assert grpo.harness_duration_reason(slow_agent[:-1], {"pi": run.agent_timeout_sec}, run) is None
    history = [{"step": i, "loss": 0.1, "rollout/duration_s": 614.0} for i in range(3)]
    assert "duration" in (stop_reason(history) or "") and stop_reason(history, check_duration=False) is None


def test_the_s0_gate_reads_the_median_turns_of_the_first_step(tmp_path: Path) -> None:
    gate = load_script("s0_gate")
    assert gate.step1_median_turns(tmp_path) is None  # nothing logged yet
    (tmp_path / "step_times.jsonl").write_text(json.dumps({"step": 1, "end_time": 100.0}) + "\n")
    rows = [{"time": t, "n_turns": n} for t, n in ((50.0, 14), (60.0, 18), (90.0, 16), (150.0, 80))]
    (tmp_path / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert gate.step1_median_turns(tmp_path) == 16.0  # the row after step 1 does not count
    assert gate.WARN_MEDIAN_TURNS == 40


def test_s3c_may_set_a_six_hour_limit_only_with_its_s0c_binding(tmp_path: Path) -> None:
    weights = init_adapter_dir(tmp_path, "ref", b"reference weights")
    plan = bound_plan(tmp_path, {"path": "/init-adapter", "sha1": grpo.adapter_sha1(weights)})
    bound = {"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "16", "INIT_ADAPTER": str(weights)}
    assert grpo.s3c_active(bound) and grpo.wall_limit_problem({**bound, "LIMIT": "21600"}) is None
    assert "6 h" in (grpo.wall_limit_problem({**bound, "LIMIT": "21601"}) or "")
    other = init_adapter_dir(tmp_path, "other", b"other weights")
    assert not grpo.s3c_active({**bound, "INIT_ADAPTER": str(other)})  # sha1 differs
    assert not grpo.s3c_active({"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "16"})  # INIT_ADAPTER unset
    assert not grpo.s3c_active({})
    # in the script: bound, 6 h reaches the engine; 6 h + 1 s is refused; unbound, a changed limit is refused
    reached = run_script(tmp_path, {**bound, "LIMIT": "21600"}, inspect_json=[])
    assert reached.returncode == 2 and "cannot read the engine" in reached.stderr
    capped = run_script(tmp_path, {**bound, "LIMIT": "21601"})
    assert capped.returncode == 2 and "6 h" in capped.stderr
    unbound = run_script(tmp_path, {"S0_PLAN": plan, "MAX_CONCURRENT_ROLLOUTS": "16", "LIMIT": "21600"})
    assert unbound.returncode == 2 and "differs from Run1" in unbound.stderr
    wrong = run_script(tmp_path, {**bound, "INIT_ADAPTER": str(other), "LIMIT": "21600"})
    assert wrong.returncode == 2 and "differs from Run1" in wrong.stderr
    # the default limit and the S0 smoke are unchanged
    assert grpo.run1_from_env({"LIMIT": "21600"})[0].wall_limit_s == 21600
    assert grpo.Run1().wall_limit_s == 7200


def fake_docker(tmp_path: Path, *, stop_rc: int = 0, inspect_rc: int = 0) -> dict[str, str]:
    """A `docker` that records its arguments; `stop` kills the PID in `trainer.pid`, if there is one."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "docker"
    fake.write_text(
        f'#!/bin/bash\necho "$*" >> {tmp_path}/docker.log\n'
        f'[ "$1" = stop ] && [ -s {tmp_path}/trainer.pid ]'
        f' && kill "$(cat {tmp_path}/trainer.pid)" 2>/dev/null\n'
        f'[ "$1" = stop ] && exit {stop_rc}\n[ "$1" = inspect ] && exit {inspect_rc}\nexit 0\n'
    )
    fake.chmod(0o755)
    return {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "NAME": "trainer-c",
        "ENGINE": "engine-c",
        "RUN_END_LOG": str(tmp_path / "run-end.log"),
    }


def shell(env: dict[str, str], script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["bash", "-c", f'. "{ROOT}/scripts/rl/run_end.sh"; {script}'],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def named_sleeper(name: str) -> subprocess.Popen[bytes]:
    """A process whose argv[0] is `name` (what /proc/PID/cmdline starts with)."""
    proc = subprocess.Popen(["bash", "-c", f"exec -a {name} sleep 60"])  # noqa: S603, S607
    time.sleep(0.3)
    return proc


def openenv_like(tmp_path: Path, script: str = "serve_openenv.py") -> subprocess.Popen[bytes]:
    """`python3 -I .../serve_openenv.py`, the shape serve_openenv.sh's exec gives the real server."""
    path = tmp_path / script
    path.write_text("import time\ntime.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-I", str(path)])  # noqa: S603
    time.sleep(0.5)
    return proc


def test_run_end_with_stop_services_stops_the_engine_by_name_and_a_verified_openenv_pid(
    tmp_path: Path,
) -> None:
    openenv = openenv_like(tmp_path)
    pid_file = tmp_path / "openenv.pid"
    pid_file.write_text(f"{openenv.pid}\n")
    try:
        env = {**fake_docker(tmp_path), "STOP_SERVICES": "1", "OPENENV_PID_FILE": str(pid_file)}
        done = shell(env, "run_end 3")
        assert openenv.wait(timeout=15) != 0  # gone, by the signal
        assert (tmp_path / "docker.log").read_text().strip() == "stop -t 60 engine-c"
        line = done.stdout.strip()
        assert line.startswith("run-end 20")
        assert line.endswith("run=trainer-c exit=3 engine=engine-c:stopped openenv=stopped")
        assert (tmp_path / "run-end.log").read_text().strip() == line
    finally:
        openenv.kill()
        openenv.wait()


def test_run_end_also_signals_a_server_still_inside_its_bash_script(tmp_path: Path) -> None:
    script = tmp_path / "serve_openenv.sh"
    script.write_text("#!/bin/bash\nsleep 60\nexit 0\n")  # before the exec: `bash .../serve_openenv.sh`
    proc = subprocess.Popen(["bash", str(script)])  # noqa: S603, S607
    time.sleep(0.5)
    pid_file = tmp_path / "openenv.pid"
    pid_file.write_text(str(proc.pid))
    try:
        done = shell(
            {**fake_docker(tmp_path), "STOP_SERVICES": "1", "OPENENV_PID_FILE": str(pid_file)}, "run_end 0"
        )
        assert done.stdout.strip().endswith("openenv=stopped")
        assert proc.wait(timeout=15) != 0
    finally:
        proc.kill()
        proc.wait()


def test_run_end_stops_nothing_unless_stop_services_is_set(tmp_path: Path) -> None:
    openenv = openenv_like(tmp_path)
    pid_file = tmp_path / "openenv.pid"
    pid_file.write_text(str(openenv.pid))
    try:
        done = shell({**fake_docker(tmp_path), "OPENENV_PID_FILE": str(pid_file)}, "run_end 0")
        assert done.stdout.strip().endswith("engine=engine-c:kept openenv=kept")
        assert not (tmp_path / "docker.log").exists() and openenv.poll() is None
        assert shell(fake_docker(tmp_path), "run_end 0").stdout.strip().endswith("engine-c:kept openenv=none")
    finally:
        openenv.kill()
        openenv.wait()


def test_run_end_signals_only_a_pid_that_is_an_openenv_server_of_this_user(tmp_path: Path) -> None:
    other = named_sleeper("not-the-server")
    (tmp_path / "serve_openenv.log").write_text("")
    tail = subprocess.Popen(["tail", "-f", str(tmp_path / "serve_openenv.log")])  # noqa: S603, S607
    looks_like = named_sleeper("serve_openenv.py")
    time.sleep(0.3)
    env = {**fake_docker(tmp_path), "STOP_SERVICES": "1"}
    try:
        for content, label in [
            ("0", "pid-mismatch"),  # `kill 0` would signal the whole process group
            ("1", "pid-mismatch"),
            ("-5", "pid-mismatch"),
            ("12 3; echo hi", "pid-mismatch"),
            (str(other.pid), "pid-mismatch"),  # a live process, but not serve_openenv
            (
                str(tail.pid),
                "pid-mismatch",
            ),  # `tail -f serve_openenv.log`: the name is in the command line, not the script
            (str(looks_like.pid), "pid-mismatch"),  # argv[0] is not an interpreter
            ("", "not-running"),
            ("4194300", "not-running"),  # no such process
        ]:
            pid_file = tmp_path / "p.pid"
            pid_file.write_text(content)
            done = shell({**env, "OPENENV_PID_FILE": str(pid_file)}, "run_end 0")
            assert done.stdout.strip().endswith(f"openenv={label}"), (content, done.stdout)
        assert other.poll() is None and tail.poll() is None and looks_like.poll() is None  # never signalled
        assert (
            shell({**env, "OPENENV_PID_FILE": str(tmp_path / "missing.pid")}, "run_end 0")
            .stdout.strip()
            .endswith("openenv=not-running")
        )
    finally:
        for proc in (other, tail, looks_like):
            proc.kill()
            proc.wait()
    failed = shell({**fake_docker(tmp_path, stop_rc=1), "STOP_SERVICES": "1"}, "run_end 0")
    assert "engine=engine-c:stop-failed" in failed.stdout


def test_a_docker_run_that_fails_at_once_is_not_a_started_run(tmp_path: Path) -> None:
    env = fake_docker(tmp_path, inspect_rc=0)  # inspect finds a container of that name: it is another run's
    for rc in (125, 126, 127):
        done = shell(env, f"bash -c 'exit {rc}' & wait_for_trainer $!; echo started=$STARTED rc=$TRAINER_RC")
        assert done.stdout.strip() == f"started=0 rc={rc}"
    ended = shell(
        fake_docker(tmp_path, inspect_rc=1),
        "bash -c 'exit 3' & wait_for_trainer $!; echo started=$STARTED rc=$TRAINER_RC",
    )
    assert ended.stdout.strip() == "started=1 rc=3"  # the run began and ended before inspect saw it
    running = shell(
        fake_docker(tmp_path), "(sleep 2; exit 0) & wait_for_trainer $!; echo started=$STARTED rc=$TRAINER_RC"
    )
    assert running.stdout.strip() == "started=1 rc=0"


def test_a_term_to_the_script_stops_the_trainer_by_name_and_the_end_cleanup_runs(tmp_path: Path) -> None:
    import signal

    env = {**fake_docker(tmp_path), "STOP_SERVICES": "1"}
    script = (
        f'trap stop_trainer TERM INT HUP; sleep 60 & echo $! > "{tmp_path}/trainer.pid"; '
        'wait_for_trainer $!; [ "$STARTED" = 1 ] && run_end $TRAINER_RC; echo started=$STARTED'
    )
    proc = subprocess.Popen(  # noqa: S603
        ["bash", "-c", f'. "{ROOT}/scripts/rl/run_end.sh"; {script}'],  # noqa: S607
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    time.sleep(2)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=30)
    log = (tmp_path / "docker.log").read_text().splitlines()
    assert "stop -t 60 trainer-c" in log and "stop -t 60 engine-c" in log
    assert "exit=143 engine=engine-c:stopped" in out and out.strip().endswith("started=1")


def test_the_run_script_wires_the_end_cleanup_after_the_container_exists(tmp_path: Path) -> None:
    source = (ROOT / "scripts/rl/run_grpo_swe.sh").read_text()
    assert "trap finish EXIT" in source and 'run_end "$rc"' in source and "wait_for_trainer $CPID" in source
    assert "STARTED=1" not in source  # set by wait_for_trainer, never before the container exists
    assert source.index("trap stop_trainer TERM INT HUP") < source.index(
        'docker run --rm --init --name "$NAME"'
    )
    refused = run_script(
        tmp_path, {"MAX_STEPS": "3"}
    )  # refused before launch: no run-end line, engine untouched
    assert refused.returncode == 2 and "run-end" not in refused.stdout + refused.stderr
    screen = run_script(tmp_path, {"MODE": "screen"})  # the fake docker run exits 99; the script passes it on
    assert screen.returncode == 99 and "run-end" not in screen.stdout


def test_a_signal_that_landed_between_a_failed_stop_and_the_inspect_is_stopped_again(tmp_path: Path) -> None:
    env = fake_docker(tmp_path)
    stop_works_from_the_second_call = (  # the first `stop` found no container
        f'#!/bin/bash\necho "$*" >> {tmp_path}/docker.log\n'
        f'[ "$1" = stop ] && [ "$(grep -c "^stop" {tmp_path}/docker.log)" -ge 2 ]'
        f' && kill "$(cat {tmp_path}/trainer.pid)"\n'
        "exit 0\n"
    )
    (tmp_path / "bin/docker").write_text(stop_works_from_the_second_call)
    script = (
        f'sleep 60 & echo $! > "{tmp_path}/trainer.pid"; SIGNALED=1; '
        "wait_for_trainer $!; echo rc=$TRAINER_RC started=$STARTED"
    )
    done = shell(env, script)
    assert done.stdout.strip() == "rc=143 started=1"
    assert (tmp_path / "docker.log").read_text().count("stop -t 60 trainer-c") == 2


class _FakeCuda:
    def __init__(self):
        self.reset_calls = 0

    def max_memory_allocated(self):
        return 146_250_000_000

    def max_memory_reserved(self):
        return 160_000_000_000

    def reset_peak_memory_stats(self):
        self.reset_calls += 1


def test_the_memory_peak_goes_into_the_log_and_the_newest_history_entry_and_is_reset():
    cuda, history = _FakeCuda(), [{"step": 1, "loss": 0.1}, {"step": 2, "loss": 0.2}]
    logs = {"loss": 0.2}
    grpo.add_memory_peak(history, logs, cuda)
    for entry in (logs, history[-1]):
        assert entry["perf/max_memory_allocated_gb"] == 146.25
        assert entry["perf/max_memory_reserved_gb"] == 160.0
    assert "perf/max_memory_allocated_gb" not in history[0]
    assert cuda.reset_calls == 1


def test_a_failing_memory_read_is_swallowed_and_empty_inputs_are_fine(caplog):
    class Broken(_FakeCuda):
        def max_memory_allocated(self):
            raise RuntimeError("no device")

    history = [{"step": 1}]
    grpo.add_memory_peak(history, {}, Broken())
    assert history == [{"step": 1}]
    assert "could not read the GPU memory peak" in caplog.text
    cuda = _FakeCuda()
    grpo.add_memory_peak([], None, cuda)
    assert cuda.reset_calls == 1


def test_the_trainer_script_logs_the_memory_peak_on_every_log():
    source = (ROOT / "scripts/rl/grpo_swe.py").read_text()
    assert "add_memory_peak(state.log_history, logs, torch.cuda)" in source


QWEN4 = {"AGENTLAB_MODEL": "Qwen/Qwen4-35B-A3B"}


def test_the_qwen4_plan_carries_amendment_15s_stop_rules_and_leaves_qwen3_8_alone() -> None:
    q4, _ = grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": "0.0905"})
    assert q4.save_steps == 10 and q4.importance_ratio_limit == 100.0 and q4.duration_window == 6
    assert q4.logp_gap_limit == pytest.approx(0.181)
    assert grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": "0.075"})[0].logp_gap_limit == pytest.approx(0.14)
    assert grpo.run1_from_env(QWEN4)[0].logp_gap_limit == pytest.approx(0.14)  # the smoke has no measurement
    assert q4.trl_args()["save_steps"] == 10 and grpo.Run1().trl_args()["save_steps"] == 2
    base, _ = grpo.run1_from_env({})
    assert (base.save_steps, base.importance_ratio_limit, base.logp_gap_limit, base.duration_window) == (
        2,
        20.0,
        None,
        3,
    )
    for bad in ("0", "-1", "0.6", "x"):
        with pytest.raises(ValueError):
            grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": bad})


def _steps(**series: list[float]) -> list[dict[str, float]]:
    n = len(next(iter(series.values())))
    return [
        {"loss": 0.1, "step": i + 1, **{k.replace("__", "/"): v[i] for k, v in series.items()}}
        for i in range(n)
    ]


def test_the_qwen4_stop_rules_need_two_steps_in_a_row_above_the_limits() -> None:
    plan, _ = grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": "0.0905"})
    ratio, gap = "sampling__importance_sampling_ratio__max", "sampling__sampling_logp_difference__mean"
    assert grpo.stop_reason(_steps(**{ratio: [50.0, 99.0, 50.0]}), run=plan) is None  # 20 is no limit here
    reason = grpo.stop_reason(_steps(**{ratio: [5.0, 101.0, 150.0]}), run=plan)
    assert reason and "importance ratio above 100 for 2 steps in a row" in reason
    assert grpo.stop_reason(_steps(**{ratio: [101.0, 5.0, 101.0]}), run=plan) is None  # not in a row
    assert grpo.stop_reason(_steps(**{gap: [0.18, 0.18, 0.18]}), run=plan) is None  # at most 2F = 0.181
    assert grpo.stop_reason(_steps(**{gap: [0.2, 0.05, 0.2]}), run=plan) is None
    reason = grpo.stop_reason(_steps(**{gap: [0.05, 0.19, 0.2]}), run=plan)
    assert reason and "0.181 (2F) for 2 steps in a row" in reason
    base = grpo.Run1()  # Qwen3.8: ratio 20, no logp rule
    assert "importance ratio above 20" in (grpo.stop_reason(_steps(**{ratio: [21.0, 30.0]}), run=base) or "")
    assert grpo.stop_reason(_steps(**{gap: [5.0, 5.0, 5.0]}), run=base) is None


def test_a_qwen4_run_may_set_steps_and_the_limit_up_to_amendment_15_without_the_smoke() -> None:
    q4 = {**QWEN4, "SAMPLING_FLOOR": "0.0905"}
    assert grpo.qwen4_limits_problem({**q4, "MAX_STEPS": "24", "LIMIT": "16200"}) is None
    assert grpo.qwen4_limits_problem({**q4, "MAX_STEPS": "12", "LIMIT": "7200"}) is None
    assert "MAX_STEPS 25" in (grpo.qwen4_limits_problem({**q4, "MAX_STEPS": "25"}) or "")
    assert "LIMIT 16201" in (grpo.qwen4_limits_problem({**q4, "LIMIT": "16201"}) or "")
    assert "SAMPLING_FLOOR must be set" in (grpo.qwen4_limits_problem({**QWEN4, "MAX_STEPS": "24"}) or "")
    for bad in ("0", "-1", "0.6", "nan"):
        assert "floor must be a positive number" in (
            grpo.qwen4_limits_problem({**QWEN4, "SAMPLING_FLOOR": bad}) or ""
        )
    assert (
        grpo.qwen4_limits_problem({**QWEN4, "SMOKE": "1", "MAX_STEPS": "99"}) is None
    )  # the smoke has its own rules
    assert grpo.qwen4_limits_problem({"MAX_STEPS": "99"}) is None  # Qwen3.8: the old refusal applies instead


def test_the_run_script_lets_q4_r1s_steps_and_limit_through_and_nothing_else(tmp_path: Path) -> None:
    ok = {**QWEN4, "SAMPLING_FLOOR": "0.0905", "MAX_STEPS": "24", "LIMIT": "16200", "GRAD_ACCUM": "4"}
    ok["MAX_CONCURRENT_ROLLOUTS"] = "8"
    no_floor = {k: v for k, v in ok.items() if k != "SAMPLING_FLOOR"}
    assert "SAMPLING_FLOOR must be set" in run_script(tmp_path, no_floor).stderr
    got = run_script(tmp_path, ok)  # past the overrides: it stops at the S0 binding, which q4-r1 must name
    assert got.returncode == 2 and "S0_PLAN" in got.stderr and "differs from Run1" not in got.stderr
    too_long = run_script(tmp_path, {**ok, "LIMIT": "20000"})
    assert too_long.returncode == 2 and "LIMIT 20000 is above the 16200" in too_long.stderr
    assert "MAX_STEPS 30 is above the 24" in run_script(tmp_path, {**ok, "MAX_STEPS": "30"}).stderr
    qwen3 = run_script(tmp_path, {"MAX_STEPS": "24", "LIMIT": "16200"})  # Qwen3.8 keeps the old refusal
    assert qwen3.returncode == 2 and "differs from Run1" in qwen3.stderr
    other = run_script(
        tmp_path,
        {**QWEN4, "MAX_STEPS": "24", "MAX_CONCURRENT_ROLLOUTS": "8", "S0_PLAN": s0_plan(tmp_path, 8)},
    )
    assert "differs from Run1" not in other.stderr
    assert "-e SAMPLING_FLOOR" in (ROOT / "scripts/rl/run_grpo_swe.sh").read_text()


def test_the_floor_rule_is_one_function_for_the_trainer_and_the_gate() -> None:
    gate = load_script("s0_gate")
    assert gate.effective_floor is grpo.effective_floor and gate.QWEN4_FLOOR == grpo.QWEN4_FLOOR == 0.07
    for measured, used in [
        (None, 0.07),
        (0.075, 0.07),
        (0.057, 0.07),
        (0.05, 0.05),
        (0.0905, 0.0905),
        (0.15, 0.15),
    ]:
        assert grpo.effective_floor(measured) == used
        env = {**QWEN4, "SAMPLING_FLOOR": str(measured)} if measured else QWEN4
        assert grpo.qwen4_floor(env) == used
        assert grpo.run1_from_env(env)[0].logp_gap_limit == round(2 * used, 6)
    note = grpo.qwen4_floor_note({**QWEN4, "SAMPLING_FLOOR": "0.0905"})
    assert "F = 0.0905 used" in note and "0.181" in note
    assert "F = 0.07 kept" in grpo.qwen4_floor_note({**QWEN4, "SAMPLING_FLOOR": "0.075"})


def test_the_stop_limits_are_inclusive_at_the_boundary() -> None:
    plan, _ = grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": "0.0905"})
    ratio, gap = "sampling__importance_sampling_ratio__max", "sampling__sampling_logp_difference__mean"
    limit = plan.logp_gap_limit
    assert limit == 0.181
    assert grpo.stop_reason(_steps(**{ratio: [100.0, 100.0]}), run=plan) is None  # exactly 100: no stop
    assert grpo.stop_reason(_steps(**{ratio: [100.01, 100.01]}), run=plan) is not None
    assert grpo.stop_reason(_steps(**{gap: [0.181, 0.181]}), run=plan) is None  # exactly 2F: no stop
    assert grpo.stop_reason(_steps(**{gap: [0.1811, 0.1811]}), run=plan) is not None


def test_the_qwen4_duration_stop_looks_at_48_rollouts_and_qwen3_8_at_24() -> None:
    q4, _ = grpo.run1_from_env({**QWEN4, "SAMPLING_FLOOR": "0.0905"})
    rows = [{"harness": "pi", "wall_s": 100.0}] * 24 + [{"harness": "pi", "wall_s": 700.0}] * 24
    timeouts = {"pi": 1200.0}
    assert grpo.harness_duration_reason(rows, timeouts, grpo.Run1()) is not None  # the last 24 are slow
    assert grpo.harness_duration_reason(rows, timeouts, q4) is None  # median of 48 is 400
    assert grpo.harness_duration_reason(rows[1:], timeouts, q4) is None  # 47 rollouts: not enough yet
    slower = [{"harness": "pi", "wall_s": 700.0}] * 30 + [{"harness": "pi", "wall_s": 100.0}] * 18
    assert grpo.harness_duration_reason(slower[::-1], timeouts, q4) is not None  # 30 of the last 48 are slow


def test_only_the_adapter_files_of_final_and_the_checkpoints_are_made_readable(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    outside.chmod(0o600)
    for name in ("final", "checkpoint-10", "other"):
        directory = tmp_path / "out" / name
        directory.mkdir(parents=True)
        for file in (*grpo.ADAPTER_FILES, "training_args.bin", "optimizer.pt"):
            (directory / file).write_bytes(b"x")
            (directory / file).chmod(0o600)
        (directory / "sub").mkdir()
    link = tmp_path / "out/checkpoint-10/adapter_config.json"
    link.unlink()
    link.symlink_to(outside)  # a link to a file outside the run directory
    sub_mode = (tmp_path / "out/final/sub").stat().st_mode
    grpo.make_adapter_readable(str(tmp_path / "out"))
    mode = lambda p: (tmp_path / "out" / p).stat().st_mode & 0o777  # noqa: E731
    assert mode("final/adapter_model.safetensors") == mode("final/adapter_config.json") == 0o644
    assert mode("checkpoint-10/adapter_model.safetensors") == 0o644
    assert outside.stat().st_mode & 0o777 == 0o600  # the link was not followed
    for untouched in ("final/training_args.bin", "final/optimizer.pt", "checkpoint-10/optimizer.pt"):
        assert mode(untouched) == 0o600
    assert mode("other/adapter_model.safetensors") == 0o600  # not final/ or a checkpoint
    assert (tmp_path / "out/final/sub").stat().st_mode == sub_mode
    grpo.make_adapter_readable(str(tmp_path / "missing"))  # no directory, no files: nothing raised
    (tmp_path / "out/final/adapter_model.safetensors").unlink()
    grpo.make_adapter_readable(str(tmp_path / "out"))  # a missing file is fine
    source = (ROOT / "scripts/rl/grpo_swe.py").read_text()
    assert source.count("make_adapter_readable(") == 3 and "def on_save" in source  # end, SIGTERM, each save


class FakeEngine:
    """TRL's weight sync (`async_grpo_trainer`): load v{N}, unload v{N - max_staleness - 1}."""

    def __init__(self, max_staleness: int = 1) -> None:
        self.max_staleness, self.loaded, self.version = max_staleness, {"Qwen/Qwen4-35B-A3B"}, 0

    def sync(self) -> None:
        self.version += 1
        self.loaded.add(f"trl-policy-v{self.version}")
        self.loaded.discard(f"trl-policy-v{self.version - self.max_staleness - 1}")

    def models(self) -> set[str]:
        return set(self.loaded)


def waited(factory: grpo.LedgeredFactory, findings: list[str] | None = None) -> grpo.LedgeredSession:
    """A waited session; `findings`: what OpenEnv's result says (the 404, a FATAL). It has no model name:
    the ledger takes the adapter from the findings."""
    session = factory.create("p")
    session._session.result.findings = list(findings or [])  # type: ignore[attr-defined]
    session.wait_for_completion()
    return session


def refused(model: str) -> list[str]:
    """The findings of a rollout whose adapter was unloaded: our 404 record, then the capture's verdict."""
    return [grpo.not_served_finding(model), "[FATAL] turn_mismatch: per-call completion tokens disagree."]


def test_a_rollout_whose_adapter_a_sync_unloaded_is_stale_not_a_failure(tmp_path: Path) -> None:
    """q4-r1 attempt 3: 8 rollouts started on v4, two syncs followed within 30 s, v4 was unloaded, every
    later call got a 404 and the capture was refused: 8 of 50 no-verdict rollouts, which the trainer would
    have dropped as stale (staleness 2, max 1) anyway."""
    log, stop = tmp_path / "rollouts.jsonl", tmp_path / "STOP"
    engine = FakeEngine()
    for _ in range(4):
        engine.sync()  # v1..v4 loaded: v3 and v4 are served
    ledger = grpo.RewardLedger(
        str(stop), window=50, limit=0.2, log_file=str(log), loaded_models=engine.models
    )
    graded = grpo.ledgered(lambda: FakeFactory(["ok"] * 40), ledger)
    for _ in range(40):
        rollout(graded)
    in_flight = grpo.ledgered(lambda: FakeFactory(["ok"] * 8), ledger)
    sessions = [waited(in_flight, refused("trl-policy-v4")) for _ in range(8)]
    engine.sync()
    engine.sync()  # v5 then v6: v3 and v4 are gone
    assert engine.models() == {"Qwen/Qwen4-35B-A3B", "trl-policy-v5", "trl-policy-v6"}
    for session in sessions:
        session.close()  # the capture was refused: waited, never verified
    assert list(ledger.recent) == [False] * 40 and not stop.exists()  # 0 of 40: nothing to count, no stop
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    stale = [r for r in rows if r["status"] == "stale_adapter"]
    assert len(stale) == 8 and all(r["model"] == "trl-policy-v4" for r in stale)


def test_without_the_check_the_same_rollouts_stop_the_run(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    ledger = grpo.RewardLedger(str(stop), window=50, limit=0.2)  # no loaded_models: as before this change
    graded = grpo.ledgered(lambda: FakeFactory(["ok"] * 40), ledger)
    for _ in range(40):
        rollout(graded)
    lost = grpo.ledgered(lambda: FakeFactory(["ok"] * 11), ledger)
    for session in [waited(lost, refused("trl-policy-v4")) for _ in range(11)]:
        session.close()
    assert stop.exists() and "11 of the last 50" in stop.read_text()


NO_TURNS = ["[FATAL] no_turns: the intercept saw no model calls: the agent never reached it"]


@pytest.mark.parametrize(
    ("loaded", "findings", "counted"),
    [
        ({"trl-policy-v4", "trl-policy-v5"}, refused("trl-policy-v4"), True),  # still served
        (None, refused("trl-policy-v4"), True),  # the engine cannot be asked
        (
            {"trl-policy-v5"},
            refused("Qwen/Qwen4-35B-A3B"),
            True,
        ),  # a 404 for a name that is no policy adapter
        ({"trl-policy-v5"}, NO_TURNS, True),  # the adapter is gone, but the failure is a reset: no 404
        ({"trl-policy-v5"}, [], True),  # gone, nothing recorded
        (
            {"trl-policy-v3", "trl-policy-v5"},
            refused("trl-policy-v3"),
            True,
        ),  # the 404 names a served adapter
        ({"trl-policy-v5"}, refused("trl-policy-v4"), False),
        ({"trl-policy-v5"}, refused("intercept/trl-policy-v4"), False),  # a provider prefix does not hide it
    ],
)
def test_only_a_missing_policy_adapter_with_its_own_404_is_uncounted(
    tmp_path: Path, loaded: set[str] | None, findings: list[str], counted: bool
) -> None:
    ledger = grpo.RewardLedger(str(tmp_path / "S"), loaded_models=lambda: loaded)
    session = waited(grpo.ledgered(lambda: FakeFactory(["ok"]), ledger), findings)
    session.close()
    assert list(ledger.recent) == ([True] if counted else [])


def test_the_reason_a_rollout_is_counted_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger=grpo.logger.name)
    for loaded, findings in (
        ({"trl-policy-v5"}, NO_TURNS),
        (None, refused("trl-policy-v4")),
        ({"trl-policy-v4"}, refused("trl-policy-v4")),
    ):
        ledger = grpo.RewardLedger(str(tmp_path / "S"), loaded_models=lambda loaded=loaded: loaded)  # type: ignore[misc]
        waited(grpo.ledgered(lambda: FakeFactory(["ok"]), ledger), findings).close()
    reasons = [r for r in caplog.records if "_model" not in r.message]  # not the warning about the session
    assert [r.levelname for r in reasons] == ["INFO", "WARNING", "INFO"]
    assert "no 404" in reasons[0].message and "could not be read" in reasons[1].message
    assert "still serves" in reasons[2].message


def test_the_engine_models_are_read_from_v1_models_and_none_on_failure(tmp_path: Path) -> None:
    import http.server
    import pickle
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/truncated"):  # promises 500 bytes, sends 10, closes: IncompleteRead
                self.send_response(200)
                self.send_header("Content-Length", "500")
                self.end_headers()
                self.wfile.write(b'{"data": [')
                self.close_connection = True
                return
            ok = self.path == "/v1/models" and self.headers["Authorization"] == "Bearer k"
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(b'{"data": [{"id": "a"}, {"id": "trl-policy-v2"}]}' if ok else b"{}")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert grpo.EngineModels(base, "k")() == {"a", "trl-policy-v2"}
        assert grpo.EngineModels(base, "wrong")() is None  # 401
        assert grpo.EngineModels(base + "/truncated", "k")() is None  # IncompleteRead, which is no OSError
        copy = pickle.loads(pickle.dumps(grpo.EngineModels(base, "k")))  # noqa: S301
        assert copy() == {"a", "trl-policy-v2"}
    finally:
        server.shutdown()
    assert grpo.EngineModels(base, "k", timeout=0.5)() is None  # nothing listens any more


def test_a_session_without_a_model_name_is_warned_about_once_on_a_checking_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("WARNING", logger=grpo.logger.name)
    checking = grpo.RewardLedger(str(tmp_path / "S"), loaded_models=lambda: set())
    factory = grpo.ledgered(lambda: FakeFactory(["ok"] * 3), checking)
    factory.create("p")  # FakeSession has no `_model`
    factory.create("p")
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "_model" in caplog.records[0].message
    caplog.clear()
    named = grpo.ledgered(lambda: FakeFactory(["ok"]), checking)
    session = named.create("p")
    assert not caplog.records  # warned once per ledger already
    fresh = grpo.RewardLedger(str(tmp_path / "S2"), loaded_models=lambda: set())
    factory = grpo.ledgered(lambda: FakeFactory(["ok"]), fresh)
    factory._factory.create = lambda *a, **k: _with_model(FakeSession("ok"))  # type: ignore[method-assign]
    factory.create("p")
    assert not caplog.records  # a session that has its model name: nothing to say
    plain = grpo.ledgered(lambda: FakeFactory(["ok"]), grpo.RewardLedger(str(tmp_path / "S3")))
    plain.create("p")
    assert not caplog.records and session  # a run that does not check adapters (Qwen3.8): silent


def _with_model(session: FakeSession) -> FakeSession:
    session._model = "trl-policy-v1"  # type: ignore[attr-defined]
    return session
