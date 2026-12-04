"""Joint Pi + OpenCode GRPO: prompt tag, routing, shares, resume, per-harness ledger and stop windows."""

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_harness_lab.training import grpo, joint
from agent_harness_lab.training.grpo import Run1, StopWindow

ROWS = {
    "pi": [{"prompt": [{"role": "user", "content": f"fix bug {i}"}], "task_index": i} for i in range(6)],
    "opencode-v2": [
        {"prompt": [{"role": "user", "content": f"fix bug {i}"}], "task_index": i} for i in range(6)
    ],
}


class FakeSession:
    def __init__(self, harness: str, reward: float | None = 1.0, **result: Any) -> None:
        self._harness, self._task_index = harness, 0
        self.result = SimpleNamespace(rewards={}, findings=[], n_trainable_tokens=100, **result)
        self.reward = reward

    def wait_for_completion(self, timeout_s: float | None = None) -> int:
        return 0

    def verify(self, *a: Any, **k: Any) -> Any:
        return SimpleNamespace(env_reward=self.reward)

    def close(self) -> None:
        pass


class FakeFactory:
    def __init__(self, url: str, split: str = "", harness: str = "", **kw: Any) -> None:
        self.url, self.split, self.harness, self.kw, self.model = url, split, harness, kw, "m"
        self.seen: list[Any] = []

    def prompt_rows(self) -> list[dict[str, Any]]:
        return ROWS[self.harness]

    def create(self, task: Any, seed: int | None = None, episode_id: str | None = None) -> FakeSession:
        self.seen.append(task)
        return FakeSession(self.harness)


def specs(**env: str) -> list[joint.HarnessSpec]:
    environ = {"JOINT_HARNESSES": "opencode-v2=http://h:8201|/s/oc", **env}
    out = joint.joint_specs(environ, Run1(), "http://h:8200", "/s/pi")
    assert out is not None
    return out


def test_tag_round_trip_and_strip_before_lookup() -> None:
    prompt = [{"role": "user", "content": "fix it\nplease"}]
    tagged = joint.tag_prompt(prompt, "opencode-v2")
    assert tagged[0]["content"].startswith("[harness:opencode-v2]\n")
    assert joint.strip_prompt(tagged) == ("opencode-v2", prompt)
    assert joint.strip_prompt(prompt) == (None, prompt)  # untagged: unchanged
    assert joint.strip_prompt("[harness:pi]\nx") == ("pi", "x")
    assert prompt[0]["content"] == "fix it\nplease"  # the input is not modified
    # a tag inside the instruction text is not a tag
    assert joint.strip_prompt([{"role": "user", "content": "see [harness:pi]\nx"}])[0] is None


def test_routing_uses_the_tag_not_the_group_counter() -> None:
    f = {n: FakeFactory(f"u-{n}", harness=n) for n in ROWS}
    router = joint.RoutingFactory(f)
    for seed in (0, 1, 7, 8, 15):  # a restarted group counter must not change the harness
        router.create(joint.tag_prompt(ROWS["pi"][2]["prompt"], "pi"), seed=seed)
        router.create(joint.tag_prompt(ROWS["opencode-v2"][2]["prompt"], "opencode-v2"), seed=seed)
    assert len(f["pi"].seen) == len(f["opencode-v2"].seen) == 5
    assert f["pi"].seen[0] == ROWS["pi"][2]["prompt"]  # the factory sees the plain instruction
    with pytest.raises(KeyError):
        router.create(ROWS["pi"][0]["prompt"])  # no tag, no fallback
    with pytest.raises(KeyError):
        router.create(joint.tag_prompt(ROWS["pi"][0]["prompt"], "other"))


def test_routing_factory_per_harness_server_and_limits_and_pickle() -> None:
    s = specs(HARNESS_AGENT_TIMEOUT_SEC="opencode-v2=1800", HARNESS_AGENT_STEP_LIMIT="opencode-v2=40")
    router = joint.routing_factory(s, FakeFactory, model="m")
    pi, oc = router.factories["pi"], router.factories["opencode-v2"]
    assert (pi.url, pi.split, pi.kw["agent_timeout_sec"], pi.kw["agent_step_limit"]) == (
        "http://h:8200",
        "/s/pi",
        1200.0,
        64,
    )
    assert (oc.url, oc.split, oc.kw["agent_timeout_sec"], oc.kw["agent_step_limit"]) == (
        "http://h:8201",
        "/s/oc",
        1800.0,
        40,
    )
    router.model = "m2"
    assert pi.model == oc.model == "m2"
    clone = pickle.loads(pickle.dumps(router))  # noqa: S301
    assert clone.harness_for(joint.tag_prompt("x", "pi")) == "pi"


def test_pi_only_default_is_unchanged() -> None:
    assert joint.joint_specs({}, Run1(), "u", "s") is None
    assert joint.joint_specs({"JOINT_HARNESSES": "  "}, Run1(), "u", "s") is None
    row = grpo.screening_row("t", 1, 0, 1.0)
    assert "harness" not in row and grpo.screening_row("t", 1, 0, 1.0, harness="pi")["harness"] == "pi"
    ledger = grpo.RewardLedger("S")
    assert ledger.harness_windows == {} and ledger.step_limit_for("pi") == ledger.step_limit
    assert grpo.stop_reason([], 0.0, check_duration=True) is None


def test_bad_joint_settings_are_refused() -> None:
    for env in (
        {"JOINT_HARNESSES": "opencode-v2"},
        {"JOINT_HARNESSES": "pi=http://x|/s"},  # configured twice
        {"JOINT_HARNESSES": "oc=http://x|/s", "HARNESS_SHARES": "nope=1"},
        {"JOINT_HARNESSES": "oc=http://x|/s", "HARNESS_AGENT_STEP_LIMIT": "oc=0"},
        {"JOINT_HARNESSES": "oc=http://x|/s", "HARNESS_SHARES": "oc"},
    ):
        with pytest.raises(ValueError):
            joint.joint_specs(env, Run1(), "u", "s")


def test_dataset_rows_equal_shares_one_harness_per_row_and_resume_stable() -> None:
    rows = joint.interleave(ROWS, {"pi": 1, "opencode-v2": 1})
    assert len(rows) == 12
    for row in rows:  # a group is one row repeated: one harness each, and the tag says which
        assert joint.strip_prompt(row["prompt"])[0] == row["harness"]
    assert [r["harness"] for r in rows[:4]] in (["opencode-v2", "pi"] * 2, ["pi", "opencode-v2"] * 2)
    assert rows == joint.interleave(ROWS, {"pi": 1, "opencode-v2": 1})  # rebuilt on resume: same order
    assert len({r["prompt"][0]["content"] for r in rows}) == 12  # two rows per task, all distinct prompts


def test_share_ratio_is_kept_in_every_prefix() -> None:
    rows = joint.interleave(ROWS, {"pi": 2, "opencode-v2": 1})
    names = [r["harness"] for r in rows]
    assert (names.count("pi"), names.count("opencode-v2")) == (6, 3)
    for n in (3, 6, 9):
        assert names[:n].count("pi") == 2 * n // 3
    assert {r["task_index"] for r in rows if r["harness"] == "opencode-v2"} <= set(range(6))


def test_equal_shares_with_unequal_task_counts_drop_rows_and_say_which(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = {
        "pi": [{"prompt": f"t{i}", "task_index": i} for i in range(39)],
        "opencode-v2": [{"prompt": f"t{i}", "task_index": i} for i in range(20)],
    }
    with caplog.at_level("WARNING"):
        out = joint.interleave(rows, {"pi": 1, "opencode-v2": 1})
    kept = joint.kept_tasks(out)
    assert (len(kept["pi"]), len(kept["opencode-v2"])) == (20, 20) and len(out) == 40
    assert kept["opencode-v2"] == list(range(20)) and set(kept["pi"]) < set(range(39))
    assert "pi: 20 of 39 rows kept" in caplog.text


def row(harness: str, **k: Any) -> dict[str, Any]:
    return {"harness": harness, "wall_s": 10.0, "time": 100.0, "tokens": 50, **k}


def test_ledger_windows_are_per_harness(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    ledger = grpo.RewardLedger(
        str(stop),
        window=4,
        limit=0.2,
        harness_windows={"pi": StopWindow(4, 0.2, 0.05), "opencode-v2": StopWindow(2, 1.0, 0.9)},
    )
    for _ in range(4):  # OpenCode without a verdict, within its own (lenient) limit
        ledger.record(False, harness="opencode-v2")
    assert not stop.exists()
    for _ in range(4):
        ledger.record(True, harness="pi")  # Pi's window is not filled by OpenCode's records
    assert not stop.exists()
    ledger.record(False, harness="pi")  # 1 of the last 4 Pi rollouts, above 0.2
    assert "(pi)" in stop.read_text()


def test_ledger_verifier_failed_window_per_harness(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    ledger = grpo.RewardLedger(str(stop), harness_windows={"opencode-v2": StopWindow(4, 0.9, 0.25)})
    for _ in range(4):
        ledger.record(True, verifier_failed=True, harness="pi")  # unknown to the ledger: the global window
    assert not stop.exists()  # 4 of 50, global window not full
    for failed in (True, False, False, False):
        ledger.record(True, verifier_failed=failed, harness="opencode-v2")
    assert not stop.exists()
    for _ in range(2):
        ledger.record(True, verifier_failed=True, harness="opencode-v2")
    assert "verifier" in stop.read_text() and "(opencode-v2)" in stop.read_text()


def test_session_rows_carry_harness_tokens_and_per_harness_step_limit(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(
        str(tmp_path / "S"),
        log_file=str(log),
        step_limit=64,
        harness_windows={"pi": StopWindow(), "opencode-v2": StopWindow()},
        step_limits={"opencode-v2": 40},
    )
    for name in ("pi", "opencode-v2"):
        session = grpo.LedgeredSession(FakeSession(name, n_turns=40), ledger)
        session.wait_for_completion()
        session.verify()
        session.close()
    rows = grpo.read_rows(log)
    assert [r["harness"] for r in rows] == ["pi", "opencode-v2"]
    assert [r["tokens"] for r in rows] == [100, 100]
    assert [r["ended_on"] for r in rows] == ["done", "call_limit"]  # 40 calls: the limit for OpenCode only


def test_pi_only_rows_have_no_tokens_column(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(log), step_limit=64)
    session = grpo.LedgeredSession(FakeSession("pi", n_turns=3), ledger)
    session.wait_for_completion()
    session.verify()
    session.close()
    (written,) = grpo.read_rows(log)
    assert "tokens" not in written and written["harness"] == "pi"


def test_create_failure_is_counted_against_the_routed_harness(tmp_path: Path) -> None:
    stop, log = tmp_path / "S", tmp_path / "r.jsonl"
    ledger = grpo.RewardLedger(
        str(stop),
        log_file=str(log),
        harness_windows={"pi": StopWindow(), "opencode-v2": StopWindow(1, 0.5, 1)},
    )

    class Boom(FakeFactory):
        def create(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("no sandbox")

    router = joint.RoutingFactory(
        {"pi": FakeFactory("u", harness="pi"), "opencode-v2": Boom("u", harness="opencode-v2")}
    )
    factory = grpo.LedgeredFactory(router, ledger)
    with pytest.raises(RuntimeError):
        factory.create(joint.tag_prompt("x", "opencode-v2"))
    assert "(opencode-v2)" in stop.read_text()
    assert grpo.read_rows(log)[0]["harness"] == "opencode-v2"


def test_duration_stop_is_per_harness() -> None:
    run = Run1()
    size = run.duration_window * run.num_generations
    rows = [row("pi", wall_s=100.0)] * size + [row("opencode-v2", wall_s=1000.0)] * size
    timeouts = {"pi": 1200.0, "opencode-v2": 3000.0}
    assert grpo.harness_duration_reason(rows, timeouts, run) is None  # 1000 < 0.5 * 3000
    reason = grpo.harness_duration_reason(rows, {**timeouts, "opencode-v2": 1200.0}, run)
    assert reason and reason.startswith("opencode-v2:")
    assert grpo.harness_duration_reason(rows[: size - 1], timeouts, run) is None  # not enough rollouts yet


def test_the_global_duration_stop_can_be_left_out() -> None:
    history = [{"step": i, "loss": 0.1, "rollout/duration_s": 900.0} for i in range(3)]
    assert "duration" in (grpo.stop_reason(history) or "")
    assert grpo.stop_reason(history, check_duration=False) is None


def test_harness_report_counts_samples_and_tokens_in_the_window() -> None:
    rows = [
        row("pi", time=10),
        row("pi", time=20, tokens=None),
        row("opencode-v2", time=15),
        {"time": 12},
        row("pi", time=99),
    ]
    got = joint.harness_report(rows, 5, 30)
    assert got == {
        "pi": {"samples": 2, "tokens": 50, "no_model_calls": 0},
        "opencode-v2": {"samples": 1, "tokens": 50, "no_model_calls": 0},
    }


def test_a_rollout_with_no_model_calls_counts_in_its_harness_no_verdict_window(tmp_path: Path) -> None:
    stop, log = tmp_path / "S", tmp_path / "r.jsonl"
    ledger = grpo.RewardLedger(
        str(stop),
        log_file=str(log),
        harness_windows={"pi": StopWindow(4, 0.2, 0.05), "opencode-v2": StopWindow(4, 0.2, 0.05)},
    )

    verdicts: list[float | None] = []

    def run(name: str, tokens: int) -> None:
        session = FakeSession(name, n_turns=0)
        session.result.n_trainable_tokens = tokens
        wrapped = grpo.LedgeredSession(session, ledger)
        wrapped.wait_for_completion()
        got = wrapped.verify()  # the verifier graded the untouched task: reward 1.0
        verdicts.append(got.env_reward)
        wrapped.close()

    for _ in range(4):
        run("pi", 100)  # a healthy harness is not affected
    run("opencode-v2", 100)
    run("opencode-v2", 100)
    run("opencode-v2", 100)
    assert not stop.exists() and verdicts == [1.0] * 7
    run("opencode-v2", 0)  # 1 of the last 4 had no model call: above 0.2
    assert "(opencode-v2)" in stop.read_text()
    assert verdicts[-1] is None  # TRL scores None as NaN: out of the group's mean and std
    rows = grpo.read_rows(log)
    assert rows[-1]["status"] == "no_model_calls" and rows[-1]["tokens"] == 0
    report = joint.harness_report(rows, 0, 1e12)
    assert report["opencode-v2"]["no_model_calls"] == 1 and report["pi"]["no_model_calls"] == 0


def test_pi_only_zero_token_rollouts_stay_graded(tmp_path: Path) -> None:
    ledger = grpo.RewardLedger(str(tmp_path / "S"), log_file=str(tmp_path / "r.jsonl"))
    session = FakeSession("pi", n_turns=0)
    session.result.n_trainable_tokens = 0
    wrapped = grpo.LedgeredSession(session, ledger)
    wrapped.wait_for_completion()
    assert wrapped.verify().env_reward == 1.0  # unchanged
    wrapped.close()
    assert grpo.read_rows(tmp_path / "r.jsonl")[0]["status"] == "graded"


def test_plan_json_is_serialisable() -> None:
    from dataclasses import asdict

    json.dumps([asdict(s) for s in specs()])


def test_screen_options_default_to_pi_and_read_the_harness_limits() -> None:
    run = Run1()
    pos = ["http://s", "/staged", "out.jsonl", "3", "8"]
    assert joint.screen_options(pos, {}, run) == (pos, None, run.agent_timeout_sec, run.agent_step_limit)
    env = {"HARNESS_AGENT_TIMEOUT_SEC": "opencode-v2=1800", "HARNESS_AGENT_STEP_LIMIT": "opencode-v2=40"}
    assert joint.screen_options(["--harness", "opencode-v2", *pos], env, run) == (
        pos,
        "opencode-v2",
        1800.0,
        40,
    )
    assert joint.screen_options([*pos[:2], "--harness", "opencode-v2", *pos[2:]], env, run)[0] == pos
    assert joint.screen_options(pos, env, run)[2:] == (
        run.agent_timeout_sec,
        run.agent_step_limit,
    )  # Pi: not named
    pi_env = {"HARNESS_AGENT_TIMEOUT_SEC": "pi=5", "HARNESS_AGENT_STEP_LIMIT": "pi=3"}
    assert joint.screen_options(pos, pi_env, run) == (  # leftovers are ignored without --harness
        pos,
        None,
        run.agent_timeout_sec,
        run.agent_step_limit,
    )
    assert joint.screen_options(["--harness", "pi", *pos], pi_env, run)[1:] == ("pi", 5.0, 3)
    for var, value in (
        ("HARNESS_AGENT_TIMEOUT_SEC", "opencode-v2=0"),
        ("HARNESS_AGENT_STEP_LIMIT", "opencode-v2=-1"),
    ):
        with pytest.raises(ValueError, match="positive"):
            joint.screen_options(["--harness", "opencode-v2", *pos], {var: value}, run)
    for bad in (["--harness"], ["--harness", "--x"], ["--harness", "bad name"]):
        with pytest.raises(ValueError):
            joint.screen_options([*bad, *pos], {}, run)


def test_screening_rows_record_the_harness_only_when_one_is_given() -> None:
    assert "harness" not in grpo.screening_row("t", 1, 0, 1.0)
    assert grpo.screening_row("t", 1, 0, 1.0, harness="opencode-v2")["harness"] == "opencode-v2"
    used = grpo.screening_row(
        "t", 1, 0, 1.0, harness="opencode-v2", agent_timeout_sec=1800.0, agent_step_limit=64
    )
    assert (used["agent_timeout_sec"], used["agent_step_limit"]) == (1800.0, 64)
    assert "agent_timeout_sec" not in grpo.screening_row("t", 1, 0, 1.0)


def test_screen_swe_passes_the_harness_to_the_rows_and_the_session() -> None:
    import ast

    from conftest import ROOT

    tree = ast.parse((ROOT / "scripts/rl/screen_swe.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    rows = [c for c in calls if getattr(c.func, "id", "") == "screening_row"]
    assert len(rows) == 2 and all(any(k.arg == "harness" for k in c.keywords) for c in rows)
    (partial,) = [c for c in calls if getattr(c.func, "id", "") == "partial"]
    harness = next(k.value for k in partial.keywords if k.arg == "harness")
    assert "harness" in ast.dump(harness) and "'pi'" in ast.dump(harness)  # harness or "pi"


def test_the_run_script_passes_screen_harness_to_the_screener(tmp_path: Path) -> None:
    from test_grpo_plan import run_script

    out = run_script(tmp_path, {"MODE": "screen", "SCREEN_HARNESS": "opencode-v2"})
    assert "--harness opencode-v2" in out.stderr and "screen_swe.py --harness" in out.stderr.replace(
        "\\\n", " "
    )
    plain = run_script(tmp_path, {"MODE": "screen"})
    assert "--harness" not in plain.stderr


def test_screen_purpose_defaults_to_eval_and_takes_train() -> None:
    pos = ["http://s", "/staged", "out.jsonl", "3", "8"]
    assert joint.screen_purpose(pos) == (pos, "eval")
    assert joint.screen_purpose(["--purpose", "train", *pos]) == (pos, "train")
    assert joint.screen_purpose([*pos[:2], "--purpose", "eval", *pos[2:]]) == (pos, "eval")
    for bad in (["--purpose"], ["--purpose", "other"]):
        with pytest.raises(ValueError, match="--purpose"):
            joint.screen_purpose([*bad, *pos])
    both = ["--harness", "opencode-v2", "--purpose", "train", *pos]  # the two flags in any order
    assert joint.screen_options(joint.screen_purpose(both)[0], {}, Run1())[:2] == (pos, "opencode-v2")


def test_a_train_purpose_screen_says_so_in_its_rows_and_runs_the_training_seam() -> None:
    import ast

    from conftest import ROOT

    assert "purpose" not in grpo.screening_row("t", 1, 0, 1.0)
    assert grpo.screening_row("t", 1, 0, 1.0, purpose="train")["purpose"] == "train"
    source = (ROOT / "scripts/rl/screen_swe.py").read_text()
    (partial,) = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "partial"
    ]
    purpose = next(k.value for k in partial.keywords if k.arg == "purpose")
    assert isinstance(purpose, ast.Name) and purpose.id == "purpose"  # not the literal "eval"
    assert '{"sampling": sampling} if purpose == "train" else {"eval_sampling": sampling}' in source


def test_the_run_script_passes_screen_purpose(tmp_path: Path) -> None:
    from test_grpo_plan import run_script

    out = run_script(tmp_path, {"MODE": "screen", "SCREEN_PURPOSE": "train", "SCREEN_HARNESS": "opencode-v2"})
    flat = out.stderr.replace("\\\n", " ")
    assert "--purpose train" in flat and "--harness opencode-v2" in flat
    assert "--purpose" not in run_script(tmp_path, {"MODE": "screen"}).stderr


def test_a_train_screen_records_the_sampling_it_sends_and_a_refused_capture() -> None:
    row = grpo.screening_row(
        "t",
        1,
        1,
        0.0,
        purpose="train",
        sampling={"temperature": 1.0, "repetition_penalty": 1.0},
        capture_refused="[FATAL no_turns] x",
    )
    assert (
        row["sampling"] == {"temperature": 1.0, "repetition_penalty": 1.0}
        and row["capture_refused"] == "[FATAL no_turns] x"
    )
    plain = grpo.screening_row("t", 1, 0, 1.0)
    assert "sampling" not in plain and "capture_refused" not in plain
    assert "capture_refused" not in grpo.screening_row("t", 1, 0, 1.0, capture_refused=None)
    import ast

    from conftest import ROOT

    source = (ROOT / "scripts/rl/screen_swe.py").read_text()
    tree = ast.parse(source)
    assign = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "sampling"
    )
    fields = {k.value for k in assign.value.keys}  # type: ignore[attr-defined]
    assert fields == {"temperature", "top_p", "top_k"}  # the eval override's three fields, all explicit
    assert 'sampling["repetition_penalty"] = 1.0' in source  # a train screen adds TRL's fourth
    assert 'startswith("[FATAL")' in source
