"""The S0 gate takes its limits from the plan's model: Qwen3.8 as before, Qwen4 from Amendment 13."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from agent_harness_lab.training.grpo import QWEN4_MODEL

ROOT = Path(__file__).resolve().parents[1]
LOGP = "sampling/sampling_logp_difference/mean"
RATIO = "sampling/importance_sampling_ratio/max"


def gate_module() -> Any:
    spec = importlib.util.spec_from_file_location("rl_s0_gate_limits", ROOT / "scripts/rl/s0_gate.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step(number: int, logp: float = 0.05, ratio: float = 4.0) -> dict[str, Any]:
    return {"step": number, "loss": -0.01, LOGP: logp, RATIO: ratio}


def test_the_default_limits_are_the_qwen38_ones_word_for_word() -> None:
    gate = gate_module()
    assert (gate.MAX_LOGP_DIFFERENCE, gate.MAX_IMPORTANCE_RATIO) == (0.02, 10.0)
    assert gate.limits_for(None) == gate.limits_for("Qwen/Qwen3.8-27B") == (0.02, 10.0)
    problems = gate.check_history([step(1, logp=0.03), step(2, logp=0.01, ratio=12.0)])
    assert [p.split(": ", 1)[1] for p in problems] == [
        f"{LOGP} is 0.03, above 0.02",
        f"{RATIO} is 12, above 10.0",
    ]
    with pytest.raises(ValueError, match="Qwen4"):
        gate.limits_for(None, 0.07)


def test_the_qwen4_limits_are_twice_the_floor_and_a_ratio_of_100() -> None:
    gate = gate_module()
    assert gate.QWEN4_MODEL == QWEN4_MODEL
    assert gate.limits_for(QWEN4_MODEL) == (0.14, 100.0)
    assert gate.limits_for(QWEN4_MODEL, 0.09) == (
        0.18,
        100.0,
    )  # a measured floor rescales, the multiple stays
    limits = gate.limits_for(QWEN4_MODEL)
    assert gate.check_history([step(1, logp=0.14, ratio=100.0), step(2, logp=0.0)], *limits) == []
    problems = gate.check_history([step(1, logp=0.15, ratio=101.0)], *limits)
    assert len(problems) == 2 and "above 0.14" in problems[0] and "above 100.0" in problems[1]


def test_a_mean_above_one_and_a_half_floors_is_a_trigger_not_a_failure() -> None:
    gate = gate_module()
    near = [step(1, logp=0.10), step(2, logp=0.10), {"train_runtime": 3.0}]
    assert gate.trigger_note(near, 0.07) is None  # 0.10 <= 0.105
    above = [step(1, logp=0.11), step(2, logp=0.12)]
    assert "above 0.105" in (gate.trigger_note(above, 0.07) or "")
    assert gate.check_history(above, *gate.limits_for(QWEN4_MODEL)) == []
    assert "above 0.135" in (gate.trigger_note([step(1, logp=0.14)], 0.09) or "")
    assert gate.trigger_note([], 0.07) is None


def run_main(gate: Any, out: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> int:
    monkeypatch.setattr(gate, "check_engine", lambda url, key, adapter: [])
    return int(gate.main([str(out), "--adapter", "trl-policy-v2", *extra]))


def test_main_reads_the_model_from_plan_json_or_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = gate_module()
    (tmp_path / "log_history.json").write_text(json.dumps([step(1, logp=0.12), step(2, logp=0.13)]))
    assert run_main(gate, tmp_path, monkeypatch) == 1  # no plan.json: the Qwen3.8 limits
    assert "above 0.02" in capsys.readouterr().out
    (tmp_path / "plan.json").write_text(json.dumps({"plan": {"model": QWEN4_MODEL}}))
    assert run_main(gate, tmp_path, monkeypatch) == 0
    out = capsys.readouterr().out
    assert "logprob gap 0.14, importance ratio 100.0" in out and "TRIGGER" in out and "passed" in out
    (tmp_path / "plan.json").write_text("{}")
    assert run_main(gate, tmp_path, monkeypatch, "--model", QWEN4_MODEL, "--floor", "0.05") == 1
    assert "above 0.1" in capsys.readouterr().out  # 2 x 0.05: outside the tolerance


def test_unknown_models_and_bad_floors_are_errors() -> None:
    gate = gate_module()
    for model in ("Qwen/Qwen2-0.5B", "", "qwen4"):
        with pytest.raises(ValueError, match="unknown model"):
            gate.limits_for(model)
    for floor in (0.0, -0.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            gate.limits_for(QWEN4_MODEL, floor)
    with pytest.raises(ValueError, match="Qwen4"):
        gate.limits_for("Qwen/Qwen3.8-27B", 0.07)


def test_main_refuses_conflicting_or_unusable_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = gate_module()
    (tmp_path / "log_history.json").write_text(json.dumps([step(1, logp=0.01)]))
    (tmp_path / "plan.json").write_text(json.dumps({"plan": {"model": "Qwen/Qwen3.8-27B"}}))
    for extra, message in (
        (("--model", QWEN4_MODEL), "differs from the model of plan.json"),  # would silently widen the gate
        (("--floor", "0.07"), "--floor belongs to the Qwen4 plan"),
        (("--model", "Qwen/Qwen2-0.5B"), "differs from the model"),
    ):
        with pytest.raises(SystemExit) as exit_info:
            run_main(gate, tmp_path, monkeypatch, *extra)
        assert exit_info.value.code == 2 and message in capsys.readouterr().err
    (tmp_path / "plan.json").write_text(json.dumps({"plan": {"model": QWEN4_MODEL}}))
    for floor in ("0", "-1"):
        with pytest.raises(SystemExit) as exit_info:
            run_main(gate, tmp_path, monkeypatch, "--floor", floor)
        assert exit_info.value.code == 2 and "positive" in capsys.readouterr().err
    (tmp_path / "plan.json").write_text(json.dumps({"plan": {"model": "Qwen/Qwen2-0.5B"}}))
    with pytest.raises(SystemExit) as exit_info:
        run_main(gate, tmp_path, monkeypatch)
    assert exit_info.value.code == 2 and "unknown model" in capsys.readouterr().err


def test_a_floor_within_the_tolerance_keeps_f_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = gate_module()
    (tmp_path / "log_history.json").write_text(json.dumps([step(1, logp=0.1)]))
    (tmp_path / "plan.json").write_text(json.dumps({"plan": {"model": QWEN4_MODEL}}))
    assert run_main(gate, tmp_path, monkeypatch, "--floor", "0.08") == 0
    out = capsys.readouterr().out
    assert "logprob gap 0.14" in out and "F = 0.07 kept" in out
    assert run_main(gate, tmp_path, monkeypatch, "--floor", "0.1") == 0
    out = capsys.readouterr().out
    assert "logprob gap 0.2," in out and "F = 0.1 used" in out
