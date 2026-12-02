import ast
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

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
    assert "NaN" in (stop_reason([step(1), step(2, loss=float("nan"))]) or "")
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
    assert screening_row("t", 2, 0, 1.0) == {"task_id": "t", "attempt": 2, "outcome": "solved", "reward": 1.0}
    assert screening_row("t", 1, 0, 0.0)["outcome"] == "failed"
    assert (
        screening_row("t", 1, 1, 1.0)["outcome"] == "infra_error"
    )  # the server did not report a usable rollout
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
