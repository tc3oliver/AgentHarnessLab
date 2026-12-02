"""What the GRPO run on SWE tasks fixes before it starts: reward, hyperparameters, limits.

Standard library only, so the trainer container can import it from a read-only mount without installing
the package. `scripts/rl/grpo_swe.py` builds TRL's config from `trl_args()`; the plan is
docs/plans/swe-grpo-run1.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol


class Outcome(Protocol):
    """The part of TRL's `HarnessRolloutOutcome` the reward reads."""

    env_reward: float | None
    tool_call_count: int


def verifier_reward(outcome: Outcome) -> float | None:
    """The task's own verifier, 0 or 1, and nothing else.

    None (no verdict: sandbox or verifier failure) drops the rollout instead of training on a made-up zero.
    The pilot added 0.3 * (1 - tool_calls / 15) when solved, to give saturated smoke tasks a signal; here the
    tasks are chosen so that groups differ, and a length bonus would train for short runs, not correct ones.
    """
    if outcome.env_reward is None:
        return None
    return 1.0 if float(outcome.env_reward) >= 1.0 else 0.0


@dataclass(frozen=True)
class Run1:
    """Run 1 (docs/plans/swe-grpo-run1.md). Changing a value here is changing the pre-registered plan."""

    model: str = "Qwen/Qwen3.8-27B"
    lora_rank: int = 32
    """The reference Pi adapter's rank; vLLM is started with --max-lora-rank 32."""
    lora_alpha: int = 64
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    num_generations: int = 8
    """Rollouts per task (the GRPO group)."""
    max_concurrent_rollouts: int = 32
    """Rollouts in flight at once. What one optimiser step consumes is TRL's business (the pilot's steps took
    51 to 68 rollouts of 15 to 30 groups); step time is measured in the smoke stage, not assumed."""
    max_steps: int = 40
    """A ceiling: the wall limit normally ends the run first."""
    learning_rate: float = 1e-5
    temperature: float = 1.0
    max_completion_length: int = 4096
    """Per model turn."""
    max_context: int = 65536
    """vLLM --max-model-len for training; the longest sequence the trainer was shown to fit (pilot rung 2)."""
    agent_step_limit: int = 40
    """Model calls per rollout."""
    agent_timeout_sec: float = 1200.0
    max_staleness: int = 1
    save_steps: int = 8
    wall_limit_s: int = 7200
    """2 h, enforced inside the container and by a host watchdog."""

    def trl_args(self) -> dict[str, Any]:
        """Keyword arguments of `AsyncGRPOConfig` (TRL 1.19.0), apart from paths and the endpoint."""
        return {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "num_generations": self.num_generations,
            "max_completion_length": self.max_completion_length,
            "max_steps": self.max_steps,
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "top_p": 1.0,
            "top_k": -1,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_concurrent_rollouts": self.max_concurrent_rollouts,
            "max_staleness": self.max_staleness,
            "save_strategy": "steps",
            "save_steps": self.save_steps,
            "optim": "adamw_torch",
            "dtype": "bfloat16",
            "bf16": True,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "report_to": "none",
            "logging_steps": 1,
            "seed": 0,
            "log_completions": False,
        }

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def stop_reason(history: list[dict[str, Any]]) -> str | None:
    """The first stop condition of the plan that the logged steps meet, else None.

    Checked after every logged step by the trainer script. The keys are those of TRL 1.19.0's log history
    (pilot `log_history.json`); a missing key is not evidence of a problem.
    """
    steps = [h for h in history if "loss" in h]
    if steps:
        for key in ("loss", "grad_norm"):
            value = steps[-1].get(key)
            if isinstance(value, float) and value != value:
                return f"{key} is NaN at step {steps[-1].get('step')}"
    if len(steps) >= 3 and all(_number(h, "grad_norm") > 50.0 for h in steps[-3:]):
        return "grad_norm above 50 for 3 steps in a row"
    if len(steps) >= 2 and all(
        _number(h, "sampling/importance_sampling_ratio/max") > 20.0 for h in steps[-2:]
    ):
        return "importance ratio above 20 for 2 steps in a row"
    if len(steps) >= 3 and all(_number(h, "frac_zero_std_groups", 0.0) >= 1.0 for h in steps[-3:]):
        return "every group had the same rewards for 3 steps in a row: nothing to learn from"
    return None


def _number(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    return float(value) if isinstance(value, (int, float)) else default


def screening_row(task_id: str, attempt: int, exit_code: int, reward: float | None) -> dict[str, Any]:
    """One results.jsonl row of a screening rollout.

    The exit code is the session's (0: the server reported a usable rollout). A rollout without a verdict
    is an infrastructure error, never a failure: the policy is not blamed for a sandbox that did not start.
    """
    if exit_code != 0 or reward is None:
        outcome = "infra_error"
    else:
        outcome = "solved" if float(reward) >= 1.0 else "failed"
    return {"task_id": task_id, "attempt": attempt, "outcome": outcome, "reward": reward}
