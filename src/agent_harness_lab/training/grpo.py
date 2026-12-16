"""What the GRPO run on SWE tasks fixes before it starts: reward, hyperparameters, limits.

Standard library only, so the trainer container can import it from a read-only mount without installing
the package. `scripts/rl/grpo_swe.py` builds TRL's config from `trl_args()`; the plan is
docs/plans/swe-grpo-run1.md.
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import logging
import math
import re
import statistics
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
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


QWEN4_MODEL = "Qwen/Qwen4-35B-A3B"
"""The second model the trainer accepts (`AGENTLAB_MODEL=...`): a 35B mixture of experts with 3B active
parameters, trained with the dense approximation of its sparse attention (`training.qwen4_patch`)."""
QWEN4_LORA_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)
"""Full-attention projections, linear-attention projections and the shared expert, by dotted suffix: PEFT
matches a suffix at a module boundary, so the vision tower, the routed experts (fused tensors, not modules),
the router and the sparse-attention indexer are not hit, which "all-linear" would not guarantee."""
QWEN4_MAX_CONTEXT = 32768
QWEN4_MAX_STEPS = 24
QWEN4_MAX_WALL_LIMIT_S = 16200
QWEN4_SAVE_STEPS = 10
QWEN4_IMPORTANCE_RATIO_LIMIT = 100.0
QWEN4_DURATION_WINDOW = 6
QWEN4_FLOOR = 0.07
"""The engine's own prefill-vs-decode mean |log-prob difference| (Amendment 13 (d))."""
FLOOR_TOLERANCE = 0.2
QWEN4_LOGP_GAP_FACTOR = 2.0
"""Amendment 15 (q4-r1): a run of Qwen4 without SMOKE=1 may set `MAX_STEPS` up to 24 and `LIMIT` up to
16,200 s (4.5 h); it saves every 10 steps; the importance ratio stops it above 100 (2 steps in a row); the
sampling logp difference stops it above 2F (2 steps in a row, F = `SAMPLING_FLOOR`, required); the
duration stop looks at 6 groups (48 rollouts)."""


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
    max_concurrent_rollouts: int = 16
    """Rollouts in flight at once: the 16 that the plan's throughput and the shared GPU allow (S0 checks
    timeouts and the vLLM queue at this value). What one optimiser step consumes is TRL's business (the
    pilot's steps took 51 to 68 rollouts of 15 to 30 groups); step time is measured in the smoke stage."""
    gradient_accumulation_steps: int = 1
    """Micro-batches (each a packed row of up to `max_context` tokens) per optimiser step. It also sets how
    far the generator may run ahead of the trainer: TRL's token allowance is
    `max(max_staleness, 1) * this * max_context` (`docs/RL_GUIDE.md`, "Why S3 ran one group at a time").
    The pre-registered 1 keeps one group (8 rollouts of about 25k tokens) in flight; 4 lets two groups, the
    16 `max_concurrent_rollouts`, run. `GRAD_ACCUM` overrides it, 1 to 8."""
    max_steps: int = 40
    """A ceiling: the wall limit normally ends the run first."""
    learning_rate: float = 1e-5
    temperature: float = 1.0
    max_completion_length: int = 4096
    """Per model turn."""
    max_context: int = 65536
    """vLLM --max-model-len for training; the longest sequence the trainer was shown to fit (pilot rung 2)."""
    attention_backend: str | None = "ROCM_AITER_FA"
    """vLLM --attention-backend the engine must be started with; None: the engine's own choice is accepted."""
    trust_remote_code: bool = False
    """Load the tokenizer with the checkpoint's own code (the Qwen4 tokenizer is such code)."""
    agent_step_limit: int = 64
    """Model calls per rollout: 64, not 40, since in S0 almost every rollout hit 40 (plan Amendment 5)."""
    agent_timeout_sec: float = 1200.0
    max_staleness: int = 1
    save_steps: int = 2
    """Every second step, so a stop between two saves loses little."""
    wall_limit_s: int = 7200
    stop_margin_s: int = 900
    """The run stops itself, saves and writes its log this long before the wall limit (the hard stop). The
    margin grows to 1.2 times the longest step seen, so a step that starts at the limit still ends in time."""
    importance_ratio_limit: float = 20.0
    """Stop when `importance_sampling_ratio/max` is above this for 2 steps in a row (Qwen4: 100)."""
    logp_gap_limit: float | None = None
    """Stop when `sampling_logp_difference/mean` is above this for 2 steps in a row; None: no such rule
    (Qwen4: 2F, Amendment 15)."""
    duration_stop_frac: float = 0.5
    duration_window: int = 3
    """Stop when the median agent `wall_s` of the last `duration_window * num_generations` logged
    rollouts is above `duration_stop_frac` of `agent_timeout_sec` (`harness_duration_reason`, from S0c on;
    before, the median of TRL's `rollout/duration_s` over the last `duration_window` logged steps): rollouts
    that long mean the endpoint or the sandboxes are saturated."""

    def trl_args(self) -> dict[str, Any]:
        """Keyword arguments of `AsyncGRPOConfig` (TRL 1.19.0), apart from paths and the endpoint."""
        return {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_generations": self.num_generations,
            "max_completion_length": self.max_completion_length,
            "max_steps": self.max_steps,
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "top_p": 1.0,
            "top_k": -1,
            "chat_template_kwargs": self.chat_template_kwargs(),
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

    def chat_template_kwargs(self) -> dict[str, Any]:
        """The template switch that turns reasoning off, spelled as the engine's default is: Qwen3.8 takes
        `enable_thinking`, Qwen4 `reasoning_effort` (the engine is started with `reasoning_effort: off`)."""
        return {"reasoning_effort": "off"} if self.model == QWEN4_MODEL else {"enable_thinking": False}

    @property
    def soft_limit_s(self) -> int:
        return self.wall_limit_s - self.stop_margin_s

    def soft_limit_for(self, longest_step_s: float) -> float:
        """When to stop and save, given the longest optimiser step so far."""
        return self.wall_limit_s - max(self.stop_margin_s, 1.2 * longest_step_s)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


SMOKE_OVERRIDES = {
    "max_steps": "MAX_STEPS",
    "wall_limit_s": "LIMIT",
    "max_concurrent_rollouts": "MAX_CONCURRENT_ROLLOUTS",
    "gradient_accumulation_steps": "GRAD_ACCUM",
}
"""The only fields S0 may change, and the environment variables that carry them. `max_concurrent_rollouts` may
only be lowered (S0 decides how many rollouts one engine carries; S3 uses that value, see the plan)."""
LOWER_ONLY = frozenset({"max_concurrent_rollouts"})
"""Overrides that may be set outside the S0 smoke (S3 repeats S0's decision) and may never exceed the plan."""
BOUNDED = {"gradient_accumulation_steps": (1, 8)}
"""Overrides with an allowed range (inclusive). `GRAD_ACCUM` is also accepted outside the smoke: a run that
sets it records it in `plan.json` (`plan.gradient_accumulation_steps`, `overrides`)."""


def effective_floor(measured: float | None) -> float:
    """F for the limits: 0.07, unless the measured floor differs from it by more than 20% (Amendment 13 (d)4).
    The trainer's stop rule and `scripts/rl/s0_gate.py` both use this function."""
    if measured is None:
        return QWEN4_FLOOR
    if not math.isfinite(measured) or not 0 < measured <= 0.5:
        raise ValueError(f"the measured floor must be a positive number, at most 0.5, got {measured}")
    return measured if abs(measured - QWEN4_FLOOR) / QWEN4_FLOOR > FLOOR_TOLERANCE else QWEN4_FLOOR


def qwen4_floor(environ: Mapping[str, str]) -> float:
    """F of the run: `effective_floor` of `SAMPLING_FLOOR`. Unset gives 0.07 here (the smoke of S0 had no
    measurement); `qwen4_limits_problem` refuses a run without the smoke that does not set it."""
    raw = environ.get("SAMPLING_FLOOR")
    return effective_floor(float(raw) if raw else None)


def qwen4_floor_note(environ: Mapping[str, str]) -> str:
    """One line for the log: the measured floor, the F used and the limit 2F."""
    raw = environ.get("SAMPLING_FLOOR")
    used = qwen4_floor(environ)
    kept = "kept" if used == QWEN4_FLOOR else "used"
    return (
        f"SAMPLING_FLOOR {raw or 'unset'}: F = {used} {kept} ({FLOOR_TOLERANCE:.0%} tolerance around "
        f"{QWEN4_FLOOR}); the logp stop limit is {round(QWEN4_LOGP_GAP_FACTOR * used, 6)}"
    )


def qwen4_limits_problem(environ: Mapping[str, str]) -> str | None:
    """A Qwen4 run without SMOKE=1 must set `SAMPLING_FLOOR` and may set `MAX_STEPS` and `LIMIT` up to
    Amendment 15's 24 steps and 16,200 s. Returns why not (the caller refuses), or None when that holds or
    does not apply (another model, the smoke)."""
    if environ.get("AGENTLAB_MODEL") != QWEN4_MODEL or environ.get("SMOKE") == "1":
        return None
    if not environ.get("SAMPLING_FLOOR"):
        return "SAMPLING_FLOOR must be set to the floor measured for the run's prompts (Amendment 15: 0.0905)"
    try:
        qwen4_floor(environ)
    except ValueError as error:
        return str(error)
    for name, high in (("MAX_STEPS", QWEN4_MAX_STEPS), ("LIMIT", QWEN4_MAX_WALL_LIMIT_S)):
        raw = environ.get(name)
        if raw and int(raw) > high:
            return f"{name} {raw} is above the {high} of Amendment 15"
    return None


def run1_from_env(environ: Mapping[str, str]) -> tuple[Run1, dict[str, int]]:
    """Run1 with the overrides (shortened `max_steps` and `wall_limit_s`, lowered `max_concurrent_rollouts`,
    `gradient_accumulation_steps` set to 1 to 8) and the values that differ from it.

    A variable that is unset, empty or equal to the plan's value changes nothing. The returned dict is what
    was overridden; `run_grpo_swe.sh` refuses it unless `SMOKE=1`, except `max_concurrent_rollouts`, which S3
    sets to the value S0 decided; the trainer writes it to `plan.json`. A `max_concurrent_rollouts` above the
    plan's is refused: S0 may only lower it.
    """
    default = Run1()
    overrides: dict[str, int] = {}
    for field, name in SMOKE_OVERRIDES.items():
        raw = environ.get(name)
        if raw:
            value = int(raw)
            if field in BOUNDED and not BOUNDED[field][0] <= value <= BOUNDED[field][1]:
                low, high = BOUNDED[field]
                raise ValueError(f"{name} must be from {low} to {high}, got {value}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            if field in LOWER_ONLY and value > getattr(default, field):
                raise ValueError(f"{name} may only be lowered from {getattr(default, field)}, got {value}")
            if value != getattr(default, field):
                overrides[field] = value
    changes: dict[str, Any] = dict(overrides)
    plan = replace(default, **changes)
    model = environ.get("AGENTLAB_MODEL") or default.model
    if model == QWEN4_MODEL:
        plan = replace(
            plan,
            model=model,
            lora_targets=QWEN4_LORA_TARGETS,
            max_context=QWEN4_MAX_CONTEXT,
            attention_backend=None,
            trust_remote_code=True,
            save_steps=QWEN4_SAVE_STEPS,
            importance_ratio_limit=QWEN4_IMPORTANCE_RATIO_LIMIT,
            logp_gap_limit=round(QWEN4_LOGP_GAP_FACTOR * qwen4_floor(environ), 6),
            duration_window=QWEN4_DURATION_WINDOW,
        )
    elif model != default.model:
        raise ValueError(f"AGENTLAB_MODEL must be {default.model} or {QWEN4_MODEL}, got {model}")
    return plan, overrides


def flag_value(args: Sequence[str], name: str) -> str | None:
    """The value of `--name value` or `--name=value` in an argument list, else None. The last occurrence wins,
    as with argparse (`serve_vllm_rocm.sh` sets `--max-model-len 131072`; a caller's later flag overrides)."""
    found: str | None = None
    for i, arg in enumerate(args):
        if arg == name:
            found = args[i + 1] if i + 1 < len(args) else None
        elif arg.startswith(name + "="):
            found = arg[len(name) + 1 :]
    return found


def redact_secrets(args: Sequence[str]) -> list[str]:
    """The arguments with the value of the secret flags hidden: `--api-key`, `--hf-token` and any flag whose
    name ends in `-key` or `-token`; `--max-num-batched-tokens` and `--tokenizer` stay readable."""

    def secret(flag: str) -> bool:
        name = flag.lower()
        return name in {"--api-key", "--hf-token"} or name.endswith(("-key", "-token"))

    out: list[str] = []
    hide = False
    for arg in args:
        if hide:
            out.append("***")
            hide = False
        elif secret(arg.split("=", 1)[0]):
            if "=" in arg:
                out.append(arg.split("=", 1)[0] + "=***")
            else:
                out.append(arg)
                hide = True
        else:
            out.append(arg)
    return out


def init_adapter_from_env(environ: Mapping[str, str]) -> str | None:
    """The directory of the LoRA the run starts from (`INIT_ADAPTER`, the path inside the trainer
    container), or None for a fresh LoRA. S3c starts from the reference Pi adapter, not from zero."""
    return environ.get("INIT_ADAPTER") or None


def init_adapter_problems(config: Mapping[str, Any], run: Run1 | None = None) -> list[str]:
    """Why an adapter's `adapter_config.json` cannot be the trainer's starting point: the trainer's LoRA
    is built from `Run1` (rank, alpha, the seven projections), vLLM serves with `--max-lora-rank` of that
    rank, and the weights are copied tensor by tensor, so every setting that changes the tensors or how they
    are applied has to be the same."""
    run = run or Run1()
    problems: list[str] = []
    if config.get("peft_type") != "LORA":
        problems.append(f"peft_type is {config.get('peft_type')!r}, not LORA")
    if config.get("r") != run.lora_rank:
        problems.append(f"rank {config.get('r')} differs from the plan's {run.lora_rank}")
    if config.get("lora_alpha") != run.lora_alpha:
        problems.append(f"lora_alpha {config.get('lora_alpha')} differs from the plan's {run.lora_alpha}")
    targets = config.get("target_modules")
    if not isinstance(targets, list) or sorted(targets) != sorted(run.lora_targets):
        problems.append(f"target_modules {targets} differ from the plan's {sorted(run.lora_targets)}")
    for key in ("rank_pattern", "alpha_pattern"):
        if config.get(key):
            problems.append(f"{key} is set: the plan has one rank and one alpha")
    for key in ("use_dora", "use_rslora", "lora_bias"):
        if config.get(key):
            problems.append(f"{key} is on: the trainer's LoRA has it off")
    if config.get("bias") not in (None, "none"):
        problems.append(f"bias is {config.get('bias')!r}, not 'none'")
    if config.get("modules_to_save"):
        problems.append("modules_to_save is set: those weights do not ride in a LoRA sync")
    return problems


def stale_policy_adapters(models: Iterable[str]) -> list[str]:
    """The `trl-policy-*` adapters an engine already serves. TRL publishes the policy as `trl-policy-v<N>` and
    vLLM refuses a name it holds (`already been loaded`): a training run needs an engine with none."""
    return sorted(m for m in models if m.startswith("trl-policy-"))


def adapter_sha1(directory: str | Path) -> str:
    """sha1 of a LoRA directory's `adapter_model.safetensors` (recorded in `plan.json`)."""
    digest = hashlib.sha1(usedforsecurity=False)
    with (Path(directory) / "adapter_model.safetensors").open("rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def s3_binding_problem(environ: Mapping[str, str]) -> str | None:
    """S3 (no SMOKE) must run with what S0 decided: `S0_PLAN` names S0's `plan.json`;
    `MAX_CONCURRENT_ROLLOUTS` must equal its `max_concurrent_rollouts` (set, even when S0 kept 16), and
    `INIT_ADAPTER` (S3c) must be the adapter S0 started from: the sha1 of its weights equals
    `init_adapter.sha1` of the plan (both unset is S3's)."""
    path = environ.get("S0_PLAN")
    if not path:
        return (
            "a run without SMOKE=1 needs S0_PLAN=<the S0 run's plan.json>: S3 uses the concurrency S0 decided"
        )
    try:
        decided = int(json.loads(Path(path).read_text(encoding="utf-8"))["plan"]["max_concurrent_rollouts"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return f"cannot read max_concurrent_rollouts from S0_PLAN {path}: {error}"
    raw = environ.get("MAX_CONCURRENT_ROLLOUTS")
    if not raw:
        return f"MAX_CONCURRENT_ROLLOUTS must be set to {decided}, the value S0 decided (S0_PLAN)"
    if int(raw) != decided:
        return f"MAX_CONCURRENT_ROLLOUTS is {raw}, S0 decided {decided} (S0_PLAN)"
    return _init_adapter_binding_problem(environ, path)


S3C_MAX_WALL_LIMIT_S = 21600
"""The wall limit S3c may set (6 h, Amendment 10); other runs keep the plan's, S0 may only shorten it."""


def s3c_active(environ: Mapping[str, str]) -> bool:
    """The S3c binding holds: `INIT_ADAPTER` is set, S0's plan names an init adapter, and the sha1 of the
    weights is that one (`s3_binding_problem` finds nothing)."""
    return bool(environ.get("INIT_ADAPTER")) and s3_binding_problem(environ) is None


def wall_limit_problem(environ: Mapping[str, str]) -> str | None:
    """`LIMIT` above `S3C_MAX_WALL_LIMIT_S` is refused when the S3c binding holds (the caller has refused a
    changed limit when it does not)."""
    raw = environ.get("LIMIT")
    if raw and int(raw) > S3C_MAX_WALL_LIMIT_S:
        return f"LIMIT {raw} is above the {S3C_MAX_WALL_LIMIT_S} s (6 h) that S3c may use"
    return None


def _init_adapter_binding_problem(environ: Mapping[str, str], s0_plan: str) -> str | None:
    init = json.loads(Path(s0_plan).read_text(encoding="utf-8")).get("init_adapter")
    wanted = init.get("sha1") if isinstance(init, dict) else None
    directory = environ.get("INIT_ADAPTER")
    if not wanted and not directory:
        return None
    if not wanted:
        return f"INIT_ADAPTER is set but S0_PLAN {s0_plan} started from a fresh LoRA (no init_adapter.sha1)"
    if not directory:
        return f"S0 started from an init adapter (sha1 {wanted}): INIT_ADAPTER must be set to it"
    try:
        actual = adapter_sha1(directory)
    except OSError as error:
        return f"cannot read the weights of INIT_ADAPTER {directory}: {error}"
    if actual != wanted:
        return f"INIT_ADAPTER {directory} has sha1 {actual}, S0 started from {wanted} (S0_PLAN)"
    return None


def serving_problems(args: Sequence[str], run: Run1 | None = None) -> list[str]:
    """What the engine's arguments lack for training (`docs/plans/swe-grpo-run1.md`, Amendment 3).

    The trainer's `SERVER_INFO` (`scripts/rl/grpo_swe.py`) states the LoRA limits and `processed_logprobs`; it
    stands in for the server's own answer, so the engine must have been started with exactly these.
    """
    plan = run or Run1()
    wanted = {
        "--logprobs-mode": "processed_logprobs",
        "--max-lora-rank": str(plan.lora_rank),
        "--max-loras": "4",
        "--max-model-len": str(plan.max_context),
    }
    if plan.attention_backend is not None:
        wanted["--attention-backend"] = plan.attention_backend
    problems = [
        f"{flag} must be {value}, the engine has {flag_value(args, flag)}"
        for flag, value in wanted.items()
        if flag_value(args, flag) != value
    ]
    if "--enable-lora" not in args:
        problems.append("--enable-lora is missing")
    if plan.trust_remote_code and "--trust-remote-code" not in args:
        problems.append("--trust-remote-code is missing")
    return problems


def serving_record(inspected: Sequence[Mapping[str, Any]], run: Run1 | None = None) -> dict[str, Any]:
    """What to keep of `docker inspect` of the engine: image, entrypoint, arguments and render nodes. The
    environment (it holds the API key) and the host mounts are left out."""
    if len(inspected) != 1:
        raise ValueError(f"expected one container, got {len(inspected)}")
    box = inspected[0]
    config = box.get("Config", {})
    args = list(config.get("Cmd") or [])
    devices = [d.get("PathOnHost", "") for d in box.get("HostConfig", {}).get("Devices") or []]
    return {
        "container": str(box.get("Name", "")).lstrip("/"),
        "image": config.get("Image"),
        "entrypoint": config.get("Entrypoint"),
        "args": redact_secrets(args),
        "render_nodes": sorted(d.rsplit("/", 1)[-1] for d in devices if "/dri/render" in d),
        "speculative_decoding": flag_value(args, "--speculative-config") is not None,
        "problems": serving_problems(args, run),
    }


def stop_reason(
    history: list[dict[str, Any]],
    elapsed_s: float | None = None,
    run: Run1 | None = None,
    longest_step_s: float = 0.0,
    check_duration: bool = True,
) -> str | None:
    """The first stop condition of the plan that the run meets, else None.

    Checked after every logged step by the trainer script. The keys are those of TRL 1.19.0's log history
    (pilot `log_history.json`); a missing key is not evidence of a problem. `elapsed_s` is the time since the
    trainer started: past `Run1.soft_limit_for(longest_step_s)` the run is told to stop, save and write its
    log. The trainer script passes `check_duration=False` and checks the duration on the agent's own time
    instead (`harness_duration_reason`, Amendment 10): TRL's `rollout/duration_s` is a tail measure.
    """
    plan = run or Run1()
    if elapsed_s is not None and elapsed_s >= plan.soft_limit_for(longest_step_s):
        minutes = plan.wall_limit_s // 60
        margin = round((plan.wall_limit_s - plan.soft_limit_for(longest_step_s)) / 60)
        return f"{margin} min before the {minutes} min wall limit: saving and stopping"
    steps = [h for h in history if "loss" in h]
    if steps:
        for key in ("loss", "grad_norm"):
            value = steps[-1].get(key)
            if isinstance(value, float) and not math.isfinite(value):
                return f"{key} is {value} at step {steps[-1].get('step')}"
    if len(steps) >= 3 and all(_number(h, "grad_norm") > 50.0 for h in steps[-3:]):
        return "grad_norm above 50 for 3 steps in a row"
    if len(steps) >= 2 and all(
        _number(h, "sampling/importance_sampling_ratio/max") > plan.importance_ratio_limit for h in steps[-2:]
    ):
        return f"importance ratio above {plan.importance_ratio_limit:g} for 2 steps in a row"
    if (
        plan.logp_gap_limit is not None
        and len(steps) >= 2
        and all(
            _number(h, "sampling/sampling_logp_difference/mean") > plan.logp_gap_limit for h in steps[-2:]
        )
    ):
        return f"sampling logp difference above {plan.logp_gap_limit:.3f} (2F) for 2 steps in a row"
    if len(steps) >= 3 and all(_number(h, "frac_zero_std_groups", 0.0) >= 1.0 for h in steps[-3:]):
        return "every group had the same rewards for 3 steps in a row: nothing to learn from"
    durations = [
        h["rollout/duration_s"] for h in steps if isinstance(h.get("rollout/duration_s"), (int, float))
    ]
    limit = plan.duration_stop_frac * plan.agent_timeout_sec
    if check_duration and len(durations) >= plan.duration_window:
        median = statistics.median(durations[-plan.duration_window :])
        if median > limit:
            return (
                f"median rollout duration {median:.0f} s over the last {plan.duration_window} steps is above "
                f"{plan.duration_stop_frac:g} of the {plan.agent_timeout_sec:.0f} s limit: "
                "endpoint or sandboxes saturated"
            )
    return None


ENDED_ON = ("agent_timeout", "context_limit", "call_limit", "agent_error", "done")


CONTEXT_TAG = "[WARN] context_budget_exhausted:"
GRADED_EXIT_TAG = "[WARN] agent exited non-zero after a graded run: "
"""The fixed beginnings of the findings OpenEnv writes itself. Only these prefixes are read: the rest of a
finding can carry text the agent produced, so it is never searched."""


def ended_on(result: Any, step_limit: int | None = None) -> str:
    """Why a rollout's agent stopped, from what OpenEnv's rollout result carries (nothing from the agent).

    `agent_timeout`: the result's `exception_type` is `AgentTimeoutError`, or, when the verifier graded the
    run anyway, OpenEnv's finding `agent exited non-zero after a graded run: AgentTimeoutError:` (matched by
    its fixed beginning). `context_limit`: vLLM answered 400 because the prompt plus the output exceeded the
    served context (65,536 for S3); the capture proxy writes a finding that begins
    `[WARN] context_budget_exhausted:` and ends the rollout with a budget stop. `call_limit`: a budget stop
    that was not the context, or `n_turns` reached `step_limit` (the proxy counts forwarded calls; a turn is
    one call). `agent_error`: it exited non-zero for another reason. `done`: none of these.
    """
    exception = str(getattr(result, "exception_type", None) or "")
    findings = [str(f) for f in getattr(result, "findings", None) or []]
    graded_exit = [f[len(GRADED_EXIT_TAG) :] for f in findings if f.startswith(GRADED_EXIT_TAG)]
    if exception == "AgentTimeoutError" or any(f.startswith("AgentTimeoutError:") for f in graded_exit):
        return "agent_timeout"
    if any(f.startswith(CONTEXT_TAG) for f in findings):
        return "context_limit"
    turns = getattr(result, "n_turns", 0) or 0
    if (getattr(result, "budget_stop_count", 0) or 0) > 0 or (step_limit is not None and turns >= step_limit):
        return "call_limit"
    if exception or graded_exit:
        return "agent_error"
    return "done"


def ended_on_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Rollouts per `ended_on` among the logged rows that have one."""
    counts = dict.fromkeys(ENDED_ON, 0)
    for row in rows:
        reason = row.get("ended_on")
        if reason in counts:
            counts[str(reason)] += 1
    return {k: v for k, v in counts.items() if v}


class StepClock:
    """Step times of the trainer, and a warning for a step longer than `factor` times the median so far.

    Log only, never a stop: one hung tool call holds its group until the agent timeout (S0's step 3 took 33
    minutes), and the 2 h wall limit and the self-stop margin already bound that.
    """

    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor
        self.seconds: list[float] = []

    def record(self, step: int, seconds: float) -> tuple[str, str | None]:
        """The log line of this step, and a warning line if it was slow compared with the steps before it."""
        before = list(self.seconds)
        self.seconds.append(seconds)
        if not before:
            return f"step {step}: step_s={seconds:.1f}", None
        median = statistics.median(before)
        line = f"step {step}: step_s={seconds:.1f} median_so_far={median:.1f} ({len(before)} steps before)"
        slow = seconds > self.factor * median
        warning = (
            f"step {step} took {seconds:.0f} s, more than {self.factor:g} times the median {median:.0f} s "
            f"of the {len(before)} steps before it (a hung tool call or a saturated engine holds a group)"
            if slow
            else None
        )
        return line, warning


MIN_PEAK_IN_FLIGHT = 12
"""Amendment 8: the peak number of rollouts in flight between the end of step 1 and the end of step 3 must
reach this, or the generator is not keeping two groups running (TRL sets the allowance after each step from
that step's tokens, and step 1 runs on the larger initial allowance, so it is left out)."""
RESTART_GRAD_ACCUM = 8
CONCURRENCY_DELAY_S = 460.0
"""The check reads `rollouts.jsonl` when step 4 ends or this long after step 3 ends, whichever comes first: a
rollout is logged when it finishes, so the ones running at the end of step 3 need time to be counted."""


def in_flight(rows: Iterable[Mapping[str, Any]], start: float, end: float) -> tuple[int, float] | None:
    """Peak and mean number of rollouts running between `start` and `end` (epoch seconds), or None.

    A `rollouts.jsonl` row has `time` (when the rollout finished) and `wall_s` (how long it ran), so it ran
    from `time - wall_s` to `time`, clipped to the window. The mean is the summed run time over the window's
    length. TRL's `rollout/concurrency` is not used: it is sampled after a group finishes, when nothing
    runs, so it reads 0.0 or is absent in S0 and S3. A rollout still running at `end` is not in the file yet
    when the trainer asks, so its numbers are a slight under-estimate there.
    """
    spans = []
    for row in rows:
        if not row.get("wall_s") or not row.get("time"):
            continue
        first, last = float(row["time"]) - float(row["wall_s"]), float(row["time"])
        if first < end and last > start:
            spans.append((max(first, start), min(last, end)))
    if not spans or end <= start:
        return None
    events = sorted(
        [(first, 1) for first, _ in spans] + [(last, -1) for _, last in spans], key=lambda e: (e[0], e[1])
    )
    running = peak = 0
    for _, step in events:  # an end sorts before a start at the same instant
        running += step
        peak = max(peak, running)
    return peak, sum(last - first for first, last in spans) / (end - start)


def concurrency_report(peak: int, mean: float, run: Run1) -> tuple[str, bool]:
    """The line to log for the rollouts in flight between steps 1 and 3, and whether the peak is below 12."""
    low = peak < MIN_PEAK_IN_FLIGHT
    line = (
        f"rollouts in flight between the end of step 1 and the end of step 3: peak {peak}, mean {mean:.1f} "
        f"(peak threshold {MIN_PEAK_IN_FLIGHT}, max_concurrent_rollouts {run.max_concurrent_rollouts}, "
        f"GRAD_ACCUM {run.gradient_accumulation_steps})"
    )
    if low and run.gradient_accumulation_steps < RESTART_GRAD_ACCUM:
        line += f": peak below it, restart once with GRAD_ACCUM={RESTART_GRAD_ACCUM} (Amendment 8)"
    elif low:
        line += ": peak below it, and GRAD_ACCUM is already the restart value; do not restart again"
    return line, low


def log_step(clock: StepClock, out: str, step: int, step_s: float, end_time: float | None = None) -> None:
    """Log step N's time, the median so far, a warning for a slow step and how the rollouts so far ended
    (from `rollouts.jsonl`), and append a line to `step_times.jsonl` with the step's `end_time` (epoch
    seconds). Whatever goes wrong here (a full disk, a cut-short file) is logged and swallowed: this is
    bookkeeping and must never stop a training run."""
    try:
        line, warning = clock.record(step, step_s)
        logging.info("%s", line)
        if warning:
            logging.warning("%s", warning)
        try:
            ended = ended_on_counts(read_rows(Path(out) / "rollouts.jsonl"))
        except (OSError, ValueError):
            ended = {}
        logging.info("step %s: rollouts so far ended on %s", step, ended or "no recorded reason yet")
        row = {
            "step": step,
            "end_time": round(end_time if end_time is not None else time.time(), 1),
            "step_s": round(step_s, 1),
            "slow": bool(warning),
            "ended_on": ended,
        }
        with (Path(out) / "step_times.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
    except Exception:
        logging.exception("step %s: could not log the step time (training goes on)", step)


ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def make_adapter_readable(out: str) -> None:
    """Add group and other read permission to the adapter files (`ADAPTER_FILES`, nothing else) of `final/`
    and of every `checkpoint-*/` under `out`: the trainer container runs as root and writes mode 600, so the
    evaluation could not read them. Regular files only (a symbolic link is skipped, never followed); a missing
    file or directory is fine. Bookkeeping: a failure is logged and swallowed."""
    try:
        root = Path(out)
        for directory in [root / "final", *sorted(root.glob("checkpoint-*"))]:
            for name in ADAPTER_FILES:
                path = directory / name
                if path.is_file() and not path.is_symlink():
                    path.chmod(path.stat().st_mode | 0o044)
    except Exception:
        logging.exception("could not make the adapter files under %s readable (the adapter is saved)", out)


def add_memory_peak(log_history: list[Any], logs: dict[str, Any] | None, cuda: Any) -> None:
    """Add the GPU memory peak since the previous log to `logs` and to the newest `log_history` entry (the
    trainer appends it before `on_log` runs), as `perf/max_memory_allocated_gb` and
    `perf/max_memory_reserved_gb` (10^9 bytes), then reset the peak so that the next entry holds its own
    interval. The first interval includes the transient of the model load and the FP8 dequantization, so read
    the later entries for the steady peak. `cuda` is `torch.cuda`. Bookkeeping: whatever goes wrong is logged
    and swallowed."""
    try:
        peak = {
            "perf/max_memory_allocated_gb": round(cuda.max_memory_allocated() / 1e9, 2),
            "perf/max_memory_reserved_gb": round(cuda.max_memory_reserved() / 1e9, 2),
        }
        if isinstance(logs, dict):
            logs.update(peak)
        if log_history and isinstance(log_history[-1], dict):
            log_history[-1].update(peak)
        cuda.reset_peak_memory_stats()
    except Exception:
        logging.exception("could not read the GPU memory peak (training goes on)")


logger = logging.getLogger(__name__)

NOT_SERVED_PREFIX = "[WARN] model_not_served:"
"""Our finding (`training.model_not_served`, written by the OpenEnv server): a 404 for a model."""


def not_served_finding(model: str) -> str:
    return f"{NOT_SERVED_PREFIX} upstream returned 404: the model `{model}` does not exist"


def not_served_models(findings: Iterable[Any]) -> list[str]:
    """The model names that a rollout's findings record a 404 for (`not_served_finding`), in order."""
    names = []
    for finding in findings:
        text = str(finding)
        if text.startswith(NOT_SERVED_PREFIX):
            found = re.search(r"the model `([^`]+)` does not exist", text)
            if found:
                names.append(found.group(1))
    return names


POLICY_PREFIX = "trl-policy-"
"""The adapter names TRL's weight sync gives the policy (`trl-policy-v{N}`)."""


class EngineModels:
    """The model names the engine serves right now (`/v1/models`), or None when it cannot be read.

    Picklable (TRL pickles the ledger into its rollout worker). Standard library only.
    """

    def __init__(self, base_url: str, api_key: str, timeout: float = 5.0) -> None:
        self.url, self.api_key, self.timeout = base_url.rstrip("/") + "/v1/models", api_key, timeout

    def __call__(self) -> set[str] | None:
        request = urllib.request.Request(self.url, headers={"Authorization": f"Bearer {self.api_key}"})  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                return {str(model["id"]) for model in json.load(response)["data"]}
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
        ):  # IncompleteRead is no OSError
            return None


@dataclass(frozen=True)
class StopWindow:
    """The no-verdict and verifier-failed stop windows of one harness (`RewardLedger`)."""

    window: int = 50
    limit: float = 0.2
    failed_limit: float = 0.05


class RewardLedger:
    """Counts rollouts without a verdict (sandbox or verifier failure) and stops the run when there are many.

    TRL skips the reward function when the session cannot be created, the rollout call fails or the capture is
    rejected, so counting in the reward function misses most infrastructure failures. `LedgeredFactory` feeds
    this from the session itself instead. TRL runs the sessions in its rollout worker, not in the trainer
    process, so a stop condition found here is written to `stop_file`, which the trainer's callback looks for.
    More than `limit` of the last `window` rollouts without a verdict stops the run: a run that mostly fails
    to    grade is not training on anything.

    A joint run (several harnesses) gives `harness_windows`: each named harness then has its own window and
    limits, and a slow or crashing harness can neither trip nor hide behind another's numbers. `step_limits`
    is the model-call limit per harness. Without them (a Pi-only run) nothing changes.
    """

    def __init__(
        self,
        stop_file: str,
        window: int = 50,
        limit: float = 0.2,
        failed_limit: float = 0.05,
        log_file: str | None = None,
        step_limit: int | None = None,
        harness_windows: Mapping[str, StopWindow] | None = None,
        step_limits: Mapping[str, int] | None = None,
        loaded_models: Callable[[], set[str] | None] | None = None,
    ) -> None:
        self._no_model_warned = False
        self.loaded_models = (
            loaded_models  # None: a rollout whose adapter was unloaded is counted like any other
        )
        self.harness_windows = dict(harness_windows or {})
        self.step_limits = dict(step_limits or {})
        self.by_harness: dict[str, tuple[deque[bool], deque[bool]]] = {
            name: (deque(maxlen=w.window), deque(maxlen=w.window)) for name, w in self.harness_windows.items()
        }
        self.stop_file, self.window, self.limit = stop_file, window, limit
        self.step_limit = (
            step_limit  # model calls per rollout: `ended_on` calls a rollout that used them all `call_limit`
        )
        self.failed_limit, self.log_file = failed_limit, log_file
        self.recent: deque[bool] = deque(maxlen=window)
        self.failed: deque[bool] = deque(maxlen=window)
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def warn_no_model(self) -> None:
        """Once per ledger: a session of a run that checks adapters carries no model name. The check reads the
        findings, so it still works; this says that TRL's per-rollout adapter name (set on the factory, passed
        to `HarborSession._model`) did not reach the session, which is not what a LoRA run expects."""
        with self._lock:
            warned, self._no_model_warned = self._no_model_warned, True
        if not warned:
            logger.warning("a session has no `_model`: TRL's per-rollout adapter name did not reach it")

    def step_limit_for(self, harness: str | None) -> int | None:
        return self.step_limits.get(harness or "", self.step_limit)

    def record(self, verdict: bool, verifier_failed: bool = False, harness: str | None = None) -> None:
        """One rollout. `verifier_failed`: a verifier that started and crashed (scored 0, so a verdict).
        `harness`: counted in that harness's window when the ledger has one for it, else in the global one."""
        with self._lock:
            if harness in self.by_harness:
                spec = self.harness_windows[harness]
                recent, failed = self.by_harness[harness]
                window, limit, failed_limit, where = (
                    spec.window,
                    spec.limit,
                    spec.failed_limit,
                    f" ({harness})",
                )
            else:
                recent, failed = self.recent, self.failed
                window, limit, failed_limit, where = self.window, self.limit, self.failed_limit, ""
            recent.append(not verdict)
            failed.append(verifier_failed)
            missing, crashed = sum(recent), sum(failed)
            if len(recent) == window and missing / window > limit:
                self._stop(f"{missing} of the last {window} rollouts{where} had no verdict\n")
            elif len(failed) == window and crashed / window > failed_limit:
                self._stop(
                    f"{crashed} of the last {window} rollouts{where} had a verifier that started and failed "
                    "(scored 0): a verifier or infrastructure problem as much as a policy that breaks it\n"
                )

    def _stop(self, message: str) -> None:
        with open(self.stop_file, "w", encoding="utf-8") as file:  # noqa: PTH123
            file.write(message)

    def log(self, row: dict[str, Any]) -> None:
        """One line per rollout (reward, the verifier's flags, exit code) to `log_file`, if there is one."""
        if self.log_file is None:
            return
        with self._lock, open(self.log_file, "a", encoding="utf-8") as file:  # noqa: PTH123
            file.write(json.dumps({"time": round(time.time(), 1), **row}) + "\n")


class LedgeredSession:
    """A rollout session that reports its outcome to the ledger exactly once.

    The verdict is the server's reward at `verify`: a graded rollout counts even if its exit code is not 0 (an
    agent timeout or an API error after which the verifier still ran; TRL trains it). No verdict: the session
    did not start, `wait_for_completion` raised (not the agent's own timeout, which is graded), the server
    gave no reward, or the rollout finished but never reached `verify` (capture rejected). A call still
    blocked when the trainer closes the session, on an orderly stop, is not counted.

    Every member of OpenEnv's `ResourceSession` and `TrainableSession` is forwarded by an explicit method:
    TRL's `isinstance(session, TrainableSession)` looks at the class (`inspect.getattr_static` since Python
    3.12), which `__getattr__` does not satisfy.
    """

    def __init__(self, session: Any, ledger: RewardLedger, dispatched: float | None = None) -> None:
        self._session, self._ledger = session, ledger
        self._dispatched = (
            time.time() if dispatched is None else dispatched
        )  # when the rollout was dispatched
        self._lock = threading.Lock()
        self._waited = self._recorded = self._closed = False
        self._exit_code: int | None = None
        self._row: dict[str, Any] | None = None
        if ledger.loaded_models is not None and not getattr(session, "_model", None):
            ledger.warn_no_model()  # TRL names the adapter on the factory; a session without it is not on one

    def _finish(self, status: str, verdict: bool | None, **row: Any) -> bool:
        """The one outcome of this rollout: counted by the ledger now (`verdict` None: not counted, the
        trainer is stopping) and kept as the row to log, which `close` writes once the session is torn
        down. Later calls do nothing."""
        with self._lock:
            if self._recorded:
                return False
            self._recorded = True
        if verdict is not None:
            self._ledger.record(
                verdict,
                verifier_failed=bool(row.get("verifier_failed")),
                harness=getattr(self._session, "_harness", None),
            )
        self._row = {
            "status": status,
            "task_index": getattr(self._session, "_task_index", None),
            "harness": getattr(self._session, "_harness", None),
            "exit_code": self._exit_code,
            **row,
        }
        return True

    def _flush(self, close_s: float) -> None:
        """Write the row, after the inner session has been closed. `dispatch`: when the factory was asked for
        this rollout's session, nearest to TRL's own `t_dispatch` (TRL's `rollout/duration_s` counts from
        there). `close_s`: how long closing the session took (the sandbox teardown). `overhead_s`: what lies
        between the dispatch and this row besides the server's own clock, (time - dispatch) - wall_s, teardown
        included. A negative `overhead_s` means the dispatch time is wrong (taken after the rollout began)."""
        with self._lock:  # two closes (a stop closes sessions that are closing) must not write one row twice
            row, self._row = self._row, None
        if row is None:
            return
        timing: dict[str, Any] = {"dispatch": round(self._dispatched, 1), "close_s": round(close_s, 1)}
        if isinstance(row.get("wall_s"), (int, float)):
            timing["overhead_s"] = round(time.time() - self._dispatched - row["wall_s"], 1)
        self._ledger.log({**row, **timing})

    def wait_for_completion(self, *args: Any, **kwargs: Any) -> int:
        try:
            code = int(self._session.wait_for_completion(*args, **kwargs))
        except TimeoutError:
            self._waited = True  # graded all the same
            raise
        except BaseException as exc:
            if not self._closed:
                self._finish("wait_failed", False, error=type(exc).__name__)
            raise
        # OpenEnv's wait returns 1 instead of raising when the trainer closed the session under it.
        self._waited = not self._closed
        self._exit_code = code
        return code  # not a verdict: `verify` decides

    def _ending(self) -> dict[str, Any]:
        """Why the agent stopped and what it cost, from OpenEnv's rollout result (only what it carries)."""
        result = getattr(self._session, "result", None)
        if result is None:
            return {}
        harness = getattr(self._session, "_harness", None)
        row: dict[str, Any] = {"ended_on": ended_on(result, self._ledger.step_limit_for(harness))}
        tokens = getattr(result, "n_trainable_tokens", None)
        if self._ledger.harness_windows and isinstance(
            tokens, int
        ):  # joint runs only: the token share per harness
            row["tokens"] = tokens
        for key, name in (
            ("n_turns", "n_turns"),
            ("budget_stop_count", "budget_stops"),
            ("wall_s", "wall_s"),
        ):
            value = getattr(result, key, None)
            if isinstance(value, (int, float)):
                row[name] = round(value, 1) if isinstance(value, float) else value
        return row

    def verify(self, *args: Any, **kwargs: Any) -> Any:
        result = self._session.verify(*args, **kwargs)
        reward = getattr(result, "env_reward", None)
        # Only what the server read from the verifier's reward file, nothing from the agent's transcript.
        rewards = getattr(getattr(self._session, "result", None), "rewards", None) or {}
        ending = self._ending()
        # Joint runs: a rollout whose agent never reached the model (0 trainable tokens) is not a
        # sample, whatever the verifier said about the untouched task. It counts in its harness's
        # no-verdict window, so a dead harness trips its own stop, and its reward is None, so that
        # TRL leaves it out of the group's mean and std. `tokens` is only recorded in joint runs:
        # a Pi-only run is unchanged.
        no_model = ending.get("tokens") == 0 and reward is not None
        self._finish(
            "no_model_calls" if no_model else "graded" if reward is not None else "no_reward",
            reward is not None and not no_model,
            reward=reward,
            forbidden=rewards.get("forbidden"),
            suspicious=rewards.get("suspicious"),
            verifier_failed=bool(rewards.get("verifier_failed")),
            **ending,
        )
        if no_model:  # TRL turns a None reward into NaN: left out of the group's mean and std, advantage 0
            result = copy.copy(result)
            result.env_reward = None
        return result

    def _lost_adapter(self) -> str | None:
        """The policy adapter the engine refused this rollout (404) and no longer serves, else None.

        TRL's weight sync unloads `trl-policy-v{N - max_staleness - 1}` when it loads v{N}: a rollout that
        spans more syncs than `max_staleness` loses its adapter (404 on its next model call) and its sample
        is dropped as stale whatever happens to it. That is no infrastructure failure. The name comes from
        the rollout's own findings (the 404 record of `training.model_not_served`), not from the session; it
        must be a policy adapter that `/v1/models` no longer lists. An adapter that is still served, a name
        that is not a policy adapter, an engine that cannot be asked, or a failure with no such 404 (a reset,
        no model call) counts as before.
        """
        if self._ledger.loaded_models is None:
            return None
        result = getattr(self._session, "result", None)
        names = [
            name.rsplit("/", 1)[-1]
            for name in not_served_models(list(getattr(result, "findings", None) or []))
        ]
        names = [name for name in names if name.startswith(POLICY_PREFIX)]
        if not names:
            logger.info("rollout without a verdict has no 404 for a policy adapter in its findings: counted")
            return None
        loaded = self._ledger.loaded_models()
        if loaded is None:
            logger.warning("the engine's models could not be read: a rollout refused %s is counted", names)
            return None
        gone = [name for name in names if name not in loaded]
        if not gone:
            logger.info("the engine still serves %s, the rollout's 404 is counted", names)
            return None
        return gone[0]

    def close(self) -> None:
        self._closed = True
        if self._waited:
            # finished without reaching `verify`: the capture was refused. Say why (a rejected multi-root
            # capture of an OpenCode harness, for one), or a STOP_INFRA caused by them cannot be diagnosed.
            result = getattr(self._session, "result", None)
            fatal = next((f for f in getattr(result, "findings", None) or [] if "[FATAL" in str(f)), None)
            lost = self._lost_adapter()
            self._finish(
                "stale_adapter" if lost else "no_verify",
                None if lost else False,  # lost: stale by rule, the trainer drops it anyway
                **({"model": lost} if lost else {}),
                **{
                    k: str(v)[:300]
                    for k, v in (("error", getattr(result, "error", None)), ("finding", fatal))
                    if v
                },
                **self._ending(),
            )
        else:
            self._finish("closed", None)  # closed before the rollout ended: the trainer is stopping
        started = time.time()
        try:
            self._session.close()
        finally:  # the row is written even if the teardown raises
            self._flush(time.time() - started)

    def fetch_training_trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.fetch_training_trace(*args, **kwargs)

    def fetch_proxy_trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.fetch_proxy_trace(*args, **kwargs)

    def initial_messages(self) -> Any:
        return self._session.initial_messages()

    def list_tools(self) -> Any:
        return self._session.list_tools()

    def call_tool(self, *args: Any, **kwargs: Any) -> Any:
        return self._session.call_tool(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._session, name)


class LedgeredFactory:
    """A session factory whose sessions report to a ledger, and whose failures to create one are counted."""

    def __init__(self, factory: Any, ledger: RewardLedger) -> None:
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_ledger", ledger)

    def create(self, *args: Any, **kwargs: Any) -> LedgeredSession:
        dispatched = time.time()  # before the sandbox is asked for, so that its start-up counts as overhead
        try:
            session = self._factory.create(*args, **kwargs)
        except Exception as exc:
            harness = self._harness_of(*args[:1], **{k: v for k, v in kwargs.items() if k == "task"})
            self._ledger.record(False, harness=harness)
            self._ledger.log(
                {"status": "create_failed", "error": type(exc).__name__}
                | ({"harness": harness} if self._ledger.harness_windows else {})
            )
            raise
        return LedgeredSession(session, self._ledger, dispatched)

    def _harness_of(self, *task: Any, **kw: Any) -> str | None:
        """The harness a task would run on, when the factory routes (`joint.RoutingFactory.harness_for`)."""
        route = getattr(self._factory, "harness_for", None)
        try:
            return route(*task, **kw) if route else None
        except Exception:
            return None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in {"_factory", "_ledger"}:
            raise AttributeError(name)
        return getattr(self._factory, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._factory, name, value)  # TRL sets `model` per rollout

    def __getstate__(self) -> dict[str, Any]:
        return {"_factory": self._factory, "_ledger": self._ledger}

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "_factory", state["_factory"])
        object.__setattr__(self, "_ledger", state["_ledger"])


def ledgered(make: Callable[..., Any], ledger: RewardLedger, *args: Any, **kwargs: Any) -> LedgeredFactory:
    """`harness_session_factory` for TRL: `functools.partial(ledgered, make, ledger)` pickles into its worker."""  # noqa: E501
    return LedgeredFactory(make(*args, **kwargs), ledger)


def _number(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    return float(value) if isinstance(value, (int, float)) else default


GRADED = ("solved", "failed")
"""The outcomes of a rollout that has a verdict; `infra_error` has none and is run again on resume."""


def is_graded(row: Mapping[str, Any]) -> bool:
    """A screening row that counts: it has a verdict and its verifier did not fail.

    A row with `verifier_failed` is scored 0 in training (the policy must not profit from crashing the
    verifier), but a screening wants the task's real solve rate: it is not an attempt, and a resumed
    screening runs it again.
    """
    return row.get("outcome") in GRADED and not row.get("verifier_failed")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """The JSON lines of a results file.

    A last line that does not parse (a write cut short) is skipped with a warning; a bad line anywhere
    else is an error.
    """
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            if any(rest.strip() for rest in lines[number:]):
                raise ValueError(f"{path}: line {number} is not JSON") from None
            logging.getLogger(__name__).warning(
                "%s: skipping a truncated last line (%d bytes)", path, len(line)
            )
    return rows


def drop_partial_tail(path: str | Path) -> bool:
    """Cut a results file back to its last complete line, so that appending cannot glue a row to a fragment.

    Returns whether a fragment was dropped.
    """
    text = Path(path).read_bytes()
    body, _, tail = text.rpartition(b"\n")
    if not tail.strip():
        return False
    try:
        json.loads(tail)
        if text.endswith(b"\n"):
            return False
        Path(path).write_bytes(text + b"\n")  # a complete last row that only lacks its newline
        return False
    except ValueError:
        Path(path).write_bytes(body + b"\n" if body else b"")
        return True


def graded_pairs(rows: Iterable[Mapping[str, Any]]) -> set[tuple[str, int]]:
    """(task id, attempt) of the screening rows that are done: the graded ones only (`is_graded`).

    A resumed screening re-runs the `infra_error` and `verifier_failed` pairs and appends their new rows;
    the old rows stay, and `selection.solve_rates` ignores them.
    """
    return {(r["task_id"], r["attempt"]) for r in rows if is_graded(r)}


def screening_row(
    task_id: str,
    attempt: int,
    exit_code: int,
    reward: float | None,
    flags: dict[str, Any] | None = None,
    *,
    engine: str | None = None,
    duration_s: float | None = None,
    harness: str | None = None,
    agent_timeout_sec: float | None = None,
    agent_step_limit: int | None = None,
    purpose: str | None = None,
    sampling: Mapping[str, Any] | None = None,
    capture_refused: str | None = None,
) -> dict[str, Any]:
    """One results.jsonl row of a screening rollout.

    The outcome comes from the reward alone: a rollout the verifier graded is solved or failed even if the
    agent timed out or hit an API error (the exit code is OpenEnv's `ok`, not the agent's status), and one
    without a verdict is an infrastructure error, never a failure: the policy is not blamed for a sandbox that
    did not start. The exit code and the verifier's flags (`forbidden`, `suspicious`, `verifier_failed`) are
    kept as their own columns. `engine` (the endpoint that served the rollout) and `duration_s` (the rollout's
    wall time) are there so that two engines can be compared. `harness`, the agent limits used
    (`agent_timeout_sec`, `agent_step_limit`), a non-default `purpose` (`train`), the `sampling` sent and
    `capture_refused` (the first `[FATAL` finding of a rollout whose capture the trainer would refuse) are
    added only when given.
    """
    outcome = "infra_error" if reward is None else ("solved" if float(reward) >= 1.0 else "failed")
    return {
        "task_id": task_id,
        "attempt": attempt,
        "outcome": outcome,
        "reward": reward,
        "exit_code": exit_code,
        **(flags or {}),
        **({"engine": engine} if engine is not None else {}),
        **({"duration_s": round(duration_s, 1)} if duration_s is not None else {}),
        **({"harness": harness} if harness is not None else {}),
        **({"agent_timeout_sec": agent_timeout_sec} if agent_timeout_sec is not None else {}),
        **({"agent_step_limit": agent_step_limit} if agent_step_limit is not None else {}),
        **({"purpose": purpose} if purpose is not None else {}),
        **({"sampling": dict(sampling)} if sampling is not None else {}),
        **({"capture_refused": capture_refused[:300]} if capture_refused else {}),
    }


def harness_duration_reason(
    rows: Iterable[Mapping[str, Any]],
    timeouts: Mapping[str, float],
    run: Run1 | None = None,
) -> str | None:
    """The duration stop on the agent's own time (Amendment 10), per harness (a Pi-only run has one).

    For each harness in `timeouts` (its agent timeout), the median `wall_s` of its last
    `duration_window * num_generations` logged rollouts (three groups: about the last 3 steps' worth)
    above `duration_stop_frac` of its timeout stops the run. None until a harness has that many.
    """
    plan = run or Run1()
    size = plan.duration_window * plan.num_generations
    rows = list(rows)
    for name, timeout in timeouts.items():
        walls = [
            float(r["wall_s"])
            for r in rows
            if r.get("harness") == name and isinstance(r.get("wall_s"), (int, float))
        ]
        if len(walls) >= size:
            median = statistics.median(walls[-size:])
            if median > plan.duration_stop_frac * timeout:
                return (
                    f"{name}: median rollout duration {median:.0f} s over its last {size} rollouts is above "
                    f"{plan.duration_stop_frac:g} of its {timeout:.0f} s limit: "
                    "endpoint or sandboxes saturated"
                )
    return None
