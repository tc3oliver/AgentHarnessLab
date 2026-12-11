"""S0 gate of the GRPO run (docs/plans/swe-grpo-run1.md, Amendment 3): read the trainer's log and ask the engine.

    s0_gate.py OUT_DIR_OR_LOG_HISTORY_JSON --adapter NAME [--url http://127.0.0.1:8110] [--model M] [--floor F]

Checks, exit 1 if any fails (every failure is printed):
- at least one training step is logged, and every step has a finite `loss`;
- on every step `sampling/sampling_logp_difference/mean` is at most 0.02 and `sampling/importance_sampling_ratio/max`
  at most 10 (a missing key is a failure here: the gate needs the numbers). For Qwen4-35B-A3B (Amendment 13) the
  limits are 2F and 100, F = 0.07 unless `--floor` gives the measured floor of the run's prompts, and a mean of the
  steps above 1.5F is printed as the trigger to re-open the faithful sparse attention (not a failure). The model is
  `--model` or the `plan.model` of the output directory's `plan.json`; without either, the limits above;
- (readout only) the median `n_turns` of the step-1 rollouts, a warning from 40 up;
- the engine's `/v1/models` lists the policy adapter NAME (required: the name the trainer's hot-load published; no
  guessing), and one chat request with it returns text. This is the hot-load check: it fails if the
  adapter the trainer published was not loaded, e.g. with speculative decoding on. The key is read from AGENTLAB_API_KEY.

A failure of the logprob or hot-load checks means serving falls back to FA without MTP and S0 is repeated. Restart the
engine before re-running S0: adapters loaded by the first attempt stay loaded under their names, and a re-run could pass on them.
Standard library only; the pure checks are tested in tests/test_grpo_plan.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

MAX_LOGP_DIFFERENCE = 0.02
MAX_IMPORTANCE_RATIO = 10.0
QWEN38_MODEL = "Qwen/Qwen3.8-27B"
QWEN4_MODEL = "Qwen/Qwen4-35B-A3B"
QWEN4_FLOOR = 0.07
"""The engine's own prefill-vs-decode mean |log-prob difference| (Amendment 13 (d))."""
QWEN4_MAX_IMPORTANCE_RATIO = 100.0
FLOOR_TOLERANCE = 0.2
GATE_MULTIPLE = 2.0
TRIGGER_MULTIPLE = 1.5
LOGP_KEY = "sampling/sampling_logp_difference/mean"
RATIO_KEY = "sampling/importance_sampling_ratio/max"


def load_history(path: Path) -> list[dict[str, Any]]:
    file = path / "log_history.json" if path.is_dir() else path
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{file} is not a list of log rows")
    return [row for row in data if isinstance(row, dict)]


def effective_floor(measured: float | None) -> float:
    """F for the limits: 0.07, unless the measured floor differs from it by more than 20% (Amendment 13 (d)4)."""
    if measured is None:
        return QWEN4_FLOOR
    if not math.isfinite(measured) or measured <= 0:
        raise ValueError(f"--floor must be a positive number, got {measured}")
    return measured if abs(measured - QWEN4_FLOOR) / QWEN4_FLOOR > FLOOR_TOLERANCE else QWEN4_FLOOR


def limits_for(model: str | None, floor: float | None = None) -> tuple[float, float]:
    """The (logprob gap, importance ratio) limits of a model's plan: Qwen3.8's 0.02 and 10, or Qwen4's 2F and 100.

    Only None (no plan.json: Qwen3.8), Qwen3.8 and Qwen4 are known; any other model is an error, not a default.
    """
    if model == QWEN4_MODEL:
        return round(GATE_MULTIPLE * effective_floor(floor), 6), QWEN4_MAX_IMPORTANCE_RATIO
    if model not in (None, QWEN38_MODEL):
        raise ValueError(f"unknown model {model!r}: the gate knows {QWEN38_MODEL} and {QWEN4_MODEL}")
    if floor is not None:
        raise ValueError("--floor belongs to the Qwen4 plan")
    return MAX_LOGP_DIFFERENCE, MAX_IMPORTANCE_RATIO


def plan_model(out: Path) -> str | None:
    """`plan.model` of the run's `plan.json` (the trainer writes it), or None."""
    try:
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))["plan"]["model"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return plan if isinstance(plan, str) else None


def trigger_note(history: list[dict[str, Any]], floor: float) -> str | None:
    """A line when the mean over the steps of the logprob gap is above 1.5 x the floor, else None."""
    values = [
        row[LOGP_KEY]
        for row in history
        if "loss" in row and isinstance(row.get(LOGP_KEY), (int, float)) and math.isfinite(row[LOGP_KEY])
    ]
    if not values:
        return None
    mean, trigger = sum(values) / len(values), round(TRIGGER_MULTIPLE * floor, 6)
    if mean <= trigger:
        return None
    return f"TRIGGER: the mean {LOGP_KEY} over the steps is {mean:.4g}, above {trigger} ({TRIGGER_MULTIPLE} x floor {floor})"


def check_history(
    history: list[dict[str, Any]],
    max_logp: float = MAX_LOGP_DIFFERENCE,
    max_ratio: float = MAX_IMPORTANCE_RATIO,
) -> list[str]:
    """Problems with the trainer's log: no step, a loss that is not finite, or a logprob gap or ratio too big."""
    steps = [row for row in history if "loss" in row]
    problems: list[str] = []
    if not steps:
        return ["the log has no training step with a loss"]
    for row in steps:
        step = row.get("step", "?")
        loss = row["loss"]
        if not isinstance(loss, (int, float)) or not math.isfinite(loss):
            problems.append(f"step {step}: loss is {loss!r}, not finite")
        for key, limit in ((LOGP_KEY, max_logp), (RATIO_KEY, max_ratio)):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                problems.append(f"step {step}: {key} is missing or not finite ({value!r})")
            elif value > limit:
                problems.append(f"step {step}: {key} is {value:.4g}, above {limit}")
    return problems


def http_json(url: str, key: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(  # noqa: S310
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        result: dict[str, Any] = json.load(response)
    return result


def check_engine(url: str, key: str, adapter: str) -> list[str]:
    try:
        models = [m["id"] for m in http_json(f"{url}/v1/models", key)["data"]]
    except Exception as error:
        return [f"{url}/v1/models failed: {error}"]
    if adapter not in models:
        return [f"/v1/models lists {models}: the adapter {adapter} is not loaded"]
    try:
        reply = http_json(
            f"{url}/v1/chat/completions",
            key,
            {"model": adapter, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8},
        )
    except Exception as error:
        return [f"a request with the adapter {adapter} failed: {error}"]
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        return [f"a request with the adapter {adapter} returned no choice"]
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    print(f"adapter {adapter}: served, reply {text!r}")
    return []


WARN_MEDIAN_TURNS = 40


def step1_median_turns(out: Path) -> float | None:
    """Median `n_turns` of the rollouts logged up to the end of step 1 (`rollouts.jsonl`, `step_times.jsonl` of the
    run's output directory), or None if either file or a row is missing. A readout, not a gate: S0c from the
    reference adapter is expected near the reference's 16 turns, a fresh LoRA near base's 80."""
    import statistics

    try:
        ends = [
            json.loads(line) for line in (out / "step_times.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        first = next(float(row["end_time"]) for row in ends if row.get("step") == 1)
        rows = [
            json.loads(line)
            for line in (out / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
    except (OSError, ValueError, StopIteration, KeyError):
        return None
    turns = [
        row["n_turns"]
        for row in rows
        if row.get("time", first + 1) <= first and isinstance(row.get("n_turns"), int)
    ]
    return float(statistics.median(turns)) if turns else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="the run's output directory or its log_history.json")
    parser.add_argument("--url", default="http://127.0.0.1:8110")
    parser.add_argument(
        "--adapter", required=True, help="the name the engine serves the policy adapter under"
    )
    parser.add_argument(
        "--model", help="the plan's model (default: plan.model of the output directory's plan.json)"
    )
    parser.add_argument(
        "--floor", type=float, help="Qwen4: the measured prefill-vs-decode floor (default 0.07)"
    )
    args = parser.parse_args(argv)
    out = args.log if args.log.is_dir() else args.log.parent
    recorded = plan_model(out)
    if args.model and recorded and args.model != recorded:
        parser.error(
            f"--model {args.model} differs from the model of plan.json ({recorded}): fix one of them"
        )
    model = args.model or recorded
    try:
        max_logp, max_ratio = limits_for(model, args.floor)
        floor = effective_floor(args.floor)
    except ValueError as error:
        parser.error(str(error))
    history = load_history(args.log)
    problems = check_history(history, max_logp, max_ratio)
    if model == QWEN4_MODEL:
        print(f"limits for {model}: logprob gap {max_logp}, importance ratio {max_ratio}")
        if args.floor is not None:
            kept = "kept" if floor == QWEN4_FLOOR else "used"
            print(
                f"floor {args.floor} measured, F = {floor} {kept} ({FLOOR_TOLERANCE:.0%} tolerance around {QWEN4_FLOOR})"
            )
        note = trigger_note(history, floor)
        if note:
            print(note)
    problems += check_engine(args.url, os.environ.get("AGENTLAB_API_KEY", ""), args.adapter)
    turns = step1_median_turns(args.log if args.log.is_dir() else args.log.parent)
    if turns is None:
        print("step-1 median n_turns: not available (rollouts.jsonl or step_times.jsonl)")
    else:
        print(f"step-1 median n_turns: {turns:g} (expected near the reference's 16, not base's 80)")
        if turns >= WARN_MEDIAN_TURNS:
            print(
                f"WARN: step-1 median n_turns {turns:g} is {WARN_MEDIAN_TURNS} or more: the init adapter may not be served"
            )
    for problem in problems:
        print("FAIL:", problem)
    print("S0 gate:", "FAILED" if problems else "passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
