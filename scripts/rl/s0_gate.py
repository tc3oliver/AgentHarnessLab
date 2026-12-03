"""S0 gate of the GRPO run (docs/plans/swe-grpo-run1.md, Amendment 3): read the trainer's log and ask the engine.

    s0_gate.py OUT_DIR_OR_LOG_HISTORY_JSON [--url http://127.0.0.1:8110] [--adapter NAME] [--base-model NAME]

Checks, exit 1 if any fails (every failure is printed):
- at least one training step is logged, and every step has a finite `loss`;
- on every step `sampling/sampling_logp_difference/mean` is at most 0.02 and `sampling/importance_sampling_ratio/max`
  at most 10 (a missing key is a failure here: the gate needs the numbers);
- the engine's `/v1/models` lists the policy adapter (the one named, else any model other than the base and the
  reference `pi-adapted`), and one chat request with it returns text. This is the hot-load check: it fails if the
  adapter the trainer published was not loaded, e.g. with speculative decoding on. The key is read from AGENTLAB_API_KEY.

A failure of the logprob or hot-load checks means serving falls back to FA without MTP and S0 is repeated.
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
LOGP_KEY = "sampling/sampling_logp_difference/mean"
RATIO_KEY = "sampling/importance_sampling_ratio/max"
REFERENCE_ADAPTER = "pi-adapted"


def load_history(path: Path) -> list[dict[str, Any]]:
    file = path / "log_history.json" if path.is_dir() else path
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{file} is not a list of log rows")
    return [row for row in data if isinstance(row, dict)]


def check_history(history: list[dict[str, Any]]) -> list[str]:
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
        for key, limit in ((LOGP_KEY, MAX_LOGP_DIFFERENCE), (RATIO_KEY, MAX_IMPORTANCE_RATIO)):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                problems.append(f"step {step}: {key} is missing or not finite ({value!r})")
            elif value > limit:
                problems.append(f"step {step}: {key} is {value:.4g}, above {limit}")
    return problems


def pick_adapter(models: list[str], base: str, adapter: str | None) -> str | None:
    """The policy adapter among the served models: the named one, else the only candidate other than the
    base and the reference adapter (the newest by name if several)."""
    if adapter:
        return adapter if adapter in models else None
    candidates = sorted(m for m in models if m not in {base, REFERENCE_ADAPTER})
    return candidates[-1] if candidates else None


def http_json(url: str, key: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(  # noqa: S310
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        result: dict[str, Any] = json.load(response)
    return result


def check_engine(url: str, key: str, base: str, adapter: str | None) -> list[str]:
    try:
        models = [m["id"] for m in http_json(f"{url}/v1/models", key)["data"]]
    except Exception as error:
        return [f"{url}/v1/models failed: {error}"]
    name = pick_adapter(models, base, adapter)
    if name is None:
        wanted = adapter or "a policy adapter"
        return [f"/v1/models lists {models}: {wanted} is not loaded"]
    try:
        reply = http_json(
            f"{url}/v1/chat/completions",
            key,
            {"model": name, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8},
        )
        text = reply["choices"][0]["message"].get("content")
    except Exception as error:
        return [f"a request with the adapter {name} failed: {error}"]
    if not reply.get("choices"):
        return [f"a request with the adapter {name} returned no choice"]
    print(f"adapter {name}: served, reply {text!r}")
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="the run's output directory or its log_history.json")
    parser.add_argument("--url", default="http://127.0.0.1:8110")
    parser.add_argument("--adapter", help="name the engine serves the policy adapter under")
    parser.add_argument("--base-model", default="Qwen/Qwen3.8-27B")
    args = parser.parse_args(argv)
    problems = check_history(load_history(args.log))
    problems += check_engine(args.url, os.environ.get("AGENTLAB_API_KEY", ""), args.base_model, args.adapter)
    for problem in problems:
        print("FAIL:", problem)
    print("S0 gate:", "FAILED" if problems else "passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
