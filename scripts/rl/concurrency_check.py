"""Amendment 8's check: the mean number of rollouts in flight over the first two optimiser steps.

    python scripts/rl/concurrency_check.py $EXP/out/<name>

From `rollouts.jsonl` (`time` is when a rollout finished, `wall_s` how long it ran) between the first rollout's start and the time
checkpoint-2 was written (`save_steps` is 2). TRL's `rollout/concurrency` is not used: it is 0.0 or absent in the logged steps. The trainer logs
the same number itself at the end of step 2. Exit 0 at 12 or more, 1 below (restart once with `GRAD_ACCUM=6` if `GRAD_ACCUM` is under 6),
2 if the run has not reached step 2. A rollout that ended after step 2 counts up to that time; one that is not in the file yet does not.
"""

import json
import sys
from pathlib import Path

from agent_harness_lab.training.grpo import Run1, concurrency_report, mean_in_flight, read_rows, run1_from_env


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1])
    checkpoint, rollouts = out / "checkpoint-2", out / "rollouts.jsonl"
    if not checkpoint.is_dir() or not rollouts.exists():
        print("not at step 2 yet (no checkpoint-2 or rollouts.jsonl)", file=sys.stderr)
        return 2
    mean = mean_in_flight(read_rows(rollouts), checkpoint.stat().st_mtime)
    if mean is None:
        print("no rollout with a start and end time before checkpoint-2", file=sys.stderr)
        return 2
    try:
        grad_accum = int(
            json.loads((out / "plan.json").read_text(encoding="utf-8"))["plan"]["gradient_accumulation_steps"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        grad_accum = Run1().gradient_accumulation_steps
    line, low = concurrency_report(mean, run1_from_env({"GRAD_ACCUM": str(grad_accum)})[0])
    print(line)
    return 1 if low else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
