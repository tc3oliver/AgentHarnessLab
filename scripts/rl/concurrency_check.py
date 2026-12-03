"""Amendment 8's check: the mean `rollout/concurrency` over the first two logged steps of a run.

    python scripts/rl/concurrency_check.py $EXP/out/<name>        # or its log_history.json

Prints the mean and exits 1 when it is below 12 (the trainer logs the same line itself after step 2). Below 12 with
`GRAD_ACCUM` under 6: restart once with `GRAD_ACCUM=6`. Stdlib only.
"""

import json
import sys
from pathlib import Path

from agent_harness_lab.training.grpo import Run1, concurrency_report, run1_from_env


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[1])
    file = path / "log_history.json" if path.is_dir() else path
    history = json.loads(file.read_text(encoding="utf-8"))
    plan_file = file.parent / "plan.json"
    try:
        grad_accum = int(
            json.loads(plan_file.read_text(encoding="utf-8"))["plan"]["gradient_accumulation_steps"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        grad_accum = Run1().gradient_accumulation_steps
    report = concurrency_report(
        [r for r in history if isinstance(r, dict)], run1_from_env({"GRAD_ACCUM": str(grad_accum)})[0]
    )
    if report is None:
        print(f"fewer than 2 logged steps carry rollout/concurrency in {file}", file=sys.stderr)
        return 2
    print(report[0])
    return 1 if report[1] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
