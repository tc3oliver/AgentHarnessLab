"""Amendment 8's check: the peak number of rollouts in flight between the end of step 1 and the end of step 3.

    python scripts/rl/concurrency_check.py $EXP/out/<name>

From `rollouts.jsonl` (`time` is when a rollout finished, `wall_s` how long it ran) and the `end_time` of each
step in `step_times.jsonl` (step 1 is left out because it runs on the larger initial allowance). Prints the peak
and the mean beside it. Exit 0 if the peak is at least 12, 1 below (restart once with `GRAD_ACCUM=8`), 2 if
`plan.json`, `step_times.jsonl` or `rollouts.jsonl` is missing or unreadable or the run has not reached step 3.
The trainer logs the same line itself when step 4 ends, or 460 s after step 3 ends if that comes first, so that
rollouts still running at the end of step 3 are counted; run this script after that. Note: since PR #53 `time` is written
after the sandbox teardown, so a rollout's end is `time - close_s` and its start is `dispatch` (rows that have them; older runs
have neither, and this script, which reads `time - wall_s`, is unchanged by that). TRL's `rollout/concurrency`
is not used: it is sampled after a group finishes, when nothing runs.
"""

import json
import sys
from pathlib import Path

from agent_harness_lab.training.grpo import Run1, concurrency_report, in_flight, read_rows


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1])
    try:
        run = Run1(**json.loads((out / "plan.json").read_text(encoding="utf-8"))["plan"])
        ends = {}
        for row in read_rows(out / "step_times.jsonl"):
            ends[int(row["step"])] = float(row["end_time"])
        rows = read_rows(out / "rollouts.jsonl")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            f"cannot read the run's plan.json, step_times.jsonl (with a time per step) and rollouts.jsonl: {error!r}",
            file=sys.stderr,
        )
        return 2
    if 1 not in ends or 3 not in ends:
        print("not at step 3 yet (step_times.jsonl lacks step 1 or 3)", file=sys.stderr)
        return 2
    found = in_flight(rows, ends[1], ends[3])
    if found is None:
        print("no rollout with a start and end time between steps 1 and 3", file=sys.stderr)
        return 2
    line, low = concurrency_report(found[0], found[1], run)
    print(line)
    return 1 if low else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
