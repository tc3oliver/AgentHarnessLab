"""Derive calibration.json from oracle runs of the generated tasks.

    python calibrate.py SOURCE TASKS_DIR RUN_DIR [RUN_DIR ...]

SOURCE is `swegym` or `swesmith-py`, TASKS_DIR the generated task directory the runs used and RUN_DIR an
`agentlab eval` output directory with the `oracle` harness. A trial whose reference solution does not
resolve is
read from its `verifier/details.json`:

- a fail-to-pass test did not pass, or 50 or more pass-to-pass tests failed: the environment of the
  repository cannot verify tasks (`broken`);
- the verifier timed out (3000 s): the repository is `broken` too;
- fewer than 50 pass-to-pass tests failed and every fail-to-pass test passed: those tests are flaky or
  depend on the sandbox, so they are dropped from the pass-to-pass lists of that repository (`ignore_p2p`).

The existing file is read first and the new findings are merged into it. Review the diff before committing.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 50  # verify.py reports at most this many ids
COMPILED = (".pyx", ".pxd", ".pxi", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh")  # as in prepare.py


def main(source: str, tasks: Path, runs: list[Path]) -> None:
    path = HERE / "calibration.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"broken": {}, "ignore_p2p": {}}
    broken = set(data["broken"].get(source, []))
    ignore = {k: set(v) for k, v in data["ignore_p2p"].items()}
    for run in runs:
        for result in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(result)
            if row["outcome"] == "solved" or ("-pr_" in row["task_id"] and source == "swesmith-py"):
                continue  # pull-request mirror tasks are not used (prepare.py)
            task = tasks / row["task_id"]
            if not task.is_dir():
                continue  # a trial of the other source
            diffs = list((task / "solution").glob("*.diff"))
            if diffs and any(
                line.startswith("diff --git") and line.split()[-1].endswith(COMPILED)
                for line in diffs[0].read_text(encoding="utf-8", errors="replace").splitlines()
            ):
                continue  # needs a rebuild: prepare.py leaves such tasks out
            repository = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))["metadata"][
                "repository"
            ]
            if row["outcome"] == "verifier_error" and "Timeout" in str(row["error"]):
                broken.add(repository)  # verification does not finish in the verifier timeout
                continue
            details = list(
                (run / "harbor").glob(
                    f"oracle-attempt*-{row['dataset']}-{row['task_id']}/*/verifier/details.json"
                )
            )
            if row["outcome"] != "failed" or not details:
                print(f"not calibrated: {row['task_id']} {row['outcome']} {str(row['error'])[:100]}")
                continue
            info = json.loads(details[0].read_text(encoding="utf-8"))
            if info["f2p_not_passed"] or len(info["p2p_failed_or_missing"]) >= LIMIT:
                broken.add(repository)
            else:
                ignore.setdefault(repository.lower(), set()).update(info["p2p_failed_or_missing"])
    data["broken"][source] = sorted(broken, key=str.lower)
    sets = [{r.lower() for r in repos} for repos in data["broken"].values()]
    broken_everywhere = (
        set.intersection(*sets) if sets else set()
    )  # ignored tests of a repository kept in one source stay
    data["ignore_p2p"] = {k: sorted(v) for k, v in sorted(ignore.items()) if k not in broken_everywhere}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"{source}: {len(broken)} broken repositories, {sum(map(len, ignore.values()))} ignored p2p tests")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
