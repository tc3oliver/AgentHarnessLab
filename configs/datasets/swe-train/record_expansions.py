"""Record, from oracle runs, the exact nodeids that ids pytest cannot select exactly stand for.

    python record_expansions.py RUN_DIR [RUN_DIR ...]

Ids that are truncated (`test[long param` without the closing bracket) or hold non-ASCII characters
are matched by prefix or base name. In a run of the reference solution that passed, `details.json` lists
the nodeids each such id matched (`expansions`). They are merged into `expansions.json` and `prepare.py`
writes them into `tests/config.json` (`expanded`), after which the verifier needs every one of them
present and PASSED, so a parametrised case that goes missing is not covered by its siblings. Tasks that no
oracle run has seen keep the prefix match; the `details.json` of their grading lists them under
`unrecorded`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(runs: list[Path]) -> None:
    path = HERE / "expansions.json"
    data: dict[str, dict[str, list[str]]] = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    )
    added = 0
    for run in runs:
        rows = map(json.loads, (run / "results.jsonl").read_text(encoding="utf-8").splitlines())
        solved = {row["task_id"] for row in rows if row["outcome"] == "solved"}
        for details in (run / "harbor").glob("oracle-attempt*/*/verifier/details.json"):
            info = json.loads(details.read_text(encoding="utf-8"))
            expansions = {k: v for k, v in info.get("expansions", {}).items() if v}
            instance = next((t for t in solved if details.parents[2].name.endswith(f"-{t}")), None)
            if instance and info.get("resolved") and expansions:
                data[instance] = expansions
                added += 1
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{added} tasks recorded, {len(data)} in {path.name}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
