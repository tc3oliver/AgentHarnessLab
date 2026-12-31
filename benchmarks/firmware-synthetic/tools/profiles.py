"""Print the profile lists of the catalog entry from the admission logs. Fixed rule, in admission (= hash) order.

    python profiles.py LIBPLDM_DIR

full   every admitted task
quick  the first 7 admitted tasks of each tier (easy: at most 3 per source file)
smoke  the first admitted task of each tier
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def admitted(directory: Path, tier: str) -> list[dict]:
    log = json.loads((directory / f"admission-{tier}.json").read_text())
    return [e for e in log if e["status"] == "admitted"]


def profiles(directory: Path) -> dict[str, list[str]]:
    full: list[str] = []
    quick: list[str] = []
    smoke: list[str] = []
    for tier in TIERS:
        entries = admitted(directory, tier)
        per_file: dict[str, int] = {}
        chosen: list[str] = []
        for e in entries:
            if len(chosen) == 7:
                break
            if tier == "easy" and per_file.get(e["files"][0], 0) >= 3:
                continue
            per_file[e["files"][0]] = per_file.get(e["files"][0], 0) + 1
            chosen.append(e["id"])
        full += [e["id"] for e in entries]
        quick += chosen
        smoke.append(chosen[0])
    return {"smoke": smoke, "quick": quick, "full": full}


if __name__ == "__main__":
    for name, ids in profiles(Path(sys.argv[1])).items():
        print(name, len(ids), *ids)
