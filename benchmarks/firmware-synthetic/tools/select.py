"""Rank the candidate tasks of a synthetic benchmark. Fixed rule, no model result is ever read.

    python select.py CANDIDATES_JSON OUT_JSON

Pool: a function of a `.c` file under src/ that the unit tests run (>= 80% of its executable lines, by at least one
test), 6 to 80 executable lines, a return type the stub can produce, parameters the stub can cast, and a body
that occurs nowhere else in the repository. dsp/fru.c and dsp/bios.c are left to the spec-driven benchmark and
src/transport/test.c is test support.

Tiers (the only difficulty knob is the number of removed functions):
  easy    one pool function
  medium  two pool functions on one call: A calls B (directed pair, both in the pool)
  hard    four pool functions of one command family: same file, same stem (name without encode_/decode_/pldm_
          prefix and _req/_resp suffix); with more than four members, the four lowest ranks

Every list is ordered by sha256("agentlab-synth-v1:" + key).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

EXCLUDED_FILES = {"src/dsp/fru.c", "src/dsp/bios.c", "src/transport/test.c"}
SIMPLE = {"void", "bool", "int", "ssize_t", "size_t"} | {
    f"{u}int{n}_t" for u in ("", "u") for n in (8, 16, 32, 64)
}


def rank(key: str) -> str:
    return hashlib.sha256(f"agentlab-synth-v1:{key}".encode()).hexdigest()


def in_pool(c: dict) -> bool:
    return (
        c["file"] not in EXCLUDED_FILES
        and 6 <= c["exec_lines"] <= 80
        and c["covered"] >= 0.8
        and bool(c["tests"])
        and (c["ret"] in SIMPLE or c["ret"].endswith("*"))
        and c["params"] is not None
        and c["body_copies"] == 0
    )


def stem(name: str) -> str:
    name = re.sub(r"^(pldm_|encode_|decode_|pack_|unpack_)+", "", name)
    return re.sub(r"_(req|resp|request|response)$", "", name)


def ranked(candidates: list[dict]) -> dict[str, list[list[str]]]:
    pool = {c["id"]: c for c in candidates if in_pool(c)}
    by_name = {c["name"]: c["id"] for c in pool.values()}
    easy = sorted(pool, key=lambda i: rank(i))
    pairs = [
        (c["id"], by_name[callee])
        for c in pool.values()
        for callee in c["callees"]
        if callee in by_name and by_name[callee] != c["id"]
    ]
    medium = sorted(set(pairs), key=lambda p: rank(f"medium:{p[0]}>{p[1]}"))
    families: dict[tuple[str, str], list[str]] = {}
    for c in pool.values():
        families.setdefault((c["file"], stem(c["name"])), []).append(c["id"])
    hard = sorted(
        (sorted(sorted(ids, key=rank)[:4]) for key, ids in families.items() if len(ids) >= 4),
        key=lambda ids: rank("hard:" + "|".join(ids)),
    )
    return {"easy": [[i] for i in easy], "medium": [list(p) for p in medium], "hard": hard}


def main() -> None:
    candidates = json.loads(Path(sys.argv[1]).read_text())
    result = ranked(candidates)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n")
    print({tier: len(items) for tier, items in result.items()}, "pool", sum(in_pool(c) for c in candidates))


if __name__ == "__main__":
    main()
