"""Put the boot block (boot_block.txt) into every verifier: `python3 benchmarks/firmware/tools/sync_boot.py`.
The block goes right after the `EXPECTED_SELF = ...` line, or replaces the copy already there."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BLOCK = (Path(__file__).parent / "boot_block.txt").read_text()
PATTERN = re.compile(r"# --- boot:begin.*?# --- boot:end\n", re.S)


def verifiers() -> list[Path]:
    found = sorted(ROOT.glob("benchmarks/**/tools/verify*.py"))
    return [p for p in found if "EXPECTED_SELF" in p.read_text()]


def sync(path: Path) -> bool:
    text = path.read_text()
    if PATTERN.search(text):
        new = PATTERN.sub(lambda _: BLOCK, text, count=1)
    else:
        new = re.sub(
            r"(^EXPECTED_SELF = .*\n)", lambda m: m.group(1) + "\n\n" + BLOCK, text, count=1, flags=re.M
        )
    if new != text:
        path.write_text(new)
    return new != text


if __name__ == "__main__":
    for p in verifiers():
        print(("updated " if sync(p) else "ok ") + p.relative_to(ROOT).as_posix())
    sys.exit(0)
