"""Remove and restore function bodies at fixed byte offsets, checking hashes at every step.

    python stub.py apply   STUB_JSON ROOT   # replace each body by its stub (also used in the image build)
    python stub.py restore RESTORE_JSON ROOT   # put the original bodies back; checks the file hash

STUB_JSON holds no original text, only the hash of what it replaces. RESTORE_JSON (kept with the oracle) also
holds the original bodies. Offsets refer to the pristine file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def body_span(text: bytes, start_line: int, end_line: int) -> tuple[int, int]:
    """Byte span of `{ ... }` of the function whose name is on `start_line` and whose last line is `end_line`."""
    offsets = [0]
    for i, c in enumerate(text):
        if c == 0x0A:
            offsets.append(i + 1)
    depth, seen, i = 0, False, offsets[start_line - 1]
    while i < len(text):
        c = text[i]
        if c == ord("("):
            depth += 1
        elif c == ord(")"):
            depth, seen = depth - 1, True
        elif c == ord("{") and depth == 0 and seen:
            break
        i += 1
    else:
        raise ValueError("no function body found")
    stop = offsets[end_line] if end_line < len(offsets) else len(text)
    end = text.rfind(b"}", i, stop) + 1
    if end <= i or text[i:end].count(b"{") != text[i:end].count(b"}"):
        raise ValueError("unbalanced function body")
    return i, end


def stub_text(ret: str, params: list[str]) -> bytes:
    """A body that compiles without warnings and returns the neutral value of the return type."""
    lines = ["{"] + [f"\t(void){p};" for p in params]
    if ret != "void":
        lines.append("\treturn " + ("false" if ret == "bool" else "NULL" if ret.endswith("*") else "0") + ";")
    return ("\n".join(lines) + "\n}").encode()


def build_specs(root: Path, targets: list[dict]) -> tuple[dict, dict]:
    """The (stub, restore) JSON documents for `targets` (file, start, end, ret, params) of the tree at `root`.

    Both are derived from the pristine files only, so the same targets always give the same documents."""
    stub: dict = {"files": {}}
    restore: dict = {"files": {}}
    for t in sorted(targets, key=lambda t: (t["file"], t["start"])):
        data = (root / t["file"]).read_bytes()
        start, end = body_span(data, t["start"], t["end"])
        entry = {
            "offset": start,
            "end": end,
            "orig_sha256": sha(data[start:end]),
            "stub": stub_text(t["ret"], t["params"]).decode(),
        }
        for doc, extra in ((stub, {}), (restore, {"orig": data[start:end].decode()})):
            file = doc["files"].setdefault(t["file"], {"sha256": sha(data), "targets": []})
            file["targets"].append({**entry, **extra})
    return stub, restore


def _edit(spec: dict, root: Path, restoring: bool) -> None:
    for name, entry in spec["files"].items():
        path = root / name
        data = path.read_bytes()
        if not restoring and sha(data) != entry["sha256"]:
            raise SystemExit(f"{name}: file differs from the pinned source")
        delta = 0
        for t in sorted(entry["targets"], key=lambda t: t["offset"]):
            old, new = (t["stub"].encode(), t["orig"].encode()) if restoring else (None, t["stub"].encode())
            start = t["offset"] + delta
            if restoring:
                assert old is not None
                end = start + len(old)
                if data[start:end] != old:
                    raise SystemExit(f"{name}: stub not found at offset {start}")
            else:
                end = t["end"] + delta
                if sha(data[start:end]) != t["orig_sha256"]:
                    raise SystemExit(f"{name}: body at offset {start} differs from the pinned source")
            data = data[:start] + new + data[end:]
            if not restoring:  # restoring left to right: everything before `start` is already pristine
                delta += len(new) - (end - start)
        if restoring and sha(data) != entry["sha256"]:
            raise SystemExit(f"{name}: restored file is not byte-identical to the original")
        path.write_bytes(data)


def main() -> None:
    mode, spec_file, root = sys.argv[1:4]
    if mode not in ("apply", "restore"):
        raise SystemExit(__doc__)
    _edit(json.loads(Path(spec_file).read_text()), Path(root), mode == "restore")


if __name__ == "__main__":
    main()
