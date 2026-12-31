"""List the functions of libpldm that its unit tests cover, with what the selection rule needs.

    python coverage.py SOURCE_ROOT OUT_JSON      (run inside the build image: needs gcc, gcov, meson, ctags)

Builds a copy of SOURCE_ROOT with coverage, runs every meson test on its own, and keeps for each function
(boundaries from ctags, because gcov reports a wrong start line for functions declared with the ABI macros):
the executable lines in its span, the share of them that some test runs, the tests that run any of them, its
return type and parameter names, the functions it calls (from -fcallgraph-info) and a hash of its body.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SIMPLE_TYPES = {"void", "bool", "int", "ssize_t", "size_t", "char"} | {
    f"{u}int{n}_t" for u in ("", "u") for n in (8, 16, 32, 64)
}


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def build(src: Path, work: Path) -> None:
    shutil.copytree(src, work, dirs_exist_ok=True)
    setup = ["meson", "setup", "build", "-Dtests=true", "-Db_coverage=true", "-Dbuildtype=debug"]
    setup += ["-Dwerror=false", "-Dc_args=-fcallgraph-info"]
    for cmd in (setup, ["ninja", "-C", "build"]):
        r = sh(cmd, cwd=work)
        if r.returncode:
            sys.exit(r.stdout[-2000:] + r.stderr[-2000:])


def line_coverage(work: Path) -> tuple[dict[str, dict[str, list[int]]], dict[str, set[int]]]:
    tests = [t["name"] for t in json.loads(sh(["meson", "introspect", "build", "--tests"], cwd=work).stdout)]
    hit: dict[str, dict[str, list[int]]] = {}
    executable: dict[str, set[int]] = {}
    for name in sorted(tests):
        for f in glob.glob(str(work / "build/**/*.gcda"), recursive=True):
            os.remove(f)
        sh(["meson", "test", "-C", "build", "--no-rebuild", name], cwd=work)
        lines: dict[str, set[int]] = {}
        for gcda in glob.glob(str(work / "build/**/*.gcda"), recursive=True):
            out = sh(["gcov", "--json-format", "--stdout", "-o", os.path.dirname(gcda), gcda]).stdout
            for chunk in out.splitlines():
                doc = json.loads(chunk)
                for f in doc.get("files", []):
                    path = os.path.normpath(os.path.join(doc["current_working_directory"], f["file"]))
                    rel = os.path.relpath(path, work)
                    if not (rel.startswith("src/") and rel.endswith(".c")):
                        continue
                    for ln in f.get("lines", []):
                        executable.setdefault(rel, set()).add(ln["line_number"])
                        if ln["count"] > 0:
                            lines.setdefault(rel, set()).add(ln["line_number"])
        hit[name] = {k: sorted(v) for k, v in lines.items()}
    return hit, executable


def call_graph(work: Path) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = {}
    for ci in glob.glob(str(work / "build/**/*.ci"), recursive=True):
        for m in re.finditer(r'edge: \{ sourcename: "([^"]+)" targetname: "([^"]+)"', Path(ci).read_text()):
            edges.setdefault(m[1], set()).add(m[2])
    return edges


def ctags_functions(work: Path, paths: list[str]) -> list[dict]:
    out = sh(
        ["ctags", "--output-format=json", "--fields=+neKSsz", "--kinds-C=f", "--kinds-C++=f", "-R", *paths],
        cwd=work,
    )
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    return [r for r in rows if r.get("kind") == "function" and "end" in r]


def params_of(signature: str) -> list[str] | None:
    """Parameter names, or None when the signature has something the stub cannot cast (varargs, callbacks)."""
    inner = signature.strip()[1:-1].strip()
    if inner in ("", "void"):
        return []
    names, depth, current = [], 0, ""
    for ch in inner + ",":
        if ch == "," and depth == 0:
            if "..." in current or "(" in current:
                return None
            found = re.findall(r"[A-Za-z_]\w*", current.split("[")[0])
            if len(found) < 2:
                return None
            names.append(found[-1])
            current = ""
            continue
        depth += (ch in "([" and 1) or -(ch in ")]")
        current += ch
    return names


def normalized(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"\s+", "", re.sub(r"//.*", "", text))


def body_text(work: Path, row: dict) -> str:
    lines = (work / row["path"]).read_text(errors="replace").splitlines()[row["line"] - 1 : row["end"]]
    text = "\n".join(lines)
    return text[text.find("{") :]


def main() -> None:
    src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    work = Path("/tmp/synth-coverage")
    build(src, work)
    hit, executable = line_coverage(work)
    graph = call_graph(work)
    functions = [r for r in ctags_functions(work, ["src"]) if r["path"].endswith(".c")]
    everything = ctags_functions(work, ["src", "include", "tests", "bindings"])
    seen: dict[str, int] = {}
    for r in everything:
        key = hashlib.sha256(normalized(body_text(work, r)).encode()).hexdigest()
        seen[key] = seen.get(key, 0) + 1
    names = {r["name"] for r in functions}
    result = []
    for r in functions:
        path, start, end = r["path"], r["line"], r["end"]
        lines = sorted(x for x in executable.get(path, set()) if start <= x <= end)
        if not lines:
            continue
        run_by = [t for t, h in hit.items() if any(start <= x <= end for x in h.get(path, []))]
        covered = {x for h in hit.values() for x in h.get(path, []) if start <= x <= end}
        ret = re.sub(r"LIBPLDM_\w+\s*", "", r.get("typeref", "").removeprefix("typename:")).strip()
        digest = hashlib.sha256(normalized(body_text(work, r)).encode()).hexdigest()
        result.append(
            {
                "id": f"{path}::{r['name']}",
                "name": r["name"],
                "file": path,
                "start": start,
                "end": end,
                "exec_lines": len(lines),
                "covered": len(covered) / len(lines),
                "tests": sorted(run_by),
                "static": r["pattern"].lstrip("/^").startswith("static"),
                "ret": ret,
                "params": params_of(r.get("signature", "()")),
                "callees": sorted(c for c in graph.get(r["name"], set()) if c in names and c != r["name"]),
                "body_copies": seen[digest] - 1,
            }
        )
    out.write_text(json.dumps(sorted(result, key=lambda c: c["id"]), indent=1) + "\n")
    print(f"{len(result)} covered-or-not functions with executable lines -> {out}")


if __name__ == "__main__":
    main()
