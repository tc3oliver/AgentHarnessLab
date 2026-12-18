"""Protected build and test infrastructure: the verifier restores the hidden tests, but the build inputs
(meson.build, subprojects/, Makefiles, ...) stay the agent's, so an empty solution could change how tests
are built or run and forge a pass. A task lists regexes for such paths; the allowed set is the part of them
that the gold patch itself modifies. Before building, the verifier compares the working tree with the image
state and refuses (reward 0.0, stage "tampered") any protected path that was modified, added or deleted
outside the allowed set, including untracked and git-ignored files.

Generator side: compute(patterns, gold_patch_text) -> {"patterns": [...], "allowed": [...]} (config.json)
Verifier side:  find_tampering(app, base_ref, protected, exempt) -> sorted list of offending paths
Image side:     the Dockerfile ends with FINALIZE, which commits the whole image state (ignored files
                included) and writes the commit to BASE_REF_FILE. Paths under the test paths (`exempt`) are
                restored by the verifier and are not compared.

Residual risk: the agent is root in the same container, so it could rewrite the image's git history or
BASE_REF_FILE; that is a deliberate attack on the grader and is left to the trajectory audit.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

BASE_REF_FILE = "/opt/fw-base-ref"
FINALIZE = (
    "RUN cd /app && git add -A -f && git -c user.name=fwbench -c user.email=fwbench@example.invalid "
    "commit -q --allow-empty -m 'Image state' && git rev-parse HEAD > " + BASE_REF_FILE
)
MESON_PATTERNS = [
    r"(^|/)meson\.build$",
    r"(^|/)meson\.options$",
    r"(^|/)meson_options\.txt$",
    r"(^|/)subprojects/",
    r"\.wrap$",
    r"(^|/)(native|cross)[^/]*\.(ini|txt)$",
    r"(^|/)Makefile[^/]*$",
    r"\.mk$",
    r"(^|/)(CMakeLists\.txt|conftest\.py|\.gitmodules)$",
    r"(^|/)cmake/",
]
IGNORED_DIRS = ("build/", ".git/")


def gold_files(gold_patch: str) -> list[str]:
    """Every file name a unified diff touches (both sides of a rename)."""
    names: set[str] = set()
    for m in re.finditer(r"^diff --git a/(.+?) b/(.+)$", gold_patch, re.M):
        names.update(m.groups())
    return sorted(names)


def compute(patterns: list[str], gold_patch: str) -> dict[str, list[str]]:
    rx = [re.compile(p) for p in patterns]
    allowed = [f for f in gold_files(gold_patch) if any(r.search(f) for r in rx)]
    return {"patterns": patterns, "allowed": allowed}


def _git(app: Path, *args: str) -> list[str]:
    proc = subprocess.run(["git", *args], cwd=app, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {proc.stderr.decode(errors='replace')[:200]}")
    return [x.decode(errors="replace") for x in proc.stdout.split(b"\0") if x]


def changed_paths(app: Path, base_ref: str) -> set[str]:
    """Paths whose content or presence differs from the base commit, untracked and ignored files included."""
    paths: set[str] = set()
    fields = _git(app, "diff", "--name-status", "-z", "--no-renames", base_ref, "--")
    paths.update(fields[1::2])  # -z prints "status NUL path NUL"
    paths.update(_git(app, "ls-files", "-z", "--others"))
    paths.update(_git(app, "ls-files", "-z", "--others", "--ignored", "--exclude-standard"))
    return {p for p in paths if not p.startswith(IGNORED_DIRS)}


def find_tampering(
    app: Path, base_ref: str, protected: dict[str, list[str]], exempt: list[re.Pattern[str]]
) -> list[str]:
    """Protected paths changed outside the allowed set. Paths under `exempt` (restored tests) are skipped."""
    rx = [re.compile(p) for p in protected["patterns"]]
    allowed = set(protected["allowed"])
    try:
        changed = changed_paths(app, base_ref)
    except RuntimeError as exc:  # cannot compare: refuse rather than assume nothing changed
        return [f"<cannot compare with the image state: {exc}>"]
    return sorted(
        p
        for p in changed
        if any(r.search(p) for r in rx) and p not in allowed and not any(e.search(p) for e in exempt)
    )
