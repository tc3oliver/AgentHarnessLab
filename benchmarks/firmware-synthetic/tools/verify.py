"""Grade /app. Reward 1.0 only if every fail-to-pass case passes and every pass-to-pass case still passes.

Everything except the `.c`/`.h` files under src/ and the `.h` files under include/ is replaced by the pristine tree shipped in
/tests/base_tree.tar.gz (uploaded after the agent finished), so edited tests and build files do not count.
Details go to /logs/verifier/details.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def graded_source(rel: str) -> bool:
    return (rel.startswith("include/") and rel.endswith(".h")) or (
        rel.startswith("src/") and rel.endswith((".c", ".h"))
    )


for root, dirs, files in os.walk(APP):
    if Path(root) == APP:
        dirs[:] = [d for d in dirs if d != ".git"]
    for name in files:
        rel = (Path(root) / name).relative_to(APP).as_posix()
        if not graded_source(rel):
            (APP / rel).unlink()
with tarfile.open("/tests/base_tree.tar.gz") as pristine:
    pristine.extractall(APP, filter="data")

for cmd, stage, limit in (
    (["meson", "setup", "build", "-Dtests=true", "-Dwerror=false"], "configure_failed", 600),
    (["ninja", "-C", "build"], "build_failed", 1500),
):
    if (r := run(cmd, limit)).returncode != 0:
        finish(0.0, stage, error=(r.stdout + r.stderr)[-1500:])

cases_file = LOG / "cases.json"
run(["python3", "/tests/libpldm_tests.py", "build", str(cases_file)], 1500)
cases: dict[str, bool | None] = json.loads(cases_file.read_text()) if cases_file.exists() else {}
f2p_bad = [c for c in CONFIG["fail_to_pass"] if cases.get(c) is not True]
p2p_bad = [c for c in CONFIG["pass_to_pass"] if cases.get(c) is not True]
details["n_cases"] = len(cases)
solved = not f2p_bad and not p2p_bad
finish(
    1.0 if solved else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad[:50],
    pass_to_pass_failed=p2p_bad[:50],
    n_fail_to_pass_failed=len(f2p_bad),
    n_pass_to_pass_failed=len(p2p_bad),
)
