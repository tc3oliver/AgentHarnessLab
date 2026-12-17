# ruff: noqa: E501, S108
"""Grade the Zephyr tree in /app with twister on native_sim. Reward 1.0 only if every fail-to-pass test case
passes and every pass-to-pass test case still passes. `tests/` (the hidden test files), `scripts/` (twister) and
`subsys/testsuite/` plus the ztest headers (the test framework) are restored from /tests before the hidden patch
is applied. A test case counts as passed only if twister reports status `passed`. Details go to
/logs/verifier/details.json; `cases` maps each twister test case id to its status."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
OUT = Path("/tmp/twister-verify")
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: str, timeout: int, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["bash", "-c", cmd],
            cwd=APP,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s")


def restore(regexes: list[str], tarball: str) -> None:
    rx = [re.compile(p) for p in regexes]
    for root, dirs, files in os.walk(APP):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            rel = (Path(root) / name).relative_to(APP).as_posix()
            if any(r.search(rel) for r in rx):
                (APP / rel).unlink()
    with tarfile.open(tarball) as pristine:
        pristine.extractall(APP, filter="data")


restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

dirs = " ".join(f"-T {d}" for d in CONFIG["test_dirs"])
run(f"rm -rf {OUT}", 60)
proc = run(
    f"python3 scripts/twister {dirs} -p native_sim -j4 --outdir {OUT}",
    3000,
    {"ZEPHYR_BASE": str(APP), "ZEPHYR_TOOLCHAIN_VARIANT": "host"},
)
details["twister_tail"] = (proc.stdout + proc.stderr)[-1200:]
results: dict[str, str] = {}
try:
    report = json.loads((OUT / "twister.json").read_text())
    for suite in report["testsuites"]:
        for case in suite["testcases"]:
            results[case["identifier"]] = str(case.get("status"))
except (OSError, ValueError, KeyError) as exc:
    finish(0.0, "no_report", error=str(exc))
details["cases"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "passed"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "passed"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
