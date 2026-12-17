"""Grade the U-Boot tree in /app on the sandbox build. Reward 1.0 only if every fail-to-pass unit test passes
and every pass-to-pass test still passes. `test/` and `include/test/` (the harness and the hidden test files)
are restored from /tests before the hidden patch is applied. The sandbox binary runs each configured `ut`
command in its own process, so a crash only fails that command's remaining tests. A test counts as passed
only if its `Test:` line is followed by the next test or by the summary without a failure line. Details go to
/logs/verifier/details.json; `suites` maps `<command>::<test>` to OK or FAIL."""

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
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["bash", "-c", cmd], cwd=APP, capture_output=True, text=True, timeout=timeout, check=False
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

run("make mrproper", 600)
if (r := run("make sandbox_defconfig", 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
if (r := run("make -j8", 2400)).returncode != 0 or not (APP / "u-boot").exists():
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1800:])

results: dict[str, str] = {}
for command in CONFIG.get("ut_commands", []):  # e.g. "lib" runs `ut lib`
    proc = run(f"timeout 900 ./u-boot -T -c 'ut {command}'", 1000)
    lines = proc.stdout.replace("\r", "").splitlines()
    current: str | None = None
    for line in lines:
        if m := re.match(r"Test: (\S+): ", line):
            if current is not None:
                results.setdefault(f"{command}::{current}", "OK")
            current = m.group(1)
        elif m := re.match(r"Test '(\S+)' failed", line):
            results[f"{command}::{m.group(1)}"] = "FAIL"
        elif line.startswith(("Tests run:", "Suites run:")):
            if current is not None:
                results.setdefault(f"{command}::{current}", "OK")
            current = None
    if current is not None:  # crashed or timed out while running this test
        results[f"{command}::{current}"] = "FAIL"
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
