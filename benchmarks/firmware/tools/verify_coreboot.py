"""Grade the coreboot tree in /app. Reward 1.0 only if every fail-to-pass unit test passes and every
pass-to-pass test still passes. The test harness (`tests/`, the cmocka submodule) and the hidden test files
are restored from /tests before the hidden patch is applied. Each unit-test executable runs once and its
verdicts are read from the XML report cmocka writes, never from stdout. Details go to
/logs/verifier/details.json; `suites` maps `<test dir>::<test name>` to OK or FAIL."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from xml.etree import ElementTree

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
details: dict[str, object] = {"stage": "start"}
ENV = {**os.environ}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["bash", "-c", cmd],
            cwd=APP,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=ENV,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s")


def restore(regexes: list[str], tarball: str) -> None:
    rx = [re.compile(p) for p in regexes]
    for root, dirs, files in os.walk(APP):
        dirs[:] = [d for d in dirs if d != ".git" and not (Path(root) == APP and d == "build")]
        for name in files:
            rel = (Path(root) / name).relative_to(APP).as_posix()
            if any(r.search(rel) for r in rx):
                (APP / rel).unlink()
    with tarfile.open(tarball) as pristine:
        pristine.extractall(APP, filter="data")


# Restore the harness first, then the test files, so edits to either (committed or not) cannot survive.
restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

run("rm -rf build", 300)
build = "make build-unit-tests USE_SYSTEM_CMOCKA=0 -j8"
if (r := run(build, 2400)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1800:])


def cmocka_results(label: str, xml: Path) -> dict[str, str]:
    try:  # one <testsuites> document is appended per suite, so wrap them
        text = re.sub(r"<\?xml[^>]*\?>", "", xml.read_text(errors="replace"))
        root = ElementTree.fromstring(f"<all>{text}</all>")  # noqa: S314
    except (OSError, ElementTree.ParseError):
        return {}
    out: dict[str, str] = {}
    for case in root.iter("testcase"):
        name = f"{label}::{case.get('name', '').strip()}"
        bad = (
            case.find("failure") is not None
            or case.find("error") is not None
            or case.find("skipped") is not None
        )
        out[name] = "FAIL" if bad or out.get(name) == "FAIL" else "OK"
    return out


results: dict[str, str] = {}
base = APP / "build/tests/tests"
binaries = sorted(p for p in base.rglob("run") if p.is_file() and os.access(p, os.X_OK))
for binary in binaries:
    label = binary.parent.relative_to(base).as_posix()
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "r.xml"
        env = {**ENV, "CMOCKA_MESSAGE_OUTPUT": "XML", "CMOCKA_XML_FILE": str(xml)}
        try:
            subprocess.run([str(binary)], cwd=APP, capture_output=True, env=env, timeout=300, check=False)
        except subprocess.TimeoutExpired:
            continue
        results.update(cmocka_results(label, xml))
details["binaries"] = [b.parent.relative_to(base).as_posix() for b in binaries]
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
