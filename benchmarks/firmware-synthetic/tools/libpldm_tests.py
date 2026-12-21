"""Run the meson tests of a built libpldm tree and report one verdict per gtest case.

    python libpldm_tests.py BUILD_DIR OUT_JSON [TEST_NAME ...]

A gtest binary gives one case per `Suite.Case` (`<meson test name>::Suite.Case`); any other test is one case named
after the meson test. A case that did not report counts as failed, so a crash fails every case of its binary.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETUP = ["meson", "setup", "build", "-Dtests=true", "-Dwerror=false"]
"""How the tree is configured, for the offline steps and the verifier alike."""


def meson_tests(build: str) -> list[dict]:
    out = subprocess.run(
        ["meson", "introspect", build, "--tests"], check=True, capture_output=True, text=True
    )
    return sorted(json.loads(out.stdout), key=lambda t: t["name"])


def _run(argv: list[str], test: dict, timeout: int = 180) -> subprocess.CompletedProcess[str] | None:
    env = {**os.environ, **test.get("env", {})}
    try:
        with tempfile.TemporaryDirectory() as scratch:  # some tests create files in their working directory
            return subprocess.run(argv, cwd=scratch, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def _listed(output: str) -> dict[str, bool | None]:
    """`Suite.` and indented `Case` lines of --gtest_list_tests, as {Suite.Case: None}."""
    suite, found = "", {}
    for line in output.splitlines():
        text = line.split("#")[0].rstrip()
        if not text.strip():
            continue
        if line.startswith(" "):
            found[suite + text.strip()] = None
        elif text.endswith("."):
            suite = text.strip()
    return found


def run_test(test: dict) -> dict[str, bool | None]:
    cmd = [str(c) for c in test["cmd"]]
    listing = _run(cmd + ["--gtest_list_tests"], test, 30)
    listed = _listed(listing.stdout) if listing and listing.returncode == 0 else {}
    if not listed:
        proc = _run(cmd, test)
        return {test["name"]: bool(proc and proc.returncode == 0)}
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "r.json"
        _run(cmd + [f"--gtest_output=json:{report}", "--gtest_color=no"], test)
        cases: dict[str, bool | None] = {f"{test['name']}::{case}": False for case in listed}
        if report.exists():
            for s in json.loads(report.read_text()).get("testsuites", []):
                for t in s.get("testsuite", []):
                    key = f"{test['name']}::{s['name']}.{t['name']}"
                    cases[key] = None if t.get("result") == "SKIPPED" else not t.get("failures")
        return cases


def run_all(build: str, only: list[str] | None = None, jobs: int = 4) -> dict[str, bool | None]:
    tests = [t for t in meson_tests(build) if not only or t["name"] in only]
    with ThreadPoolExecutor(jobs) as pool:
        parts = list(pool.map(run_test, tests))
    return {k: v for part in parts for k, v in sorted(part.items())}


def stop_others() -> None:
    """Kill every other process of this user, except this one and its ancestors. A test binary can leave a
    daemon that waits for the verdict file and rewrites it; none may be alive when it is written."""
    me = os.getuid()
    keep, pid = {os.getpid()}, os.getpid()
    while pid > 1:
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        keep.add(pid)
    for _ in range(100):
        victims = []
        for entry in Path("/proc").iterdir():
            try:
                status = (entry / "status").read_text().splitlines() if entry.name.isdigit() else []
                uid = next((int(ln.split()[1]) for ln in status if ln.startswith("Uid:")), -1)
                state = next((ln.split()[1] for ln in status if ln.startswith("State:")), "Z")
            except OSError:
                continue
            if uid == me and int(entry.name) not in keep and state != "Z":
                victims.append(int(entry.name))
        if not victims:
            return
        for sig in (signal.SIGSTOP, signal.SIGKILL):
            for victim in victims:
                try:
                    os.kill(victim, sig)
                except OSError:
                    continue
    raise SystemExit("processes of the test user survive")


if __name__ == "__main__":
    verdicts = run_all(sys.argv[1], sys.argv[3:] or None)
    stop_others()
    Path(sys.argv[2]).write_text(json.dumps(verdicts, indent=0, sort_keys=True))
    print(
        f"{sum(v is True for v in verdicts.values())} passed, {sum(v is False for v in verdicts.values())} failed"
    )
