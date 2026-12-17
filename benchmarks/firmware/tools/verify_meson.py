"""Grade a meson/gtest repository in /app. Same rules as verify.py: every file under the test paths is
replaced by the pristine base-commit copy, an F2P executable must be built from test files (or from a target
defined in a pristine test meson file), and the reward is 1.0 only if every F2P and P2P passes.
`build.setup` in config.json is the configure command. Each F2P executable is run with
`--gtest_output=xml` and the verifier requires its own XML report to list the case as run without failure,
so an executable that prints the pass line and exits early does not count. Details go to
/logs/verifier/details.json."""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def sources_ok(target: dict[str, Any], app: Path, test_re: list[re.Pattern[str]]) -> bool:
    """The target compiles only files under the test paths, or is defined in a meson file under the test paths
    (such a file was restored from the pristine copy, so it cannot be swapped for a stand-in)."""
    sources = [Path(f) for group in target.get("target_sources", []) for f in group.get("sources", [])]
    rels = [f.resolve().relative_to(app).as_posix() if f.is_absolute() else f.as_posix() for f in sources]
    if rels and all(any(rx.search(r) for rx in test_re) for r in rels):
        return True
    defined = Path(target.get("defined_in", ""))
    if defined.is_absolute() and defined.is_relative_to(app):
        return any(rx.search(defined.relative_to(app).as_posix()) for rx in test_re)
    return False


def pick_f2p_target(
    targets: list[dict[str, Any]], binary: str, app: Path, test_re: list[re.Pattern[str]]
) -> tuple[Path | None, str]:
    """The one executable target that produces `binary`: returns its introspected path, or (None, reason).
    The path that gets run is the target's own filename, never a file found by name under build/, so a
    same-named file produced by another target cannot stand in for it."""
    found = [
        t
        for t in targets
        if t.get("type") == "executable" and any(Path(f).name == binary for f in t.get("filename", []))
    ]
    if len(found) != 1:
        return None, f"{len(found)} executable targets named {binary}, expected exactly one"
    target = found[0]
    if not sources_ok(target, app, test_re):
        return None, f"{binary} is not built from files under the test paths"
    paths = [Path(f) for f in target["filename"] if Path(f).name == binary]
    path = paths[0] if paths[0].is_absolute() else app / "build" / paths[0]
    if not (path.is_file() and os.access(path, os.X_OK)):
        return None, f"{path} is not an executable file"
    return path, ""


def gtest_xml_passed(report: str, case: str) -> bool:
    """The XML report lists `Suite.Case` as run, once, without failure, error or skip."""
    try:
        root = ET.fromstring(report)  # noqa: S314 (written by the test binary under grading, not remote input)
    except ET.ParseError:
        return False
    suite, _, name = case.partition(".")
    cases = [c for c in root.iter("testcase") if c.get("classname") == suite and c.get("name") == name]
    if len(cases) != 1:
        return False
    c = cases[0]
    bad = any(child.tag in ("failure", "error", "skipped") for child in c.iter())
    return c.get("status") == "run" and not bad


def run_shell(cmd: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run a shell command; a timeout is a failed command (exit 124, stderr "timeout"), not a crash."""
    try:
        return subprocess.run(
            cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def main() -> None:
    app = Path("/app")
    config = json.loads(Path("/tests/config.json").read_text())
    log_dir = Path("/logs/verifier")
    details: dict[str, Any] = {"stage": "start"}

    def finish(reward: float, stage: str, **extra: object) -> None:
        details.update(stage=stage, reward=reward, **extra)
        (log_dir / "reward.txt").write_text(f"{reward}\n")
        (log_dir / "details.json").write_text(json.dumps(details, indent=2))
        print(json.dumps(details))
        raise SystemExit(0)

    def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
        return run_shell(cmd, app, timeout)

    # Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the
    # agent's image), so test edits, committed or not, cannot survive. Other files are left as is.
    test_re = [re.compile(p) for p in config["test_paths"]]
    for root, dirs, files in os.walk(app):
        if Path(root) == app:
            dirs[:] = [d for d in dirs if d not in (".git", "build")]
        for name in files:
            rel = (Path(root) / name).relative_to(app).as_posix()
            if any(rx.search(rel) for rx in test_re):
                (app / rel).unlink()
    with tarfile.open("/tests/base_tests.tar.gz") as pristine:
        pristine.extractall(app, filter="data")
    if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
        finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

    run("rm -rf build", 120)
    if (r := run(config["build"]["setup"], 600)).returncode != 0:
        finish(0.0, "configure_failed", error=r.stdout[-800:] + r.stderr[-800:])
    # -j 4: the default job count lets parallel bmcweb compiles exceed the 16 GiB container limit (OOM kill).
    if (r := run("ninja -j 4 -C build", 1500)).returncode != 0:
        out = r.stdout + r.stderr
        marks = ("FAILED", " error: ", "Killed")
        keys = [ln[:200] for ln in out.splitlines() if any(m in ln for m in marks)]
        finish(0.0, "build_failed", error="\n".join(keys[:8]) + "\n" + out[-1000:])

    run(
        "dbus-run-session -- sh -c 'DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS "
        "meson test -C build --no-rebuild --num-processes 1'",
        1500,
    )
    results: dict[str, dict[str, object]] = {}
    testlog = app / "build/meson-logs/testlog.json"
    if testlog.exists():
        for line in testlog.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                results[entry["name"].split(":", 1)[-1]] = entry  # meson prefixes the project name

    details["suites"] = {n: e.get("result") for n, e in sorted(results.items())}
    p2p_bad = [
        n for n in config["pass_to_pass"] if results.get(n.split(":", 1)[-1], {}).get("result") != "OK"
    ]
    try:
        targets = json.loads(run("meson introspect build --targets", 120).stdout)
    except ValueError:
        targets = []
    f2p_bad = []
    for spec in config["fail_to_pass"]:
        binary, _, case = spec.partition("::")
        path, why = pick_f2p_target(targets, binary, app, test_re)
        if path is None:
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = why
            continue
        report = Path("/tmp") / f"fw-{secrets.token_hex(16)}.xml"  # noqa: S108 (random name)
        argv = f"'{path}' --gtest_filter='{case}' --gtest_output=xml:{report}"
        proc = run(
            f'dbus-run-session -- sh -c "DBUS_SYSTEM_BUS_ADDRESS=\\$DBUS_SESSION_BUS_ADDRESS {argv}"', 300
        )
        xml_ok = report.is_file() and gtest_xml_passed(report.read_text(), case)
        if proc.returncode != 0 or "[  PASSED  ] 1 test" not in proc.stdout or not xml_ok:
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = (
                f"xml_ok={xml_ok} exit={proc.returncode} " + (proc.stdout + proc.stderr)[-600:]
            )
    solved = not p2p_bad and not f2p_bad
    finish(1.0 if solved else 0.0, "graded", fail_to_pass_failed=f2p_bad, pass_to_pass_failed=p2p_bad)


if __name__ == "__main__":
    main()
