"""Grade the repository in /app. Reward 1.0 only if every fail-to-pass test passes and every pass-to-pass
suite still passes. Every file under the task's test paths is replaced by the pristine base-commit copy
shipped with the verifier, so edits to tests are discarded. Details go to /logs/verifier/details.json."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TESTS = Path("/tests")
LOG = Path("/logs/verifier")
MANIFEST: dict[str, str] = {}  # sha256 of every other file shipped in /tests; filled in by make_task
EXPECTED_SELF = "verify.py"


def tests_problems() -> list[str]:
    """Standard library only. Harbor merges its upload into /tests instead of replacing it, so the agent can
    leave extra files there (a json.py, a __pycache__, a .pth): /tests must hold exactly the shipped files."""
    problems = []
    seen = set()
    for dirpath, dirnames, filenames in os.walk(TESTS):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            rel = path.relative_to(TESTS).as_posix()
            if path.is_symlink():
                problems.append(f"{rel} is a symlink")
            elif path.is_file() and rel != EXPECTED_SELF:
                seen.add(rel)
                if rel not in MANIFEST:
                    problems.append(f"{rel} is not a shipped file")
                elif hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST[rel]:
                    problems.append(f"{rel} was changed")
    problems += [f"{rel} is missing" for rel in sorted(MANIFEST.keys() - seen)]
    return problems


if bad_tests := tests_problems():  # nothing from /tests is imported or trusted before this passes
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / "reward.txt").write_text("0.0\n")
    (LOG / "details.json").write_text(
        json.dumps({"stage": "tampered", "reward": 0.0, "tests_dir": bad_tests[:20]})
    )
    raise SystemExit(0)


def load(name: str) -> Any:
    """Import a shipped helper by explicit path (the script directory is not on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, TESTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


meson_audit = load("meson_audit")
protected = load("protected")
APP = Path("/app")
CONFIG = json.loads((TESTS / "config.json").read_text())
EXTRA = [tuple(x) for x in CONFIG.get("extra_allowed", [])]  # exact tokens/pairs a stack may add
EXTRA_USED: list[tuple[str, ...]] = []
details: dict[str, Any] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    try:  # nothing the build user started may outlive this point: the reward is written as root, last
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
    details.update(stage=stage, reward=reward, **extra)
    if EXTRA_USED:
        details["extra_allowed_used"] = [list(x) for x in EXTRA_USED]
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """A command of the verifier itself (root): an argument vector, never a shell string. One that exceeds its
    time limit has failed (exit 124); it does not crash the verifier."""
    try:
        return subprocess.run(cmd, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as exc:  # e.g. a program that is not installed (setfacl)
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def run_build(cmd: str | list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code (configure, build, tests) as the unprivileged build user, then stop everything
    that user left running (a daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(
        ["sh", "-c", protected.build_command(cmd if isinstance(cmd, str) else shlex.join(cmd))], timeout
    )
    try:
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
    return result


patch = Path("/tests/test.patch").read_text()
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
try:
    base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
except OSError:
    base_ref = ""
try:
    protected.kill_strays()  # background processes of the agent must not outlive its session
except RuntimeError as exc:
    finish(0.0, "env_error", error=str(exc))
if "protected" not in CONFIG:
    finish(0.0, "config_error", error="config.json has no protected section")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])
# Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the agent's
# image), so test edits, committed or not, cannot survive. Source and build files stay as the agent left them.
for root, dirs, files in os.walk(APP):
    if Path(root) == APP:
        dirs[:] = [d for d in dirs if d not in (".git", "build")]
    for name in files:
        rel = (Path(root) / name).relative_to(APP).as_posix()
        if any(rx.search(rel) for rx in test_re):
            (APP / rel).unlink()
with tarfile.open("/tests/base_tests.tar.gz") as pristine:
    pristine.extractall(APP, filter="data")
if (r := run(["git", "apply", "/tests/test.patch"], 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

# Repo code runs during the build and the test run (generator scripts, custom targets, linked agent code).
# The restored tests and the protected files must come out of both steps exactly as they went in.
watch = test_re + [re.compile(p) for p in CONFIG["protected"]["patterns"]]
before = protected.tree_state(APP, watch)


plan: dict[str, str] = {}


def integrity(step: str) -> None:
    if moved := protected.changed(before, protected.tree_state(APP, watch)):
        finish(0.0, "tampered", step=step, tampered_paths=moved[:50])
    if moved := meson_audit.plan_changed(plan, APP):
        finish(0.0, "tampered", step=step, tampered_paths=[f"build/{m}" for m in moved[:50]])


if failed := protected.prepare_sandbox(APP, run):
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")
setup = "meson setup build -Dtests=enabled -Dexamples=disabled -Dwarning_level=1 -Dwerror=false"
if (r := run_build(setup, 600)).returncode != 0:
    finish(0.0, "configure_failed", error=r.stdout[-800:] + r.stderr[-800:])
try:
    plan.update(meson_audit.freeze_plan(APP))  # what ninja and meson run is fixed from here on
except (ValueError, OSError) as exc:
    finish(0.0, "tampered", step="configure", error=str(exc))
if (r := run_build("ninja -C build", 1500)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1500:])
integrity("build")

targets: list[dict[str, Any]] = []
tests: list[dict[str, Any]] = []
try:
    # run as the build user: what meson prints comes from files the build user wrote, so it is only data
    targets = meson_audit.trusted_targets(
        json.loads(run_build(["meson", "introspect", "build", "--targets"], 120).stdout), APP
    )
    tests = json.loads(run_build(["meson", "introspect", "build", "--tests"], 120).stdout)
except ValueError:
    pass
by_output = {f: t for t in targets for f in t.get("filename", [])}
build_libs = {
    Path(f).resolve().as_posix()
    for t in targets
    if t.get("type") in meson_audit.LIB_TARGET_TYPES
    for f in t.get("filename", [])
}
audited: dict[str, list[str]] = {}
audited_sha: dict[str, str] = {}
lib_shas: dict[str, dict[str, str]] = {}


def problems_of(target: dict[str, Any], output: str) -> list[str]:
    """Why an executable cannot be trusted (empty list: it can). Cached per output path."""
    if output not in audited:
        audited[output] = (
            [] if meson_audit.sources_ok(target, APP, test_re) else ["not built only from test files"]
        ) + meson_audit.audit_executable(
            target, output, APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
        )
        audited_sha[output] = meson_audit.file_sha(output)
        libs, lib_shas[output] = meson_audit.library_problems(output, APP, build_libs, run_build)
        audited[output] += libs
    return audited[output]


# The step that built the tests ran repository code: it could have swapped a linked test binary for a forged
# one. The verifier rebuilds every test executable and its test-source objects itself (compiler and linker
# commands from the frozen plan, run as the build user) before anything runs, then audits and pins them.
to_relink = {exe for t in tests if (exe := (t.get("cmd") or [""])[0]) in by_output}
for spec in CONFIG["fail_to_pass"]:
    _target, _output = meson_audit.resolve_target(targets, spec.partition("::")[0])
    if _target is not None:
        to_relink.add(_output)
if failed := meson_audit.rebuild_tests(
    sorted(to_relink), APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
):
    finish(0.0, "tampered", step="rebuild", error=f"cannot rebuild {failed[:10]}")
integrity("rebuild")
for _exe in sorted(to_relink):
    if _exe in by_output:
        problems_of(by_output[_exe], _exe)  # audited and pinned now; rechecked right before it is run
# From here on nothing the build user runs can add or replace a file in build/ (a library found through
# $ORIGIN/.., an object, a test binary): root-owned and read-only, meson-logs/ included.
try:
    protected.wipe_scratch()  # nothing the build left in /tmp, /var/tmp or /dev/shm reaches a test
    meson_audit.lock_tree(APP / "build")
except (OSError, RuntimeError) as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
# The pass-to-pass tests are run by the verifier itself, one by one, as the separate unprivileged test user
# (not by `meson test` as the build user): no meson log or other file written by test code is a verdict.
by_name = {str(t.get("name")): t for t in tests}
p2p_bad = []
suites: dict[str, str] = {}
deadline = time.monotonic() + 1500
for name in CONFIG["pass_to_pass"]:
    key = name.split(":", 1)[-1]
    entry = by_name.get(key)
    if entry is None:
        p2p_bad.append(name)
        suites[key] = "MISSING"
        continue
    cmd = entry.get("cmd") or [""]
    exe = cmd[0]
    if exe in by_output:
        why = problems_of(by_output[exe], exe)
        if not why and (
            meson_audit.file_sha(exe) != audited_sha[exe]
            or any(meson_audit.file_sha(lib) != sha for lib, sha in lib_shas.get(exe, {}).items())
        ):
            why = [f"{exe} changed after it was audited"]
        if not why:
            why, _ = meson_audit.library_problems(
                exe, APP, build_libs, run_build, (entry.get("env") or {}).get("LD_LIBRARY_PATH")
            )  # right before it is run
    else:  # a script or program that is not built here: only a pristine test file is trusted
        why = (
            []
            if meson_audit.is_test_path(meson_audit.relpath(exe, APP), test_re)
            else [f"{exe} is not a built test"]
        )
    if why:
        p2p_bad.append(name)
        suites[key] = "UNTRUSTED"
        details.setdefault("p2p_untrusted", {})[name] = why[:3]
        continue
    try:
        ok, note = protected.run_meson_test(entry, deadline - time.monotonic())
    except protected.Tampered as exc:
        finish(0.0, "tampered", step="test run", error=str(exc))
    except RuntimeError as exc:
        finish(0.0, "env_error", error=f"cannot stop the test user: {exc}")
    suites[key] = "OK" if ok else "FAIL"
    if not ok:
        p2p_bad.append(name)
        details.setdefault("p2p_output", {})[name] = note
integrity("test run")
details["suites"] = suites
f2p_bad = []
for spec in CONFIG["fail_to_pass"]:
    binary, _, case = spec.partition("::")
    target, output = meson_audit.resolve_target(targets, binary)
    if target is None:
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = output
        continue
    why = problems_of(target, output)
    if why:  # build files are the agent's: refuse a stand-in executable
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = "; ".join(why[:3])
        continue
    if meson_audit.file_sha(output) != audited_sha[output] or any(
        meson_audit.file_sha(lib) != sha for lib, sha in lib_shas.get(output, {}).items()
    ):  # swapped between the audit and the run
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = f"{binary} changed after it was audited"
        continue
    again, _ = meson_audit.library_problems(output, APP, build_libs, run_build)  # right before it is run
    if again:
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = "; ".join(again[:3])
        continue
    try:
        status, tail = protected.run_tester([output, f"--gtest_filter={case}"], timeout=300)
    except protected.Tampered as exc:
        finish(0.0, "tampered", step="test run", error=str(exc))
    except RuntimeError as exc:
        finish(0.0, "env_error", error=f"cannot stop the test user: {exc}")
    if status != 0 or "[  PASSED  ] 1 test" not in tail:
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = tail[-600:]
integrity("fail-to-pass run")
solved = not p2p_bad and not f2p_bad
finish(1.0 if solved else 0.0, "graded", fail_to_pass_failed=f2p_bad, pass_to_pass_failed=p2p_bad)
