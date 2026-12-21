"""Grade /app: replace everything but `src/dsp/fru.c` by the pristine tree (with the full test file), build with
meson and run all libpldm unit suites. Reward 1.0 only if exactly the expected suites ran and all passed,
including the complete `dsp/fru` suite. The agent's code is built and run the way the firmware verifier does it
(benchmarks/firmware/tools): as an unprivileged user in a fresh build dir, with every process stopped after each
step, the build plan frozen after configure, every test executable rebuilt from allow-listed commands and its
libraries checked. Details go to /logs/verifier/details.json.

Started by test.sh as `env -i PATH=/usr/bin:/bin python3 -I -S`. The helpers are loaded by explicit path, and
only after /tests has been checked against the MANIFEST sealed into this file: Harbor's upload merges into
/tests, so the agent may have planted files there.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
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


RESTORE = TESTS / "restore.tar"
EXPECTED = TESTS / "expected_suites.json"
MODULE = "src/dsp/fru.c"


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """A command of the verifier itself (root): an argument vector, never a shell string. One that exceeds its
    time limit has failed (exit 124); it does not crash the verifier."""
    try:
        return subprocess.run(cmd, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as exc:  # e.g. a program that is not installed (setfacl)
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def run_build(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code as the unprivileged build user, then stop everything that user left running (a
    daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(["sh", "-c", protected.build_command(shlex.join(cmd))], timeout)
    try:
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
    return result


def restore() -> None:
    """Keep only the agent's module; every other top-level entry (a symlink included) is replaced by the pristine
    tree."""
    module_path = APP / MODULE
    module = module_path.read_bytes() if module_path.is_file() and not module_path.is_symlink() else b""
    for entry in sorted(APP.iterdir()):
        if entry.name == ".git":
            continue
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink()
        else:
            shutil.rmtree(entry)
    with tarfile.open(RESTORE) as pristine:
        pristine.extractall(APP, filter="data")
    module_path.write_bytes(module)


try:
    protected.kill_strays()  # background processes of the agent must not outlive its session
except RuntimeError as exc:
    finish(0.0, "env_error", error=str(exc))
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
try:
    base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
except OSError:
    base_ref = ""
try:
    restore()
except (OSError, tarfile.TarError, shutil.Error) as exc:
    finish(0.0, "restore_failed", error=str(exc))
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Repo code runs during the build and the test run. The restored tests and build files must come out of both
# steps exactly as they went in.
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
setup = ["meson", "setup", "build", "-Dtests=true"]
if (r := run_build(setup, 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
try:
    plan.update(meson_audit.freeze_plan(APP))  # what ninja and meson run is fixed from here on
except (ValueError, OSError) as exc:
    finish(0.0, "tampered", step="configure", error=str(exc))
if (r := run_build(["ninja", "-C", "build"], 1500)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1500:])
integrity("build")

targets: list[dict[str, Any]] = []
tests: list[dict[str, Any]] = []
try:  # run as the build user: what meson prints comes from files it wrote, so it is only data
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
exe_of = {t["name"]: (t.get("cmd") or [""])[0] for t in tests}

# The build ran repository code: it could have swapped a linked test binary for a forged one. The verifier
# rebuilds every test executable and its test-source objects itself (commands from the frozen plan, run as the
# build user) before anything runs, then audits and pins them.
to_relink = sorted({exe for exe in exe_of.values() if exe in by_output})
if failed := meson_audit.rebuild_tests(
    to_relink, APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
):
    finish(0.0, "tampered", step="rebuild", error=f"cannot rebuild {failed[:10]}")
integrity("rebuild")
untrusted: dict[str, list[str]] = {}
pinned_sha: dict[str, dict[str, str]] = {}
for exe in to_relink:
    why = [] if meson_audit.sources_ok(by_output[exe], APP, test_re) else ["not built only from test files"]
    why += meson_audit.audit_executable(
        by_output[exe], exe, APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
    )
    libs, lib_shas = meson_audit.library_problems(exe, APP, build_libs, run_build)
    why += libs
    if why:
        untrusted[exe] = why
    pinned_sha[exe] = {exe: meson_audit.file_sha(exe), **lib_shas}
# From here on nothing the build user runs can add or replace a file in build/: root-owned and read-only;
# only meson-logs/ stays writable (the verdicts go there).
try:
    meson_audit.lock_tree(APP / "build", skip=("meson-logs",))
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
for exe in to_relink:  # right before the run: nothing changed since the audit, libraries still resolve
    if any(meson_audit.file_sha(path) != sha for path, sha in pinned_sha[exe].items()):
        untrusted.setdefault(exe, []).append("changed after it was audited")
    again, _ = meson_audit.library_problems(exe, APP, build_libs, run_build)
    if again:
        untrusted.setdefault(exe, []).extend(again)

cases_file = "build/meson-logs/cases.json"
run_build(["python3", "-I", "-S", "/tests/libpldm_tests.py", "build", cases_file], 1500)
integrity("test run")
cases: dict[str, bool | None] = {}
try:
    loaded = json.loads((APP / cases_file).read_text())
    cases = {k: v for k, v in loaded.items() if isinstance(k, str) and isinstance(v, bool | None)}
except (OSError, ValueError, AttributeError):
    pass


def trusted(name: str) -> bool:
    """A suite counts only if its test executable was audited clean (a test that is not a built executable is
    one of the restored test files)."""
    exe = exe_of.get(name, "")
    if exe in untrusted:
        return False
    return exe in by_output or meson_audit.is_test_path(meson_audit.relpath(exe, APP), test_re)


expected = set(json.loads(EXPECTED.read_text()))
ran = {c.split("::")[0] for c in cases}
suites: dict[str, str] = {}
for name in sorted(ran):
    mine = [v for k, v in cases.items() if k.split("::")[0] == name]
    suites[name] = "OK" if all(v is not False for v in mine) and trusted(name) else "FAIL"
bad = sorted(n for n, r in suites.items() if r != "OK")
bad += [f"{n} (not run)" for n in sorted(expected - ran)]
bad += [f"{n} (unexpected)" for n in sorted(ran - expected)]
if untrusted:
    details["untrusted"] = {Path(k).name: v[:3] for k, v in sorted(untrusted.items())[:20]}
fru_detail = ""
if any(n.startswith("dsp/fru") for n in bad):
    fru_detail = "\n".join(
        k for k, v in sorted(cases.items()) if k.startswith("dsp/fru::") and v is not True
    )[:3000]
finish(1.0 if not bad else 0.0, "graded", suites=suites, failed_suites=bad, fru_summary=fru_detail)
