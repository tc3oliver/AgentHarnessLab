"""Grade a meson/gtest repository in /app. Same rules as verify.py: every file under the test paths is
replaced by the pristine base-commit copy, every executable whose result is trusted (F2P and the test behind
each P2P suite) passes `meson_audit`, and the reward is 1.0 only if every F2P and P2P passes.
`build.setup` in config.json is the configure command. Each F2P executable is run with
`--gtest_output=xml` and the verifier requires its own XML report to list the case as run without failure,
so an executable that prints the pass line and exits early does not count. Details go to
/logs/verifier/details.json."""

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
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
TESTS = Path("/tests")
MANIFEST: dict[str, str] = {}  # sha256 of every other file shipped in /tests; filled in by make_task
EXPECTED_SELF = "verify.py"
meson_audit: Any = None  # shipped helpers, loaded by main() after /tests is checked
protected: Any = None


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


def load(name: str) -> Any:
    """Import a shipped helper by explicit path (the script directory is not on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, TESTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


def run_shell(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run an argument vector (never a shell string); a timeout is a failed command (exit 124, stderr
    "timeout"), not a crash, and so is a program that is not installed (exit 127)."""
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as exc:
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def main() -> None:
    global meson_audit, protected
    log_dir = Path("/logs/verifier")
    if bad_tests := tests_problems():  # nothing from /tests is imported or trusted before this passes
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "reward.txt").write_text("0.0\n")
        (log_dir / "details.json").write_text(
            json.dumps({"stage": "tampered", "reward": 0.0, "tests_dir": bad_tests[:20]})
        )
        return
    meson_audit = load("meson_audit")
    protected = load("protected")
    app = Path("/app")
    config = json.loads((TESTS / "config.json").read_text())
    extra_ok = [tuple(x) for x in config.get("extra_allowed", [])]  # exact tokens/pairs a stack may add
    extra_used: list[tuple[str, ...]] = []
    details: dict[str, Any] = {"stage": "start"}

    def finish(reward: float, stage: str, **extra: object) -> None:
        try:  # nothing the build user started may outlive this point: the reward is written as root, last
            protected.kill_after_step()
        except (RuntimeError, KeyError) as exc:
            reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
        details.update(stage=stage, reward=reward, **extra)
        if extra_used:
            details["extra_allowed_used"] = [list(x) for x in extra_used]
        (log_dir / "reward.txt").write_text(f"{reward}\n")
        (log_dir / "details.json").write_text(json.dumps(details, indent=2))
        print(json.dumps(details))
        raise SystemExit(0)

    def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        return run_shell(cmd, app, timeout)

    def run_build(cmd: str | list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        """Repository code (configure, build, tests) runs as the unprivileged build user; whatever that user
        left running is killed afterwards (a daemon could restore a file or swap a binary later)."""
        text = cmd if isinstance(cmd, str) else shlex.join(cmd)
        result = run(["sh", "-c", protected.build_command(text)], timeout)
        try:
            protected.kill_after_step()
        except (RuntimeError, KeyError) as exc:
            finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
        return result

    test_re = [re.compile(p) for p in config["test_paths"]]
    try:
        base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
    except OSError:
        base_ref = ""
    try:
        protected.kill_strays()  # background processes of the agent must not outlive its session
    except RuntimeError as exc:
        finish(0.0, "env_error", error=str(exc))
    if "protected" not in config:
        finish(0.0, "config_error", error="config.json has no protected section")
    if tampered := protected.find_tampering(app, base_ref, config["protected"], test_re):
        finish(0.0, "tampered", tampered_paths=tampered[:50])
    # Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the
    # agent's image), so test edits, committed or not, cannot survive. Other files are left as is.
    for root, dirs, files in os.walk(app):
        if Path(root) == app:
            dirs[:] = [d for d in dirs if d not in (".git", "build")]
        for name in files:
            rel = (Path(root) / name).relative_to(app).as_posix()
            if any(rx.search(rel) for rx in test_re):
                (app / rel).unlink()
    with tarfile.open("/tests/base_tests.tar.gz") as pristine:
        pristine.extractall(app, filter="data")
    if (r := run(["git", "apply", "/tests/test.patch"], 120)).returncode != 0:
        finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

    # Repo code runs during configure, build and test run (generators, custom targets, linked agent code).
    # The restored tests and the protected files must come out of every step exactly as they went in.
    watch = test_re + [re.compile(p) for p in config["protected"]["patterns"]]
    before = protected.tree_state(app, watch)

    plan: dict[str, str] = {}

    def integrity(step: str) -> None:
        if moved := protected.changed(before, protected.tree_state(app, watch)):
            finish(0.0, "tampered", step=step, tampered_paths=moved[:50])
        if moved := meson_audit.plan_changed(plan, app):
            finish(0.0, "tampered", step=step, tampered_paths=[f"build/{m}" for m in moved[:50]])

    if failed := protected.prepare_sandbox(app, run):
        finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")
    if (r := run_build(config["build"]["setup"], 600)).returncode != 0:
        finish(0.0, "configure_failed", error=r.stdout[-800:] + r.stderr[-800:])
    try:
        plan.update(meson_audit.freeze_plan(app))  # what ninja and meson run is fixed from here on
    except (ValueError, OSError) as exc:
        finish(0.0, "tampered", step="configure", error=str(exc))
    # -j 4: the default job count lets parallel bmcweb compiles exceed the 16 GiB container limit (OOM kill).
    if (r := run_build("ninja -j 4 -C build", 1500)).returncode != 0:
        out = r.stdout + r.stderr
        marks = ("FAILED", " error: ", "Killed")
        keys = [ln[:200] for ln in out.splitlines() if any(m in ln for m in marks)]
        finish(0.0, "build_failed", error="\n".join(keys[:8]) + "\n" + out[-1000:])
    integrity("build")

    try:
        # run as the build user: what meson prints comes from files the build user wrote, so it is only data
        targets = meson_audit.trusted_targets(
            json.loads(run_build(["meson", "introspect", "build", "--targets"], 120).stdout), app
        )
        tests = json.loads(run_build(["meson", "introspect", "build", "--tests"], 120).stdout)
    except ValueError:
        targets, tests = [], []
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
                [] if meson_audit.sources_ok(target, app, test_re) else ["not built from test files"]
            ) + meson_audit.audit_executable(
                target, output, app, test_re, run_build, extra_allowed=extra_ok, used=extra_used
            )
            audited_sha[output] = meson_audit.file_sha(output)
            libs, lib_shas[output] = meson_audit.library_problems(output, app, build_libs, run_build)
            audited[output] += libs
        return audited[output]

    # The step that built the tests ran repository code: it could have swapped a linked test binary for a
    # forged one. The verifier rebuilds every test executable and its test-source objects itself (compiler and
    # linker commands from the frozen plan, run as the build user), then audits and pins them before any test.
    to_relink = {exe for t in tests if (exe := (t.get("cmd") or [""])[0]) in by_output}
    for spec in config["fail_to_pass"]:
        found, out_path = meson_audit.resolve_target(targets, spec.partition("::")[0])
        if found is not None:
            to_relink.add(out_path)
    if failed := meson_audit.rebuild_tests(
        sorted(to_relink), app, test_re, run_build, extra_allowed=extra_ok, used=extra_used
    ):
        finish(0.0, "tampered", step="rebuild", error=f"cannot rebuild {failed[:10]}")
    integrity("rebuild")
    for exe in sorted(to_relink):
        if exe in by_output:
            problems_of(by_output[exe], exe)  # audited and pinned now; rechecked right before it is run

    # From here on nothing the build user runs can add or replace a file in build/ (a library found through
    # $ORIGIN/.., an object, a test binary): root-owned and read-only, meson-logs/ included.
    try:
        protected.wipe_scratch()  # nothing the build left in /tmp, /var/tmp or /dev/shm reaches a test
        meson_audit.lock_tree(app / "build")
    except (OSError, RuntimeError) as exc:
        finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
    # The pass-to-pass tests are run by the verifier itself, one by one, as the separate unprivileged test
    # user (not by `meson test` as the build user): no file written by test code is a verdict.
    by_name = {str(t.get("name")): t for t in tests}
    p2p_bad = []
    suites: dict[str, str] = {}
    deadline = time.monotonic() + 1500
    for name in config["pass_to_pass"]:
        key = name.split(":", 1)[-1]
        entry = by_name.get(key)
        if entry is None:
            p2p_bad.append(name)
            suites[key] = "MISSING"
            continue
        exe = (entry.get("cmd") or [""])[0]
        if exe in by_output:
            why = problems_of(by_output[exe], exe)
            if not why and (
                meson_audit.file_sha(exe) != audited_sha[exe]
                or any(meson_audit.file_sha(lib) != sha for lib, sha in lib_shas.get(exe, {}).items())
            ):
                why = [f"{exe} changed after it was audited"]
            if not why:
                why, _ = meson_audit.library_problems(
                    exe, app, build_libs, run_build, (entry.get("env") or {}).get("LD_LIBRARY_PATH")
                )
        elif meson_audit.is_test_path(meson_audit.relpath(exe, app), test_re):
            why = []  # a script from the pristine test files
        else:
            why = [f"{exe} is not a built test"]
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
    for spec in config["fail_to_pass"]:
        binary, _, case = spec.partition("::")
        target, output = meson_audit.resolve_target(targets, binary)
        if target is None:
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = output
            continue
        why = problems_of(target, output)
        if why:  # the build files are the agent's: refuse a stand-in executable
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = "; ".join(why[:3])
            continue
        again, _ = meson_audit.library_problems(output, app, build_libs, run_build)  # right before it is run
        if again:
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = "; ".join(again[:3])
            continue
        report = Path(f"/home/{protected.TEST_USER}/report.xml")  # the test user's fresh home
        if meson_audit.file_sha(output) != audited_sha[output] or any(
            meson_audit.file_sha(lib) != sha for lib, sha in lib_shas.get(output, {}).items()
        ):  # swapped between the audit and the run
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = f"{binary} changed after it was audited"
            continue
        try:
            status, tail = protected.run_tester(
                [output, f"--gtest_filter={case}", f"--gtest_output=xml:{report}"], timeout=300
            )
        except protected.Tampered as exc:
            finish(0.0, "tampered", step="test run", error=str(exc))
        except RuntimeError as exc:
            finish(0.0, "env_error", error=f"cannot stop the test user: {exc}")
        xml_text = protected.read_capped(report)  # None: missing, not a plain file or over the size cap
        xml_ok = xml_text is not None and gtest_xml_passed(xml_text, case)
        if status != 0 or "[  PASSED  ] 1 test" not in tail or not xml_ok:
            f2p_bad.append(spec)
            details.setdefault("f2p_output", {})[spec] = f"xml_ok={xml_ok} exit={status} " + tail[-600:]
    integrity("fail-to-pass run")
    solved = not p2p_bad and not f2p_bad
    finish(1.0 if solved else 0.0, "graded", fail_to_pass_failed=f2p_bad, pass_to_pass_failed=p2p_bad)


if __name__ == "__main__":
    main()
