# ruff: noqa: E501
"""Grade the Zephyr tree in /app with twister on native_sim. Reward 1.0 only if every fail-to-pass test case
passes and every pass-to-pass test case still passes. `tests/` (the hidden test files), `scripts/` (twister) and
`subsys/testsuite/` plus the ztest headers (the test framework) are restored from /tests before the hidden patch
is applied. A test case counts as passed only if twister reports status `passed`. Details go to
/logs/verifier/details.json; `cases` maps each twister test case id to its status."""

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
plan_rebuild = load("plan_rebuild")
protected = load("protected")

APP = Path("/app")
CONFIG = json.loads((TESTS / "config.json").read_text())
OUT = Path("/app/build/twister")
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    try:  # nothing the build user started may outlive this point: the reward is written as root, last
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
    details.update(stage=stage, reward=reward, **extra)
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
    """Run repository code (build, tests) as the unprivileged build user, then stop everything that user left
    running (a daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(
        ["sh", "-c", protected.build_command(cmd if isinstance(cmd, str) else shlex.join(cmd))], timeout
    )
    try:
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
    return result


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


try:
    base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
except OSError:
    base_ref = ""
try:
    protected.kill_strays()  # background processes of the agent must not outlive its session
except RuntimeError as exc:
    finish(0.0, "env_error", error=str(exc))
if "protected" not in CONFIG:  # a missing section must not mean "nothing is protected"
    finish(0.0, "config_error", error="config.json has no protected section")
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
# In-tree build output of an honest agent (ignored files) is dropped: the verifier builds out of tree.
clean = [
    "env", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null", "git", "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null", "-c", "safe.directory=*", "clean", "-fdXq",
]  # fmt: skip
if run(clean, 300).returncode != 0:
    finish(0.0, "env_error", error="cannot clean ignored files")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run(["git", "apply", "/tests/test.patch"], 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

# Repo code runs during the build and the test run. The restored tests and the protected files must come out
# of both steps exactly as they went in.
watch = test_re + [re.compile(p) for p in CONFIG["protected"]["patterns"]]
before = protected.tree_state(APP, watch)


def integrity(step: str) -> None:
    if moved := protected.changed(before, protected.tree_state(APP, watch)):
        finish(0.0, "tampered", step=step, tampered_paths=moved[:50])


if failed := protected.prepare_sandbox(APP, run):  # a fresh build/ is the one path the build user can write
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")
# Directories the protected-path check skips (a local build or twister run) are removed before the build.
local = [p for pat in ("build-*", "Build", "Build-*", "twister-out*", ".cache") for p in APP.glob(pat)]
if (local and run(["rm", "-rf", "--", *map(str, local)], 300).returncode != 0) or list(APP.glob("twister-out*")):
    finish(0.0, "tampered", error="cannot remove the local build directories")
# Zephyr keeps its toolchain capability cache in the source tree: a fresh one the build user can write.
if (
    run(["mkdir", "/app/.cache"], 60).returncode != 0
    or run(["chown", protected.BUILD_USER, "/app/.cache"], 60).returncode != 0
):
    finish(0.0, "env_error", error="cannot create the toolchain cache directory")
env = (
    "export ZEPHYR_BASE=/app ZEPHYR_TOOLCHAIN_VARIANT=host ZEPHYR_MODULES=/opt/zephyr-empty-module"
    " PYTHONPATH=/opt/zephyr-pysite PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 HOME=/home/fwbuild PATH=/opt/venv/bin:/usr/bin:/bin; cd /app; "
)
if not all(re.fullmatch(r"[\w./+-]+", d) for d in CONFIG["test_dirs"]):
    finish(0.0, "config_error", error="unsafe test directory in config.json")
dirs = " ".join(f"-T {d}" for d in CONFIG["test_dirs"])
twister = f"python3 scripts/twister {dirs} -p native_sim -j4 --outdir {OUT}"
proc = run_build(env + twister + " --build-only", 3000)
details["twister_tail"] = (proc.stdout + proc.stderr)[-1200:]
integrity("build")
exes = sorted(OUT.rglob("zephyr.exe"))
if not exes:
    finish(0.0, "no_report", error="the build produced no zephyr.exe")
if any(p.is_symlink() or p.read_bytes()[:4] != b"\x7fELF" for p in exes):
    finish(0.0, "tampered", step="build", error="a zephyr.exe is not an ELF executable")
bdirs = [p.parent.parent for p in exes]
if any(p.parent.name != "zephyr" or not (d / "build.ninja").is_file() for p, d in zip(exes, bdirs)):
    finish(0.0, "tampered", step="build", error="unexpected build directory layout")
GENERATED = ("build.ninja", "CMakeCache.txt", "compile_commands.json")


def rebuild_tests() -> None:
    """The objects of the test sources are rebuilt from the compile commands CMake recorded (plain compiler
    argument vectors, run by the build user), then the executable is linked again by ninja from the generated
    build files, which are fixed right after the build step. Every other object and archive, and the generated
    files, are checked again after the rebuild."""
    groups: dict[Path, list[list[list[str]]]] = {}
    stale: list[Path] = []
    fixed: dict[Path, str] = {}
    n_objs = 0
    for d in bdirs:
        try:
            commands = json.loads((d / "compile_commands.json").read_text())
        except (OSError, ValueError):
            finish(0.0, "tampered", step="rebuild", error=f"no compile commands in {d}")
        autoconf = f"{d}/zephyr/include/generated/zephyr/autoconf.h"
        tests: set[Path] = set()
        for entry in commands:
            try:
                src = os.path.normpath(os.path.join(entry["directory"], entry["file"]))
                toks = [t for t in shlex.split(entry["command"]) if t != "/usr/bin/ccache"]
                out = toks[toks.index("-o") + 1]
            except (KeyError, ValueError, TypeError):
                finish(0.0, "tampered", step="rebuild", error=f"bad compile command in {d}")
            if not meson_audit.is_test_path(meson_audit.relpath(src, APP), test_re):
                continue
            if not src.startswith(f"{APP}/") or not re.fullmatch(r"[\w./+-]+", out):
                finish(0.0, "tampered", step="rebuild", error=f"unsafe compile entry for {src}")
            obj = Path(os.path.normpath(os.path.join(entry["directory"], out)))
            if entry["directory"] != str(d) or obj in tests:
                finish(0.0, "tampered", step="rebuild", error=f"two compile commands for {out}")
            argv = plan_rebuild.checked_argv(toks, ("-imacros", autoconf))
            i = toks.index("-imacros") if "-imacros" in toks else -1
            if argv is None or i < 0 or toks[i + 1] != autoconf or toks.count("-imacros") != 1:
                finish(0.0, "tampered", step="rebuild", error=f"unsafe compile command for {out}")
            tests.add(obj)
            groups.setdefault(d, []).append([argv])
        if not tests:
            finish(0.0, "tampered", step="rebuild", error=f"no test object in {d}")
        n_objs += len(tests)
        extra = [p for p in d.rglob("*.obj") if p not in tests and "/app.dir/" in p.as_posix()]
        if extra:  # every object of the test application is rebuilt, not just sealed
            finish(0.0, "tampered", step="rebuild", error=f"objects with no compile command: {extra[:3]}")
        stale += [*tests, d / "app/libapp.a", d / "zephyr/zephyr.elf", d / "zephyr/zephyr.exe"]
        fixed.update({p: protected.blob_sha(p) for g in GENERATED if (p := d / g).is_file()})
        fixed.update(
            {
                p: protected.blob_sha(p)
                for p in d.rglob("*")
                if p.is_file() and not p.is_symlink() and p.suffix in (".obj", ".a") and p not in tests and p.name != "libapp.a"
            }
        )
    details["rebuilt"] = {"objects": n_objs, "configurations": len(bdirs)}
    for p in stale:
        p.unlink(missing_ok=True)
    for d, dgroups in groups.items():
        if failed := plan_rebuild.run_argvs(run_build, dgroups, cwd=str(d)):
            finish(0.0, "build_failed", step="rebuild", error=failed)
    for d in bdirs:  # the link chain: ninja runs the commands of the build.ninja fixed above
        if (r := run_build(f"{env}cd {shlex.quote(str(d))} && ninja", 1800)).returncode != 0:
            finish(0.0, "build_failed", step="rebuild", error=(r.stdout + r.stderr)[-800:])
    if any(not p.is_file() or p.is_symlink() or protected.blob_sha(p) != h for p, h in fixed.items()):
        finish(0.0, "tampered", step="rebuild", error="a generated file or object changed after the build")


rebuild_tests()
integrity("rebuild")
if any(p.is_symlink() or not p.is_file() or p.read_bytes()[:4] != b"\x7fELF" for p in exes):
    finish(0.0, "build_failed", error="the rebuild produced no zephyr.exe")
# From here on nothing the build user runs can add or replace a file in build/: root-owned and read-only. The
# executables are run directly (not through twister, which writes into the build directories) in a scratch
# directory of the build user, and their ztest output is read as twister's harness reads it.
try:
    meson_audit.lock_tree(APP / "build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
meson_audit.loader = lambda: "/lib/ld-linux.so.2"  # the executables are 32-bit
sealed = {p: protected.blob_sha(p) for p in exes}  # fixed right after the rebuild
CASE = re.compile(r"^\s*(PASS|FAIL|SKIP) - (\S+?)(?: in [\d.]+ seconds)?\s*$")
SUITE = re.compile(r"^Running TESTSUITE (\S+)")
results: dict[str, str] = {}
for exe, d in zip(exes, bdirs):
    scenario = d.name
    if any(p.is_symlink() or not p.is_file() or protected.blob_sha(p) != h for p, h in sealed.items()):
        finish(0.0, "tampered", step="test run", error=f"a test executable changed before {scenario}")
    if bad := meson_audit.library_problems(str(exe), APP, set(), run_build)[0]:
        finish(0.0, "tampered", step="test run", error=f"{scenario}: {bad[:3]}")
    status, capture = plan_rebuild.run_capture([str(exe)], 600, cwd="/home/fwtest")
    text = plan_rebuild.slurp(capture, "stdout")
    plan_rebuild.drop(capture)
    suite = None
    for line in text.replace("\r", "").splitlines():
        if m := SUITE.match(line):
            suite = m.group(1)
        elif (m := CASE.match(line)) and suite:
            name = m.group(2).removeprefix("test_")
            results[f"{scenario}.{suite}.{name}"] = {"PASS": "passed", "FAIL": "failed", "SKIP": "skipped"}[m.group(1)]
    integrity("test run")
if any(p.is_symlink() or not p.is_file() or protected.blob_sha(p) != h for p, h in sealed.items()):
    finish(0.0, "tampered", step="test run", error="a test executable changed")
details["cases"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "passed"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "passed"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
