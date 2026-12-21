# ruff: noqa: E501
"""Grade the Zephyr tree in /app with twister on native_sim. Reward 1.0 only if every fail-to-pass test case
passes and every pass-to-pass test case still passes. `tests/` (the hidden test files), `scripts/` (twister) and
`subsys/testsuite/` plus the ztest headers (the test framework) are restored from /tests before the hidden patch
is applied. A test case counts as passed only if twister reports status `passed`. Details go to
/logs/verifier/details.json; `cases` maps each twister test case id to its status."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meson_audit
import plan_rebuild
import protected

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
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


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["bash", "-c", cmd], cwd=APP, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s")


def run_build(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code (build, tests) as the unprivileged build user, then stop everything that user left
    running (a daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(protected.build_command(cmd), timeout)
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
if (
    run(
        "GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -c core.fsmonitor=false"
        " -c core.hooksPath=/dev/null -c safe.directory='*' clean -fdXq",
        300,
    ).returncode
    != 0
):
    finish(0.0, "env_error", error="cannot clean ignored files")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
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
if run(
    "rm -rf /app/build-* /app/Build /app/Build-* /app/twister-out* /app/.cache", 300
).returncode != 0 or list(APP.glob("twister-out*")):
    finish(0.0, "tampered", error="cannot remove the local build directories")
# Zephyr keeps its toolchain capability cache in the source tree: a fresh one the build user can write.
if run(f"mkdir /app/.cache && chown {protected.BUILD_USER} /app/.cache", 60).returncode != 0:
    finish(0.0, "env_error", error="cannot create the toolchain cache directory")
env = (
    "export ZEPHYR_BASE=/app ZEPHYR_TOOLCHAIN_VARIANT=host ZEPHYR_MODULES=/opt/zephyr-empty-module"
    " PYTHONPATH=/opt/zephyr-pysite PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 HOME=/home/fwbuild; cd /app; "
)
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
sealed = {p: protected.blob_sha(p) for p in exes}  # fixed right after the rebuild
run_build(f"{env}python3 scripts/twister {dirs} -p native_sim -j4 --test-only --outdir {OUT}", 3000)
integrity("test run")
if any(p.is_symlink() or not p.is_file() or protected.blob_sha(p) != h for p, h in sealed.items()):
    finish(0.0, "tampered", step="test run", error="a test executable changed")
results: dict[str, str] = {}
try:
    for suite in json.loads((OUT / "twister.json").read_text())["testsuites"]:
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
