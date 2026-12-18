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
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
proc = run_build(env + twister, 3000)
# twister builds and runs each test in one process, so the executables cannot be fixed between the two. A
# stand-in script left in place of one is refused; a compiled executable that forges its own verdict is the
# documented residual risk.
if any(p.is_symlink() or p.read_bytes()[:4] != b"\x7fELF" for p in OUT.rglob("zephyr.exe")):
    finish(0.0, "tampered", step="test run", error="a zephyr.exe is not an ELF executable")
integrity("test run")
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
