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
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protected

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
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
# Out-of-tree build: the source tree stays read-only for the build user.
if (r := run_build("make O=/app/build sandbox_defconfig", 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
if (r := run_build("make O=/app/build -j8", 2400)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1800:])
binary = APP / "build" / "u-boot"
if binary.is_symlink() or not binary.is_file() or binary.read_bytes()[:4] != b"\x7fELF":
    finish(0.0, "build_failed", error="the build produced no u-boot executable")
sealed = protected.blob_sha(binary)  # fixed right after the build
integrity("build")

results: dict[str, str] = {}
for command in CONFIG.get("ut_commands", []):  # e.g. "lib" runs `ut lib`
    if binary.is_symlink() or protected.blob_sha(binary) != sealed:
        results[f"{command}::<binary changed>"] = "FAIL"  # swapped by an earlier test run
        continue
    proc = run_build(f"timeout 900 {binary} -T -c 'ut {command}'", 1000)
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
integrity("test run")
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
