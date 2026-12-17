"""Grade the repository in /app. Reward 1.0 only if every fail-to-pass test passes and every pass-to-pass
suite still passes. Every file under the task's test paths is replaced by the pristine base-commit copy
shipped with the verifier, so edits to tests are discarded. Details go to /logs/verifier/details.json."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, shell=True, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False
    )


patch = Path("/tests/test.patch").read_text()
# Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the agent's
# image), so test edits, committed or not, cannot survive. Source and build files stay as the agent left them.
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
for root, dirs, files in os.walk(APP):
    if Path(root) == APP:
        dirs[:] = [d for d in dirs if d not in (".git", "build")]
    for name in files:
        rel = (Path(root) / name).relative_to(APP).as_posix()
        if any(rx.search(rel) for rx in test_re):
            (APP / rel).unlink()
with tarfile.open("/tests/base_tests.tar.gz") as pristine:
    pristine.extractall(APP, filter="data")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

run("rm -rf build", 120)
setup = "meson setup build -Dtests=enabled -Dexamples=disabled -Dwarning_level=1 -Dwerror=false"
if (r := run(setup, 600)).returncode != 0:
    finish(0.0, "configure_failed", error=r.stdout[-800:] + r.stderr[-800:])
if (r := run("ninja -C build", 1500)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1500:])

env_cmd = (
    "dbus-run-session -- sh -c 'DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS "
    "meson test -C build --no-rebuild --num-processes 1'"
)
run(env_cmd, 1500)
results: dict[str, dict[str, object]] = {}
log = APP / "build/meson-logs/testlog.json"
if log.exists():
    for line in log.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            results[entry["name"].split(":", 1)[-1]] = entry  # meson prefixes the project name


def built_from_tests(binary: str) -> bool:
    """The target that produces `binary` must compile only files under the test paths, so editing meson.build
    cannot swap in an executable that prints the pass line without running the hidden test."""
    out = run("meson introspect build --targets", 120).stdout
    try:
        targets = json.loads(out)
    except ValueError:
        return False
    for target in targets:
        if any(Path(f).name == binary for f in target.get("filename", [])):
            sources = [
                Path(f) for group in target.get("target_sources", []) for f in group.get("sources", [])
            ]
            rels = [
                f.resolve().relative_to(APP).as_posix() if f.is_absolute() else f.as_posix() for f in sources
            ]
            return bool(rels) and all(any(rx.search(r) for rx in test_re) for r in rels)
    return False


details["suites"] = {n: e.get("result") for n, e in sorted(results.items())}
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n.split(":", 1)[-1], {}).get("result") != "OK"]
f2p_bad = []
for spec in CONFIG["fail_to_pass"]:
    binary, _, case = spec.partition("::")
    found = [p for p in (APP / "build").rglob(binary) if p.is_file() and os.access(p, os.X_OK)]
    if not found:  # the meson test name can differ from the executable name
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = f"no executable named {binary} under build/"
        continue
    if not built_from_tests(binary):  # build files are the agent's: refuse a stand-in executable
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = (
            f"{binary} is not built only from files under the test paths"
        )
        continue
    argv = f"'{found[0]}' --gtest_filter='{case}'"
    proc = run(f'dbus-run-session -- sh -c "DBUS_SYSTEM_BUS_ADDRESS=\\$DBUS_SESSION_BUS_ADDRESS {argv}"', 300)
    if proc.returncode != 0 or "[  PASSED  ] 1 test" not in proc.stdout:
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = (proc.stdout + proc.stderr)[-600:]
solved = not p2p_bad and not f2p_bad
finish(1.0 if solved else 0.0, "graded", fail_to_pass_failed=f2p_bad, pass_to_pass_failed=p2p_bad)
