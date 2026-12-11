"""Grade the repository in /app. Reward 1.0 only if every fail-to-pass test passes and every pass-to-pass
suite still passes. Test files of the hidden patch are restored from the base commit first, so edits to them
are discarded. Details go to /logs/verifier/details.json."""

from __future__ import annotations

import json
import os
import re
import subprocess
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
paths = sorted(set(re.findall(r"^diff --git a/(\S+) b/", patch, re.M)))
for p in paths:  # discard anything the agent did to the files the hidden patch touches
    if run(f"git cat-file -e HEAD:{p}", 60).returncode == 0:
        run(f"git checkout -- {p}", 60)
    else:
        (APP / p).unlink(missing_ok=True)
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
    argv = f"'{found[0]}' --gtest_filter='{case}'"
    proc = run(f'dbus-run-session -- sh -c "DBUS_SYSTEM_BUS_ADDRESS=\\$DBUS_SESSION_BUS_ADDRESS {argv}"', 300)
    if proc.returncode != 0 or "[  PASSED  ] 1 test" not in proc.stdout:
        f2p_bad.append(spec)
        details.setdefault("f2p_output", {})[spec] = (proc.stdout + proc.stderr)[-600:]
solved = not p2p_bad and not f2p_bad
finish(1.0 if solved else 0.0, "graded", fail_to_pass_failed=f2p_bad, pass_to_pass_failed=p2p_bad)
