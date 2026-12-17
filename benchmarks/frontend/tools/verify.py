"""Run the project's Playwright specs against /app/src and write the reward.

Reward = share of the task-N spec files whose tests all pass, 0 if the init spec (the starting state's own
checks) no longer passes or did not run, if the verifier's Node packages or node binary differ from the pinned
manifest, or on timeout.
Details go to /logs/verifier/details.json. Runs inside the task container.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

TESTS = Path("/tests")
OUT = Path("/logs/verifier")
MODULES = Path("/opt/wb/node_modules")
NODE = "/usr/local/bin/node"
PLAYWRIGHT = "/opt/wb/node_modules/playwright/cli.js"
SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def snapshot(root: Path) -> dict[str, str]:
    """Path to sha256 (files) or `->target` (symlinks) of a package tree; root-level dot files are ignored."""
    found: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        here = Path(dirpath)
        for name in sorted(filenames + [d for d in dirnames if (here / d).is_symlink()]):
            path = here / name
            rel = path.relative_to(root).as_posix()
            if rel.startswith(".") and "/" not in rel:
                continue
            if path.is_symlink():
                found[rel] = "->" + str(path.readlink())
            else:
                found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def tamper_report(root: Path, manifest: dict[str, str], binaries: dict[str, str] | None = None) -> list[str]:
    """Differences between installed packages (and pinned binaries) and the manifest, at most ten lines."""
    now = snapshot(root)
    diff = [f"missing {p}" for p in sorted(manifest.keys() - now.keys())]
    diff += [f"extra {p}" for p in sorted(now.keys() - manifest.keys())]
    diff += [f"changed {p}" for p in sorted(p for p in manifest.keys() & now.keys() if manifest[p] != now[p])]
    for path, expected in (binaries or {}).items():
        p = Path(path)
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            diff.append(f"changed binary {path}")
    return diff[:10]


def link_modules() -> None:
    """`/tests/node_modules`: the verified packages (symlinked) and the shipped test-util (copied)."""
    nm = TESTS / "node_modules"
    shutil.rmtree(nm, ignore_errors=True)
    nm.mkdir()
    for entry in sorted(MODULES.iterdir()):
        if not entry.name.startswith("."):
            (nm / entry.name).symlink_to(entry)
    (nm / "@web-bench").mkdir()
    shutil.copytree(TESTS / "test-util", nm / "@web-bench" / "test-util")


def walk(suite: dict, found: dict[str, list[bool]]) -> None:
    for spec in suite.get("specs", []):
        for test in spec["tests"]:
            ok = bool(test["results"]) and test["results"][-1]["status"] == "passed"
            found.setdefault(Path(spec["file"]).name, []).append(ok)
    for child in suite.get("suites", []):
        walk(child, found)


def finish(reward: float, stage: str, **extra: object) -> int:
    (OUT / "details.json").write_text(
        json.dumps({"stage": stage, "reward": reward, **extra}, indent=2) + "\n"
    )
    (OUT / "reward.txt").write_text(f"{reward:.6f}\n")
    passed, total = len(extra.get("passed_specs", [])), extra.get("task_specs", "-")  # type: ignore[arg-type]
    print(f"reward {reward:.4f} ({stage}, {passed}/{total} task specs)")
    return 0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reward.txt").write_text("0\n")
    pinned = json.loads((TESTS / "node_modules.manifest.json").read_text())
    if diff := tamper_report(MODULES, pinned["modules"], pinned["binaries"]):
        return finish(0.0, "tampered", differences=diff)
    link_modules()
    # specs read ../src next to themselves
    link = TESTS / "src"
    if not link.is_symlink() and not link.exists():
        link.symlink_to("/app/src")
    report = OUT / "pw-report.json"
    report.unlink(missing_ok=True)
    env = {**os.environ, "PATH": SAFE_PATH, "WB_PORT": str(free_port()), "WB_REPORT": str(report)}
    try:
        proc = subprocess.run(
            [NODE, PLAYWRIGHT, "test", "-c", str(TESTS / "playwright.config.cjs")],
            cwd=TESTS,
            env=env,
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("WB_VERIFY_TIMEOUT", "1100")),
        )
    except subprocess.TimeoutExpired:
        return finish(0.0, "timeout")
    (OUT / "playwright.log").write_text((proc.stdout + proc.stderr)[-20000:])
    if not report.exists():
        return finish(0.0, "no_report")
    found: dict[str, list[bool]] = {}
    for suite in json.loads(report.read_text()).get("suites", []):
        walk(suite, found)
    task_specs = sorted(f for f in (TESTS / "spec").iterdir() if re.fullmatch(r"task-\d+\.spec\.js", f.name))
    passed = [f.name for f in task_specs if found.get(f.name) and all(found[f.name])]
    init_ok = bool(found.get("init.spec.js")) and all(
        found["init.spec.js"]
    )  # an absent init spec is a failure
    reward = (len(passed) / len(task_specs)) if init_ok and task_specs else 0.0
    return finish(
        reward,
        "graded",
        task_specs=len(task_specs),
        passed_specs=passed,
        init_ok=init_ok,
        tests={k: [sum(v), len(v)] for k, v in sorted(found.items())},
    )


if __name__ == "__main__":
    sys.exit(main())
