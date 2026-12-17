"""Run the project's Playwright specs against /app/src and write the reward.

Reward = share of the task-N spec files whose tests all pass, 0 if the init spec (the starting state's own
checks) no longer passes. Details go to /logs/verifier/details.json. Runs inside the task container.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

TESTS = Path("/tests")
OUT = Path("/logs/verifier")
PLAYWRIGHT = "/opt/wb/node_modules/.bin/playwright"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def walk(suite: dict, found: dict[str, list[bool]]) -> None:
    for spec in suite.get("specs", []):
        for test in spec["tests"]:
            ok = bool(test["results"]) and test["results"][-1]["status"] == "passed"
            found.setdefault(Path(spec["file"]).name, []).append(ok)
    for child in suite.get("suites", []):
        walk(child, found)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reward.txt").write_text("0\n")
    # specs read ../src next to themselves; ES-module specs resolve packages from node_modules, not NODE_PATH
    for name, target in (("src", "/app/src"), ("node_modules", "/opt/wb/node_modules")):
        link = TESTS / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(target)
    report = OUT / "pw-report.json"
    report.unlink(missing_ok=True)
    env = {**os.environ, "WB_PORT": str(free_port()), "WB_REPORT": str(report)}
    proc = subprocess.run(
        [PLAYWRIGHT, "test", "-c", str(TESTS / "playwright.config.cjs")],
        cwd=TESTS,
        env=env,
        capture_output=True,
        text=True,
        timeout=int(os.environ.get("WB_VERIFY_TIMEOUT", "1100")),
    )
    (OUT / "playwright.log").write_text((proc.stdout + proc.stderr)[-20000:])
    if not report.exists():
        print("no Playwright report; treating as failure", file=sys.stderr)
        return 0
    found: dict[str, list[bool]] = {}
    for suite in json.loads(report.read_text()).get("suites", []):
        walk(suite, found)
    task_specs = sorted(f for f in (TESTS / "spec").iterdir() if re.fullmatch(r"task-\d+\.spec\.js", f.name))
    passed = [f.name for f in task_specs if found.get(f.name) and all(found[f.name])]
    init_ok = all(found.get("init.spec.js", [True]))
    reward = (len(passed) / len(task_specs)) if init_ok and task_specs else 0.0
    details = {
        "task_specs": len(task_specs),
        "passed_specs": passed,
        "init_ok": init_ok,
        "tests": {k: [sum(v), len(v)] for k, v in sorted(found.items())},
    }
    (OUT / "details.json").write_text(json.dumps(details, indent=2) + "\n")
    (OUT / "reward.txt").write_text(f"{reward:.6f}\n")
    print(f"reward {reward:.4f} ({len(passed)}/{len(task_specs)} task specs, init_ok={init_ok})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
