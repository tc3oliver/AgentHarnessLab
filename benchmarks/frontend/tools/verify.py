"""Run the project's Playwright specs against /app/src and write the reward.

Reward = share of the task-N spec files whose tests all pass, 0 if the init spec (the starting state's own
checks) no longer passes or did not run, if the verifier's files, Node packages or node and browser
binaries differ from the pinned manifests, if processes left by the agent cannot be killed, or on timeout.
Details go to /logs/verifier/details.json. Runs inside the task container as root, started by tests/test.sh
with absolute paths and an empty environment. Before anything else every process the agent left behind is
killed (Harbor does not do it), then Playwright, the web server and the browser run as an unprivileged user.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pwd
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True  # /tests must stay exactly as shipped


def _load_strays():  # type: ignore[no-untyped-def]
    """The process killer shipped next to this file (-I keeps the script directory off the import path)."""
    spec = importlib.util.spec_from_file_location("strays", Path(__file__).resolve().parent / "strays.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strays = _load_strays()

TESTS = Path("/tests")
OUT = Path("/logs/verifier")
MODULES = Path("/opt/wb/node_modules")
NODE = "/usr/local/bin/node"
PLAYWRIGHT = "/opt/wb/node_modules/playwright/cli.js"
SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"
RUN_USER = "wbrun"
ENV_BIN = "/usr/bin/env"
SETPRIV = "/usr/bin/setpriv"
CHMOD = "/bin/chmod"
CHOWN = "/bin/chown"
BROWSERS = "/opt/pw-browsers"
APP_SRC = Path("/app/src")
KILL = strays.kill_strays  # replaced in unit tests
UNPRIVILEGED = True  # unit tests run the fake Playwright as the current user
TOP_LEVEL_BUILT = ("node_modules", "src")  # created by this script, never part of the shipped files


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


def tests_report(root: Path, manifest: dict[str, str]) -> list[str]:
    """Differences between /tests and the shipped files (path to sha256): extra, missing or changed files and
    any symlink; at most ten lines. `node_modules` and `src` are built by this script and skipped."""
    found: dict[str, str] = {}
    odd: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if here == root:
            dirnames[:] = sorted(d for d in dirnames if d not in TOP_LEVEL_BUILT)
            filenames = [f for f in filenames if f not in TOP_LEVEL_BUILT]
        for name in sorted(filenames + [d for d in dirnames if (here / d).is_symlink()]):
            path = here / name
            rel = path.relative_to(root).as_posix()
            if rel == "tests.manifest.json":
                continue
            if path.is_symlink() or not path.is_file():
                odd.append(f"unexpected link or special file {rel}")
            else:
                found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    diff = odd
    diff += [f"missing {p}" for p in sorted(manifest.keys() - found.keys())]
    diff += [f"extra {p}" for p in sorted(found.keys() - manifest.keys())]
    diff += [
        f"changed {p}" for p in sorted(p for p in manifest.keys() & found.keys() if manifest[p] != found[p])
    ]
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


def run_playwright(workdir: Path, report: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    """Playwright, the web server and the browser as the unprivileged user (no new privileges, no
    capabilities), with a cleared environment; only `workdir` is writable for it."""
    env = {
        "PATH": SAFE_PATH,
        "HOME": f"/home/{RUN_USER}",
        "LANG": "C.UTF-8",
        "NODE_PATH": str(MODULES),
        "PLAYWRIGHT_BROWSERS_PATH": BROWSERS,
        "WB_PORT": str(free_port()),
        "WB_SRC": str(workdir / "src"),
        "WB_REPORT": str(report),
        "WB_OUT": str(workdir / "results"),
    }
    cmd = [ENV_BIN, "-i", *(f"{k}={v}" for k, v in env.items()), NODE, PLAYWRIGHT, "test", "-c"]
    cmd.append(str(TESTS / "playwright.config.cjs"))
    if UNPRIVILEGED:
        cmd = [
            SETPRIV,
            f"--reuid={RUN_USER}",
            f"--regid={RUN_USER}",
            "--clear-groups",
            "--no-new-privs",
            "--bounding-set=-all",
            "--inh-caps=-all",
            *cmd,
        ]
    return subprocess.run(cmd, cwd=TESTS, capture_output=True, text=True, timeout=timeout, check=False)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reward.txt").write_text("0\n")
    try:
        KILL()  # whatever the agent left running could rewrite the reward or the report
    except RuntimeError as exc:
        return finish(0.0, "stray_processes", error=str(exc))
    pinned = json.loads((TESTS / "node_modules.manifest.json").read_text())
    shipped = json.loads((TESTS / "tests.manifest.json").read_text())
    if diff := tests_report(TESTS, shipped["files"]) + tamper_report(
        MODULES, pinned["modules"], pinned["binaries"]
    ):
        return finish(0.0, "tampered", differences=diff[:10])
    link_modules()
    # the project is graded from a copy owned by the unprivileged user: the specs of some projects run the
    # project's own Node code (esmodule writes a config file next to it), so /app stays read-only
    workdir = Path(tempfile.mkdtemp(prefix="wb-"))
    src = workdir / "src"
    try:
        shutil.copytree(APP_SRC, src, symlinks=True)
        if (APP_SRC.parent / "package.json").is_file():  # its module type decides how Node loads src/*.js
            shutil.copy(APP_SRC.parent / "package.json", workdir / "package.json")
        if UNPRIVILEGED:
            owner = pwd.getpwnam(RUN_USER)
            workdir.chmod(0o700)
            subprocess.run([CHOWN, "-hR", f"{owner.pw_uid}:{owner.pw_gid}", str(workdir)], check=True)
            subprocess.run([CHMOD, "-R", "a+rX", str(TESTS)], check=False, capture_output=True)
    except (KeyError, OSError, subprocess.CalledProcessError, shutil.Error) as exc:
        return finish(0.0, "setup_error", error=str(exc))
    link = TESTS / "src"  # the specs read ../src next to themselves
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.exists():
        shutil.rmtree(link)
    link.symlink_to(src)
    report = workdir / "pw-report.json"
    try:
        proc = run_playwright(workdir, report, int(os.environ.get("WB_VERIFY_TIMEOUT", "1100")))
    except subprocess.TimeoutExpired:
        proc = None
    try:
        KILL()  # the browser and the web server may have been started by the agent's page code
    except RuntimeError as exc:
        return finish(0.0, "stray_processes", error=str(exc))
    if proc is None:
        return finish(0.0, "timeout")
    (OUT / "playwright.log").write_text((proc.stdout + proc.stderr)[-20000:])
    if not report.exists():
        return finish(0.0, "no_report")
    found: dict[str, list[bool]] = {}
    try:
        suites = json.loads(report.read_text()).get("suites", [])
        for suite in suites:
            walk(suite, found)
    except (ValueError, KeyError, TypeError, AttributeError):
        return finish(0.0, "bad_report")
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
