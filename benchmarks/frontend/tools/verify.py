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
import json
import os
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

sys.dont_write_bytecode = True  # /tests must stay exactly as shipped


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
UNPRIVILEGED = True  # unit tests run the fake Playwright as the current user
TOP_LEVEL_BUILT = ("node_modules", "src")  # created by this script, never part of the shipped files


# --- leftover processes (the same code as the firmware verifiers' protected.py) ---

ALLOW_HOST_ENV = "FE_ALLOW_HOST"  # only unit tests set it


def find_strays(proc_root: Path, keep: set[int]) -> list[int]:
    """Process ids under `proc_root` (/proc) that are not in `keep`, not kernel threads, not lone zombies."""
    pids = []
    for entry in proc_root.iterdir():
        if entry.name.isdigit() and int(entry.name) not in keep:
            try:
                if not _kernel_thread(entry) and not _lone_zombie(entry):
                    pids.append(int(entry.name))
            except OSError:
                continue
    return sorted(pids)


def _kernel_thread(entry: Path) -> bool:
    """PF_KTHREAD in /proc/<pid>/stat (never an empty cmdline: a process can blank its own)."""
    stat = (entry / "stat").read_text()
    return int(stat[stat.rindex(")") + 2 :].split()[6]) & 0x200000 != 0


def _lone_zombie(entry: Path) -> bool:
    """A zombie leader with no other thread runs no code and cannot be killed (only its parent reaps it).
    A zombie leader whose other threads still run (SYS_exit on the main thread) is a live process."""
    try:
        status = (entry / "status").read_text().splitlines()
        if not any(ln.startswith("State:") and "Z" in ln.split()[1] for ln in status):
            return False
        return [t.name for t in (entry / "task").iterdir()] == [entry.name]
    except OSError:
        return True


def escaping_links(root: Path) -> list[str]:
    """Symlinks under `root` that dangle or resolve outside it (the copy would hand them to the test user)."""
    base = root.resolve()
    bad = []
    for here, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(here, name)
            if path.is_symlink() and (not path.exists() or not path.resolve().is_relative_to(base)):
                bad.append(str(path.relative_to(root)))
    return sorted(bad)


def ancestors(proc_root: Path, pid: int) -> set[int]:
    chain = {pid}
    while pid > 1:
        try:
            status = (proc_root / str(pid) / "status").read_text().splitlines()
            pid = int(next(ln for ln in status if ln.startswith("PPid:")).split()[1])
        except (OSError, StopIteration):
            break
        chain.add(pid)
    return chain


def kill_all(select: Callable[[], list[int]], rounds: int = 100, pause: float = 0.02) -> bool:
    """Freeze, then kill, every process `select` returns, until it returns none (a fork loop cannot keep
    ahead of SIGSTOP on its parent). False if processes are still there after `rounds` rounds."""
    for _ in range(rounds):
        victims = select()
        if not victims:
            return True
        for sig in (signal.SIGSTOP, signal.SIGKILL):
            for pid in victims:
                try:
                    os.kill(pid, sig)
                except OSError:
                    continue
        time.sleep(pause)
    return not select()


def in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() or ALLOW_HOST_ENV in os.environ


CLK_TCK = os.sysconf("SC_CLK_TCK")
START_SLACK = 2 * CLK_TCK  # the keep-alive starts within 2 s of pid 1
SYSTEM_MAP = ("/usr/", "/lib/", "/lib64/", "/bin/", "/sbin/")
KEEPALIVE_MAP = re.compile(
    r"^(?:sleep|coreutils|ld-linux[\w.-]*|lib[\w+-]+\.so[\w.]*)$"  # the binary, ld.so and system libraries
)
PRELOAD_FILE = "/etc/ld.so.preload"
PTRACE_SCOPE_FILE = "/proc/sys/kernel/yama/ptrace_scope"
pinned: dict[str, int] = {}  # the one verified keep-alive: {"pid": ..., "start": ...}
pin_done = False


def start_time(entry: Path) -> int:
    """Field 22 of /proc/<pid>/stat: the kernel's start time of the process, in clock ticks since boot."""
    return int((entry / "stat").read_text().rsplit(")", 1)[1].split()[19])


def mapped_files(entry: Path) -> list[str]:
    """Paths of the files mapped into a process (anonymous and [special] regions are skipped)."""
    out = []
    for line in (entry / "maps").read_text().splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and not parts[5].startswith("["):
            out.append(parts[5])
    return out


def preload_problem(entry: Path, strict: bool) -> str:
    """Why a process cannot be trusted as part of the container's init (empty: it can): an LD_* variable in
    its environment, or a mapped file that is not a system file (if `strict`: not sleep, libc or ld.so)."""
    try:
        environ = (entry / "environ").read_bytes().split(b"\0")
        mapped = mapped_files(entry)
    except OSError as exc:
        return f"cannot inspect {entry.name}: {exc}"
    if any(e.startswith(b"LD_") for e in environ):
        return f"process {entry.name} has LD_* in its environment"
    for path in mapped:
        base = path.rsplit("/", 1)[-1]
        if not path.startswith(SYSTEM_MAP) or (strict and not KEEPALIVE_MAP.match(base)):
            return f"process {entry.name} maps {path}"
    return ""


def pin_keepalive(proc_root: Path, stop: Callable[[int], None] | None = None) -> None:
    """When pid 1 is `sh -c "sleep infinity"` its child `sleep infinity` must stay alive or the container
    stops. The agent can start a lookalike (same command line, sleep binary, parent 1, preloaded library),
    so take the oldest one that started within 2 s of pid 1 with no LD_* variable and only system files
    mapped, and freeze it with SIGSTOP for good: a stopped sleep keeps the container alive and none of its
    threads can run. Anything else is killed by the stray loop. Raises RuntimeError if pid 1 or the
    keep-alive does not check out. What keeps a root
    process from writing into pid 1 is Yama (ptrace_scope >= 1 allows ptrace only of descendants), so scope
    0 is refused too."""
    global pin_done
    pinned.clear()
    pin_done = False
    try:
        if Path(PTRACE_SCOPE_FILE).read_text().strip() == "0":
            raise RuntimeError("kernel.yama.ptrace_scope is 0: a root process could write into pid 1")
    except OSError:
        pass
    try:
        if Path(PRELOAD_FILE).read_text().strip():
            raise RuntimeError(f"{PRELOAD_FILE} is not empty")
    except OSError:
        pass
    stop = stop or (lambda pid: os.kill(pid, signal.SIGSTOP))
    try:
        args = (proc_root / "1/cmdline").read_bytes().split(b"\0")
    except OSError as exc:
        raise RuntimeError(f"cannot read pid 1: {exc}") from exc
    if why := preload_problem(proc_root / "1", strict=False):
        raise RuntimeError(why)
    if args[:2] != [b"sh", b"-c"] or len(args) < 3:
        pin_done = True
        return
    start1 = start_time(proc_root / "1")
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            same = (entry / "cmdline").read_bytes().rstrip(b"\0").replace(b"\0", b" ") == args[2]
            exe = (entry / "exe").readlink().as_posix()
            parent = next(ln for ln in (entry / "status").read_text().splitlines() if ln.startswith("PPid:"))
            start = start_time(entry)
        except (OSError, StopIteration, ValueError, IndexError):
            continue
        if (
            same
            and exe.rsplit("/", 1)[-1] == "sleep"
            and exe.startswith(("/usr/", "/bin/"))
            and int(parent.split()[1]) == 1
            and abs(start - start1) <= START_SLACK
        ):
            found.append((int(entry.name), start, entry))
    if not found:
        raise RuntimeError("no keep-alive process found")
    pid, start, entry = min(found, key=lambda f: (f[1], f[0]))  # the real one is the oldest, lowest pid
    if why := preload_problem(entry, strict=True):
        raise RuntimeError(why)
    stop(pid)
    pinned.update(pid=pid, start=start)
    pin_done = True


def keepalive(proc_root: Path) -> set[int]:
    """The pinned keep-alive, while it is still the same process."""
    try:
        if pinned and start_time(proc_root / str(pinned["pid"])) == pinned["start"]:
            return {pinned["pid"]}
    except (OSError, ValueError, IndexError):
        pass
    return set()


def kill_strays(proc_root: Path = Path("/proc")) -> None:
    """Kill every process left in the container except the verifier, its ancestors and pid 1 (a background
    process of the agent could otherwise rewrite files or the reward while the verifier runs). Raises
    RuntimeError outside a container (unless FE_ALLOW_HOST is set, for tests) or if processes survive."""
    if not in_container():
        raise RuntimeError("not inside a container: refusing to kill processes")
    if not pin_done:
        pin_keepalive(proc_root)
    keep = ancestors(proc_root, os.getpid()) | {1} | keepalive(proc_root)
    if not kill_all(lambda: find_strays(proc_root, keep)):
        raise RuntimeError("processes survive the kill loop")


KILL = kill_strays  # replaced in unit tests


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


def clear_dir(path: Path) -> None:
    for entry in path.iterdir():
        if entry.is_symlink() or entry.is_file():
            entry.unlink()
        else:
            shutil.rmtree(entry, ignore_errors=True)


def finish(reward: float, stage: str, **extra: object) -> int:
    """The only place that writes the reward: after a last kill, so nothing can rewrite it afterwards."""
    try:
        KILL()
    except RuntimeError as exc:
        reward, stage, extra = 0.0, "stray_processes", {"error": str(exc)}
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
    try:
        KILL()  # whatever the agent left running could rewrite the reward or the report
    except RuntimeError as exc:
        return finish(0.0, "stray_processes", error=str(exc))
    clear_dir(OUT)  # nothing the agent or test.sh left here is kept; the reward is written once, at the end
    try:
        pinned = json.loads((TESTS / "node_modules.manifest.json").read_text())
        shipped = json.loads((TESTS / "tests.manifest.json").read_text())
    except (OSError, ValueError) as exc:
        return finish(0.0, "tampered", differences=[f"manifest unreadable: {exc}"])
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
        if escaped := escaping_links(APP_SRC):
            raise OSError(f"symlinks leaving {APP_SRC}: {', '.join(escaped[:5])}")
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
