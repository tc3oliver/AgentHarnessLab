"""Kill every process the agent left in the container before grading.

Harbor does no process cleanup between the agent and the verifier, so a background process of the agent
could rewrite the reward or the Playwright report while the verifier runs. Copied from the firmware
verifiers' `protected.py` (kill_strays and the keep-alive pin) so that the frontend tasks do not depend on it.

Everything except the verifier and its ancestors, pid 1 and the container's keep-alive (`sleep infinity`,
found and frozen with SIGSTOP; a lookalike is killed) is killed, whatever user it runs as. Fails closed
(RuntimeError) outside a container, when pid 1 or the keep-alive does not check out, or when processes
survive.
"""

from __future__ import annotations

import os
import re
import signal
import time
from collections.abc import Callable
from pathlib import Path

ALLOW_HOST_ENV = "FE_ALLOW_HOST"  # only unit tests set it


def find_strays(proc_root: Path, keep: set[int]) -> list[int]:
    """Process ids under `proc_root` (/proc) that are not in `keep` and not kernel threads."""
    pids = []
    for entry in proc_root.iterdir():
        if entry.name.isdigit() and int(entry.name) not in keep:
            try:
                if (entry / "cmdline").read_bytes() and not _zombie(entry):  # kernel threads: no cmdline
                    pids.append(int(entry.name))
            except OSError:
                continue
    return sorted(pids)


def _zombie(entry: Path) -> bool:
    """A zombie cannot be killed (only its parent can reap it) and runs no code."""
    try:
        status = (entry / "status").read_text().splitlines()
        return any(ln.startswith("State:") and "Z" in ln.split()[1] for ln in status)
    except OSError:
        return True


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
