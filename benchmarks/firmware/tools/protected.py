"""Protected build and test infrastructure: the verifier restores the hidden tests, but the build inputs
(meson.build, subprojects/, Makefiles, ...) stay the agent's, so an empty solution could change how tests
are built or run and forge a pass. A task lists regexes for such paths; the allowed set is the part of them
that the gold patch itself modifies. Before building, the verifier compares the working tree with the pinned
base and refuses (reward 0.0, stage "tampered") any protected path that was modified, added, deleted,
replaced by a symlink or given another mode outside the allowed set, untracked and git-ignored files included.

Generator side: compute(patterns, gold_patch_text, upstream_files) -> config["protected"]
    {"patterns": [regex], "allowed": [path], "files": {path: [mode, blob_sha]}}
    `files` pins the protected files of the upstream base commit (`upstream_files` from `ls_tree`).
Verifier side:  find_tampering(app, base_ref, protected, exempt) -> sorted list of offending paths
Image side:     the Dockerfile commits the whole image state (`git add -A -f`, ignored files included) as one
                root commit and FINALIZE writes its sha to BASE_REF_FILE. Protected paths that the image
                build added (vendored subprojects) are compared with that commit; all others with `files`.

The comparison does not use git's view of the work tree (skip-worktree, assume-unchanged, attributes and
filters, fsmonitor and hooks cannot hide or run anything): it walks the file system with lstat, never follows
symlinks, hashes the raw bytes itself and reads only object data from git, run with the system and global
config disabled and the config keys that execute code overridden. Paths under the test paths (`exempt`)
are restored by the verifier and are not compared.

Every tree object is hashed again, so an object the agent overwrote in /app/.git is refused. An ordinary build
is not tampering: the empty meson lock file and build directories of another name are skipped, and
`__pycache__` directories the image does not have are deleted.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

BASE_REF_FILE = "/opt/fw-base-ref"
ALLOW_HOST_ENV = "FW_ALLOW_HOST"  # only unit tests set it
BUILD_USER = "fwbuild"
TEST_USER = "fwtest"  # runs only test executables; never owns or writes anything the verifier reads
BUILD_ID = 19999  # numeric ids are used to start processes and to chown: a user name is looked up in
TEST_ID = 19998  # /etc/passwd, which the agent (root) could have edited so that the name maps to 0
BUILD_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"  # not the verifier's own PATH
FINALIZE = (
    f"RUN groupadd --gid {BUILD_ID} {BUILD_USER} && groupadd --gid {TEST_ID} {TEST_USER} \\\n"
    f" && useradd --create-home --shell /usr/sbin/nologin --uid {BUILD_ID} --gid {BUILD_ID} {BUILD_USER} \\\n"
    f" && useradd --no-create-home --shell /usr/sbin/nologin --uid {TEST_ID} --gid {TEST_ID} {TEST_USER} \\\n"
    f" && git -C /app rev-parse HEAD > {BASE_REF_FILE}"
)
MESON_PATTERNS = [
    r"(^|/)meson\.build$",
    r"(^|/)meson\.options$",
    r"(^|/)meson_options\.txt$",
    r"(^|/)subprojects/",
    r"\.wrap$",
    r"(^|/)(native|cross)[^/]*\.(ini|txt)$",
    r"(^|/)([Mm]akefile|GNUmakefile)[^/]*$",
    r"\.mk$",
    r"(^|/)(CMakeLists\.txt|conftest\.py|\.gitmodules)$",
    r"(^|/)cmake/",
]
SKIP_TOP = (".git", "build")
GIT_FLAGS = [
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "safe.directory=*",
    "-c",
    "protocol.allow=never",  # a lazy fetch of a missing object must not start a transport
]
SYMLINK_MODE = "120000"
GITLINK_MODE = "160000"
# `meson setup` leaves this empty file, and the tasks tell the agent to build
MESON_LOCK = "subprojects/.wraplock"


def gold_files(gold_patch: str) -> list[str]:
    """Every file name a unified diff touches (both sides of a rename)."""
    names: set[str] = set()
    for m in re.finditer(r"^diff --git a/(.+?) b/(.+)$", gold_patch, re.M):
        names.update(m.groups())
    return sorted(names)


def _git_env(git_dir: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/nonexistent",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_DIR": str(git_dir),
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
    }


def _git(git_dir: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", *GIT_FLAGS, *args], env=_git_env(git_dir), capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {proc.stderr.decode(errors='replace')[:200]}")
    return proc.stdout


class _Objects:
    """Objects of a repository read through `git cat-file --batch`. The agent owns /app/.git, and git does not
    check the hash of every object it reads, so the id of each one is computed again here."""

    def __init__(self, git_dir: Path) -> None:
        self.proc = subprocess.Popen(
            ["git", *GIT_FLAGS, "cat-file", "--batch"],
            env=_git_env(git_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def read(self, sha: str, kind: str) -> bytes:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(sha.encode() + b"\n")
        self.proc.stdin.flush()
        head = self.proc.stdout.readline().split()
        if len(head) != 3 or head[1] != kind.encode():
            raise RuntimeError(f"no {kind} {sha}")
        data = self.proc.stdout.read(int(head[2]))
        self.proc.stdout.read(1)
        if hashlib.sha1(b"%s %d\0" % (head[1], len(data)) + data).hexdigest() != sha:  # noqa: S324
            raise RuntimeError(f"the content of {kind} {sha} does not match its id")
        return data

    def close(self) -> None:
        self.proc.kill()
        self.proc.communicate()


def ls_tree(git_dir: Path, ref: str) -> dict[str, list[str]]:
    """{path: [mode, blob_sha]} of every file in the commit's tree (gitlinks included)."""
    commit = _git(git_dir, "rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    objects = _Objects(git_dir)
    files: dict[str, list[str]] = {}
    try:
        first = objects.read(commit, "commit").split(b"\n", 1)[0].decode()
        pending = [(b"", first.removeprefix("tree "))]
        while pending:
            prefix, tree = pending.pop()
            data, pos = objects.read(tree, "tree"), 0
            while pos < len(data):
                end = data.index(b"\0", pos)
                mode, name = data[pos:end].split(b" ", 1)
                sha, pos = data[end + 1 : end + 21].hex(), end + 21
                if mode == b"40000":
                    pending.append((prefix + name + b"/", sha))
                else:
                    files[(prefix + name).decode(errors="surrogateescape")] = [mode.decode(), sha]
    finally:
        objects.close()
    return files


def compute(patterns: list[str], gold_patch: str, upstream_files: dict[str, list[str]]) -> dict[str, object]:
    rx = [re.compile(p) for p in patterns]
    return {
        "patterns": patterns,
        "allowed": [f for f in gold_files(gold_patch) if any(r.search(f) for r in rx)],
        "files": {  # a gitlink has no file in the image: it holds an empty directory or a fetched submodule
            p: v
            for p, v in sorted(upstream_files.items())
            if v[0] != GITLINK_MODE and any(r.search(p) for r in rx)
        },
    }


def blob_sha(path: Path) -> str:
    """Git's blob id of the raw bytes (a symlink hashes its target text), no filters involved."""
    if path.is_symlink():
        data = path.readlink().as_posix().encode()
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git object id)
    with path.open("rb") as handle:  # in chunks: a huge file must not exhaust the verifier's memory
        digest = hashlib.sha1(b"blob %d\0" % os.fstat(handle.fileno()).st_size)  # noqa: S324
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _mode(path: Path) -> str:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        return SYMLINK_MODE
    return "100755" if st.st_mode & 0o111 else "100644"


def _symlink_parent(app: Path, rel: str) -> bool:
    parts = Path(rel).parts[:-1]
    return any((app.joinpath(*parts[: i + 1])).is_symlink() for i in range(len(parts)))


def drop_bytecode(app: Path, image: dict[str, list[str]]) -> None:
    """Remove the `__pycache__` directories the image does not have. An ordinary build leaves them next to
    protected generator scripts; they are deleted, not ignored, because python would run a forged one."""
    kept = {p.rsplit("__pycache__/", 1)[0] for p in image if "__pycache__/" in p}
    for root, dirs, _ in os.walk(app, followlinks=False):
        path = Path(root) / "__pycache__"
        if "__pycache__" in dirs and not path.is_symlink():
            dirs.remove("__pycache__")
            if f"{path.parent.relative_to(app).as_posix()}/".removeprefix("./") not in kept:
                shutil.rmtree(path)


CONFIG_NAME = re.compile(r"(^|/)(Kconfig[^/]*|[^/]*defconfig[^/]*)$")
ACTIVE_LINE = re.compile(rb"\$|^\s*(?:r|o|or)?source\b")
# Zephyr's devicetree functions with plain-text arguments: they only look a value up
DT_CALL = re.compile(rb"\$\(dt_[a-z0-9_]+(?:,[\w@/.-]*)*\)")


def active_config_lines(
    app: Path, git_dir: Path, image: dict[str, list[str]], allowed: set[str]
) -> list[str]:
    """Config files the gold patch changes may be edited, but Kconfig runs `$(shell, ...)`, a defconfig value
    ends up in a makefile and `source` reads any file: no such line may be new, except devicetree lookups."""
    bad = []
    objects = _Objects(git_dir)
    try:
        for rel in sorted(allowed):
            path = app / rel
            if not CONFIG_NAME.search(rel) or not path.is_file() or path.is_symlink():
                continue
            old = set(objects.read(image[rel][1], "blob").splitlines()) if rel in image else set()
            if any(
                ACTIVE_LINE.search(DT_CALL.sub(b"", ln))
                for ln in path.read_bytes().splitlines()
                if ln not in old
            ):
                bad.append(rel)
    finally:
        objects.close()
    return bad


def find_tampering(app: Path, base_ref: str, protected: dict, exempt: list[re.Pattern[str]]) -> list[str]:
    """Protected paths changed outside the allowed set; empty list if none. Fails closed on any git error."""
    rx = [re.compile(p) for p in protected["patterns"]]
    allowed = set(protected["allowed"])

    def guarded(rel: str) -> bool:
        return (
            any(r.search(rel) for r in rx) and rel not in allowed and not any(e.search(rel) for e in exempt)
        )

    def meson_output(name: str) -> bool:
        """A build directory of another name (`meson setup builddir`): new, top level, no build input."""
        new = not any(p.startswith(name + "/") for p in image)
        return new and not guarded(name + "/x") and (app / name / "meson-private").is_dir()

    git_dir = app / ".git"
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", base_ref):
            return ["<base ref is not a commit id>"]
        parents = _git(git_dir, "rev-list", "--parents", "-n", "1", base_ref).split()
        if len(parents) != 1:
            return ["<base ref is not the root image commit>"]
        image = ls_tree(git_dir, base_ref)
        expected = {p: v for p, v in image.items() if guarded(p)}
        pinned = {p: list(v) for p, v in protected.get("files", {}).items() if guarded(p)}
        if any(image.get(p) != v for p, v in pinned.items()):
            return ["<the image commit does not match the pinned files>"]
    except (RuntimeError, ValueError) as exc:  # cannot compare: refuse rather than assume nothing changed
        return [f"<cannot compare with the image state: {exc}>"]
    expected.update(pinned)

    drop_bytecode(app, image)
    bad: set[str] = set()
    try:
        bad.update(active_config_lines(app, git_dir, image, allowed))
    except (RuntimeError, OSError) as exc:
        return [f"<cannot compare with the image state: {exc}>"]
    seen: set[str] = set()
    for root, dirs, files in os.walk(app, followlinks=False):
        rel_root = Path(root).relative_to(app).as_posix()
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in SKIP_TOP and not meson_output(d)]
            files = [f for f in files if f not in SKIP_TOP]
            rel_root = ""
        for name in [*files, *(d for d in dirs if (Path(root) / d).is_symlink())]:
            rel = f"{rel_root}/{name}".lstrip("/")
            path = Path(root) / name
            if path.is_symlink() and not path.is_file():  # a symlinked directory: not descended into
                under = any(p.startswith(rel + "/") for p in expected)
                if under or guarded(rel) or guarded(rel + "/x"):
                    bad.add(rel)
                continue
            seen.add(rel)
            if not guarded(rel):
                continue
            if rel == MESON_LOCK and _mode(path) == "100644" and path.lstat().st_size == 0:
                continue
            want = expected.get(rel)
            if want is None or [_mode(path), blob_sha(path)] != want:
                bad.add(rel)
    for rel in expected:
        if rel not in seen or _symlink_parent(app, rel):
            bad.add(rel)
    return sorted(bad)


SCRIPT_SUFFIXES = (".py", ".sh", ".pl", ".awk", ".so", ".pth", ".pyc", ".pc", ".ini", ".cmake")


def _runs(path: Path) -> bool:
    """Whether a configure step could execute this file (mode, name or first bytes)."""
    if path.is_symlink() or path.suffix in SCRIPT_SUFFIXES or path.lstat().st_mode & 0o111:
        return True
    with path.open("rb") as handle:
        return handle.read(2) == b"#!"


class AgentFilesAside:
    """While `meson setup` runs, the tree holds no file the agent added and no script it changed: configure
    executes programs and imports python modules of the source tree (`python3 -c 'import yaml'` runs in
    /app), and code running there could rewrite the build plan before it is frozen. Configure cannot need an
    added file, since the build files are the pristine ones. `aside()` moves them out and puts the image's
    copy of a changed script in place (its blob is hashed again); `back()` undoes it after the freeze."""

    def __init__(self, app: Path, base_ref: str, exempt: list[re.Pattern[str]], store: Path) -> None:
        self.app, self.exempt, self.store = app, exempt, store
        self.git_dir = app / ".git"
        self.image = ls_tree(self.git_dir, base_ref)
        self.moved: list[tuple[Path, Path]] = []
        self.placed: list[Path] = []

    def _move(self, path: Path) -> None:
        target = self.store / str(len(self.moved))
        shutil.move(path, target)
        self.moved.append((path, target))

    def aside(self) -> None:
        self.store.mkdir(mode=0o700)
        known = {"/".join(p.split("/")[:n]) for p in self.image for n in range(1, p.count("/") + 1)}
        objects = _Objects(self.git_dir)
        try:
            for root, dirs, files in os.walk(self.app, followlinks=False):
                here = Path(root)
                if here == self.app:
                    dirs[:] = [d for d in dirs if d not in SKIP_TOP]
                for name in [*dirs, *files]:
                    path = here / name
                    rel = path.relative_to(self.app).as_posix()
                    is_dir = name in dirs and not path.is_symlink()
                    if any(r.search(rel) or r.search(rel + "/") for r in self.exempt):
                        continue  # restored by the verifier
                    if is_dir:
                        if rel not in known and not self._holds_tests(path):
                            dirs.remove(name)
                            self._move(path)
                    elif rel not in self.image:
                        self._move(path)
                    elif [_mode(path), blob_sha(path)] != self.image[rel]:
                        self._replace(path, self.image[rel], objects)
        finally:
            objects.close()

    def _holds_tests(self, path: Path) -> bool:
        return any(
            r.search((Path(root) / f).relative_to(self.app).as_posix())
            for root, _, files in os.walk(path)
            for f in files
            for r in self.exempt
        )

    def _replace(self, path: Path, want: list[str], objects: _Objects) -> None:
        if want[0] != SYMLINK_MODE and want[0] != "100755" and not _runs(path):
            return  # an edited source, header or template: only read
        self._move(path)
        data = objects.read(want[1], "blob")
        if want[0] == SYMLINK_MODE:
            path.symlink_to(data.decode())
        else:
            path.write_bytes(data)
            path.chmod(0o755 if want[0] == "100755" else 0o644)
        self.placed.append(path)

    def back(self) -> None:
        for path in self.placed:
            path.unlink()
        for path, target in reversed(self.moved):
            shutil.move(target, path)
        self.store.rmdir()


def tree_state(app: Path, regexes: list[re.Pattern[str]]) -> dict[str, list[str]]:
    """{path: [mode, blob_sha]} of every file (symlinks hashed, never followed) whose path matches a regex.
    The verifier takes it right after restoring the tests and again after the build and the test run: a
    build or test step that rewrites a restored test (a generator script, a custom target) shows up."""
    state: dict[str, list[str]] = {}
    for root, dirs, files in os.walk(app, followlinks=False):
        rel_root = Path(root).relative_to(app).as_posix()
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in SKIP_TOP]
            rel_root = ""
        for name in [*files, *(d for d in dirs if (Path(root) / d).is_symlink())]:
            rel = f"{rel_root}/{name}".lstrip("/")
            if any(r.search(rel) for r in regexes):
                path = Path(root) / name
                state[rel] = [_mode(path), blob_sha(path)]
    return state


def changed(before: dict[str, list[str]], after: dict[str, list[str]]) -> list[str]:
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


PF_KTHREAD = 0x00200000


def _kernel_thread(entry: Path) -> bool:
    """A kernel thread has PF_KTHREAD set. Neither an empty cmdline nor a pid or parent number proves it: a
    zombie leader that still has live threads has no cmdline either."""
    fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
    return bool(int(fields[6]) & PF_KTHREAD)


def find_strays(proc_root: Path, keep: set[int]) -> list[int]:
    """Process ids under `proc_root` (/proc) that are not in `keep`, not kernel threads or lone zombies."""
    pids = []
    for entry in proc_root.iterdir():
        if entry.name.isdigit() and int(entry.name) not in keep:
            try:
                if not _kernel_thread(entry) and not _zombie(entry):
                    pids.append(int(entry.name))
            except (OSError, IndexError, ValueError):
                continue
    return sorted(pids)


def _zombie(entry: Path) -> bool:
    """A lone zombie cannot be killed (only its parent can reap it) and runs no code. A zombie leader whose
    other threads are alive (main thread exited with the raw exit syscall) still runs code: not a zombie here;
    SIGKILL hits the whole thread group."""
    try:
        status = (entry / "status").read_text().splitlines()
        if not any(ln.startswith("State:") and "Z" in ln.split()[1] for ln in status):
            return False
        return [t.name for t in (entry / "task").iterdir()] in ([], [entry.name])
    except OSError:
        return True


def pids_of_uid(proc_root: Path, uid: int) -> list[int]:
    pids = []
    for entry in proc_root.iterdir():
        if entry.name.isdigit():
            try:
                line = next(ln for ln in (entry / "status").read_text().splitlines() if ln.startswith("Uid:"))
            except (OSError, StopIteration):
                continue
            if int(line.split()[1]) == uid and not _zombie(entry):
                pids.append(int(entry.name))
    return sorted(pids)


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
    RuntimeError outside a container (unless FW_ALLOW_HOST is set, for tests) or if processes survive."""
    if not in_container():
        raise RuntimeError("not inside a container: refusing to kill processes")
    if not pin_done:
        pin_keepalive(proc_root)
    keep = ancestors(proc_root, os.getpid()) | {1} | keepalive(proc_root)
    if not kill_all(lambda: find_strays(proc_root, keep)):
        raise RuntimeError("processes survive the kill loop")


def kill_after_step(proc_root: Path = Path("/proc")) -> None:
    """After every step that ran repository code: kill every process except the verifier's ancestors and the
    container's keep-alive, whatever user it runs as (a setuid or capability binary could have turned the
    build user into root, so killing by user is not enough)."""
    kill_strays(proc_root)


def build_command(cmd: str) -> str:
    """`cmd` as the unprivileged build user with a cleared environment."""
    env = {
        "PATH": BUILD_PATH,
        "HOME": f"/home/{BUILD_USER}",
        "LC_ALL": "C.UTF-8",
    }
    env.update({k: os.environ[k] for k in ("CC", "CXX", "LANG") if k in os.environ})
    env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory", GIT_CONFIG_VALUE_0="*")
    assigns = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return (
        f"setpriv --no-new-privs --bounding-set=-all --inh-caps=-all "
        f"--reuid={BUILD_ID} --regid={BUILD_ID} --clear-groups "
        f"env -i {assigns} bash -c {shlex.quote(cmd)}"
    )


FORBIDDEN_ENV = frozenset({"GCONV_PATH", "LOCPATH", "NLSPATH", "HOSTALIASES", "BASH_ENV", "ENV"})
SCRATCH_DIRS = ("/tmp", "/var/tmp", "/dev/shm")  # noqa: S108
REPORT_CAP = 1 << 20  # bytes the verifier will read from a file the test user could write


class Tampered(Exception):
    """The build or test environment contains something that can redirect code loading: result 0.0."""


BUILD_ROOT = Path("/app/build")


def forbidden_env(env: dict[str, str] | None, build: Path = BUILD_ROOT) -> list[str]:
    """Names in `env` that change what the loader, libc or shells load (LD_*, GCONV_PATH, BASH_ENV, ...).
    The one exception: meson sets LD_LIBRARY_PATH to the build directory for every test of a project with a
    shared library; that is fine if each entry is a real path inside `build` (root-owned and read-only by
    then), and the library audit resolves with that very value."""
    bad = []
    for key, value in (env or {}).items():
        if key == "LD_LIBRARY_PATH":
            entries = value.split(":")
            if all(e and Path(e).resolve().is_relative_to(build.resolve()) for e in entries):
                continue
        elif not (key.startswith("LD_") or key in FORBIDDEN_ENV):
            continue
        bad.append(key)
    return sorted(bad)


def wipe_scratch() -> None:
    """Empty /tmp, /var/tmp and /dev/shm (mode 1777, root-owned): nothing an earlier build step or test left
    there reaches a later test. RuntimeError if that fails."""
    for d in SCRATCH_DIRS:
        for cmd in (
            ["find", d, "-mindepth", "1", "-delete"],
            ["chown", "root:root", d],
            ["chmod", "1777", d],
        ):
            if subprocess.run(cmd, capture_output=True, check=False).returncode != 0:
                raise RuntimeError(f"cannot clean {d}")


def read_capped(path: Path, cap: int = REPORT_CAP) -> str | None:
    """Text of a regular file the test user could write, or None if it is missing, not a regular file (a
    symlink, a FIFO), or larger than `cap` bytes."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
            return None
        return handle.read(cap + 1).decode(errors="replace")


def tester_command(argv: list[str], extra_env: dict[str, str] | None = None) -> list[str]:
    """`argv` as the unprivileged test user: no new privileges, no capabilities, a cleared environment, a
    private D-Bus session bus, and /home/fwtest (fresh, its own) as the working directory. An argument
    vector all the way: nothing from the build is ever parsed by a shell."""
    if bad := forbidden_env(extra_env):
        raise Tampered(f"test environment sets {bad}")
    env = {"PATH": BUILD_PATH, "HOME": f"/home/{TEST_USER}", "LC_ALL": "C.UTF-8"}
    env.update({k: v for k, v in (extra_env or {}).items() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)})
    script = 'cd "$1" && shift && DBUS_SYSTEM_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS exec "$@"'
    return [
        "setpriv", "--no-new-privs", "--bounding-set=-all", "--inh-caps=-all",
        f"--reuid={TEST_ID}", f"--regid={TEST_ID}", "--clear-groups",
        "env", "-i", *(f"{k}={v}" for k, v in env.items()),
        "dbus-run-session", "--", "sh", "-c", script, "sh", f"/home/{TEST_USER}", *argv,
    ]  # fmt: skip


def run_tester(
    argv: list[str], extra_env: dict[str, str] | None = None, timeout: int = 300
) -> tuple[int, str]:
    """Run one test executable as the test user, as a child of the verifier, and return (exit status, tail of
    its output). The verdict is the status the verifier itself reads from its own child, and the output goes
    to an anonymous file the verifier opened: nothing the test, a library in it or a daemon it leaves
    behind can write is read as a result. Everything left running is killed afterwards (RuntimeError if
    that fails; Tampered if the environment sets a loader variable). 124 means the time limit was exceeded."""
    if bad := forbidden_env(extra_env):
        raise Tampered(f"test environment sets {bad}")
    home = f"/home/{TEST_USER}"
    wipe_scratch()
    for cmd in (
        ["rm", "-rf", home],
        ["mkdir", "-m", "700", home],
        ["chown", f"{TEST_ID}:{TEST_ID}", home],
    ):
        if subprocess.run(cmd, capture_output=True, check=False).returncode != 0:
            raise RuntimeError(f"cannot prepare {home}")
    with tempfile.TemporaryFile() as out:
        try:
            status = subprocess.run(
                tester_command(argv, extra_env),
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                timeout=timeout, check=False, start_new_session=True,
            ).returncode  # fmt: skip
        except subprocess.TimeoutExpired:
            status = 124
        except OSError:
            status = 127
        kill_after_step()
        out.seek(0, os.SEEK_END)
        out.seek(max(0, out.tell() - 2000))
        tail = out.read().decode(errors="replace")
    return status, tail


def run_meson_test(entry: dict[str, object], budget: float) -> tuple[bool, str]:
    """Run one test of `meson introspect --tests` as the test user (meson itself does not run it, so no
    meson log is ever read) and say whether it passed, with a reason or the tail of its output. `budget` is
    the time left for the whole test phase. Only the exit-code and gtest protocols are understood."""
    cmd = entry.get("cmd")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) for c in cmd):
        return False, "no command"
    if entry.get("protocol", "exitcode") not in ("exitcode", "gtest"):
        return False, f"unsupported test protocol {entry.get('protocol')!r}"
    raw_env = entry.get("env")
    env = {k: v for k, v in raw_env.items() if isinstance(v, str)} if isinstance(raw_env, dict) else {}
    timeout = entry.get("timeout")
    limit = min(timeout if isinstance(timeout, int) and timeout > 0 else 30, 600, int(budget))
    if limit <= 0:
        return False, "no time left for the test phase"
    status, tail = run_tester(cmd, env, limit)
    passed = status != 0 and status != 124 if entry.get("should_fail") else status == 0
    return passed, f"exit {status}: {tail[-600:]}"


def apply_patch(app: Path, patch: bytes) -> tuple[bool, str]:
    """Apply a unified diff (the bytes read from /tests, on stdin) to the files under `app`. The agent owns
    /app/.git/config, .git/info/attributes and .gitattributes, and `git apply` run in /app would obey them: a
    `filter.x.clean` command runs as root while the preimage is read. So git runs against an empty bare
    repository of its own (a fresh GIT_DIR, no global or system config, no attributes file, no template, no
    hooks), where nothing from /app configures it, and every process is killed afterwards.
    Returns (applied, error); RuntimeError if the sandbox cannot be set up or cleaned."""
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/nonexistent",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",
    }
    with tempfile.TemporaryDirectory(prefix="fw-git-") as empty:
        init = subprocess.run(
            ["git", "init", "-q", "--bare", "--template=", empty], env=env, capture_output=True, check=False
        )
        if init.returncode != 0:
            raise RuntimeError(f"cannot create the empty repository: {init.stderr[-200:]!r}")
        cmd = ["git", "--git-dir", empty, *GIT_FLAGS, "apply", "-"]
        try:
            done = subprocess.run(
                cmd, input=patch, cwd=app, env=env, capture_output=True, timeout=120, check=False
            )
            ok, err = done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
        except subprocess.TimeoutExpired:
            ok, err = False, "git apply timed out"
        kill_after_step()
    return ok, err


def _strict_member(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """Only plain files and directories with relative names without `..`: no link of any kind."""
    if (
        not (member.isreg() or member.isdir())
        or member.name.startswith("/")
        or ".." in Path(member.name).parts
    ):
        raise tarfile.TarError(f"refused tar member {member.name!r}")
    return tarfile.data_filter(member, dest)


def restore_tree(
    app: Path, regexes: list[str], tar_bytes: bytes, skip_top: tuple[str, ...] = (".git", "build")
) -> list[str]:
    """Replace every file under `app` that matches `regexes` by its pristine copy in the tarball. Returns the
    problems (empty: done). A symlink is refused, never followed: any symlink whose path matches a pattern
    and any symlink (file or directory) that is, or lies above, a path of the tarball, since extraction would
    write through it and leave the restored path pointing somewhere the agent controls."""
    rx = [re.compile(p) for p in regexes]
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as pristine:
        members = pristine.getmembers()
        tops = {
            "/".join(Path(m.name).parts[:i]) for m in members for i in range(1, len(Path(m.name).parts) + 1)
        }
        problems: list[str] = []
        doomed: list[Path] = []
        for root, dirs, files in os.walk(app):
            dirs[:] = [d for d in dirs if not (Path(root) == app and d in skip_top)]
            for name in [*dirs, *files]:
                path = Path(root) / name
                rel = path.relative_to(app).as_posix()
                if path.is_symlink():
                    if rel in tops or any(r.search(rel) or r.search(rel + "/") for r in rx):
                        problems.append(f"symlink {rel}")
                elif name in files and any(r.search(rel) for r in rx):
                    doomed.append(path)
        for m in members:  # a link above a tarball path that the walk did not reach
            parts = Path(m.name).parts
            for i in range(1, len(parts)):
                link = f"symlink {'/'.join(parts[:i])}"
                if (app / Path(*parts[:i])).is_symlink() and link not in problems:
                    problems.append(link)
        if problems:
            return problems[:20]
        for path in doomed:
            path.unlink()
        try:
            pristine.extractall(app, filter=_strict_member)  # noqa: S202
        except (tarfile.TarError, OSError) as exc:
            return [str(exc)]
    return []


def reset_git_config(app: Path) -> bool:
    """Build scripts run git in the tree (version strings), and the agent's git config can name programs
    git starts (core.fsmonitor, filters, hooks): only a minimal config stays. False if .git is not a plain
    directory; a tree without one is fine."""
    git_dir = app / ".git"
    if not os.path.lexists(git_dir):
        return True
    if git_dir.is_symlink() or not git_dir.is_dir():
        return False
    for name in ("config", "config.worktree", "hooks", "info", "commondir", "worktrees", "modules"):
        path = git_dir / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    (git_dir / "config").write_text("[core]\n\trepositoryformatversion = 0\n\tbare = false\n")
    return True


def prepare_sandbox(
    app: Path, run: Callable[[list[str], int], subprocess.CompletedProcess[str]]
) -> list[str]:
    """As root, before any build step: everything under /app, /tests and /logs/verifier is root-owned and not
    writable by others (ACLs stripped); the only path the build user can write is a fresh `build/`.
    Every command is an argument vector, never a shell string. Returns the commands that failed."""
    if not reset_git_config(app):
        return ["/app/.git is not a plain directory"]
    home = f"/home/{BUILD_USER}"
    build = str(app / "build")
    owner = f"{BUILD_ID}:{BUILD_ID}"
    steps = [
        ["chown", "-R", "root:root", str(app), "/tests", "/logs/verifier"],
        ["chmod", "-R", "u=rwX,go=rX", str(app), "/tests", "/logs/verifier"],
        ["find", "/tmp", "/var/tmp", "/dev/shm", "-mindepth", "1", "-delete"],  # noqa: S108
        ["rm", "-rf", home],
        ["mkdir", "-m", "700", home],
        ["chown", owner, home],
        ["rm", "-rf", build],
        ["mkdir", build],
        ["chown", owner, build],
    ]
    failed = [" ".join(c) for c in steps if run(c, 600).returncode != 0]
    run(["setfacl", "-R", "-b", str(app), "/tests", "/logs/verifier"], 600)  # acl may not be installed
    return failed
