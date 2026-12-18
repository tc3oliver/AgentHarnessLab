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

Residual risk: the agent is root in the same container. It could build a new root commit that reproduces
every pinned blob and also holds its own extra protected file, and point BASE_REF_FILE at it (a commit that
misses a pinned blob is refused), or
replace tools the verifier runs. That is a deliberate attack on the grader and is left to the
trajectory audit.
"""

from __future__ import annotations

import hashlib
import os
import re
import signal
import stat
import subprocess
from pathlib import Path

BASE_REF_FILE = "/opt/fw-base-ref"
FINALIZE = "RUN git -C /app rev-parse HEAD > " + BASE_REF_FILE
MESON_PATTERNS = [
    r"(^|/)meson\.build$",
    r"(^|/)meson\.options$",
    r"(^|/)meson_options\.txt$",
    r"(^|/)subprojects/",
    r"\.wrap$",
    r"(^|/)(native|cross)[^/]*\.(ini|txt)$",
    r"(^|/)Makefile[^/]*$",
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
]
SYMLINK_MODE = "120000"


def gold_files(gold_patch: str) -> list[str]:
    """Every file name a unified diff touches (both sides of a rename)."""
    names: set[str] = set()
    for m in re.finditer(r"^diff --git a/(.+?) b/(.+)$", gold_patch, re.M):
        names.update(m.groups())
    return sorted(names)


def _git(git_dir: Path, *args: str) -> bytes:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/nonexistent",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_DIR": str(git_dir),
        "GIT_NO_REPLACE_OBJECTS": "1",
    }
    proc = subprocess.run(["git", *GIT_FLAGS, *args], env=env, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {proc.stderr.decode(errors='replace')[:200]}")
    return proc.stdout


def ls_tree(git_dir: Path, ref: str) -> dict[str, list[str]]:
    """{path: [mode, blob_sha]} of every file in the commit's tree."""
    out = _git(git_dir, "ls-tree", "-r", "-z", "--full-tree", ref)
    files: dict[str, list[str]] = {}
    for rec in out.split(b"\0"):
        if rec:
            meta, _, path = rec.partition(b"\t")
            mode, _kind, sha = meta.decode().split()
            files[path.decode(errors="surrogateescape")] = [mode, sha]
    return files


def compute(patterns: list[str], gold_patch: str, upstream_files: dict[str, list[str]]) -> dict[str, object]:
    rx = [re.compile(p) for p in patterns]
    return {
        "patterns": patterns,
        "allowed": [f for f in gold_files(gold_patch) if any(r.search(f) for r in rx)],
        "files": {p: v for p, v in sorted(upstream_files.items()) if any(r.search(p) for r in rx)},
    }


def blob_sha(path: Path) -> str:
    """Git's blob id of the raw bytes (a symlink hashes its target text), no filters involved."""
    data = path.readlink().as_posix().encode() if path.is_symlink() else path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git object id)


def _mode(path: Path) -> str:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        return SYMLINK_MODE
    return "100755" if st.st_mode & 0o111 else "100644"


def _symlink_parent(app: Path, rel: str) -> bool:
    parts = Path(rel).parts[:-1]
    return any((app.joinpath(*parts[: i + 1])).is_symlink() for i in range(len(parts)))


def find_tampering(app: Path, base_ref: str, protected: dict, exempt: list[re.Pattern[str]]) -> list[str]:
    """Protected paths changed outside the allowed set; empty list if none. Fails closed on any git error."""
    rx = [re.compile(p) for p in protected["patterns"]]
    allowed = set(protected["allowed"])

    def guarded(rel: str) -> bool:
        return (
            any(r.search(rel) for r in rx) and rel not in allowed and not any(e.search(rel) for e in exempt)
        )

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

    bad: set[str] = set()
    seen: set[str] = set()
    for root, dirs, files in os.walk(app, followlinks=False):
        rel_root = Path(root).relative_to(app).as_posix()
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in SKIP_TOP]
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
            want = expected.get(rel)
            if want is None or [_mode(path), blob_sha(path)] != want:
                bad.add(rel)
    for rel in expected:
        if rel not in seen or _symlink_parent(app, rel):
            bad.add(rel)
    return sorted(bad)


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


def find_strays(proc_root: Path, keep: set[int]) -> list[int]:
    """Process ids under `proc_root` (/proc) that are not in `keep` and not kernel threads."""
    pids = []
    for entry in proc_root.iterdir():
        if entry.name.isdigit() and int(entry.name) not in keep:
            try:
                if (entry / "cmdline").read_bytes():  # kernel threads have an empty command line
                    pids.append(int(entry.name))
            except OSError:
                continue
    return sorted(pids)


def ancestors(proc_root: Path, pid: int) -> set[int]:
    chain = {pid}
    while pid > 1:
        try:
            line = next(
                ln
                for ln in (proc_root / str(pid) / "status").read_text().splitlines()
                if ln.startswith("PPid:")
            )
        except (OSError, StopIteration):
            break
        pid = int(line.split()[1])
        chain.add(pid)
    return chain


def kill_strays(proc_root: Path = Path("/proc")) -> list[int]:
    """Kill every process left in the container except the verifier, its ancestors and pid 1 (a background
    process of the agent could otherwise rewrite files or the reward while the verifier runs). Only runs
    inside a container, never on a host."""
    if not Path("/.dockerenv").exists() and not Path("/run/.containerenv").exists():
        return []
    keep = ancestors(proc_root, os.getpid()) | {1}
    killed = []
    for _ in range(3):  # a killed process can have started children
        victims = find_strays(proc_root, keep)
        if not victims:
            break
        for pid in victims:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                continue
    return killed
