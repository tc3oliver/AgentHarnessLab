"""Shared helpers of the host-built verifiers (coreboot, EDK II, U-Boot, Zephyr) to rebuild the test
objects and the final test executable after the build step, from the plan the build itself printed, with
plain toolchain argument vectors only (no make, cmake, ninja, shell or repository script) run as the build
user.

The command checks are those of `meson_audit` (`tool_argv`, and `flag_problems` once the helper has it). The
extra checks here keep a plan edited by a build step from adding a wrapper, plugin, spec file, response file
or a header search path outside the tree and the system."""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import shutil
import stat
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import meson_audit

EXTRA_TOOLS = ("objcopy",)
SAFE_PATH = re.compile(r"^[\w./+-]+$")
SAFE_ROOTS = ("/app/", "/usr/", "/opt/cmocka/", "/lib/")
# Flags that take their value as the next token: the value is a plain path (below), a name or a macro.
PATH_FLAGS = ("-o", "-MF", "-MT", "-MQ", "-T", "-L", "-I", "-isystem", "-iquote", "-idirafter", "-include")
BAD_MACRO = re.compile(r"^(?:main|assert|static_assert|__FILE__|__LINE__|NDEBUG)(?![\w])")
PLAIN_FLAG = re.compile(
    r"^(?:-c|-E|-S|-w|-pipe|-pthread|-pedantic|-static|-shared|-pie|-no-pie|-rdynamic|-nostdinc|-nostdlib"
    r"|-nodefaultlibs|-nostartfiles|--coverage|-undef|-MD|-MMD|-MP|-ansi|-trigraphs|-fno-\w[\w-]*|-fPIC|-fPIE|-fpic|-fpie"
    r"|-O[0-3sgz]?|-g[\w-]*|-std=[\w+:.]+|-m[\w=.,+-]+|-W(?![alp],)[\w+=.-]+"
    r"|-f[\w-]+(?:=[\w,./:+-]*)?|-f(?:file|macro|debug)-prefix-map=[\w./+-]+=[\w./+-]*|--param=[\w-]+=\d+|-Wp,-M?MD,[\w./+-]+|-l[\w+.-]+|-print-\w+)$"
)
# Even among those: loading code, another linker or tool, a wrapper, a start script, a sysroot.
BAD_WORDS = re.compile(
    r"plugin|use-ld|linker|wrap|dynamic-linker|specs|sysroot|rpath|preload|audit|--defsym|--version-script"
    r"|--script|-Wl,-?-?(?:R|dynamic-list|retain-symbols|just-symbols|auxiliary|filter)\b|^-fuse|^-B"
    r"|^-Xlinker|^-Xassembler|^-Xpreprocessor"
)
SAFE_WL_PLAIN = re.compile(
    r"^-Wl,(?:-rpath[,=]/opt/cmocka/src|-T,tests/[\w./+-]+\.ld|--(?:enable-new-dtags|disable-new-dtags|as-needed|no-as-needed|no-undefined|start-group|end-group|fatal-warnings|gc-sections"
    r"|no-gc-sections|whole-archive|no-whole-archive|sort-common(?:=\w+)?|sort-section=\w+|build-id(?:=\w+)?"
    r"|unresolved-symbols=ignore-all|allow-multiple-definition|print-memory-usage|warn-common|no-warn-rwx-segments)"
    r"|-[Ou]|-O\d|-z,[\w-]+|-u,\w+|-Map=[\w./+-]+|-Bstatic|-Bdynamic|-Bsymbolic)$"
)


WL_PAIRS = {
    "-Wl,-T": re.compile(r"^[\w./+-]+\.lds$"),
    "-Wl,-Map": re.compile(r"^[\w./+-]+\.map$"),
    "-Wl,-z": re.compile(r"^(?:noexecstack|norelro|relro|now|execstack|text|notext)$"),
}


def path_ok(value: str, cwd: str = "/app") -> bool:
    """A plain path: below the tree, the system or the root-built cmocka, or relative and not above its
    base."""
    if not SAFE_PATH.match(value):
        return False
    if value.startswith("/"):
        return value.startswith(SAFE_ROOTS)
    return os.path.normpath(os.path.join(cwd, value)).startswith("/app/")  # noqa: PTH118


def flag_problems(argv: list[str], allow: tuple[str, ...] = (), cwd: str = "/app") -> list[str]:
    """What an argument vector may not contain: an ALLOW-list, token by token. Anything not named here is a
    problem. Allowed: plain compile and link flags (`PLAIN_FLAG`, none of the words in `BAD_WORDS`), `-Wl,`
    options
    of `SAFE_WL_PLAIN`, `-D`/`-U`-free macro definitions that do not redefine `main` or `assert`, value flags
    (`PATH_FLAGS`) whose value is a plain path, and input files that are plain paths. Refused: -Xlinker,
    -Wa/-Wp, -B, -specs, -wrapper, -fplugin, -fuse-ld, -x, -U, @file, --sysroot, -include of a path
    outside the tree, `-Wl,--wrap`, `-Wl,-T`, `--dynamic-linker`, -rpath. `allow` names exact tokens the
    stack's own Makefile puts on every line (nothing else is exempted)."""
    problems: list[str] = []
    toks = [t for t in argv[1:] if t not in allow]
    i = 0
    while i < len(toks):
        tok = toks[i]
        i += 1
        flag = next(
            (f for f in PATH_FLAGS if tok == f or (tok.startswith(f) and f in ("-I", "-L", "-T", "-o"))), None
        )
        if flag is not None:
            value = toks[i] if tok == flag and i < len(toks) else tok[len(flag) :]
            if tok == flag:
                i += 1
            if not path_ok(value, cwd):
                problems.append(f"{flag} value outside the tree and the system: {value!r}")
        elif tok == "-D" or tok.startswith("-D"):
            value = toks[i] if tok == "-D" and i < len(toks) else tok[2:]
            if tok == "-D":
                i += 1
            if (
                BAD_MACRO.match(value)
                or meson_audit.BAD_DEFINE.match(f"-D{value}")
                or any(c in value for c in "`$;|&<>\n")
            ):
                problems.append(f"forbidden macro definition -D{value}")
        elif tok in ("-f", "-F"):  # nasm: the object format and the debug format
            if i >= len(toks) or not re.fullmatch(r"[\w.]+", toks[i]):
                problems.append(f"forbidden value of {tok}")
            i += 1
        elif tok in WL_PAIRS:  # `-Wl,-T -Wl,file`: the option and its value as two arguments
            value = toks[i] if i < len(toks) else ""
            i += 1
            name = value[4:] if value.startswith("-Wl,") else value
            fine = WL_PAIRS[tok].match(name) and (tok == "-Wl,-z" or path_ok(name, cwd))
            if not fine:
                problems.append(f"forbidden value of {tok}: {value}")
        elif tok == "-z":
            if i >= len(toks) or not WL_PAIRS["-Wl,-z"].match(toks[i]):
                problems.append("forbidden value of -z")
            i += 1
        elif tok.startswith("-Wl,--start-group,"):  # a comma-joined archive list
            parts = tok.split(",")[2:]
            if parts and parts[-1] == "--end-group":
                parts = parts[:-1]
            if not parts or not all(p.endswith((".lib", ".a", ".o")) and path_ok(p, cwd) for p in parts):
                problems.append(f"forbidden archive list {tok[:80]}")
        elif tok.startswith("-Wl,"):
            if not SAFE_WL_PLAIN.match(tok):
                problems.append(f"forbidden linker option {tok}")
        elif tok.startswith("-"):
            if tok in ("-fuse-linker-plugin", "-fno-use-linker-plugin"):
                continue
            if not PLAIN_FLAG.match(tok) or BAD_WORDS.search(tok):
                problems.append(f"forbidden flag {tok}")
        elif not path_ok(tok, cwd):
            problems.append(f"input outside the tree and the system: {tok!r}")
    return problems


def checked_argv(tokens: list[str] | str, allow: tuple[str, ...] = (), cwd: str = "/app") -> list[str] | None:
    """The command as an argument vector if it is a plain compiler, linker, archiver or objcopy call with
    allowed flags, else None."""
    line = tokens if isinstance(tokens, str) else shlex.join(tokens)
    argv = meson_audit.tool_argv(line)
    if argv is None:
        try:
            parts = shlex.split(line)
        except ValueError:
            return None
        tool = shutil.which(parts[0]) if parts else None
        if not tool or Path(tool).name not in EXTRA_TOOLS or not tool.startswith(meson_audit.TOOL_DIRS):
            return None
        if any(meson_audit.SHELL_CHARS.search(t) for t in parts):
            return None
        argv = [tool, *parts[1:]]
    if problems := flag_problems(argv, allow, cwd):
        print(f"refused {argv[0]}: {problems[:8]}", file=sys.stderr)  # for the verifier log
        return None
    return argv


def render(argv: list[str]) -> str:
    """The argument vector as one shell word list; a trailing `>`, FILE pair is a redirect (the preprocessor
    steps of an assembler source write their result to stdout)."""
    if len(argv) > 2 and argv[-2] == ">":
        return f"{shlex.join(argv[:-2])} > {shlex.quote(argv[-1])}"
    return shlex.join(argv)


def run_argvs(
    run_user: Callable[[str, int], Any],
    groups: list[list[list[str]]],
    jobs: int = 8,
    timeout: int = 3000,
    env: str = "",
    cwd: str = "/app",
) -> str | None:
    """Run each group (a list of argument vectors, one after the other) as the build user, `jobs` groups at
    a time, in one build step (`run_user` ends it with the kill loop). None if every command passed, else the
    tail of the error output."""
    if not groups:
        return None
    plan = Path(tempfile.mkdtemp(prefix="fw-plan-", dir="/opt"))  # root-owned, read by the build user
    for i, group in enumerate(groups):  # one file per group: an expanded line can exceed the limit of xargs
        (plan / f"{i}.sh").write_text(" && ".join(render(a) for a in group) + "\n")
        (plan / f"{i}.sh").chmod(0o644)
    plan.chmod(0o755)
    cmd = f"cd {cwd} && {env}seq 0 {len(groups) - 1} | xargs -P {jobs} -I{{}} sh {plan}/{{}}.sh"
    done = run_user(cmd, timeout)
    shutil.rmtree(plan, ignore_errors=True)
    return None if done.returncode == 0 else (done.stdout + done.stderr)[-800:]


# Root steps whose paths come from the build user (a make log, a JSON file, a plan) go through these. Each
# walks the path one component at a time from "/" with O_NOFOLLOW, so a symlink the build user planted on it
# is refused, never followed. The build user's processes are killed before a root step, so nothing races.
class UnsafePath(Exception):
    """A path that escapes its root, or has a symlink on it."""


def _parts(root: Path | str, path: Path | str) -> tuple[list[str], list[str]]:
    base = os.path.normpath(str(root))
    full = os.path.normpath(f"{base}/{path}" if not str(path).startswith("/") else str(path))
    if full != base and not full.startswith(base.rstrip("/") + "/"):
        raise UnsafePath(f"{path} is outside {root}")
    return [p for p in base.split("/") if p], [p for p in full[len(base) :].split("/") if p]


def _open_dir(root: Path | str, path: Path | str, make: int | None = None) -> tuple[int, str]:
    """An fd for the parent directory of `path` below `root`, and the last name. With `make` (a uid) missing
    directories are created and handed to that uid (and its group)."""
    base, rest = _parts(root, path)
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for i, part in enumerate(base + rest[:-1]):
            try:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                if make is None or i < len(base):
                    raise
                os.mkdir(part, 0o755, dir_fd=fd)
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.fchown(nxt, make, make)
            except OSError as exc:
                raise UnsafePath(f"{path}: {part} is a link or not a directory ({exc.strerror})") from exc
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd, rest[-1] if rest else ""


def build_uid() -> int:
    import protected  # the verifier loaded it by path

    return int(protected.BUILD_ID)


def write_file(root: Path | str, path: Path | str, data: str, owner: int | None = None) -> None:
    """Write `data` to root/path, replacing a regular file, refusing any symlink on the way."""
    fd, name = _open_dir(root, path)
    try:
        if not name:
            raise UnsafePath(f"{path} names the root")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=fd)
        out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=fd)
        with os.fdopen(out, "w") as handle:
            handle.write(data)
            if owner is not None:
                os.fchown(handle.fileno(), owner, owner)
    finally:
        os.close(fd)


def read_file(root: Path | str, path: Path | str, limit: int = 1 << 20) -> str:
    """The text of a regular file at root/path, refusing any symlink on the way."""
    fd, name = _open_dir(root, path)
    try:
        out = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(out, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise UnsafePath(f"{path} is not a regular file")
            return handle.read(limit).decode(errors="replace")
    except OSError as exc:
        raise UnsafePath(f"{path}: {exc.strerror}") from exc
    finally:
        os.close(fd)


def unlink_file(root: Path | str, path: Path | str) -> None:
    """Remove root/path if it exists (a symlink at the end is removed itself, never followed)."""
    try:
        fd, name = _open_dir(root, path)
    except FileNotFoundError:
        return
    try:
        if name:
            os.unlink(name, dir_fd=fd)
    except FileNotFoundError:
        pass
    finally:
        os.close(fd)


def make_dirs(root: Path | str, path: Path | str, owner: int) -> None:
    """`mkdir -p` root/path with every directory made handed to `owner`, refusing any symlink on the way."""
    fd, _ = _open_dir(root, Path(path) / "x", make=owner)  # the parents of a dummy leaf: the whole path
    os.close(fd)


def tree_links(root: Path | str) -> list[str]:
    """Everything under `root` that a root-run chown or write must not meet: symlinks, hard-linked files,
    and anything that is not a plain file or directory. Nothing is followed."""
    if Path(root).is_symlink():
        return [str(root)]
    found: list[str] = []
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            full = f"{dirpath}/{name}"
            mode = os.lstat(full)
            plain = stat.S_ISDIR(mode.st_mode) or (stat.S_ISREG(mode.st_mode) and mode.st_nlink == 1)
            if not plain:
                found.append(full)
    return found


def chown_tree(root: Path | str, owner: int) -> list[str]:
    """Hand everything below `root` to `owner` without following a link. Returns the links found (nothing is
    changed then); [] on success."""
    if bad := tree_links(root):
        return bad
    os.lchown(root, owner, owner)
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            os.lchown(f"{dirpath}/{name}", owner, owner)
    return []


MAX_REPORT = 8_000_000


def run_capture(
    argv: list[str], timeout: int, cwd: str = "/app", extra_env: dict[str, str] | None = None
) -> tuple[int, Path]:
    """Run a test executable as the test user (`protected.run_tester`: a child of the verifier, everything
    left running killed afterwards). Its working directory is `cwd`. A directory only the test user can
    write (`{out}` in an argument or an environment value stands for it) takes its stdout as `stdout` and
    any report it writes. The directory is read by the verifier (`slurp`) only after the kill, so nothing a
    daemon of the test does can reach the verdict. Returns (exit status, the directory); the caller removes
    it with `drop`."""
    import protected  # the verifier loaded it by path

    out = Path(tempfile.mkdtemp(prefix="fw-out-", dir="/opt"))
    out.chmod(0o700)
    shutil.chown(out, protected.TEST_ID, protected.TEST_ID)
    script = 'cd "$1" && out="$2" && shift 2 && exec "$@" > "$out/stdout" 2>&1'
    status, _ = protected.run_tester(
        ["sh", "-c", script, "sh", cwd, str(out), *(a.replace("{out}", str(out)) for a in argv)],
        {k: v.replace("{out}", str(out)) for k, v in (extra_env or {}).items()},
        timeout,
    )
    return status, out


def slurp(out: Path, name: str) -> str:
    """A regular file of the capture directory (`protected.read_capped`: no symlink, size cap); empty if it
    is missing or refused."""
    import protected

    return protected.read_capped(out / name) or ""


def drop(out: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)


def _strict(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """Plain files, directories and symbolic links that stay inside the tree (`data_filter`), relative names
    without `..`; no hard link, device or other special file."""
    parts = Path(member.name).parts
    if (
        not (member.isreg() or member.isdir() or member.issym())
        or member.name.startswith("/")
        or ".." in parts
        or member.islnk()
    ):
        raise tarfile.TarError(f"refused tar member {member.name!r}")
    return tarfile.data_filter(member, dest)


def restore(app: Path, regexes: list[str], tar_bytes: bytes, skip_top: tuple[str, ...] = ()) -> list[str]:
    """Replace every file matching `regexes` below `app` by its pristine copy in `tarball`. Returns the
    problems (empty: done). A symlink anywhere on the way is refused, never followed: any symlink whose path
    matches a pattern and is not the very link the tarball holds, and any symlink that lies above a path of
    the tarball, since extraction would write through it. The tarball holds no hard links."""
    rx = [re.compile(p) for p in regexes]
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as pristine:
        members = pristine.getmembers()
        pristine_links = {m.name: m.linkname for m in members if m.issym()}
        above = {"/".join(Path(m.name).parts[:i]) for m in members for i in range(1, len(Path(m.name).parts))}
        problems: list[str] = []
        doomed: list[Path] = []
        for root, dirs, files in os.walk(app):
            dirs[:] = [d for d in dirs if not (Path(root) == app and (d == ".git" or d in skip_top))]
            for name in [*dirs, *files]:
                path = Path(root) / name
                rel = path.relative_to(app).as_posix()
                if name == ".git" and any(r.search(rel) or r.search(rel + "/") for r in rx):
                    problems.append(f"nested .git {rel}")  # a repository inside a restored tree
                elif path.is_symlink():
                    matches = any(r.search(rel) or r.search(rel + "/") for r in rx)
                    if rel in above or (matches and pristine_links.get(rel) != str(path.readlink())):
                        problems.append(f"symlink {rel}")
                    elif matches:
                        doomed.append(path)  # the pristine link: put back by the extraction below
                elif name in files and any(r.search(rel) for r in rx):
                    doomed.append(path)
        # a symlink above a tarball path that the walk did not reach (a link to a directory)
        for path in sorted(above):
            if (app / path).is_symlink() and f"symlink {path}" not in problems:
                problems.append(f"symlink {path}")
        if problems:
            return problems[:20]
        for path in doomed:
            path.unlink()
        try:
            pristine.extractall(app, filter=_strict)  # noqa: S202
        except (tarfile.TarError, OSError) as exc:
            return [str(exc)]
    return []


def clean_ignored(app: Path, run: Callable[[list[str], int], Any], scratch: Path = Path("/opt")) -> bool:
    """Drop the ignored files (in-tree build output) of the agent's tree, as `git clean -fdXq`, reading
    anything of the agent's repository configuration: git runs against a fresh git directory that holds only
    the index and a trusted config, with no global or system config, so `core.worktree`, `core.fsmonitor`,
    filters or hooks the agent set in /app/.git/config are not seen. True if it worked."""
    git_dir = Path(tempfile.mkdtemp(prefix="fw-git-", dir=scratch))
    try:
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
        (git_dir / "config").write_text("[core]\n\trepositoryformatversion = 0\n")
        for sub in ("objects", "refs"):
            (git_dir / sub).mkdir()
        index = app / ".git" / "index"
        if index.is_file() and not index.is_symlink():
            shutil.copyfile(index, git_dir / "index")
        env = ["env", "-i", "PATH=/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null"]
        cmd = [*env, "git", f"--git-dir={git_dir}", f"--work-tree={app}", "clean", "-fdXq"]
        return bool(run(cmd, 300).returncode == 0)
    finally:
        shutil.rmtree(git_dir, ignore_errors=True)
