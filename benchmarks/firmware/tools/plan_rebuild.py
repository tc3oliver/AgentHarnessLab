"""Shared helpers of the host-built verifiers (coreboot, EDK II, U-Boot, Zephyr) to rebuild the test
objects and the final test executable after the build step, from the plan the build itself printed, with
plain toolchain argument vectors only (no make, cmake, ninja, shell or repository script) run as the build
user.

The command checks are those of `meson_audit` (`tool_argv`, and `flag_problems` once the helper has it). The
extra checks here keep a plan edited by a build step from adding a wrapper, plugin, spec file, response file
or a header search path outside the tree and the system."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import meson_audit

BAD_FLAG_PREFIXES = (
    "-B",
    "-wrapper",
    "-specs",
    "-fplugin",
    "-x",
    "--sysroot",
    "-iprefix",
    "-imacros",
    "-U",
    "@",
)
EXTRA_TOOLS = ("objcopy",)


def _search_path(argv: list[str], i: int) -> str | None:
    """The directory an include flag at argv[i] names, or None if argv[i] is not an include flag."""
    tok = argv[i]
    for flag in ("-isystem", "-iquote", "-idirafter", "-I"):
        if tok == flag:
            return argv[i + 1] if i + 1 < len(argv) else ""
        if tok.startswith(flag):
            return tok[len(flag) :]
    return None


def flag_problems(argv: list[str], allow: tuple[str, ...] = ()) -> list[str]:
    """Forbidden flags of one command (the helper's allow-list if it has one, else a deny list). `allow` names
    exact tokens the stack's own Makefile puts on every line (nothing else is exempted)."""
    argv = [t for t in argv if t not in allow]
    shared = getattr(meson_audit, "flag_problems", None)
    if callable(shared):
        return list(shared(argv))
    problems = []
    for i, tok in enumerate(argv[1:], 1):
        if tok.startswith(BAD_FLAG_PREFIXES):
            problems.append(f"forbidden flag {tok}")
        path = _search_path(argv, i)
        if path and path.startswith("/") and not path.startswith(("/app/", "/usr/", "/opt/cmocka")):
            problems.append(f"search path outside the tree and the system: {path}")
    return problems


def checked_argv(tokens: list[str] | str, allow: tuple[str, ...] = ()) -> list[str] | None:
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
    return None if flag_problems(argv, allow) else argv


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
    script = "\n".join(" && ".join(render(a) for a in g) for g in groups) + "\n"
    plan = Path(tempfile.mkstemp(prefix="fw-plan-", dir="/opt")[1])  # root-owned, read by the build user
    plan.write_text(script)
    plan.chmod(0o644)
    cmd = f"cd {cwd} && {env}xargs -d '\\n' -P {jobs} -I{{}} sh -c '{{}}' < {plan}"
    done = run_user(cmd, timeout)
    plan.unlink(missing_ok=True)
    return None if done.returncode == 0 else (done.stdout + done.stderr)[-800:]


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
    shutil.chown(out, protected.TEST_USER, protected.TEST_USER)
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


def restore(app: Path, regexes: list[str], tarball: str, skip_top: tuple[str, ...] = ()) -> list[str]:
    """Replace every file matching `regexes` below `app` by its pristine copy in `tarball`. Returns the
    problems (empty: done). A symlink anywhere on the way is refused, never followed: any symlink whose path
    matches a pattern and is not the very link the tarball holds, and any symlink that lies above a path of
    the tarball, since extraction would write through it. The tarball holds no hard links."""
    rx = [re.compile(p) for p in regexes]
    with tarfile.open(tarball) as pristine:
        members = pristine.getmembers()
        pristine_links = {m.name: m.linkname for m in members if m.issym()}
        above = {"/".join(Path(m.name).parts[:i]) for m in members for i in range(1, len(Path(m.name).parts))}
        problems: list[str] = []
        doomed: list[Path] = []
        for root, dirs, files in os.walk(app):
            dirs[:] = [d for d in dirs if d != ".git" and not (Path(root) == app and d in skip_top)]
            for name in [*dirs, *files]:
                path = Path(root) / name
                rel = path.relative_to(app).as_posix()
                if path.is_symlink():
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
