"""Shared helpers of the host-built verifiers (coreboot, EDK II, U-Boot, Zephyr) to rebuild the test
objects and the final test executable after the build step, from the plan the build itself printed, with
plain toolchain argument vectors only (no make, cmake, ninja, shell or repository script) run as the build
user.

The command checks are those of `meson_audit` (`tool_argv`, and `flag_problems` once the helper has it). The
extra checks here keep a plan edited by a build step from adding a wrapper, plugin, spec file, response file
or a header search path outside the tree and the system."""

from __future__ import annotations

import shlex
import shutil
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
