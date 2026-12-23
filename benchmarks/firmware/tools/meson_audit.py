"""Checks the verifier runs on a built meson/gtest executable before it trusts the executable's result.

The agent owns the build files (the root meson.build is not restored), so it could build a stand-in that
prints the gtest pass line without running the hidden test, for example by overriding the `gtest` dependency
with a library that defines `main`. These checks look at what meson and ninja say about the target, not at
its output:

- exactly one target has the file name, and the path that is run is the introspected one;
- its sources are test files (or the target is defined in a test meson file);
- its link line uses only known flags, objects of its own target directory, build-dir libraries and
  libraries from the system directories; no build-dir library and no object compiled from a non-test source
  defines `main`;
- its test objects are compiled without `-include`/`-imacros` or macros that redefine gtest, and the gtest
  headers they include come from the system include directory.

Residual risk: a system library the agent rewrote under /usr; a flag this list does not know is refused.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

Run = Callable[[list[str], int], "subprocess.CompletedProcess[str]"]  # argv lists only: never a shell string

COMPILER = re.compile(r"^(?:/usr/bin/)?(?:g\+\+|c\+\+|gcc|cc|clang\+\+|clang)(?:-\d+)?$")
SAFE_FLAG = re.compile(
    r"^(?:-pthread|-pie|-fPIE|-fPIC|-m\d+|-g\d?|-O[0-3sg]?|-flto(?:=\w+)?|-fsanitize=[\w,]+|-std=[\w+]+"
    r"|-fdiagnostics-color=\w+|-fuse-ld=(?:bfd|gold|lld|mold)|-static-libstdc\+\+|-static-libgcc"
    r"|-fprofile-[\w-]+|--coverage|-l[\w+.-]+)$"
)
SAFE_WL = re.compile(
    r"^-Wl,(?:--as-needed|--no-as-needed|--no-undefined|--start-group|--end-group|--fatal-warnings"
    r"|-O\d|--sort-common|--gc-sections|--export-dynamic|--allow-shlib-undefined|--no-allow-shlib-undefined"
    r"|-z,[\w-]+|--build-id(?:=\w+)?|-rpath,[^,]+|-rpath-link,[^,]+|--enable-new-dtags|--disable-new-dtags"
    r"|--as-needed|-Bsymbolic)$"
)
SYSTEM_LIB_DIRS = ("/usr/lib/", "/lib/", "/usr/local/lib/", "/usr/lib64/", "/lib64/")
BAD_DEFINE = re.compile(
    r"^-D(?:main|TEST|TEST_F|TEST_P|TYPED_TEST|EXPECT_\w*|ASSERT_\w*|FAIL|SUCCEED"
    r"|RUN_ALL_TESTS|GTEST_(?!HAS_PTHREAD\b)\w*)(?!\w)"
)
SAFE_COMPILE_FLAG = re.compile(
    r"^(?:-pthread|-pipe|-MD|-w|-pedantic|-g\d?|-ggdb\d?|-O[0-3sgz]?|-std=[\w+:.]+|-m(?:64|32)|-m(?:arch|tune)=[\w-]+"
    r"|-W[a-zA-Z][\w+=-]*|-f(?:PIC|PIE|pic|pie|visibility=\w+|visibility-inlines-hidden|diagnostics-color=\w+"
    r"|no-strict-aliasing|stack-protector(?:-strong|-all)?|no-omit-frame-pointer|sanitize=[\w,]+|function-sections"
    r"|data-sections|coroutines|no-semantic-interposition|no-plt|exceptions|no-exceptions|rtti|no-rtti"
    r"|permissive|ext-numeric-literals))$"
)


def file_sha(path: str | Path) -> str:
    """sha256 of a file's bytes, to recheck an audited executable right before it is run."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relpath(path: str | Path, root: Path) -> str:
    p = Path(path)
    try:
        return (p if p.is_absolute() else root / p).resolve().relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def is_test_path(rel: str, test_re: list[re.Pattern[str]]) -> bool:
    return any(rx.search(rel) for rx in test_re)


def resolve_target(targets: list[dict[str, Any]], binary: str) -> tuple[dict[str, Any] | None, str]:
    """The one target whose output is named `binary`; a second target with that name (any type) refuses."""
    named = [t for t in targets if any(Path(f).name == binary for f in t.get("filename", []))]
    if len(named) != 1:
        return None, f"{len(named)} targets produce {binary}"
    if named[0].get("type") != "executable":
        return None, f"the target that produces {binary} is a {named[0].get('type')}, not an executable"
    outputs = [f for f in named[0]["filename"] if Path(f).name == binary]
    if len(outputs) != 1:
        return None, f"{len(outputs)} outputs named {binary}"
    return named[0], outputs[0]


def sources_ok(target: dict[str, Any], app: Path, test_re: list[re.Pattern[str]]) -> bool:
    """Sources are test files, or the target is defined in a meson file under the test paths."""
    sources = [Path(f) for g in target.get("target_sources", []) for f in g.get("sources", [])]
    rels = [relpath(f, app) for f in sources]
    if rels and all(is_test_path(r, test_re) for r in rels):
        return True
    defined_in = target.get("defined_in")
    return bool(rels) and bool(defined_in) and is_test_path(relpath(defined_in, app), test_re)


def defines_main(path: Path, run: Run | None = None) -> bool:
    """Whether the object or library defines `main`. Given `run` (the build-user runner), `nm` reads the
    untrusted file as the unprivileged build user, never as root."""
    cmd = ["nm", "-g", "--defined-only", *(["-D"] if ".so" in path.name else []), str(path)]
    if run is not None:
        proc = run(cmd, 120)
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return any(re.search(r"\sT\s+main$", ln) for ln in proc.stdout.splitlines())


Exempt = Sequence[Sequence[str]]


def exempted(tokens: list[str], i: int, extra: Exempt, used: list[tuple[str, ...]] | None) -> int:
    """How many tokens starting at `tokens[i]` a stack explicitly allows (0: none): an exact single token such
    as ("-U_FORTIFY_SOURCE",) or an exact pair such as ("-x", "assembler-with-cpp"). No patterns."""
    for item in extra:
        n = len(item)
        if tuple(tokens[i : i + n]) == tuple(item) and n in (1, 2):
            if used is not None and tuple(item) not in used:
                used.append(tuple(item))
            return n
    return 0


def check_link_line(
    line: str,
    build: Path,
    own_dir: str,
    nm_main: Callable[[Path], bool] = defines_main,
    extra_allowed: Exempt = (),
    used: list[tuple[str, ...]] | None = None,
) -> tuple[list[str], list[Path]]:
    """Return (problems, object files). `own_dir` is the target's `<name>.p` dir relative to the build dir.
    `extra_allowed`: exact tokens or token pairs a stack may add to the allow-list (recorded in `used`)."""
    problems: list[str] = []
    objects: list[Path] = []
    build_dirs: list[Path] = []
    names: list[str] = []
    tokens = shlex.split(line)
    if not tokens or not COMPILER.match(tokens[0]):
        return [f"link command does not start with a known compiler: {tokens[:1]}"], objects
    i = 1
    while i < len(tokens):
        if n := exempted(tokens, i, extra_allowed, used):
            i += n
            continue
        tok = tokens[i]
        i += 1
        if tok == "-o":
            i += 1
        elif tok.startswith("-L"):
            d = tok[2:]
            if not (d.startswith(SYSTEM_LIB_DIRS) or not Path(d).is_absolute()):
                problems.append(f"library directory outside the build and system dirs: {d}")
            elif not Path(d).is_absolute():
                build_dirs.append(build / d)
        elif SAFE_FLAG.match(tok) or SAFE_WL.match(tok):
            if tok.startswith("-l"):
                names.append(tok[2:])
        elif tok.startswith("-"):
            problems.append(f"unknown link flag {tok}")
        elif tok.endswith(".o"):
            if Path(tok).parent.as_posix() != own_dir:
                problems.append(f"object outside {own_dir}: {tok}")
            objects.append(build / tok)
        elif re.search(r"\.(?:a|so(?:\.[\d.]+)?)$", tok):
            p = Path(tok)
            if p.is_absolute():
                if not tok.startswith(SYSTEM_LIB_DIRS):
                    problems.append(f"library outside the system dirs: {tok}")
            else:
                full = (build / p).resolve()
                if not full.is_relative_to(build.resolve()):
                    problems.append(f"library outside the build dir: {tok}")
                elif nm_main(full):
                    problems.append(f"build library defines main: {tok}")
        else:
            problems.append(f"unknown link input {tok}")
    for name in names:  # -l<name> found in a build -L<dir> is a build library too
        for d in build_dirs:
            for cand in (d / f"lib{name}.a", *sorted(d.glob(f"lib{name}.so*"))):
                if cand.is_file() and nm_main(cand):
                    problems.append(f"build library defines main: {cand.name}")
    return problems, objects


def compile_map(lines: list[str]) -> dict[str, tuple[str, list[str]]]:
    """object path -> (source path, tokens) for each compile command (`-o X -c Y`)."""
    out: dict[str, tuple[str, list[str]]] = {}
    for ln in lines:
        toks = shlex.split(ln)
        if "-c" in toks and "-o" in toks:
            out[toks[toks.index("-o") + 1]] = (toks[toks.index("-c") + 1], toks)
    return out


def compile_problems(
    tokens: list[str],
    app: Path,
    test_re: list[re.Pattern[str]],
    extra_allowed: Exempt = (),
    used: list[tuple[str, ...]] | None = None,
) -> list[str]:
    """Allow-list for the compile command of a test object: a plain compiler, known warning/optimisation/
    language flags, `-D` macros that do not redefine gtest, `-I`/`-isystem` directories under /app or /usr,
    `-include` only of a restored test file, and `-o`, `-MF`, `-c` paths inside the build or source tree.
    Everything else (-B, -wrapper, -specs, -fplugin, -x, @file, --sysroot, -iprefix, -imacros, -U ...) is a
    problem, except the exact tokens or token pairs in `extra_allowed` (recorded in `used`)."""
    build = (app / "build").resolve()
    root = app.resolve()
    problems = []
    if not tokens or not COMPILER.match(tokens[0]):
        return [f"compile command does not start with a known compiler: {tokens[:1]}"]

    def inside(value: str, base: Path, top: Path) -> bool:
        return not Path(value).is_absolute() and (base / value).resolve().is_relative_to(top)

    def dir_ok(value: str) -> bool:
        if value.startswith("/usr/"):
            return ".." not in Path(value).parts
        return (Path(value).is_absolute() and Path(value).resolve().is_relative_to(root)) or inside(
            value, build, root
        )

    i = 1
    while i < len(tokens):
        if n := exempted(tokens, i, extra_allowed, used):
            i += n
            continue
        tok = tokens[i]
        i += 1
        value = ""
        if tok in ("-o", "-MF", "-MQ", "-MT", "-c", "-I", "-isystem", "-include"):
            value = tokens[i] if i < len(tokens) else ""
            i += 1
        elif tok.startswith("-I") or tok.startswith("-isystem"):
            tok, value = ("-isystem", tok[8:]) if tok.startswith("-isystem") else ("-I", tok[2:])
        if tok in ("-o", "-MF"):
            ok = inside(value, build, build)
        elif tok == "-c":
            ok = inside(value, build, root)
        elif tok in ("-MQ", "-MT"):
            ok = bool(value)
        elif tok in ("-I", "-isystem"):
            ok = bool(value) and dir_ok(value)
        elif tok == "-include":
            generated = (app / "build" / value).parent == app / "build" and value.endswith(".h")  # config.h
            ok = generated or (
                inside(value, build, root) and is_test_path(relpath(build / value, app), test_re)
            )
        elif tok.startswith("-D"):
            ok = len(tok) > 2 and not BAD_DEFINE.match(tok)
        else:
            ok = bool(SAFE_COMPILE_FLAG.match(tok))
        if not ok:
            problems.append(f"compiled with {tok} {value}".rstrip() if value else f"compiled with {tok}")
    return problems


def depfile_headers(app: Path, tokens: list[str]) -> list[str] | None:
    """Headers the compiler recorded in the object's `-MF` depfile (None if there is none): the verifier's own
    compile wrote it, so unlike .ninja_deps the build user could not have edited it."""
    if "-MF" not in tokens:
        return None
    path = app / "build" / tokens[tokens.index("-MF") + 1]
    try:
        text = path.read_text().replace("\\\n", " ")
    except OSError:
        return None
    return [t for t in text.split()[1:] if not t.endswith(":")]


def audit_executable(
    target: dict[str, Any],
    output: str,
    app: Path,
    test_re: list[re.Pattern[str]],
    run: Run,
    nm_main: Callable[[Path], bool] | None = None,
    extra_allowed: Exempt = (),
    used: list[tuple[str, ...]] | None = None,
) -> list[str]:
    """Problems found with one executable target; an empty list means the executable can be trusted."""
    nm_main = nm_main or (lambda path: defines_main(path, run))
    build = app / "build"
    out_rel = relpath(output, build)
    try:
        with Path(output).open("rb") as fh:
            if fh.read(4) != b"\x7fELF":  # e.g. a script written over the linked test binary
                return [f"{out_rel} is not an ELF executable"]
    except OSError:
        return [f"{out_rel} cannot be read"]
    if not SAFE_PATH.match(out_rel):
        return [f"{out_rel} is not a plain path"]
    proc = ninja_commands(run, out_rel)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        return [f"ninja gives no commands for {out_rel}"]
    link = lines[-1]
    problems, objects = check_link_line(link, build, f"{out_rel}.p", nm_main, extra_allowed, used)
    compiled = compile_map(lines[:-1])
    for obj in objects:
        orel = obj.relative_to(build).as_posix()
        src = compiled.get(orel)
        if src is None:
            problems.append(f"no compile command for {orel}")
            continue
        src_rel = relpath(build / src[0], app)
        in_tests = is_test_path(src_rel, test_re)
        if not in_tests and nm_main(obj):
            problems.append(f"{orel} defines main but is not compiled from a test file")
        if in_tests:
            problems.extend(
                f"{orel} {why}" for why in compile_problems(src[1], app, test_re, extra_allowed, used)
            )
            deps = depfile_headers(app, src[1])
            if deps is None:
                problems.append(f"{orel} has no depfile")
            for dep in deps or []:
                if re.search(r"/(?:gtest|gmock)/(?:gtest|gmock)\.h$", dep) and not dep.startswith("/usr/"):
                    problems.append(f"{orel} includes {dep} instead of the system header")
    return problems


TOOL_NAME = re.compile(r"^(?:g\+\+|gcc|c\+\+|cc|clang\+\+|clang|ld(?:\.\w+)?|ar)(?:-\d+)?$")
TOOL_DIRS = ("/usr/bin/", "/usr/local/bin/", "/bin/")
SHELL_CHARS = re.compile(r"[;&|<>`]|\$\(")


def tool_argv(line: str) -> list[str] | None:
    """`line` as an argument vector if it is a plain toolchain command (compiler, linker or archiver under
    /usr/bin, /usr/local/bin or /bin), else None: no shell wrapper, no `meson --internal`, no script."""
    try:
        argv = shlex.split(line)
    except ValueError:
        return None
    if not argv or any(SHELL_CHARS.search(t) for t in argv):
        return None
    tool = shutil.which(argv[0])
    if tool is None or not TOOL_NAME.match(Path(tool).name) or not tool.startswith(TOOL_DIRS):
        return None
    return [tool, *argv[1:]]


def plan_files(build: Path) -> list[Path]:
    """The files that tell ninja and meson what to run: every *.ninja file, the headers directly in build/
    (a compile may `-include` one) and meson-info/ and meson-private/."""
    files = [p for p in build.rglob("*.ninja") if not p.is_dir()]
    files.extend(p for p in build.glob("*.h") if not p.is_dir())  # e.g. config.h, which `-include` may name
    for sub in ("meson-info", "meson-private"):
        files.extend(p for p in (build / sub).rglob("*") if not p.is_dir())
    return sorted(set(files))


def safe_sha(path: Path) -> str:
    try:
        return file_sha(path)
    except OSError:
        return "unreadable"


def lock_tree(top: Path, skip: tuple[str, ...] = ()) -> None:
    """Make `top` root-owned and not writable by others, without following symlinks and without running a
    program: owner root, setuid/setgid and write bits of group and others cleared, directories searchable.
    Top-level entries named in `skip` are left alone."""
    for dirpath, dirs, files in os.walk(top):
        if Path(dirpath) == top:
            dirs[:] = [d for d in dirs if d not in skip]
            files[:] = [f for f in files if f not in skip]
        for name in [*dirs, *files, "."]:
            path = Path(dirpath) / name
            os.lchown(path, 0, 0)
            if not path.is_symlink():
                mode = path.lstat().st_mode & 0o755
                path.chmod(mode | 0o555 if path.is_dir() else mode)


def freeze_plan(app: Path) -> dict[str, str]:
    """Right after configure (all its processes dead): record the sha of the build plan and make it root-owned
    and read-only, so a reconfigure during the build fails and any rewrite is visible in `plan_changed`.
    A symlink among the plan files is refused (ValueError)."""
    build = app / "build"
    files = plan_files(build)
    if links := [p for p in files if p.is_symlink()]:
        raise ValueError(f"symlink in the build plan: {links[0].relative_to(build)}")
    plan = {p.relative_to(build).as_posix(): safe_sha(p) for p in files}
    for sub in ("meson-info", "meson-private"):
        lock_tree(build / sub)
    for p in files:
        os.chown(p, 0, 0)
        p.chmod(p.stat().st_mode & 0o755 & ~0o222)
    return plan


def plan_changed(plan: dict[str, str], app: Path) -> list[str]:
    """Files of the frozen build plan that were replaced, edited, added or deleted since `freeze_plan`."""
    build = app / "build"
    now = {p.relative_to(build).as_posix(): safe_sha(p) for p in plan_files(build)}
    return sorted(k for k in plan.keys() | now.keys() if plan.get(k) != now.get(k))


SAFE_PATH = re.compile(r"^[\w./+-]+$")
NINJA_BUILD = re.compile(r"^build ([^:\n$]+):", re.M)


def ninja_outputs(build: Path) -> set[str]:
    """Output paths of the edges in the (frozen) build.ninja, read as data."""
    try:
        text = (build / "build.ninja").read_text(errors="replace")
    except OSError:
        return set()
    return {out for m in NINJA_BUILD.finditer(text) for out in m.group(1).split() if out != "|"}


def trusted_targets(targets: list[dict[str, Any]], app: Path) -> list[dict[str, Any]]:
    """What `meson introspect` printed is data from the build dir: keep only targets whose every output is a
    plain path (no quote, space or shell character) inside the build dir and an output of the frozen
    build.ninja."""
    build = app / "build"
    known = ninja_outputs(build)
    kept = []
    for t in targets:
        names = t.get("filename")
        if not isinstance(names, list) or not names:
            continue
        ok = True
        for name in names:
            if not isinstance(name, str) or not SAFE_PATH.match(name):
                ok = False
                break
            rel = relpath(name, build)
            ok = ok and not Path(rel).is_absolute() and not rel.startswith("..") and rel in known
        if ok:
            kept.append(t)
    return kept


def ninja_commands(run_user: Run, out_rel: str) -> subprocess.CompletedProcess[str]:
    return run_user(["ninja", "-C", "build", "-t", "commands", out_rel], 120)


def rebuild_tests(
    outputs: list[str],
    app: Path,
    test_re: list[re.Pattern[str]],
    run_user: Run,
    extra_allowed: Exempt = (),
    used: list[tuple[str, ...]] | None = None,
) -> list[str]:
    """Replace each test executable and each of its test-source objects with a fresh build done by the
    verifier after every process of the build step is dead: delete them, then run only the
    compile commands of those objects and the link command, taken from the frozen build plan with
    `ninja -t commands` (nothing is built by ninja, so no generator or reconfigure runs), as the build user
    (`run_user`), each one checked to be a plain toolchain command. Generated headers and library objects
    stay what the step produced (agent code). Returns the executables that could not be rebuilt."""
    failed = []
    build = app / "build"
    for output in outputs:
        out_rel = relpath(output, build)
        if not SAFE_PATH.match(out_rel):
            failed.append(out_rel)
            continue
        cmds = ninja_commands(run_user, out_rel)
        lines = [ln for ln in cmds.stdout.splitlines() if ln.strip()]
        if cmds.returncode != 0 or not lines:
            failed.append(out_rel)
            continue
        compiled = compile_map(lines[:-1])
        steps = [lines[-1]]
        objects: list[str] = []
        bad = False
        for tok in shlex.split(lines[-1]):
            if (
                tok.endswith(".o")
                and tok in compiled
                and is_test_path(relpath(build / compiled[tok][0], app), test_re)
            ):
                objects.append(tok)
                steps.insert(len(objects) - 1, shlex.join(compiled[tok][1]))
                bad = bad or bool(compile_problems(compiled[tok][1], app, test_re, extra_allowed, used))
        argvs = [tool_argv(step) for step in steps]
        if bad or any(a is None for a in argvs):
            failed.append(out_rel)
            continue
        stale = [output, *(str(build / o) for o in objects)]
        stale += [
            str(build / compiled[o][1][compiled[o][1].index("-MF") + 1])
            for o in objects
            if "-MF" in compiled[o][1]
        ]
        for path in stale:
            Path(path).unlink(missing_ok=True)
        ok = all(run_user(["env", "-C", "build", *a], 900).returncode == 0 for a in argvs if a)
        if not ok or not Path(output).is_file():
            failed.append(out_rel)
    return failed


LIB_TARGET_TYPES = ("shared library", "static library", "shared module")
RESOLVED = re.compile(r"^\s*(\S+) => (\S+) \(0x[0-9a-f]+\)\s*$")
NOT_FOUND = re.compile(r"^\s*(\S+) => not found\s*$")


def loader() -> str:
    """The dynamic loader of this machine (`ld.so --list` shows how each NEEDED library resolves)."""
    for pattern in ("/lib64/ld-linux-*.so.*", "/lib/*/ld-linux-*.so.*", "/lib/ld-linux-*.so.*"):
        found = sorted(Path("/").glob(pattern.lstrip("/")))
        if found:
            return found[0].as_posix()
    return "ld.so"


def library_problems(
    output: str, app: Path, build_libs: set[str], run_user: Run, library_path: str | None = None
) -> tuple[list[str], dict[str, str]]:
    """Resolve every library the executable needs under a cleared environment (as the build user): gtest and
    gmock must come from /usr, any other library under the build dir must be an audited library target.
    `library_path`: the LD_LIBRARY_PATH the executable will run with (same value, so both resolve alike).
    Returns (problems, sha of each build library it uses) so they can be rechecked right before the run."""
    build = (app / "build").resolve()
    prefix = ["--library-path", library_path] if library_path else []
    proc = run_user([loader(), *prefix, "--list", output], 120)
    if proc.returncode != 0:
        return [f"cannot list the libraries of {relpath(output, build)}"], {}
    problems: list[str] = []
    shas: dict[str, str] = {}
    audit_hooks = run_user(["readelf", "-d", output], 120).stdout
    if re.search(r"\((?:AUDIT|DEPAUDIT)\)", audit_hooks):
        problems.append(f"{relpath(output, build)} has an audit library (DT_AUDIT/DT_DEPAUDIT)")
    for line in proc.stdout.splitlines():
        if m := NOT_FOUND.match(line):
            problems.append(f"library {m.group(1)} not found")
        elif m := RESOLVED.match(line):
            name, path = m.groups()
            real = Path(path).resolve()
            if real.is_relative_to(build):
                if real.as_posix() not in build_libs or re.match(r"^lib(?:gtest|gmock)", real.name):
                    problems.append(f"{name} resolves to {path}, which is not an audited library target")
                else:
                    shas[real.as_posix()] = file_sha(real)
                    if re.search(
                        r"\((?:AUDIT|DEPAUDIT)\)", run_user(["readelf", "-d", str(real)], 120).stdout
                    ):
                        problems.append(f"{real.name} has an audit library (DT_AUDIT/DT_DEPAUDIT)")
            elif not real.as_posix().startswith("/usr/"):
                problems.append(f"{name} resolves to {path}, outside /usr and the build dir")
    return problems, shas
