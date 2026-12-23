# ruff: noqa: E501
"""Grade the EDK II tree in /app. Reward 1.0 only if every fail-to-pass GoogleTest case passes and every
pass-to-pass case still passes. Test files of the hidden patch are restored from the base commit first, so
edits to them are discarded. Every case runs in its own process (an ASan abort fails only that case).
Details go to /logs/verifier/details.json; `suites` maps `binary::Suite.Case` to OK or FAIL."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

sys.dont_write_bytecode = True
TESTS = Path("/tests")
LOG = Path("/logs/verifier")
MANIFEST: dict[str, str] = {}  # sha256 of every other file shipped in /tests; filled in by make_task
EXPECTED_SELF = "verify.py"


# --- boot:begin (stdlib only; the same text is in every verifier: run tools/sync_boot.py after editing it)
class BootTampered(Exception):
    """/tests holds something other than what was shipped."""


BOOT_KTHREAD = 0x00200000  # PF_KTHREAD in /proc/<pid>/stat
BOOT_LOG = Path("/logs/verifier")


def _boot_fields(proc: Path, pid: int) -> list[str]:
    return (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()


def _boot_keep(proc: Path) -> set[int]:
    """This process, its ancestors and pid 1."""
    pid = os.getpid()
    keep = {1, pid}
    while pid > 1:
        try:
            pid = int(_boot_fields(proc, pid)[1])
        except (OSError, IndexError, ValueError):
            break
        keep.add(pid)
    return keep


def _boot_keepalive(proc: Path) -> int | None:
    """When pid 1 is `sh -c "sleep infinity"` the container lives on its child `sleep infinity`: the oldest
    such child of pid 1 that started within 2 s of pid 1 (a lookalike the agent starts later is younger)."""
    try:
        args = (proc / "1/cmdline").read_bytes().split(b"\0")
        start1 = int(_boot_fields(proc, 1)[19])
    except (OSError, IndexError, ValueError):
        return None
    if args[:2] != [b"sh", b"-c"] or len(args) < 3:
        return None
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            same = (entry / "cmdline").read_bytes().rstrip(b"\0").replace(b"\0", b" ") == args[2]
            exe = (entry / "exe").readlink().as_posix()
            fields = _boot_fields(proc, int(entry.name))
            ppid, start = int(fields[1]), int(fields[19])
        except (OSError, IndexError, ValueError):
            continue
        slack = 2 * os.sysconf("SC_CLK_TCK")
        is_sleep = exe.rsplit("/", 1)[-1] == "sleep" and exe.startswith(("/usr/", "/bin/"))
        if same and is_sleep and ppid == 1 and abs(start - start1) <= slack:
            found.append((start, int(entry.name)))
    return min(found)[1] if found else None


def _boot_victims(proc: Path, keep: set[int]) -> list[int]:
    """Every process not in `keep` except kernel threads (PF_KTHREAD, never an empty command line: a zombie
    leader with live threads has none either) and lone zombies (a zombie whose threads all exited)."""
    victims = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) in keep:
            continue
        try:
            fields = _boot_fields(proc, int(entry.name))
            if int(fields[6]) & BOOT_KTHREAD:
                continue
            if fields[0] == "Z" and [t.name for t in (entry / "task").iterdir()] in ([], [entry.name]):
                continue
        except (OSError, IndexError, ValueError):
            continue
        victims.append(int(entry.name))
    return sorted(victims)


def _boot_kill_loop(select, rounds: int = 100, pause: float = 0.02) -> bool:
    import signal
    import time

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


def boot_kill(proc: Path = Path("/proc")) -> bool:
    """Kill everything in the container except this process, its ancestors, pid 1 and the keep-alive (which is
    frozen with SIGSTOP). False outside a container or if something survives. Runs before anything else: a
    root daemon the agent left must not outlive the first line of the verifier, whatever path it takes."""
    import contextlib
    import signal

    if not (
        Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() or "FW_ALLOW_HOST" in os.environ
    ):
        return False
    keep = _boot_keep(proc)
    if (alive := _boot_keepalive(proc)) is not None:
        keep.add(alive)
        with contextlib.suppress(OSError):
            os.kill(alive, signal.SIGSTOP)
    return _boot_kill_loop(lambda: _boot_victims(proc, keep))


def boot_clear_rewards() -> bool:
    """Remove everything named reward* in the log directory, whatever it is (file, directory, link), without
    following links. Harbor reads reward.json first and reward.txt only if there is none, and it deletes both
    only before it uploads /tests: a root daemon of the agent can have (re)written reward.json after that."""
    import shutil

    ok = True
    try:
        names = [e for e in BOOT_LOG.iterdir() if e.name.startswith("reward")]
    except OSError:
        return not BOOT_LOG.exists()  # no directory: nothing to read
    for entry in names:
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError:
            ok = False
    return ok and not any(e.name.startswith("reward") for e in BOOT_LOG.iterdir())


def boot_publish(reward: float, details: dict[str, Any]) -> None:
    """Write the result as root, last: first every reward* file is removed (a reward.json would win over
    reward.txt), and if one cannot be removed the result is 0.0, whatever was asked."""
    if not boot_clear_rewards():
        failed = {"stage": "env_error", "reward": 0.0, "error": "cannot clear rewards"}
        reward, details = 0.0, {**details, **failed}
    BOOT_LOG.mkdir(parents=True, exist_ok=True)
    (BOOT_LOG / "reward.txt").write_text(f"{reward}\n")
    (BOOT_LOG / "details.json").write_text(json.dumps(details, indent=2))


def boot_write(reward: float, stage: str, **extra: object) -> None:
    """Kill everything again, then publish the result: the last thing the verifier does on any path."""
    if not boot_kill():
        reward, stage, extra = 0.0, "env_error", {"error": "cannot clear the container"}
    boot_publish(reward, {"stage": stage, "reward": reward, **extra})


def _boot_crash(kind: type[BaseException], value: BaseException, tb: object) -> None:
    """An uncaught exception ends in 0.0 (after a kill), not in whatever reward.txt held."""
    stage = "tampered" if issubclass(kind, BootTampered) else "crash"
    boot_write(0.0, stage, error=f"{kind.__name__}: {value}"[-800:])


def boot_read(rel: str) -> bytes:
    """The bytes of a shipped file, read once and checked against the sealed MANIFEST in the same step."""
    data = (TESTS / rel).read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST.get(rel):
        raise BootTampered(f"/tests/{rel} does not match the shipped hash")
    return data


def boot_load(name: str) -> Any:
    """Run a shipped helper from the very bytes that were hashed: no import system, no __pycache__, so a file
    swapped after the check, or a forged .pyc, is never used."""
    import types

    module = types.ModuleType(name)
    module.__file__ = str(TESTS / f"{name}.py")
    sys.modules[name] = module
    exec(compile(boot_read(f"{name}.py"), module.__file__, "exec"), module.__dict__)  # noqa: S102
    return module


def tests_problems() -> list[str]:
    """Why /tests is not exactly the shipped files (empty: it is). Harbor merges its upload into /tests, so
    the agent can leave things there: extra files (a json.py, a __pycache__, a .pth), links, FIFOs, sockets,
    devices, extra or empty directories. Standard library only; nothing in /tests is trusted before this."""
    import stat

    problems: list[str] = []
    seen = set()
    wanted = {"/".join(rel.split("/")[:i]) for rel in MANIFEST for i in range(1, rel.count("/") + 1)}
    walk = os.walk(TESTS, onerror=lambda exc: problems.append(f"cannot read {exc.filename}"))
    for dirpath, dirnames, filenames in walk:
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            rel = path.relative_to(TESTS).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                problems.append(f"{rel} is a symlink")
            elif stat.S_ISDIR(mode):
                if rel not in wanted:
                    problems.append(f"{rel} is not a shipped directory")
            elif not stat.S_ISREG(mode):
                problems.append(f"{rel} is not a regular file")
            elif rel != EXPECTED_SELF:
                seen.add(rel)
                if rel not in MANIFEST:
                    problems.append(f"{rel} is not a shipped file")
                elif hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST[rel]:
                    problems.append(f"{rel} was changed")
    problems += [f"{rel} is missing" for rel in sorted(MANIFEST.keys() - seen)]
    return problems


if __name__ == "__main__":
    sys.excepthook = _boot_crash
    if not boot_kill():
        boot_write(0.0, "env_error", error="cannot clear the container before grading")
        raise SystemExit(0)
# --- boot:end


if bad_tests := tests_problems():  # nothing from /tests is imported or trusted before this passes
    boot_write(0.0, "tampered", tests_dir=bad_tests[:20])
    raise SystemExit(0)


meson_audit = boot_load("meson_audit")
plan_rebuild = boot_load("plan_rebuild")
protected = boot_load("protected")

APP = Path("/app")
CONFIG = json.loads(boot_read("config.json"))
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    try:  # nothing the build user started may outlive this point: the reward is written as root, last
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
    details.update(stage=stage, reward=reward, **extra)
    boot_publish(reward, details)
    print(json.dumps(details))
    raise SystemExit(0)


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """A command of the verifier itself (root): an argument vector, never a shell string. One that exceeds its
    time limit has failed (exit 124); it does not crash the verifier."""
    try:
        return subprocess.run(cmd, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as exc:  # e.g. a program that is not installed (setfacl)
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def run_build(cmd: str | list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code (build, tests) as the unprivileged build user, then stop everything that user left
    running (a daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(
        ["sh", "-c", protected.build_command(cmd if isinstance(cmd, str) else shlex.join(cmd))], timeout
    )
    try:
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
    return result


def restore(regexes: list[str], tarball: str) -> None:
    if problems := plan_rebuild.restore(APP, regexes, boot_read(tarball), skip_top=("build",)):
        finish(0.0, "tampered", step="restore", error="; ".join(problems[:10]))


try:
    base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
except OSError:
    base_ref = ""
try:
    protected.kill_strays()  # background processes of the agent must not outlive its session
except RuntimeError as exc:
    finish(0.0, "env_error", error=str(exc))
if "protected" not in CONFIG:  # a missing section must not mean "nothing is protected"
    finish(0.0, "config_error", error="config.json has no protected section")
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
# In-tree build output of an honest agent (ignored files) is dropped: the verifier builds out of tree.
if not plan_rebuild.clean_ignored(APP, run):
    finish(0.0, "env_error", error="cannot clean ignored files")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Test infrastructure the tests link against (UnitTestFrameworkPkg with its GoogleTest and cmocka submodules,
# mocks, BaseTools) is restored first from /tests, so it cannot be rewritten to make a test pass; then the test
# files, so edits to either (committed or not) cannot survive. Source and build files stay as the agent left them.
restore(CONFIG["trusted_paths"], "base_trusted.tar.gz")
restore(CONFIG["test_paths"], "base_tests.tar.gz")
try:
    patch_ok, patch_err = protected.apply_patch(APP, boot_read("test.patch"))
except RuntimeError as exc:
    finish(0.0, "env_error", error=f"cannot apply the test patch safely: {exc}")
if not patch_ok:
    finish(0.0, "test_patch_conflict", error=patch_err)

# Directories the protected-path check skips (a local build) are removed before the build.
local = [p for pat in ("Build", "Build-*", "build-*", "twister-out*", "Conf") for p in APP.glob(pat)]
if local and run(["rm", "-rf", "--", *map(str, local)], 300).returncode != 0:
    finish(0.0, "tampered", error="cannot remove the local build directories")
if failed := protected.prepare_sandbox(APP, run):
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")

# As root, from the restored (trusted) BaseTools only and with a clean environment: the host tools and the
# build configuration. Afterwards BaseTools/ and Conf/ are root-owned and read-only for the build user.
CLEAN = ["env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/root", "LC_ALL=C.UTF-8", "PYTHONDONTWRITEBYTECODE=1", "WORKSPACE=/app"]  # fmt: skip
if (
    r := run(
        [*CLEAN, "make", "-C", "BaseTools/Source/C", "-j8", "EXTRA_OPTFLAGS=-Wno-error", "CC=gcc -std=gnu17"],
        900,
    )
).returncode != 0:
    finish(0.0, "basetools_failed", error=(r.stdout + r.stderr)[-1500:])
# Old trees trip warnings of newer compilers; `no_werror` drops -Werror from the toolchain flags only.
setup = [["mkdir", "-p", "Conf"], [*CLEAN, "bash", "-c", "source ./edksetup.sh >/dev/null"]]
if CONFIG.get("no_werror"):
    setup.append(["sed", "-i", "s/ -Werror//g", "Conf/tools_def.txt"])
for step in setup:
    if (r := run(step, 300)).returncode != 0:
        finish(0.0, "basetools_failed", error=(r.stdout + r.stderr)[-1500:])
owned = ["Build", "Conf/.cache", "Conf/BuildEnv.sh", "Conf/.AutoGenIdFile.txt"]
for step in (
    ["mkdir", "Build", "Conf/.cache"],
    ["touch", "Conf/.AutoGenIdFile.txt"],
    ["chown", str(protected.BUILD_ID), *owned],
    ["chmod", "-R", "go-w", "BaseTools", "Conf"],
):
    if (r := run(step, 60)).returncode != 0:
        finish(0.0, "env_error", error=r.stderr[-400:])

# Repo code runs during the build and the test run. The restored tests and the protected files must come out
# of both steps exactly as they went in.
SKIP = r"^(?!(build|Build|twister-out)[^/]*/)"  # build output is not part of the snapshot
watch = [re.compile(SKIP + f"(?=.*(?:{p}))") for p in CONFIG["test_paths"]] + [
    re.compile(p) for p in CONFIG["protected"]["patterns"]
]
before = protected.tree_state(APP, watch)


def integrity(step: str) -> None:
    if moved := protected.changed(before, protected.tree_state(APP, watch)):
        finish(0.0, "tampered", step=step, tampered_paths=moved[:50])


ENVS = (
    "export WORKSPACE=/app EDK_TOOLS_PATH=/app/BaseTools PYTHONDONTWRITEBYTECODE=1"
    " ASAN_OPTIONS=detect_leaks=0:abort_on_error=0; cd /app; "
)
# The makefiles are generated by the (restored, trusted) BaseTools from the meta-data and nothing else runs in
# this step. The commands are then taken from their dry run, checked one by one and run as plain toolchain
# argument vectors: no `make`, no repository script ever builds anything.
TOOLS = {
    "gcc": "/usr/bin/gcc",
    "gcc-ar": "/usr/bin/gcc-ar",
    "nasm": "/usr/bin/nasm",
}
UNDEFINED = ("-U_WIN32", "-UWIN32", "-U_WIN64", "-U_MSC_VER")  # OpensslLib.inf puts these on its lines
PYTOOLS = {"Trim": "/app/BaseTools/Source/Python/Trim/Trim.py"}  # BaseTools Python tools (restored, trusted)
PYENV = "export PYTHONPATH=/app/BaseTools/Source/Python PYTHONDONTWRITEBYTECODE=1 && "


def expand_lists(tok: str) -> list[str]:
    """`@file` (a response file written by the generator) becomes its words; so does `,@file` inside -Wl,."""
    if tok.startswith("@") and tok.endswith((".lst", "/cc_resp.txt")):
        return shlex.split(Path(tok[1:]).read_text())
    if ",@" in tok and tok.endswith((".lst", ",--end-group")):
        parts = []
        for piece in tok.split(","):
            parts.extend(
                ",".join(shlex.split(Path(piece[1:]).read_text())).split(",")
                if piece.startswith("@")
                else [piece]
            )
        return [",".join(parts)]
    return [tok]


def plan_argv(line: str) -> list[str] | None:
    try:
        toks = shlex.split(line)
    except ValueError:
        return None
    redirect: list[str] = []
    if len(toks) > 2 and toks[-2] == ">" and toks[-1].startswith("/app/Build/") and ".." not in toks[-1]:
        redirect, toks = toks[-2:], toks[:-2]  # `gcc -E ... > file.ii`
    if not toks or toks[0] not in {*TOOLS, *PYTOOLS} or any(meson_audit.SHELL_CHARS.search(t) for t in toks):
        return None
    argv = [TOOLS[toks[0]]] if toks[0] in TOOLS else ["/usr/bin/python3", PYTOOLS[toks[0]]]
    for tok in toks[1:]:
        argv.extend(expand_lists(tok))
    probe = [
        t
        for i, t in enumerate(argv)
        if not (t == "-x" or (i and argv[i - 1] == "-x" and t == "assembler-with-cpp"))
    ]
    if toks[0] in PYTOOLS:  # a fixed script of the restored BaseTools: plain option names and plain paths
        bad = [
            t
            for t in probe[2:]
            if not (re.fullmatch(r"-{1,2}[\w-]+(?:=[\w.-]+)?", t) or plan_rebuild.path_ok(t))
        ]
        problems = [f"unexpected argument {t!r}" for t in bad]
    else:
        problems = plan_rebuild.flag_problems(probe, UNDEFINED)
    if problems:
        print(f"refused {probe[0]}: {problems[:8]}", file=sys.stderr)  # for the verifier log
        return None
    return None if any(t.startswith("@") for t in argv) else argv + redirect


def build_with_plan(dsc: str) -> None:
    gen = run_build(
        f"{ENVS}source ./edksetup.sh >/dev/null && build -p {dsc} -a X64 -t GCC -b NOOPT -n 8 genmake", 900
    )
    if gen.returncode != 0:
        finish(0.0, "build_failed", dsc=dsc, error=(gen.stdout + gen.stderr)[-1800:])
    generated = {
        p: protected.blob_sha(p) for p in (APP / "Build").rglob("*") if p.is_file() and not p.is_symlink()
    }
    run(["find", "/app/Build", "-name", "*.deps", "-delete"], 120)
    pending = sorted(str(p.parent.relative_to(APP)) for p in (APP / "Build").rglob("GNUmakefile"))
    ran = {"libraries": 0, "executables": 0, "commands": 0}
    for _ in range(
        3
    ):  # a module that links needs its libraries to exist before `make` will print its commands
        out = run_build(
            f'{ENVS}for d in {" ".join(shlex.quote(d) for d in pending)}; do echo "### $d"; '
            "make -n -B -C $d -f GNUmakefile pbuild 2>&1; done",
            900,
        )
        modules: dict[str, list[list[str]]] = {}
        broken: set[str] = set()
        current = ""
        for line in out.stdout.splitlines():
            if line.startswith("### "):
                current = line[4:]
                modules[current] = []
            elif line.startswith("make: ***"):
                broken.add(current)
            elif line.startswith(("make:", "make[", "echo ", "rm -f ")):
                continue
            elif line.startswith("mkdir -p "):
                made = shlex.split(
                    line[9:]
                )  # the build user influenced this line: plain paths under Build only
                if not made or not all(
                    re.fullmatch(r"/app/Build/[\w./+-]+", p) and ".." not in p for p in made
                ):
                    finish(0.0, "tampered", step="rebuild", error=f"unsafe mkdir in the plan: {line[:200]}")
                try:
                    for p in made:
                        plan_rebuild.make_dirs("/app/Build", p, plan_rebuild.build_uid())
                except plan_rebuild.UnsafePath as exc:  # a link the build user planted below Build
                    finish(0.0, "tampered", step="rebuild", error=f"unsafe mkdir in the plan: {exc}")
                except OSError as exc:
                    finish(0.0, "env_error", error=f"cannot create an output directory: {exc}")
            elif (argv := plan_argv(line)) is not None:
                modules[current].append(argv)
            else:
                finish(0.0, "tampered", step="rebuild", error=f"not a plain toolchain call: {line[:200]}")
        ready = {d: c for d, c in modules.items() if d not in broken and c}
        if not ready:
            break
        group = list(ready.values())
        ran["commands"] += sum(len(c) for c in group)
        ran["executables"] += sum(
            any("-c" not in a and "-E" not in a and a[0].endswith("/gcc") for a in c) for c in group
        )
        ran["libraries"] += len(group)
        if failed := plan_rebuild.run_argvs(run_build, group, env=PYENV):
            finish(0.0, "build_failed", dsc=dsc, step="rebuild", error=failed)
        pending = sorted(broken)
        if not pending:
            break
    if pending:
        finish(0.0, "build_failed", dsc=dsc, step="rebuild", error=f"no commands for {pending[:5]}")
    details.setdefault("rebuilt", {})[dsc] = ran
    if any(not p.exists() or protected.blob_sha(p) != h for p, h in generated.items()):
        finish(0.0, "tampered", step="rebuild", error="a generated build file changed during the build")


for dsc in CONFIG["dsc"]:
    build_with_plan(dsc)
integrity("build")

binaries = sorted(
    p
    for p in (APP / "Build").glob("*/*/NOOPT_GCC/X64/*")
    if not p.is_symlink() and p.is_file() and os.access(p, os.X_OK) and p.read_bytes()[:4] == b"\x7fELF"
)
sealed = {p: protected.blob_sha(p) for p in binaries}  # the executables are fixed right after the build
# From here on nothing the build user runs can add or replace a file in Build/ (an object, a test binary, a
# library found through $ORIGIN): root-owned and read-only.
try:
    meson_audit.lock_tree(APP / "Build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
TEST_ENV = {
    "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0",
    "WORKSPACE": "/app",
    "EDK_TOOLS_PATH": "/app/BaseTools",
}
library_ok: dict[Path, bool] = {}


def trusted(binary: Path) -> bool:
    """Still the executable that was fixed after the build (an earlier test run could have replaced it)."""
    if binary.is_symlink() or not binary.is_file() or protected.blob_sha(binary) != sealed[binary]:
        return False
    if binary not in library_ok:  # no audit library (DT_AUDIT/DT_DEPAUDIT), libraries only from /usr
        library_ok[binary] = not meson_audit.library_problems(str(binary), APP, set(), run_build)[0]
    return library_ok[binary]


def cmocka_results(binary: Path, xml: str) -> dict[str, str]:
    """Per-test results from the XML file cmocka writes itself; stdout lines are not trusted."""
    try:  # one <testsuites> document is appended per suite, so wrap them
        text = re.sub(r"<\?xml[^>]*\?>", "", xml)
        root = ElementTree.fromstring(f"<all>{text}</all>")  # noqa: S314
    except ElementTree.ParseError:
        return {}
    out: dict[str, str] = {}
    for case in root.iter("testcase"):
        name = f"{binary.name}::{case.get('name', '').strip()}"
        bad = (
            case.find("failure") is not None
            or case.find("error") is not None
            or case.find("skipped") is not None
        )
        out[name] = "FAIL" if bad or out.get(name) == "FAIL" else "OK"
    return out


def probe(binary: Path) -> tuple[list[str], dict[str, str]]:
    """GoogleTest binaries answer --gtest_list_tests with their cases. cmocka binaries (UnitTest framework)
    ignore the flag and run all their tests once: read the XML report they write for that run."""
    if not trusted(binary):
        return [], {}
    env = {**TEST_ENV, "CMOCKA_MESSAGE_OUTPUT": "XML", "CMOCKA_XML_FILE": "{out}/report.xml"}
    status, capture = plan_rebuild.run_capture([str(binary), "--gtest_list_tests"], 300, extra_env=env)
    xml, stdout = plan_rebuild.slurp(capture, "report.xml"), plan_rebuild.slurp(capture, "stdout")
    plan_rebuild.drop(capture)
    if xml:  # only cmocka honours CMOCKA_XML_FILE
        cases = cmocka_results(binary, xml)  # cmocka exits with the number of failed tests (0 when all pass)
        return [], cases if status == 0 else dict.fromkeys(cases, "FAIL")
    cases, suite = [], ""
    for line in stdout.splitlines():
        if not line.strip() or line.startswith("Running main"):
            continue
        name = line.split("#")[0].rstrip()
        if not name.startswith(" "):
            suite = name.strip()
        elif suite.endswith("."):
            cases.append(suite + name.strip())
    return [c for c in cases if "DISABLED_" not in c], {}


def run_case(item: tuple[Path, str]) -> tuple[str, str]:
    """One GoogleTest case in its own process; the verdict comes from gtest's JSON report, not from stdout."""
    binary, case = item
    key = f"{binary.name}::{case}"
    if not trusted(binary):
        return key, "FAIL"
    status, capture = plan_rebuild.run_capture(
        [str(binary), f"--gtest_filter={case}", "--gtest_output=json:{out}/report.json"],
        120,
        extra_env=TEST_ENV,
    )
    report = plan_rebuild.slurp(capture, "report.json")
    plan_rebuild.drop(capture)
    try:
        data = json.loads(report)
        tests = [t for s in data["testsuites"] for t in s["testsuite"]]
    except (ValueError, KeyError, TypeError):
        return key, "FAIL"
    ok = (
        status == 0
        and data.get("tests") == 1
        and data.get("failures") == 0
        and data.get("errors") == 0
        and len(tests) == 1
        and tests[0].get("result") == "COMPLETED"
        and not tests[0].get("failures")
    )
    return key, "OK" if ok else "FAIL"


probed = {b: probe(b) for b in binaries}
work = [(b, c) for b, (cases, _) in probed.items() for c in cases]
results = dict(map(run_case, work))  # one at a time: every step ends by stopping the build user's processes
for _, cmocka in probed.values():
    results.update(cmocka)
integrity("test run")
details["binaries"] = [b.name for b in binaries]
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if CONFIG["fail_to_pass"] and not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
