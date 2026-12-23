# ruff: noqa: E501
"""Grade the Zephyr tree in /app with twister on native_sim. Reward 1.0 only if every fail-to-pass test case
passes and every pass-to-pass test case still passes. `tests/` (the hidden test files), `scripts/` (twister) and
`subsys/testsuite/` plus the ztest headers (the test framework) are restored from /tests before the hidden patch
is applied. A test case counts as passed only if twister reports status `passed`. Details go to
/logs/verifier/details.json; `cases` maps each twister test case id to its status."""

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
OUT = Path("/app/build/twister")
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
    if problems := plan_rebuild.restore(APP, regexes, boot_read(tarball), skip_top=()):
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

restore(CONFIG["trusted_paths"], "base_trusted.tar.gz")
restore(CONFIG["test_paths"], "base_tests.tar.gz")
try:
    patch_ok, patch_err = protected.apply_patch(APP, boot_read("test.patch"))
except RuntimeError as exc:
    finish(0.0, "env_error", error=f"cannot apply the test patch safely: {exc}")
if not patch_ok:
    finish(0.0, "test_patch_conflict", error=patch_err)

# Repo code runs during the build and the test run. The restored tests and the protected files must come out
# of both steps exactly as they went in.
watch = test_re + [re.compile(p) for p in CONFIG["protected"]["patterns"]]
before = protected.tree_state(APP, watch)


def integrity(step: str) -> None:
    if moved := protected.changed(before, protected.tree_state(APP, watch)):
        finish(0.0, "tampered", step=step, tampered_paths=moved[:50])


if failed := protected.prepare_sandbox(APP, run):  # a fresh build/ is the one path the build user can write
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")
# Directories the protected-path check skips (a local build or twister run) are removed before the build.
local = [p for pat in ("build-*", "Build", "Build-*", "twister-out*", ".cache") for p in APP.glob(pat)]
if (local and run(["rm", "-rf", "--", *map(str, local)], 300).returncode != 0) or list(
    APP.glob("twister-out*")
):
    finish(0.0, "tampered", error="cannot remove the local build directories")
# Zephyr keeps its toolchain capability cache in the source tree: a fresh one the build user can write.
if (
    run(["mkdir", "/app/.cache"], 60).returncode != 0
    or run(["chown", str(protected.BUILD_ID), "/app/.cache"], 60).returncode != 0
):
    finish(0.0, "env_error", error="cannot create the toolchain cache directory")
env = (
    "export ZEPHYR_BASE=/app ZEPHYR_TOOLCHAIN_VARIANT=host ZEPHYR_MODULES=/opt/zephyr-empty-module"
    " PYTHONPATH=/opt/zephyr-pysite PYTHONDONTWRITEBYTECODE=1 CCACHE_DISABLE=1 HOME=/home/fwbuild PATH=/opt/venv/bin:/usr/bin:/bin; cd /app; "
)
if not all(re.fullmatch(r"[\w./+-]+", d) for d in CONFIG["test_dirs"]):
    finish(0.0, "config_error", error="unsafe test directory in config.json")
dirs = " ".join(f"-T {d}" for d in CONFIG["test_dirs"])
twister = f"python3 scripts/twister {dirs} -p native_sim -j4 --outdir {OUT}"
proc = run_build(env + twister + " --build-only", 3000)
details["twister_tail"] = (proc.stdout + proc.stderr)[-1200:]
integrity("build")
exes = sorted(OUT.rglob("zephyr.exe"))
if not exes:
    finish(0.0, "no_report", error="the build produced no zephyr.exe")
if any(p.is_symlink() or p.read_bytes()[:4] != b"\x7fELF" for p in exes):
    finish(0.0, "tampered", step="build", error="a zephyr.exe is not an ELF executable")
bdirs = [p.parent.parent for p in exes]
if any(
    p.parent.name != "zephyr" or not (d / "build.ninja").is_file() for p, d in zip(exes, bdirs, strict=True)
):
    finish(0.0, "tampered", step="build", error="unexpected build directory layout")
GENERATED = ("build.ninja", "CMakeCache.txt", "compile_commands.json")


def rebuild_tests() -> None:
    """The objects of the test sources are rebuilt from the compile commands CMake recorded (plain compiler
    argument vectors, run by the build user), then the executable is linked again by ninja from the generated
    build files, which are fixed right after the build step. Every other object and archive, and the generated
    files, are checked again after the rebuild."""
    groups: dict[Path, list[list[list[str]]]] = {}
    stale: list[Path] = []
    fixed: dict[Path, str] = {}
    n_objs = 0
    for d in bdirs:
        try:
            commands = json.loads((d / "compile_commands.json").read_text())
        except (OSError, ValueError):
            finish(0.0, "tampered", step="rebuild", error=f"no compile commands in {d}")
        autoconf = f"{d}/zephyr/include/generated/zephyr/autoconf.h"
        tests: set[Path] = set()
        listed: set[Path] = set()
        for entry in commands:
            try:
                src = os.path.normpath(Path(entry["directory"]) / entry["file"])
                toks = [t for t in shlex.split(entry["command"]) if t != "/usr/bin/ccache"]
                out = toks[toks.index("-o") + 1]
            except (KeyError, ValueError, TypeError):
                finish(0.0, "tampered", step="rebuild", error=f"bad compile command in {d}")
            if not meson_audit.is_test_path(meson_audit.relpath(src, APP), test_re):
                # some test applications compile the source under test themselves: sealed below, not rebuilt
                listed.add(Path(os.path.normpath(Path(entry["directory"]) / out)))
                continue
            if not src.startswith(f"{APP}/") or not re.fullmatch(r"[\w./+-]+", out):
                finish(0.0, "tampered", step="rebuild", error=f"unsafe compile entry for {src}")
            obj = Path(os.path.normpath(Path(entry["directory"]) / out))
            if entry["directory"] != str(d) or obj in tests:
                finish(0.0, "tampered", step="rebuild", error=f"two compile commands for {out}")
            argv = plan_rebuild.checked_argv(toks, ("-imacros", autoconf), str(d))
            i = toks.index("-imacros") if "-imacros" in toks else -1
            if argv is None or i < 0 or toks[i + 1] != autoconf or toks.count("-imacros") != 1:
                finish(0.0, "tampered", step="rebuild", error=f"unsafe compile command for {out}")
            tests.add(obj)
            groups.setdefault(d, []).append([argv])
        if not tests:
            finish(0.0, "tampered", step="rebuild", error=f"no test object in {d}")
        n_objs += len(tests)
        extra = [p for p in d.rglob("*.obj") if p not in tests | listed and "/app.dir/" in p.as_posix()]
        if extra:  # an object nobody compiled
            finish(0.0, "tampered", step="rebuild", error=f"objects with no compile command: {extra[:3]}")
        stale += [*tests, d / "app/libapp.a", d / "zephyr/zephyr.elf", d / "zephyr/zephyr.exe"]
        fixed.update({p: protected.blob_sha(p) for g in GENERATED if (p := d / g).is_file()})
        fixed.update(
            {
                p: protected.blob_sha(p)
                for p in d.rglob("*")
                if p.is_file()
                and not p.is_symlink()
                and p.suffix in (".obj", ".a")
                and p not in tests
                and p.name != "libapp.a"
            }
        )
    details["rebuilt"] = {"objects": n_objs, "configurations": len(bdirs)}
    try:
        for p in stale:
            plan_rebuild.unlink_file("/app", p)
    except (plan_rebuild.UnsafePath, OSError) as exc:  # a path from compile_commands.json, or a planted link
        finish(0.0, "tampered", step="rebuild", error=f"unsafe object path: {exc}")
    for d, dgroups in groups.items():
        if failed := plan_rebuild.run_argvs(run_build, dgroups, cwd=str(d)):
            finish(0.0, "build_failed", step="rebuild", error=failed)
    for d in bdirs:  # the link chain: ninja runs the commands of the build.ninja fixed above
        if (r := run_build(f"{env}cd {shlex.quote(str(d))} && ninja", 1800)).returncode != 0:
            finish(0.0, "build_failed", step="rebuild", error=(r.stdout + r.stderr)[-800:])
    if any(not p.is_file() or p.is_symlink() or protected.blob_sha(p) != h for p, h in fixed.items()):
        finish(0.0, "tampered", step="rebuild", error="a generated file or object changed after the build")


rebuild_tests()
integrity("rebuild")
if any(p.is_symlink() or not p.is_file() or p.read_bytes()[:4] != b"\x7fELF" for p in exes):
    finish(0.0, "build_failed", error="the rebuild produced no zephyr.exe")
# From here on nothing the build user runs can add or replace a file in build/: root-owned and read-only. The
# executables are run directly (not through twister, which writes into the build directories) in a scratch
# directory of the build user, and their ztest output is read as twister's harness reads it.
try:
    meson_audit.lock_tree(APP / "build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
meson_audit.loader = lambda: "/lib/ld-linux.so.2"  # the executables are 32-bit
sealed = {p: protected.blob_sha(p) for p in exes}  # fixed right after the rebuild
CASE = re.compile(r"^\s*(PASS|FAIL|SKIP) - (\S+?)(?: in [\d.]+ seconds)?\s*$")
SUITE = re.compile(r"^Running TESTSUITE (\S+)")
results: dict[str, str] = {}
by_case: dict[str, str] = {}
for exe, d in zip(exes, bdirs, strict=True):
    scenario = d.name
    if any(p.is_symlink() or not p.is_file() or protected.blob_sha(p) != h for p, h in sealed.items()):
        finish(0.0, "tampered", step="test run", error=f"a test executable changed before {scenario}")
    if bad := meson_audit.library_problems(str(exe), APP, set(), run_build)[0]:
        finish(0.0, "tampered", step="test run", error=f"{scenario}: {bad[:3]}")
    status, capture = plan_rebuild.run_capture([str(exe)], 600, cwd="/home/fwtest")
    text = plan_rebuild.slurp(capture, "stdout")
    plan_rebuild.drop(capture)
    suite = None
    found: dict[str, str] = {}
    for line in text.replace("\r", "").splitlines():
        if m := SUITE.match(line):
            suite = m.group(1)
        elif (m := CASE.match(line)) and suite:
            name = m.group(2).removeprefix("test_")
            found[f"{scenario}.{suite}.{name}"] = {"PASS": "passed", "FAIL": "failed", "SKIP": "skipped"}[
                m.group(1)
            ]
    # a ztest executable exits 0 only when every case passed: cases of a run that did not are not passes
    found = found if status == 0 else dict.fromkeys(found, "failed")
    results.update(found)
    for name, state in found.items():  # some reports name a case without its scenario: all must pass
        short = name.removeprefix(f"{scenario}.")
        by_case[short] = state if by_case.get(short, "passed") == "passed" else by_case[short]
    integrity("test run")
if any(p.is_symlink() or not p.is_file() or protected.blob_sha(p) != h for p, h in sealed.items()):
    finish(0.0, "tampered", step="test run", error="a test executable changed")
details["cases"] = dict(sorted(results.items()))
results = {**by_case, **results}
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "passed"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "passed"]
finish(
    1.0 if CONFIG["fail_to_pass"] and not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
