"""Grade /app: replace everything but `src/dsp/fru.c` by the pristine tree (with the full test file), build with
meson and run all libpldm unit suites. Reward 1.0 only if exactly the expected suites ran and all passed,
including the complete `dsp/fru` suite. The agent's code is built and run the way the firmware verifier does it
(benchmarks/firmware/tools): as an unprivileged user in a fresh build dir, with every process stopped after each
step, the build plan frozen after configure, every test executable rebuilt from allow-listed commands and its
libraries checked. Details go to /logs/verifier/details.json.

Started by test.sh as `env -i PATH=/usr/bin:/bin python3 -I -S`. The helpers are loaded by explicit path, and
only after /tests has been checked against the MANIFEST sealed into this file: Harbor's upload merges into
/tests, so the agent may have planted files there.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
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
protected = boot_load("protected")
APP = Path("/app")
CONFIG = json.loads(boot_read("config.json"))
EXTRA = [tuple(x) for x in CONFIG.get("extra_allowed", [])]  # exact tokens/pairs a stack may add
EXTRA_USED: list[tuple[str, ...]] = []
details: dict[str, Any] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    try:  # nothing the build user started may outlive this point: the reward is written as root, last
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
    details.update(stage=stage, reward=reward, **extra)
    if EXTRA_USED:
        details["extra_allowed_used"] = [list(x) for x in EXTRA_USED]
    boot_publish(reward, details)
    print(json.dumps(details))
    raise SystemExit(0)


MODULE = "src/dsp/fru.c"


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """A command of the verifier itself (root): an argument vector, never a shell string. One that exceeds its
    time limit has failed (exit 124); it does not crash the verifier."""
    try:
        return subprocess.run(cmd, cwd=APP, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    except OSError as exc:  # e.g. a program that is not installed (setfacl)
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def run_build(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code as the unprivileged build user, then stop everything that user left running (a
    daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(["sh", "-c", protected.build_command(shlex.join(cmd))], timeout)
    try:
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        finish(0.0, "env_error", error=f"cannot stop the build user: {exc}")
    return result


def restore() -> None:
    """Keep only the agent's module; every other top-level entry (a symlink included) is replaced by the pristine
    tree."""
    module_path = APP / MODULE
    module = module_path.read_bytes() if module_path.is_file() and not module_path.is_symlink() else b""
    for entry in sorted(APP.iterdir()):
        if entry.name == ".git":
            continue
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink()
        else:
            shutil.rmtree(entry)
    with tarfile.open(fileobj=io.BytesIO(boot_read("restore.tar"))) as pristine:
        pristine.extractall(APP, filter="data")
    module_path.write_bytes(module)


try:
    protected.kill_strays()  # background processes of the agent must not outlive its session
except RuntimeError as exc:
    finish(0.0, "env_error", error=str(exc))
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
try:
    base_ref = Path(protected.BASE_REF_FILE).read_text().strip()
except OSError:
    base_ref = ""
try:
    restore()
except (OSError, tarfile.TarError, shutil.Error) as exc:
    finish(0.0, "restore_failed", error=str(exc))
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Repo code runs during the build and the test run. The restored tests and build files must come out of both
# steps exactly as they went in.
watch = test_re + [re.compile(p) for p in CONFIG["protected"]["patterns"]]
before = protected.tree_state(APP, watch)
plan: dict[str, str] = {}


def integrity(step: str) -> None:
    if moved := protected.changed(before, protected.tree_state(APP, watch)):
        finish(0.0, "tampered", step=step, tampered_paths=moved[:50])
    if moved := meson_audit.plan_changed(plan, APP):
        finish(0.0, "tampered", step=step, tampered_paths=[f"build/{m}" for m in moved[:50]])


if failed := protected.prepare_sandbox(APP, run):
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")
setup = ["meson", "setup", "build", "-Dtests=true"]
if (r := run_build(setup, 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
try:
    plan.update(meson_audit.freeze_plan(APP))  # what ninja and meson run is fixed from here on
except (ValueError, OSError) as exc:
    finish(0.0, "tampered", step="configure", error=str(exc))
if (r := run_build(["ninja", "-C", "build"], 1500)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1500:])
integrity("build")

targets: list[dict[str, Any]] = []
tests: list[dict[str, Any]] = []
try:  # run as the build user: what meson prints comes from files it wrote, so it is only data
    targets = meson_audit.trusted_targets(
        json.loads(run_build(["meson", "introspect", "build", "--targets"], 120).stdout), APP
    )
    tests = json.loads(run_build(["meson", "introspect", "build", "--tests"], 120).stdout)
except ValueError:
    pass
by_output = {f: t for t in targets for f in t.get("filename", [])}
build_libs = {
    Path(f).resolve().as_posix()
    for t in targets
    if t.get("type") in meson_audit.LIB_TARGET_TYPES
    for f in t.get("filename", [])
}
exe_of = {t["name"]: (t.get("cmd") or [""])[0] for t in tests}

# The build ran repository code: it could have swapped a linked test binary for a forged one. The verifier
# rebuilds every test executable and its test-source objects itself (commands from the frozen plan, run as the
# build user) before anything runs, then audits and pins them.
to_relink = sorted({exe for exe in exe_of.values() if exe in by_output})
if failed := meson_audit.rebuild_tests(
    to_relink, APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
):
    finish(0.0, "tampered", step="rebuild", error=f"cannot rebuild {failed[:10]}")
integrity("rebuild")
untrusted: dict[str, list[str]] = {}
pinned_sha: dict[str, dict[str, str]] = {}
for exe in to_relink:
    why = [] if meson_audit.sources_ok(by_output[exe], APP, test_re) else ["not built only from test files"]
    why += meson_audit.audit_executable(
        by_output[exe], exe, APP, test_re, run_build, extra_allowed=EXTRA, used=EXTRA_USED
    )
    libs, lib_shas = meson_audit.library_problems(exe, APP, build_libs, run_build)
    why += libs
    if why:
        untrusted[exe] = why
    pinned_sha[exe] = {exe: meson_audit.file_sha(exe), **lib_shas}
# From here on nothing the build user runs can add or replace a file in build/: root-owned and read-only.
try:
    meson_audit.lock_tree(APP / "build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
for exe in to_relink:  # right before the run: nothing changed since the audit, libraries still resolve
    if any(meson_audit.file_sha(path) != sha for path, sha in pinned_sha[exe].items()):
        untrusted.setdefault(exe, []).append("changed after it was audited")
    again, _ = meson_audit.library_problems(exe, APP, build_libs, run_build)
    if again:
        untrusted.setdefault(exe, []).extend(again)


def trusted(name: str) -> bool:
    """A suite counts only if its test executable was audited clean (a test that is not a built executable is
    one of the restored test files)."""
    exe = exe_of.get(name, "")
    if exe in untrusted:
        return False
    return exe in by_output or meson_audit.is_test_path(meson_audit.relpath(exe, APP), test_re)


# Every meson test is run by the verifier itself, as the separate unprivileged test user (not by `meson test`):
# the verdict is the exit status of its own child, so nothing a test or a daemon it leaves can write is a result.
by_name = {str(t.get("name")): t for t in tests}
suites: dict[str, str] = {}
failures: dict[str, str] = {}
deadline = time.monotonic() + 1500
for name, entry in sorted(by_name.items()):
    if not trusted(name):
        suites[name] = "UNTRUSTED"
        continue
    try:
        ok, note = protected.run_meson_test(entry, deadline - time.monotonic())
    except RuntimeError as exc:
        finish(0.0, "env_error", error=f"cannot stop the test user: {exc}")
    suites[name] = "OK" if ok else "FAIL"
    if not ok:
        failures[name] = note
integrity("test run")
expected = set(json.loads(boot_read("expected_suites.json")))
ran = set(suites)
bad = sorted(n for n, r in suites.items() if r != "OK")
bad += [f"{n} (not run)" for n in sorted(expected - ran)]
bad += [f"{n} (unexpected)" for n in sorted(ran - expected)]
if untrusted:
    details["untrusted"] = {Path(k).name: v[:3] for k, v in sorted(untrusted.items())[:20]}
fru_detail = failures.get("dsp/fru", "")[:3000]
finish(
    1.0 if expected and not bad else 0.0, "graded", suites=suites, failed_suites=bad, fru_summary=fru_detail
)
