"""Grade the coreboot tree in /app. Reward 1.0 only if every fail-to-pass unit test passes and every
pass-to-pass test still passes. The test harness (`tests/`, the cmocka submodule) and the hidden test files
are restored from /tests before the hidden patch is applied. Each unit-test executable runs once and its
verdicts are read from the XML report cmocka writes, never from stdout. Details go to
/logs/verifier/details.json; `suites` maps `<test dir>::<test name>` to OK or FAIL."""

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
# In-tree build output of an honest agent (ignored files) is dropped, as in the other verifiers.
if not plan_rebuild.clean_ignored(APP, run):
    finish(0.0, "env_error", error="cannot clean ignored files")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Restore the harness first, then the test files, so edits to either (committed or not) cannot survive.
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
# The test framework library comes from the restored (trusted) source, built by root with a cleared
# environment into a root-owned directory; the test executables are relinked against it.
CMOCKA = "/opt/cmocka"
CLEAN_ENV = ["env", "-i", "PATH=/usr/bin:/bin", "HOME=/root"]
for step in (
    ["rm", "-rf", CMOCKA],
    ["mkdir", "-p", CMOCKA],
    [*CLEAN_ENV, "cmake", "-S", "/app/3rdparty/cmocka", "-B", CMOCKA],
    [*CLEAN_ENV, "make", "-C", CMOCKA, "-j8"],
):
    if (r := run(step, 900)).returncode != 0:
        finish(0.0, "env_error", error=(r.stdout + r.stderr)[-800:])
build = "make build-unit-tests USE_SYSTEM_CMOCKA=0 -j8"
if (r := run_build(build, 2400)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1800:])
integrity("build")


def source_of(compile_line: list[str]) -> str:
    """The source file of a compile command: the argument of `-c`, else the last argument."""
    i = compile_line.index("-c") + 1 if "-c" in compile_line else 0
    return (
        compile_line[i]
        if i and i < len(compile_line) and not compile_line[i].startswith("-")
        else compile_line[-1]
    )


def rebuild_tests() -> None:
    """After the build step (every process of it dead): the test objects (sources under the test paths)
    and the test executables are rebuilt from the plan `make -n` prints, with toolchain argument vectors
    only, as the build user. Objects of agent sources stay what the build produced; their sha is fixed
    before the rebuild and checked again right before the link."""
    run(["find", "/app/build", "-name", "*.d", "-delete"], 300)  # no stale rule can be pulled into the plan
    plan = run_build("make -n -B build-unit-tests USE_SYSTEM_CMOCKA=0", 900)
    compiles: dict[str, list[str]] = {}
    links: dict[str, list[str]] = {}
    for line in plan.stdout.splitlines():
        if not line.startswith(("gcc ", "g++ ")):
            continue
        toks = shlex.split(line)
        out = toks[toks.index("-o") + 1] if "-o" in toks else ""
        if out.startswith("build/tests/tests/") and out.endswith("/run"):
            links[out] = toks
        elif out.startswith("build/tests/tests/") and out.endswith(".o.orig"):
            compiles[out.removesuffix(".orig")] = toks
        elif out.startswith("build/tests/tests/") and out.endswith(".o"):
            compiles[out] = toks  # a host-tool test (`-syssrcs`): compiled without the objcopy step
    if set(links) != {p.relative_to(APP).as_posix() for p in (APP / "build/tests/tests").rglob("run")}:
        finish(0.0, "tampered", step="rebuild", error="the test executables differ from the plan")
    compile_groups, link_groups, seal, rebuilt = [], [], {}, []
    for out, toks in links.items():
        objs = [t for t in toks if t.endswith(".o") and not t.startswith("-")]
        n_rebuilt = len(rebuilt)
        for obj in objs:
            src = compiles.get(obj)
            if src is not None and meson_audit.is_test_path(
                meson_audit.relpath(source_of(src), APP), test_re
            ):
                argvs = [plan_rebuild.checked_argv(src)]
                if src[src.index("-o") + 1] != obj:
                    argvs.append(plan_rebuild.checked_argv(["objcopy", obj + ".orig", obj]))
                if None in argvs:
                    finish(0.0, "tampered", step="rebuild", error=f"unsafe command for {obj}")
                compile_groups.append(argvs)
                rebuilt.append(obj)
            elif obj.startswith("build/tests/tests/"):
                seal[obj] = protected.blob_sha(APP / obj)
        if len(rebuilt) == n_rebuilt:  # e.g. a replaced link rule that leaves the hidden test out
            finish(0.0, "tampered", step="rebuild", error=f"no test object in the link of {out}")
        link = [re.sub(r"(/app/)?build/tests/util/cmocka/src", f"{CMOCKA}/src", t) for t in toks]
        argv = plan_rebuild.checked_argv(link)
        if argv is None:
            finish(0.0, "tampered", step="rebuild", error=f"unsafe link command for {out}")
        link_groups.append([argv])
    try:
        intermediates = [f"{o}.orig" for o in rebuilt if (APP / f"{o}.orig").exists()]
        for path in [*links, *rebuilt, *intermediates]:
            plan_rebuild.unlink_file(APP, path)
    except (plan_rebuild.UnsafePath, OSError) as exc:  # a path from the make plan, or a planted link
        finish(0.0, "tampered", step="rebuild", error=f"unsafe object path: {exc}")
    if failed := plan_rebuild.run_argvs(run_build, compile_groups):
        finish(0.0, "build_failed", step="rebuild", error=failed)
    if any(protected.blob_sha(APP / o) != h for o, h in seal.items() if (APP / o).exists()) or any(
        not (APP / o).exists() for o in seal
    ):
        finish(0.0, "tampered", step="rebuild", error="an object changed after the build")
    if failed := plan_rebuild.run_argvs(run_build, link_groups):
        finish(0.0, "build_failed", step="rebuild", error=failed)


rebuild_tests()
integrity("rebuild")


def cmocka_results(label: str, xml: str) -> dict[str, str]:
    try:  # one <testsuites> document is appended per suite, so wrap them
        text = re.sub(r"<\?xml[^>]*\?>", "", xml)
        root = ElementTree.fromstring(f"<all>{text}</all>")  # noqa: S314
    except ElementTree.ParseError:
        return {}
    out: dict[str, str] = {}
    for case in root.iter("testcase"):
        name = f"{label}::{case.get('name', '').strip()}"
        bad = (
            case.find("failure") is not None
            or case.find("error") is not None
            or case.find("skipped") is not None
        )
        out[name] = "FAIL" if bad or out.get(name) == "FAIL" else "OK"
    return out


results: dict[str, str] = {}
base = APP / "build/tests/tests"


def is_elf(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_file() and path.read_bytes()[:4] == b"\x7fELF"
    except OSError:
        return False


binaries = sorted(p for p in base.rglob("run") if is_elf(p))
sealed = {p: protected.blob_sha(p) for p in binaries}  # the executables are fixed right after the build
# From here on nothing the build user runs can add or replace a file in build/ (an object, a test binary, a
# library found through $ORIGIN): root-owned and read-only;
try:
    meson_audit.lock_tree(APP / "build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
for binary in binaries:
    label = binary.parent.relative_to(base).as_posix()
    bad = [  # the test framework library is the one built by root from the restored source above
        p
        for p in meson_audit.library_problems(str(binary), APP, set(), run_build)[0]
        if not p.startswith(f"libcmocka.so.0 resolves to {CMOCKA}/src/libcmocka.so.0,")
    ]
    if bad:
        results[f"{label}::<libraries>"] = "FAIL"  # an audit library, or one that does not come from /usr
        details.setdefault("library_problems", {})[label] = bad[:3]
        continue
    if not is_elf(binary) or protected.blob_sha(binary) != sealed[binary]:
        results[f"{label}::<binary changed>"] = "FAIL"  # swapped by an earlier test run
        continue
    status, capture = plan_rebuild.run_capture(
        [str(binary)], 300, extra_env={"CMOCKA_MESSAGE_OUTPUT": "XML", "CMOCKA_XML_FILE": "{out}/report.xml"}
    )
    cases = cmocka_results(label, plan_rebuild.slurp(capture, "report.xml"))
    # cmocka exits with the number of failed tests: a run that passes exits 0, whatever its report says
    results.update(cases if status == 0 else dict.fromkeys(cases, "FAIL"))
    plan_rebuild.drop(capture)
integrity("test run")
details["binaries"] = [b.parent.relative_to(base).as_posix() for b in binaries]
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if CONFIG["fail_to_pass"] and not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
