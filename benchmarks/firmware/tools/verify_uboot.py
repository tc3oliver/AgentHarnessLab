"""Grade the U-Boot tree in /app on the sandbox build. Reward 1.0 only if every fail-to-pass unit test passes
and every pass-to-pass test still passes. `test/` and `include/test/` (the harness and the hidden test files)
are restored from /tests before the hidden patch is applied. The sandbox binary runs each configured `ut`
command in its own process, so a crash only fails that command's remaining tests. A test counts as passed
only if its `Test:` line is followed by the next test or by the summary without a failure line. Details go to
/logs/verifier/details.json; `suites` maps `<command>::<test>` to OK or FAIL."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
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
# Out-of-tree build: the source tree stays read-only for the build user.
if (r := run_build("make O=/app/build sandbox_defconfig", 600)).returncode != 0:
    finish(0.0, "configure_failed", error=(r.stdout + r.stderr)[-1500:])
if (r := run_build("make O=/app/build V=1 -j8", 2400)).returncode != 0:
    finish(0.0, "build_failed", error=(r.stdout + r.stderr)[-1800:])
build_log = r.stdout
binary = APP / "build" / "u-boot"
if binary.is_symlink() or not binary.is_file() or binary.read_bytes()[:4] != b"\x7fELF":
    finish(0.0, "build_failed", error="the build produced no u-boot executable")
integrity("build")

# U-Boot's own Makefile puts this on every compile line; no other `-U` is allowed.
OWN_FLAGS = ("-U_FORTIFY_SOURCE",)


DTB_FLAGS = ("-x", "assembler-with-cpp")  # the preprocessor line of a device tree source, exactly this pair


def dtb_chain(line: str) -> dict[str, object] | None:
    """The log line of a test device tree source (`dts` or `dtso` to `dtb`): preprocess and dtc arguments.
    The blob is rebuilt with the system dtc (the vendored one is built from the agent tree)."""
    cpp = re.search(r"(?:cc|gcc) -E [^;]*?(?= ;)", line)
    dtc = re.search(r"\./scripts/dtc/dtc [^;]*?(?= \|\| \(echo| ;)", line)
    if cpp is None or dtc is None:
        return None
    cpp_toks, dtc_toks = shlex.split(cpp.group()), shlex.split(dtc.group())
    cat = re.search(
        r"\(cat ((?:/app|\.\.)/test/\S+) > (test/\S+)\)", line
    )  # `dts`: the source plus an include line
    if any(meson_audit.SHELL_CHARS.search(t) for t in [*cpp_toks, *dtc_toks]) or "-o" not in dtc_toks:
        return None
    if "-o" not in cpp_toks or tuple(cpp_toks[cpp_toks.index("-o") - 2 : cpp_toks.index("-o")]) != DTB_FLAGS:
        return None
    from_file = cpp_toks[2].startswith("@")  # older trees pass the flags in a file, newer ones inline
    return {
        "out": dtc_toks[dtc_toks.index("-o") + 1],
        "flags": cpp_toks[2][1:] if from_file else None,
        "inline": [] if from_file else cpp_toks[2 : cpp_toks.index("-o") - 2],
        "cpp_out": cpp_toks[cpp_toks.index("-o") + 1],
        "cpp_in": cpp_toks[-1],
        "cat": (cat.group(1).replace("../", "/app/", 1), cat.group(2)) if cat else None,
        "dtc": dtc_toks[1:],
    }


def rebuild_tests() -> None:
    """The objects of the test sources and the final link are re-run from the V=1 log of the build step, as
    plain toolchain argument vectors (no make, no script) by the build user; so are the device tree blobs of
    the test sources (system dtc). The log of the build step could carry lines an in-step process printed, so
    every object and the link must have exactly one line: a forged line shows up as a duplicate. The other
    objects and archives, the linker script and the keep-symbols file keep the sha they had after the build
    and are checked again right before the link."""
    seen: dict[str, list[list[str]]] = {}
    links: list[list[str]] = []
    chains: dict[str, list[dict[str, object]]] = {}
    asm: dict[str, list[str]] = {}
    for raw in build_log.splitlines():
        line = raw.strip()
        if "; gcc -o u-boot " in line:
            links.append(shlex.split(line.split("; ", 1)[1]))
        elif chain := dtb_chain(line):
            chains.setdefault(str(chain["out"]), []).append(chain)
        elif line.startswith("{ echo '.section") and "> test/" in line:
            asm.setdefault(line.rsplit("> ", 1)[1].strip(), []).append(line)
        elif line.startswith("gcc ") and " -c " in line and " -o " in line:
            toks = shlex.split(line)
            out = toks[toks.index("-o") + 1]
            if out.endswith(".o") and re.fullmatch(r"test/[\w./+-]+", out) and ".." not in out:
                seen.setdefault(out, []).append(toks)
    build = APP / "build"
    compiles: dict[str, list[str]] = {}
    dtbs: dict[str, dict[str, object]] = {}
    for out, lines in seen.items():
        toks = lines[0]
        src = os.path.normpath(build / toks[-1])
        if src.startswith(f"{build}/"):  # built from a generated assembler file that embeds a blob
            dtb = toks[-1].removesuffix(".S")
            if (
                len(chains.get(dtb, [])) != 1
                or len(asm.get(toks[-1], [])) != 1
                or not dtb.endswith((".dtb", ".dtbo"))
            ):
                finish(0.0, "tampered", step="rebuild", error=f"no single device tree line for {out}")
            dtbs[out] = chains[dtb][0]
        elif not meson_audit.is_test_path(meson_audit.relpath(src, APP), test_re):
            continue
        if len(lines) != 1:
            finish(0.0, "tampered", step="rebuild", error=f"{len(lines)} compile lines for {out}")
        compiles[out] = toks
    if len(links) != 1 or not compiles:
        finish(
            0.0, "tampered", step="rebuild", error="the build log has no single link line or no test object"
        )
    groups = []
    for out, toks in compiles.items():
        argv = plan_rebuild.checked_argv(toks, OWN_FLAGS, "/app/build")
        if argv is None:
            finish(0.0, "tampered", step="rebuild", error=f"unsafe compile command for {out}")
        group = [argv]
        if out in dtbs:
            chain = dtbs[out]
            try:
                flags = (
                    shlex.split((build / str(chain["flags"])).read_text())
                    if chain["flags"]
                    else list(chain["inline"])  # type: ignore[call-overload]
                )
            except OSError:
                finish(0.0, "tampered", step="rebuild", error=f"no preprocess flags for {out}")
            pre = plan_rebuild.checked_argv(
                ["cc", "-E", *flags, *DTB_FLAGS, "-o", str(chain["cpp_out"]), str(chain["cpp_in"])],
                (*OWN_FLAGS, *DTB_FLAGS),
                "/app/build",
            )
            dtc = ["/usr/bin/dtc", *map(str, chain["dtc"])]  # type: ignore[call-overload]
            if pre is None or any(t.startswith("/") and not t.startswith(("/app/", "/usr/")) for t in dtc):
                finish(0.0, "tampered", step="rebuild", error=f"unsafe device tree command for {out}")
            derived = [
                toks[-1],
                str(chain["out"]),
                str(chain["cpp_out"]),
                *([chain["cat"][1]] if chain["cat"] else []),
            ]  # type: ignore[index]
            if not all(
                re.fullmatch(r"[\w./+-]+", p) and os.path.normpath(build / p).startswith(f"{build}/test/")
                for p in derived
            ):  # the log is the build user's: written as root, so only plain paths below test/
                finish(0.0, "tampered", step="rebuild", error=f"unsafe path in the device tree line of {out}")
            text = "\n".join(re.findall(r"echo '([^']*)'", asm[toks[-1]][0])) + "\n"
            try:
                plan_rebuild.write_file(build, toks[-1], text, plan_rebuild.build_uid())
                if chain["cat"]:
                    cat_src, cat_dst = chain["cat"]  # type: ignore[misc]
                    body = plan_rebuild.read_file("/app", cat_src) + '#include "sandbox_scripts.dtsi"\n'
                    plan_rebuild.write_file(build, cat_dst, body, plan_rebuild.build_uid())
            except (plan_rebuild.UnsafePath, OSError) as exc:  # a link the build user planted, or a bad path
                finish(0.0, "tampered", step="rebuild", error=f"unsafe path for {out}: {exc}")
            group = [pre, dtc, argv]
        groups.append(group)
    link_argv = plan_rebuild.checked_argv(links[0], OWN_FLAGS, "/app/build")
    if link_argv is None:
        finish(0.0, "tampered", step="rebuild", error="unsafe link command")
    extra = sorted(
        p.relative_to(build).as_posix()
        for p in (build / "test").rglob("*.o")
        if p.relative_to(build).as_posix() not in compiles
    )
    if extra:  # every object below test/ is built from a test source and must be rebuilt, not just sealed
        finish(0.0, "tampered", step="rebuild", error=f"objects with no compile line in the log: {extra[:5]}")
    archive = next((t for t in links[0] if re.fullmatch(r"test/built-in\.[ao]", t)), None)
    if archive is None:
        finish(0.0, "tampered", step="rebuild", error="the link line has no archive of the test objects")
    if (build / archive).is_symlink() or (build / archive).read_bytes()[:8] != b"!<thin>\n":
        finish(0.0, "tampered", step="rebuild", error=f"{archive} does not refer to the rebuilt objects")
    listing = run_build(f"cd /app/build && gcc-ar t {archive}", 120)
    if missing := sorted(set(compiles) - {os.path.normpath(n) for n in listing.stdout.split()}):
        finish(0.0, "tampered", step="rebuild", error=f"test objects not in {archive}: {missing[:5]}")
    details["rebuilt"] = {"objects": len(compiles), "device_trees": len(dtbs)}
    try:
        for out in compiles:
            plan_rebuild.unlink_file(build, out)
        for chain in dtbs.values():
            plan_rebuild.unlink_file(build, str(chain["out"]))
    except (plan_rebuild.UnsafePath, OSError) as exc:
        finish(0.0, "tampered", step="rebuild", error=f"unsafe object path: {exc}")
    if bad := plan_rebuild.chown_tree(build / "test", plan_rebuild.build_uid()):  # the files written above
        finish(0.0, "tampered", step="rebuild", error=f"links or odd files under build/test: {bad[:5]}")
    others = {
        p: protected.blob_sha(p)
        for p in build.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and (p.suffix in (".o", ".a") or p.name in ("u-boot.lds", "keep-syms-lto.c"))
        and p.relative_to(build).as_posix() not in compiles
    }
    if failed := plan_rebuild.run_argvs(run_build, groups, cwd="/app/build"):
        finish(0.0, "build_failed", step="rebuild", error=failed)
    if any(not p.exists() or p.is_symlink() or protected.blob_sha(p) != h for p, h in others.items()):
        finish(0.0, "tampered", step="rebuild", error="an object changed after the build")
    plan_rebuild.unlink_file(build, "u-boot")
    if failed := plan_rebuild.run_argvs(run_build, [[link_argv]], cwd="/app/build"):
        finish(0.0, "build_failed", step="rebuild", error=failed)


rebuild_tests()
integrity("rebuild")
if binary.is_symlink() or not binary.is_file() or binary.read_bytes()[:4] != b"\x7fELF":
    finish(0.0, "build_failed", error="the rebuild produced no u-boot executable")
sealed = protected.blob_sha(binary)  # fixed right after the rebuild
# From here on nothing the build user runs can add or replace a file in build/ (an object, the executable, a
# library found through $ORIGIN): root-owned and read-only. The tests run from the (read-only) source
# tree: some read files of it.
try:
    meson_audit.lock_tree(APP / "build")
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
if bad := meson_audit.library_problems(str(binary), APP, set(), run_build)[0]:
    finish(0.0, "tampered", step="test run", error=f"the executable's libraries: {bad[:3]}")


def test_dir() -> str:
    """A working directory the test user can write: some tests create files (spi.bin) next to the source
    files others read. The entries of the read-only tree are links in it."""
    work = Path(tempfile.mkdtemp(prefix="fw-cwd-", dir="/opt"))
    for entry in APP.iterdir():
        if entry.name != ".git":
            (work / entry.name).symlink_to(entry)
    work.chmod(0o755)
    os.chown(work, protected.TEST_ID, protected.TEST_ID)
    return str(work)


def counted_failures(status: int, output: str) -> bool:
    """`ut` exits non-zero when a test failed (the value differs between versions); some tests need files or
    devices no container has. That exit is accepted only if it is a normal one (no signal, no timeout), the
    summary was printed and it counts exactly the failures reported by name."""
    named = sum(int(n) for n in re.findall(r"^Test '\S+' failed (\d+) times", output, re.M))
    totals = re.findall(r"^Tests run: .*failures: (\d+)\s*$", output, re.M)
    return 0 < status < 124 and len(totals) == 1 and named > 0 and int(totals[0]) == named


results: dict[str, str] = {}
for command in CONFIG.get("ut_commands", []):  # e.g. "lib" runs `ut lib`
    if binary.is_symlink() or protected.blob_sha(binary) != sealed:
        results[f"{command}::<binary changed>"] = "FAIL"  # swapped by an earlier test run
        continue
    status, capture = plan_rebuild.run_capture(
        [str(binary), "-T", "-c", f"ut {command}"], 900, cwd=test_dir()
    )
    output = plan_rebuild.slurp(capture, "stdout")
    plan_rebuild.drop(capture)
    if status != 0:
        details.setdefault("ut_tail", {})[command] = output[-600:]
    before_run = dict(results)
    lines = output.replace("\r", "").splitlines()
    current: str | None = None
    for line in lines:
        if m := re.match(r"Test: (\S+): ", line):
            if current is not None:
                results.setdefault(f"{command}::{current}", "OK")
            current = m.group(1)
        elif m := re.match(r"Test '(\S+)' failed", line):
            results[f"{command}::{m.group(1)}"] = "FAIL"
        elif line.startswith(("Tests run:", "Suites run:")):
            if current is not None:
                results.setdefault(f"{command}::{current}", "OK")
            current = None
    if current is not None:  # crashed or timed out while running this test
        results[f"{command}::{current}"] = "FAIL"
    if status != 0 and not counted_failures(status, output.replace("\r", "")):  # crashed, killed or cut off
        results.update({k: "FAIL" for k in results if k not in before_run or before_run[k] != "FAIL"})
integrity("test run")
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if CONFIG["fail_to_pass"] and not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
