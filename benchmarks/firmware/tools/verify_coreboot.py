"""Grade the coreboot tree in /app. Reward 1.0 only if every fail-to-pass unit test passes and every
pass-to-pass test still passes. The test harness (`tests/`, the cmocka submodule) and the hidden test files
are restored from /tests before the hidden patch is applied. Each unit-test executable runs once and its
verdicts are read from the XML report cmocka writes, never from stdout. Details go to
/logs/verifier/details.json; `suites` maps `<test dir>::<test name>` to OK or FAIL."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

sys.dont_write_bytecode = True
TESTS = Path("/tests")
LOG = Path("/logs/verifier")
MANIFEST: dict[str, str] = {}  # sha256 of every other file shipped in /tests; filled in by make_task
EXPECTED_SELF = "verify.py"


def tests_problems() -> list[str]:
    """Standard library only. Harbor merges its upload into /tests instead of replacing it, so the agent can
    leave extra files there (a json.py, a __pycache__, a .pth): /tests must hold exactly the shipped files."""
    problems = []
    seen = set()
    for dirpath, dirnames, filenames in os.walk(TESTS):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            rel = path.relative_to(TESTS).as_posix()
            if path.is_symlink():
                problems.append(f"{rel} is a symlink")
            elif path.is_file() and rel != EXPECTED_SELF:
                seen.add(rel)
                if rel not in MANIFEST:
                    problems.append(f"{rel} is not a shipped file")
                elif hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST[rel]:
                    problems.append(f"{rel} was changed")
    problems += [f"{rel} is missing" for rel in sorted(MANIFEST.keys() - seen)]
    return problems


if bad_tests := tests_problems():  # nothing from /tests is imported or trusted before this passes
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / "reward.txt").write_text("0.0\n")
    (LOG / "details.json").write_text(
        json.dumps({"stage": "tampered", "reward": 0.0, "tests_dir": bad_tests[:20]})
    )
    raise SystemExit(0)


def load(name: str) -> Any:
    """Import a shipped helper by explicit path (the script directory is not on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, TESTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


meson_audit = load("meson_audit")
plan_rebuild = load("plan_rebuild")
protected = load("protected")

APP = Path("/app")
CONFIG = json.loads((TESTS / "config.json").read_text())
details: dict[str, object] = {"stage": "start"}


def finish(reward: float, stage: str, **extra: object) -> None:
    try:  # nothing the build user started may outlive this point: the reward is written as root, last
        protected.kill_after_step()
    except (RuntimeError, KeyError) as exc:
        reward, stage, extra = 0.0, "env_error", {"error": f"cannot stop the build user: {exc}"}
    details.update(stage=stage, reward=reward, **extra)
    (LOG / "reward.txt").write_text(f"{reward}\n")
    (LOG / "details.json").write_text(json.dumps(details, indent=2))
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
    rx = [re.compile(p) for p in regexes]
    for root, dirs, files in os.walk(APP):
        dirs[:] = [d for d in dirs if d != ".git" and not (Path(root) == APP and d == "build")]
        for name in files:
            rel = (Path(root) / name).relative_to(APP).as_posix()
            if any(r.search(rel) for r in rx):
                (APP / rel).unlink()
    with tarfile.open(tarball) as pristine:
        pristine.extractall(APP, filter="data")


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
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Restore the harness first, then the test files, so edits to either (committed or not) cannot survive.
restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run(["git", "apply", "/tests/test.patch"], 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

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
    if set(links) != {p.relative_to(APP).as_posix() for p in (APP / "build/tests/tests").rglob("run")}:
        finish(0.0, "tampered", step="rebuild", error="the test executables differ from the plan")
    compile_groups, link_groups, seal, rebuilt = [], [], {}, []
    for out, toks in links.items():
        objs = [t for t in toks if t.endswith(".o") and not t.startswith("-")]
        for obj in objs:
            src = compiles.get(obj)
            if src is not None and meson_audit.is_test_path(
                meson_audit.relpath(source_of(src), APP), test_re
            ):
                argvs = [
                    plan_rebuild.checked_argv(src),
                    plan_rebuild.checked_argv(["objcopy", obj + ".orig", obj]),
                ]
                if None in argvs:
                    finish(0.0, "tampered", step="rebuild", error=f"unsafe command for {obj}")
                compile_groups.append(argvs)
                rebuilt.append(obj)
            elif obj.startswith("build/tests/tests/"):
                seal[obj] = protected.blob_sha(APP / obj)
        link = [re.sub(r"(/app/)?build/tests/util/cmocka/src", f"{CMOCKA}/src", t) for t in toks]
        argv = plan_rebuild.checked_argv(link)
        if argv is None:
            finish(0.0, "tampered", step="rebuild", error=f"unsafe link command for {out}")
        link_groups.append([argv])
    for path in [*links, *rebuilt, *(f"{o}.orig" for o in rebuilt)]:
        (APP / path).unlink(missing_ok=True)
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


def cmocka_results(label: str, xml: Path) -> dict[str, str]:
    try:  # one <testsuites> document is appended per suite, so wrap them
        text = re.sub(r"<\?xml[^>]*\?>", "", xml.read_text(errors="replace"))
        root = ElementTree.fromstring(f"<all>{text}</all>")  # noqa: S314
    except (OSError, ElementTree.ParseError):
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
xml_dir = APP / "build" / "fw-xml"
if (
    run(["mkdir", str(xml_dir)], 60).returncode != 0
    or run(["chown", protected.BUILD_USER, str(xml_dir)], 60).returncode != 0
):
    finish(0.0, "env_error", error="cannot create the report directory")
# From here on nothing the build user runs can add or replace a file in build/ (an object, a test binary, a
# library found through $ORIGIN): root-owned and read-only; only the report directory stays writable.
try:
    meson_audit.lock_tree(APP / "build", skip=("fw-xml",))
except OSError as exc:
    finish(0.0, "env_error", error=f"cannot lock the build dir: {exc}")
for number, binary in enumerate(binaries):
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
    xml = xml_dir / f"{number}.xml"
    run_build(f"cd {APP} && CMOCKA_MESSAGE_OUTPUT=XML CMOCKA_XML_FILE={xml} {binary}", 300)
    results.update(cmocka_results(label, xml))
integrity("test run")
details["binaries"] = [b.parent.relative_to(base).as_posix() for b in binaries]
details["suites"] = dict(sorted(results.items()))
p2p_bad = [n for n in CONFIG["pass_to_pass"] if results.get(n) != "OK"]
f2p_bad = [n for n in CONFIG["fail_to_pass"] if results.get(n) != "OK"]
finish(
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
