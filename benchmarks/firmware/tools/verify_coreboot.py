"""Grade the coreboot tree in /app. Reward 1.0 only if every fail-to-pass unit test passes and every
pass-to-pass test still passes. The test harness (`tests/`, the cmocka submodule) and the hidden test files
are restored from /tests before the hidden patch is applied. Each unit-test executable runs once and its
verdicts are read from the XML report cmocka writes, never from stdout. Details go to
/logs/verifier/details.json; `suites` maps `<test dir>::<test name>` to OK or FAIL."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meson_audit
import plan_rebuild
import protected

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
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


def run(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["bash", "-c", cmd],
            cwd=APP,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s")


def run_build(cmd: str, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run repository code (build, tests) as the unprivileged build user, then stop everything that user left
    running (a daemon could restore a file, swap a binary or rewrite the reward later)."""
    result = run(protected.build_command(cmd), timeout)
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
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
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
if (
    r := run(
        f"rm -rf {CMOCKA} && mkdir -p {CMOCKA} && cd {CMOCKA} && env -i PATH=/usr/bin:/bin HOME=/root"
        " sh -c 'cmake /app/3rdparty/cmocka >/dev/null && make -j8 >/dev/null'",
        900,
    )
).returncode != 0:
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
    run("find /app/build -name '*.d' -delete", 300)  # no stale rule can be pulled into the plan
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
if run(f"mkdir {xml_dir} && chown {protected.BUILD_USER} {xml_dir}", 60).returncode != 0:
    finish(0.0, "env_error", error="cannot create the report directory")
for number, binary in enumerate(binaries):
    label = binary.parent.relative_to(base).as_posix()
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
