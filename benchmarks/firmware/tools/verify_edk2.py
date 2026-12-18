# ruff: noqa: E501
"""Grade the EDK II tree in /app. Reward 1.0 only if every fail-to-pass GoogleTest case passes and every
pass-to-pass case still passes. Test files of the hidden patch are restored from the base commit first, so
edits to them are discarded. Every case runs in its own process (an ASan abort fails only that case).
Details go to /logs/verifier/details.json; `suites` maps `binary::Suite.Case` to OK or FAIL."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
        dirs[:] = [d for d in dirs if d != ".git"]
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
# In-tree build output of an honest agent (ignored files) is dropped: the verifier builds out of tree.
if (
    run(
        "GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -c core.fsmonitor=false"
        " -c core.hooksPath=/dev/null -c safe.directory='*' clean -fdXq",
        300,
    ).returncode
    != 0
):
    finish(0.0, "env_error", error="cannot clean ignored files")
if tampered := protected.find_tampering(APP, base_ref, CONFIG["protected"], test_re):
    finish(0.0, "tampered", tampered_paths=tampered[:50])

# Test infrastructure the tests link against (UnitTestFrameworkPkg with its GoogleTest and cmocka submodules,
# mocks, BaseTools) is restored first from /tests, so it cannot be rewritten to make a test pass; then the test
# files, so edits to either (committed or not) cannot survive. Source and build files stay as the agent left them.
restore(CONFIG["trusted_paths"], "/tests/base_trusted.tar.gz")
restore(CONFIG["test_paths"], "/tests/base_tests.tar.gz")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

# Directories the protected-path check skips (a local build) are removed before the build.
if run("rm -rf /app/Build /app/Build-* /app/build-* /app/twister-out* /app/Conf", 300).returncode != 0:
    finish(0.0, "tampered", error="cannot remove the local build directories")
if failed := protected.prepare_sandbox(APP, run):
    finish(0.0, "env_error", error=f"cannot prepare the build sandbox: {failed}")

# As root, from the restored (trusted) BaseTools only and with a clean environment: the host tools and the
# build configuration. Afterwards BaseTools/ and Conf/ are root-owned and read-only for the build user.
CLEAN = "env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/root LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 WORKSPACE=/app"
if (
    r := run(
        f"{CLEAN} bash -c 'make -C BaseTools/Source/C -j8 EXTRA_OPTFLAGS=-Wno-error CC=\"gcc -std=gnu17\"'",
        900,
    )
).returncode != 0:
    finish(0.0, "basetools_failed", error=(r.stdout + r.stderr)[-1500:])
relax = " && sed -i 's/ -Werror//g' Conf/tools_def.txt" if CONFIG.get("no_werror") else ""
# Old trees trip warnings of newer compilers; `no_werror` drops -Werror from the toolchain flags only.
if (
    r := run(f"{CLEAN} bash -c 'mkdir -p Conf && source edksetup.sh >/dev/null{relax}'", 300)
).returncode != 0:
    finish(0.0, "basetools_failed", error=(r.stdout + r.stderr)[-1500:])
if (
    r := run(
        f"mkdir Build Conf/.cache && touch Conf/.AutoGenIdFile.txt"
        f" && chown {protected.BUILD_USER} Build Conf/.cache Conf/BuildEnv.sh Conf/.AutoGenIdFile.txt"
        " && chmod -R go-w BaseTools Conf",
        60,
    )
).returncode != 0:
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
    "export WORKSPACE=/app PYTHONDONTWRITEBYTECODE=1 ASAN_OPTIONS=detect_leaks=0:abort_on_error=0; cd /app; "
)
for dsc in CONFIG["dsc"]:
    cmd = f"{ENVS}source edksetup.sh >/dev/null && build -p {dsc} -a X64 -t GCC -b NOOPT -n 8"
    if (r := run_build(cmd, 2400)).returncode != 0:
        finish(0.0, "build_failed", dsc=dsc, error=(r.stdout + r.stderr)[-1800:])
integrity("build")

binaries = sorted(
    p
    for p in (APP / "Build").glob("*/*/NOOPT_GCC/X64/*")
    if not p.is_symlink() and p.is_file() and os.access(p, os.X_OK) and p.read_bytes()[:4] == b"\x7fELF"
)
sealed = {p: protected.blob_sha(p) for p in binaries}  # the executables are fixed right after the build
report_dir = APP / "Build" / "fw-reports"
if run(f"mkdir {report_dir} && chown {protected.BUILD_USER} {report_dir}", 60).returncode != 0:
    finish(0.0, "env_error", error="cannot create the report directory")
counter = iter(range(10**9))


def trusted(binary: Path) -> bool:
    """Still the executable that was fixed after the build (an earlier test run could have replaced it)."""
    return not binary.is_symlink() and binary.is_file() and protected.blob_sha(binary) == sealed[binary]


def cmocka_results(binary: Path, xml: Path) -> dict[str, str]:
    """Per-test results from the XML file cmocka writes itself; stdout lines are not trusted."""
    try:  # one <testsuites> document is appended per suite, so wrap them
        text = re.sub(r"<\?xml[^>]*\?>", "", xml.read_text(errors="replace"))
        root = ElementTree.fromstring(f"<all>{text}</all>")  # noqa: S314
    except (OSError, ElementTree.ParseError):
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
    xml = report_dir / f"{next(counter)}.xml"
    proc = run_build(
        f"{ENVS}CMOCKA_MESSAGE_OUTPUT=XML CMOCKA_XML_FILE={xml} {binary} --gtest_list_tests", 300
    )
    if xml.exists():  # only cmocka honours CMOCKA_XML_FILE
        return [], cmocka_results(binary, xml)
    cases, suite = [], ""
    for line in proc.stdout.splitlines():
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
    report = report_dir / f"{next(counter)}.json"
    proc = run_build(f"{ENVS}{binary} --gtest_filter='{case}' --gtest_output=json:{report}", 120)
    try:
        data = json.loads(report.read_text())
        tests = [t for s in data["testsuites"] for t in s["testsuite"]]
    except (OSError, ValueError, KeyError):
        return key, "FAIL"
    ok = (
        proc.returncode == 0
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
    1.0 if not p2p_bad and not f2p_bad else 0.0,
    "graded",
    fail_to_pass_failed=f2p_bad,
    pass_to_pass_failed=p2p_bad,
)
