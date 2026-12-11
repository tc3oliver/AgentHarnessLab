"""Grade the EDK II tree in /app. Reward 1.0 only if every fail-to-pass GoogleTest case passes and every
pass-to-pass case still passes. Test files of the hidden patch are restored from the base commit first, so
edits to them are discarded. Every case runs in its own process (an ASan abort fails only that case).
Details go to /logs/verifier/details.json; `suites` maps `binary::Suite.Case` to OK or FAIL."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

APP = Path("/app")
CONFIG = json.loads(Path("/tests/config.json").read_text())
LOG = Path("/logs/verifier")
details: dict[str, object] = {"stage": "start"}
ENV = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0", "WORKSPACE": str(APP)}


def finish(reward: float, stage: str, **extra: object) -> None:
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
            env=ENV,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s")


# Test infrastructure the tests link against (UnitTestFrameworkPkg with its GoogleTest and cmocka submodules,
# mocks) is restored first from /tests, so it cannot be rewritten to make a test pass.
trusted_re = [re.compile(p) for p in CONFIG["trusted_paths"]]
for root, dirs, files in os.walk(APP):
    dirs[:] = [d for d in dirs if d != ".git" and not (Path(root) == APP and d in ("Build", "Conf"))]
    for name in files:
        rel = (Path(root) / name).relative_to(APP).as_posix()
        if any(rx.search(rel) for rx in trusted_re):
            (APP / rel).unlink()
with tarfile.open("/tests/base_trusted.tar.gz") as pristine:
    pristine.extractall(APP, filter="data")
# Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the agent's
# image), so test edits, committed or not, cannot survive. Source and build files stay as the agent left them.
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
for root, dirs, files in os.walk(APP):
    dirs[:] = [d for d in dirs if d != ".git" and not (Path(root) == APP and d in ("Build", "Conf"))]
    for name in files:
        rel = (Path(root) / name).relative_to(APP).as_posix()
        if any(rx.search(rel) for rx in test_re):
            (APP / rel).unlink()
with tarfile.open("/tests/base_tests.tar.gz") as pristine:
    pristine.extractall(APP, filter="data")
if (r := run("git apply /tests/test.patch", 120)).returncode != 0:
    finish(0.0, "test_patch_conflict", error=r.stderr[-800:])

run("rm -rf Build", 300)
if (
    r := run('make -C BaseTools/Source/C -j8 EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17"', 900)
).returncode != 0:
    finish(0.0, "basetools_failed", error=(r.stdout + r.stderr)[-1500:])
run(
    "rm -rf Conf/.cache; rm -f Conf/*.txt", 60
)  # edksetup regenerates them from the restored BaseTools templates
for dsc in CONFIG["dsc"]:
    # Old trees trip warnings of newer compilers; `no_werror` drops -Werror from the toolchain flags only.
    relax = " && sed -i 's/ -Werror//g' Conf/tools_def.txt" if CONFIG.get("no_werror") else ""
    cmd = f"source edksetup.sh >/dev/null{relax} && build -p {dsc} -a X64 -t GCC -b NOOPT -n 8"
    if (r := run(cmd, 2400)).returncode != 0:
        finish(0.0, "build_failed", dsc=dsc, error=(r.stdout + r.stderr)[-1800:])

binaries = sorted(
    p
    for p in (APP / "Build").glob("*/*/NOOPT_GCC/X64/*")
    if p.is_file() and os.access(p, os.X_OK) and p.read_bytes()[:4] == b"\x7fELF"
)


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
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "cmocka.xml"
        env = {**ENV, "CMOCKA_MESSAGE_OUTPUT": "XML", "CMOCKA_XML_FILE": str(xml)}
        try:
            proc = subprocess.run(
                [str(binary), "--gtest_list_tests"],
                cwd=APP,
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
            )
            out = proc.stdout
        except subprocess.TimeoutExpired:
            return [], {}
        if xml.exists():  # only cmocka honours CMOCKA_XML_FILE
            return [], cmocka_results(binary, xml)
    cases, suite = [], ""
    for line in out.splitlines():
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
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        try:
            proc = subprocess.run(
                [str(binary), f"--gtest_filter={case}", f"--gtest_output=json:{report}"],
                cwd=APP,
                capture_output=True,
                text=True,
                env=ENV,
                timeout=120,
            )
            data = json.loads(report.read_text())
            tests = [t for s in data["testsuites"] for t in s["testsuite"]]
        except (subprocess.TimeoutExpired, OSError, ValueError, KeyError):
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
with ThreadPoolExecutor(max_workers=8) as pool:
    results = dict(pool.map(run_case, work))
for _, cmocka in probed.values():
    results.update(cmocka)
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
