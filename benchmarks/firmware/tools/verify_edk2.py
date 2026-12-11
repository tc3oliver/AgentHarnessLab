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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    return subprocess.run(
        ["bash", "-c", cmd], cwd=APP, capture_output=True, text=True, timeout=timeout, check=False, env=ENV
    )


# Replace every file under test_paths with the pristine base-commit copy kept in /tests (not in the agent's
# image), so test edits, committed or not, cannot survive. Source and build files stay as the agent left them.
test_re = [re.compile(p) for p in CONFIG["test_paths"]]
for root, dirs, files in os.walk(APP):
    dirs[:] = [d for d in dirs if d not in (".git", "Build", "Conf")]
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


def probe(binary: Path) -> tuple[list[str], dict[str, str]]:
    """GoogleTest binaries answer --gtest_list_tests with their cases. cmocka binaries (UnitTest framework)
    ignore the flag and run all their tests once: read `[ RUN ]`/`[ OK ]`/`[ FAILED ]` lines from that run."""
    try:
        proc = subprocess.run(
            [str(binary), "--gtest_list_tests"], cwd=APP, capture_output=True, text=True, env=ENV, timeout=300
        )
        out = proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = (
            (exc.stdout or b"").decode(errors="replace")
            if isinstance(exc.stdout, bytes)
            else exc.stdout or ""
        )
    if "[==========] Running" in out or "[ RUN      ]" in out:
        cmocka: dict[str, str] = {}
        for line in out.splitlines():
            m = re.match(r"\[ +(OK|FAILED) +\] (.+)$", line)
            if m and not re.match(r"\d+ test\(s\)", m.group(2)):
                name = f"{binary.name}::{m.group(2).strip()}"
                cmocka[name] = "FAIL" if m.group(1) == "FAILED" or cmocka.get(name) == "FAIL" else "OK"
        return [], cmocka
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
    binary, case = item
    key = f"{binary.name}::{case}"
    try:
        proc = subprocess.run(
            [str(binary), f"--gtest_filter={case}"],
            cwd=APP,
            capture_output=True,
            text=True,
            env=ENV,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return key, "FAIL"
    return key, "OK" if proc.returncode == 0 and "[  PASSED  ] 1 test" in proc.stdout else "FAIL"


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
