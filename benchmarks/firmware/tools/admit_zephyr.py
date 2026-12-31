# ruff: noqa: E501
"""Admission run for Zephyr candidates (stack zephyr-native-sim).

    python admit_zephyr.py CLONE WORK_DIR [--limit N] [--jobs 4] [--since 2025-07-01] [--only SHA ...]

Candidates are non-merge commits on the clone's HEAD since `--since` that change at least one file under
tests/ and one to ten non-test C/C++ files. They are taken in sha256 order of the full commit id (fixed
before anything is run, independent of any model result). For each candidate the base tree plus the commit's
test changes (base) and the commit itself (gold) are run three times with twister on native_sim inside the
task image's toolchain (4 CPUs, 12 GiB). Every candidate gets a JSON record in WORK_DIR/admission with the
verdict, so rejected candidates keep their reason. F2P: executed and `failed` at base in all 3 runs, `passed`
at gold in all 3. P2P: `passed` in all 6 runs. Test cases whose status differs between runs are excluded.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from make_edk2_task import STACKS, UBUNTU

IMAGE = "ahl-zephyr-admit"
TEST = re.compile(
    r"(^|/)(tests?|unittests?|UnitTest|ut|gtest)(/|$)|(^|/)test_[^/]*$|_test\.(c|cc|cpp)$|Tests?\.(c|cpp)$",
    re.I,
)
SRC = re.compile(r"\.(c|cc|cpp|cxx|h|hh|hpp)$")
YAMLS = ("testcase.yaml", "tests.yaml")
MODULE_HINT = re.compile(
    r"(?<!cmake)/modules/(?!kconfig|zephyr_|kernel|extensions)[a-z_]+/|mbedtls|PSA_|\bhal_[a-z0-9_]+|tf-psa|ZEPHYR_[A-Z0-9_]+_MODULE_DIR"
)
RUNS = 3


def sh(*args: str, **kw) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, errors="replace", **kw)


def build_image() -> None:
    st = STACKS["zephyr-native-sim"]
    docker = f"FROM {UBUNTU}\nENV DEBIAN_FRONTEND=noninteractive\nRUN apt-get update && apt-get install -y --no-install-recommends {st['apt']} && rm -rf /var/lib/apt/lists/*\n{st['pre']}"
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-"], input=docker, text=True, check=True)


def candidates(clone: Path, since: str) -> list[dict]:
    out = sh(
        "git",
        "-C",
        str(clone),
        "log",
        "--no-merges",
        f"--since={since}",
        "--name-only",
        "--format=@@%H%x09%cs%x09%s",
        "HEAD",
    ).stdout
    found = []
    for block in out.split("@@")[1:]:
        head, *files = [x for x in block.splitlines() if x]
        sha, date, subject = [*head.split("\t", 2), "", ""][:3]
        tests = [f for f in files if TEST.search(f)]
        src = [f for f in files if SRC.search(f) and not TEST.search(f)]
        if any(f.startswith("tests/") for f in tests) and 1 <= len(src) <= 10:
            found.append({"sha": sha, "date": date, "subject": subject, "src": src, "tests": tests})
    return sorted(found, key=lambda c: hashlib.sha256(c["sha"].encode()).hexdigest())


def test_dirs(clone: Path, sha: str, tests: list[str]) -> list[str]:
    dirs: set[str] = set()
    for f in tests:
        d = str(Path(f).parent)
        while d.startswith("tests/") or d == "tests":
            if any(
                sh("git", "-C", str(clone), "cat-file", "-e", f"{sha}:{d}/{y}").returncode == 0 for y in YAMLS
            ):
                dirs.add(d)
                break
            d = str(Path(d).parent)
    return sorted(d for d in dirs if d != "tests")


def twister(tree: Path, out: Path, dirs: list[str]) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    targets = " ".join(f"-T {d}" for d in dirs)
    cmd = f"git init -q . 2>/dev/null; git add VERSION; ZEPHYR_BASE=/z timeout 1500 python3 scripts/twister {targets} -p native_sim -j4 --outdir /o/twister-out > /o/tw.log 2>&1; true"
    sh(
        "docker",
        "run",
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "--cpus",
        "4",
        "-m",
        "12g",
        "-v",
        f"{tree}:/z",
        "-v",
        f"{out}:/o",
        "-w",
        "/z",
        IMAGE,
        "sh",
        "-c",
        cmd,
    )
    res: dict[str, str] = {}
    try:
        for suite in json.loads(
            (out / "twister.json").read_text()
            if (out / "twister.json").exists()
            else (out / "twister-out/twister.json").read_text()
        )["testsuites"]:
            for case in suite["testcases"]:
                res[case["identifier"]] = str(case.get("status"))
    except (OSError, ValueError, KeyError):
        pass
    log = (out / "tw.log").read_text(errors="replace") if (out / "tw.log").exists() else ""
    return {"cases": res, "log": log}


def why_no_pass(run: dict, out: Path) -> str:
    log, cases = run["log"], run["cases"]
    builds = "".join(p.read_text(errors="replace") for p in out.rglob("build.log"))
    if "can't load" in log or "ConfigurationError" in log:
        return "invalid testcase.yaml at gold"
    if "by static filter" in log and not cases and "configurations filtered" in log:
        return "not runnable on native_sim (filtered by platform_allow or depends_on)"
    if any(v == "failed" for v in cases.values()):
        return "fails at gold"
    if re.search(r"[1-9]\d* built \(not run\)", log) and "Build failure" not in log:
        return "build-only test (no test case executes on native_sim)"
    if "Build failure" in log or "CMake build failure" in log or "error" in set(cases.values()):
        return (
            "needs west modules (Kconfig/build refers to modules/ or module dirs)"
            if MODULE_HINT.search(builds)
            else "build error at gold (not a module)"
        )
    return "no test case executed at gold"


def admit(clone: Path, work: Path, c: dict) -> dict:
    sha = c["sha"]
    rec = {k: c[k] for k in ("sha", "date", "subject", "src", "tests")}
    base_dir, gold_dir = work / "trees" / f"{sha[:8]}-base", work / "trees" / f"{sha[:8]}-gold"
    try:
        trusted = [re.compile(p) for p in STACKS["zephyr-native-sim"]["trusted"]]
        if any(r.search(f) for f in c["src"] + c["tests"] for r in trusted):
            return rec | {
                "verdict": "rejected",
                "reason": "gold touches a trusted path (test framework or twister)",
            }
        dirs = test_dirs(clone, sha, c["tests"])
        rec["test_dirs"] = dirs
        if not dirs:
            return rec | {
                "verdict": "rejected",
                "reason": "no twister test directory (bsim, build_all or helper files only)",
            }
        for d in (base_dir, gold_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        subprocess.run(f"git -C {clone} archive {sha}^ | tar -x -C {base_dir}", shell=True, check=True)
        shutil.copytree(base_dir, gold_dir, dirs_exist_ok=True, symlinks=True)
        diff = sh("git", "-C", str(clone), "diff", "--binary", "--full-index", f"{sha}^", sha).stdout
        tdiff = sh(
            "git", "-C", str(clone), "diff", "--binary", "--full-index", f"{sha}^", sha, "--", "tests"
        ).stdout
        for d, p in ((gold_dir, diff), (base_dir, tdiff)):
            r = subprocess.run(["git", "apply", "-"], input=p, text=True, cwd=d, capture_output=True)
            if r.returncode:
                return rec | {"verdict": "rejected", "reason": "patch does not apply: " + r.stderr[-200:]}
        g1 = twister(gold_dir, work / "out" / f"{sha[:8]}-gold-1", dirs)
        if not any(v == "passed" for v in g1["cases"].values()):
            return rec | {
                "verdict": "rejected",
                "reason": why_no_pass(g1, work / "out" / f"{sha[:8]}-gold-1"),
            }
        b1 = twister(base_dir, work / "out" / f"{sha[:8]}-base-1", dirs)
        if not any(v == "failed" and g1["cases"].get(k) == "passed" for k, v in b1["cases"].items()):
            built = bool(b1["cases"]) and any(v == "passed" for v in b1["cases"].values())
            why = (
                "no test case executed and failed at base (build error or all blocked at base)"
                if not built
                else "no test case fails at base (tests do not detect the fix)"
            )
            if built and not any(v != "passed" for v in b1["cases"].values()):
                why = "no test case fails at base (tests do not detect the fix)"
            return rec | {
                "verdict": "rejected",
                "reason": why,
                "base_status": sorted(set(b1["cases"].values())),
            }
        golds, bases = [g1["cases"]], [b1["cases"]]
        for i in range(2, RUNS + 1):
            golds.append(twister(gold_dir, work / "out" / f"{sha[:8]}-gold-{i}", dirs)["cases"])
            bases.append(twister(base_dir, work / "out" / f"{sha[:8]}-base-{i}", dirs)["cases"])
        names = set().union(*golds)
        f2p = sorted(
            n
            for n in names
            if all(g.get(n) == "passed" for g in golds) and all(b.get(n) == "failed" for b in bases)
        )
        p2p = sorted(
            n
            for n in names
            if all(g.get(n) == "passed" for g in golds) and all(b.get(n) == "passed" for b in bases)
        )
        unstable = sorted(
            n
            for n in names | set().union(*bases)
            if len({r.get(n) for r in golds}) > 1 or len({r.get(n) for r in bases}) > 1
        )
        rec |= {"f2p": f2p, "p2p": p2p, "unstable": unstable}
        if not f2p:
            return rec | {"verdict": "rejected", "reason": "no stable fail-to-pass test case (3 runs)"}
        return rec | {"verdict": "admitted"}
    finally:
        for d in (base_dir, gold_dir):
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clone", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--limit", type=int, default=10, help="stop after this many admitted candidates")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--since", default="2025-07-01")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.work = a.work.resolve()
    adm = a.work / "admission"
    adm.mkdir(parents=True, exist_ok=True)
    build_image()
    todo = [c for c in candidates(a.clone, a.since) if not a.only or c["sha"].startswith(tuple(a.only))]
    admitted = sum(1 for p in adm.glob("*.json") if json.loads(p.read_text())["verdict"] == "admitted")
    print(f"{len(todo)} candidates, {admitted} already admitted", flush=True)
    todo = [c for c in todo if not (adm / f"{c['sha'][:12]}.json").exists()]
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        pending: list[cf.Future] = []
        it = iter(todo)
        while True:
            while len(pending) < a.jobs and admitted + sum(1 for _ in ()) < a.limit:
                c = next(it, None)
                if c is None:
                    break
                pending.append(pool.submit(admit, a.clone, a.work, c))
            if not pending:
                break
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in done:
                pending.remove(f)
                rec = f.result()
                (adm / f"{rec['sha'][:12]}.json").write_text(json.dumps(rec, indent=1))
                admitted += rec["verdict"] == "admitted"
                print(
                    rec["sha"][:12],
                    rec["verdict"],
                    rec.get("reason", f"F2P {len(rec.get('f2p', []))} P2P {len(rec.get('p2p', []))}"),
                    flush=True,
                )


if __name__ == "__main__":
    sys.exit(main())
