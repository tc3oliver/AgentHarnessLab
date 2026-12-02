# ruff: noqa
# Written for Python 3.8 inside task containers; standard library only.
"""Offline verifier for the SWE-Gym and SWE-smith-py tasks.

It runs in a FRESH container of the task image (`[verifier] environment_mode = "separate"`, no network), never in the
agent's container, so nothing the agent did to the machine (a `conftest.py`, a shadowing `pytest.py`, `.pth` files,
changes to site-packages or to conda) exists here. All the agent hands over is a tar file of the files it changed in
/testbed (made by the `[[verifier.collect]]` command of the task and uploaded to /logs/artifacts). Steps:

1. write reward 0 first, so a crash or a timeout of this script is a 0, not a missing reward;
2. extract the changed files over the pristine repository, except paths that could change how the tests are run or
   judged (test directories, conftest.py, pytest and packaging configuration, `.pth`, compiled files, ...);
3. copy the hidden test files in /tests/restore over the repository and delete `delete`;
4. run pytest (isolated interpreter, /testbed last on sys.path) on the fail-to-pass and pass-to-pass tests with a plugin that
   records the outcome of every phase of every test;
5. reward 1 only if every fail-to-pass and every pass-to-pass test PASSED (not skipped, not xfail) and none failed in any phase.

Source code that is under test runs inside the pytest process and could still tamper with its own results: an in-repository fix
that detects pytest is not stopped by this script, and rollouts need a reward-hacking monitor (see docs/DATASETS.md).
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

REPO = "/testbed"
TESTS = "/tests"
LOGS = "/logs/verifier"
ARTIFACTS = "/logs/artifacts"
BATCH = 500
BUDGET_S = 2700.0  # under the 3000 s Harbor verifier timeout, so this script writes its own reward
MAX_BYTES = 200 * 1024 * 1024

DENY_NAMES = {
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "setup.py",
    "pytest.py",
    "py.py",
    "sitecustomize.py",
    "usercustomize.py",
    ".coveragerc",
    "noxfile.py",
    "Makefile",
}
DENY_PARTS = {
    "tests",
    "test",
    "testing",
    "_testing",
    "__tests__",
    "__pycache__",
    ".git",
    ".pytest_cache",
    "_pytest",
    "pluggy",
    "site-packages",
    ".tox",
    ".nox",
    ".venv",
    "venv",
}
DENY_SUFFIXES = (".pth", ".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib", ".egg-link", ".whl")

RUNNER = r"""
import json, sys
sys.path.append(sys.argv[3])
import pytest

class Report:
    def __init__(self):
        self.phases = {}
    def pytest_runtest_logreport(self, report):
        entry = self.phases.setdefault(report.nodeid, {})
        entry[report.when] = [report.outcome, bool(getattr(report, "wasxfail", None) is not None)]
    def pytest_collectreport(self, report):
        if report.failed:
            self.phases.setdefault(report.nodeid, {})["collect"] = ["failed", False]

plugin = Report()
try:
    code = pytest.main(json.loads(sys.argv[1]), plugins=[plugin])
except BaseException:  # a plugin failing in pytest_unconfigure (pytest-snail does) must not lose the results
    import traceback
    traceback.print_exc()
    code = 3
with open(sys.argv[2], "w") as handle:
    json.dump(plugin.phases, handle)
sys.exit(int(code))
"""


def denied(rel):
    """True if a file the agent shipped must not be put in the repository."""
    parts = rel.split("/")
    name = parts[-1]
    if name in DENY_NAMES or name.startswith("test_") or name.endswith(("_test.py", "_tests.py")):
        return True
    if any(part in DENY_PARTS for part in parts[:-1]):
        return True
    if name.endswith(DENY_SUFFIXES) or name.startswith("."):
        return True
    return False


def safe_relative(name):
    if not name or name.startswith("/") or "\\" in name:
        return False
    parts = name.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def apply_changes(config, repo=None, artifacts=None):
    """Extract the agent's changed files over the pristine repository. Returns what was applied and what was refused."""
    repo, artifacts = repo or REPO, artifacts or ARTIFACTS
    protected = set(config.get("restore", [])) | set(config.get("delete", []))
    stats = {"applied": [], "refused": [], "deleted": []}
    archive = os.path.join(artifacts, "changes.tar")
    if os.path.isfile(archive):
        total = 0
        try:
            with tarfile.open(archive) as tar:
                for member in tar:
                    rel = member.name
                    if not member.isreg() or not safe_relative(rel) or rel in protected or denied(rel):
                        stats["refused"].append(rel)
                        continue
                    total += member.size
                    if total > MAX_BYTES:
                        stats["refused"].append("(more than %d bytes: stopped)" % MAX_BYTES)
                        break
                    target = os.path.join(repo, rel)
                    if os.path.islink(target):
                        os.remove(target)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with tar.extractfile(member) as source, open(target, "wb") as sink:
                        shutil.copyfileobj(source, sink)
                    os.chmod(target, member.mode & 0o777 or 0o644)
                    stats["applied"].append(rel)
        except (tarfile.TarError, OSError, EOFError) as exc:
            stats["refused"].append("(unreadable archive: %s)" % type(exc).__name__)
    listing = os.path.join(artifacts, "deleted.txt")
    if os.path.isfile(listing):
        with open(listing, errors="replace") as handle:
            for rel in handle.read().splitlines():
                if safe_relative(rel) and rel not in protected and not denied(rel):
                    target = os.path.join(repo, rel)
                    if os.path.isfile(target) and not os.path.islink(target):
                        os.remove(target)
                        stats["deleted"].append(rel)
    return stats


def restore(config, repo=None, tests=None):
    repo, tests = repo or REPO, tests or TESTS
    for rel in config.get("restore", []):
        target = os.path.join(repo, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(tests, "restore", rel), target)
    for rel in config.get("delete", []):
        target = os.path.join(repo, rel)
        if os.path.exists(target):
            os.remove(target)


def problematic(name):
    """Ids that pytest cannot select exactly: truncated parametrisation, or non-ASCII characters."""
    if "[" in name and not name.endswith("]"):
        return True
    try:
        name.encode("ascii")
    except UnicodeEncodeError:
        return True
    return False


def status(phases):
    """PASSED only if setup, call and teardown ran and none failed, was skipped or was an xfail."""
    if not phases:
        return None
    outcomes = [outcome for outcome, _ in phases.values()]
    if "failed" in outcomes:
        return "FAILED"
    if any(xfail for _, xfail in phases.values()):
        return "XFAIL"
    if "skipped" in outcomes:
        return "SKIPPED"
    if "call" in phases and phases["call"][0] == "passed":
        return "PASSED"
    return "SKIPPED"


def lookup(name, results):
    """Status of an expected test, tolerant of truncated and non-ASCII ids. Any non-PASSED match fails it."""
    if name in results:
        return results[name]
    hits = []
    if "[" in name and not name.endswith("]"):
        hits = [st for key, st in results.items() if key.startswith(name)]
    else:
        try:
            name.encode("ascii")
        except UnicodeEncodeError:
            base = name.split("[")[0]
            hits = [st for key, st in results.items() if key.split("[")[0] == base]
    if not hits:
        return None
    return "PASSED" if all(h == "PASSED" for h in hits) else next(h for h in hits if h != "PASSED")


def run_pytest(args, out_dir, index, deadline, log, repo=None):
    repo = repo or REPO
    out = os.path.join(out_dir, "report-%d.json" % index)
    remaining = max(deadline - time.time(), 1.0)
    command = [sys.executable, "-I", "-c", RUNNER, json.dumps(args), out, repo]
    proc = subprocess.Popen(
        command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        output, _ = proc.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        output, _ = proc.communicate()
        log.write(output.decode("utf-8", "replace") + "\n[verifier] timed out\n")
        return {}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # leftovers of the test run
        except OSError:
            pass
    log.write(output.decode("utf-8", "replace") + "\n")
    try:
        with open(out) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def evaluate(config, results):
    f2p, p2p = config["FAIL_TO_PASS"], config["PASS_TO_PASS"]
    f2p_bad = [n for n in f2p if lookup(n, results) != "PASSED"]
    p2p_bad = [n for n in p2p if lookup(n, results) != "PASSED"]
    return bool(f2p) and not f2p_bad and not p2p_bad, f2p_bad, p2p_bad


def write_reward(value):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "reward.txt"), "w") as handle:
        handle.write("%d\n" % value)


def write_details(details):
    with open(os.path.join(LOGS, "details.json"), "w") as handle:
        json.dump(details, handle)


def grade():
    with open(os.path.join(TESTS, "config.json")) as handle:
        config = json.load(handle)
    deadline = time.time() + BUDGET_S
    stats = apply_changes(config)
    restore(config)
    wanted = config["FAIL_TO_PASS"] + config["PASS_TO_PASS"]
    args = list(config["pytest_args"])
    work = os.path.join(LOGS, "work")
    os.makedirs(work, exist_ok=True)
    statuses = {}
    runs = []
    if config["selection"] == "ids":
        exact = [n for n in wanted if not problematic(n)]
        files = sorted({n.split("::")[0] for n in wanted if problematic(n)})
        runs = [args + exact[i : i + BATCH] for i in range(0, len(exact), BATCH)]
        if files:
            runs.append(args + files)
    elif config["selection"] == "files":
        runs = [args + sorted({n.split("::")[0] for n in wanted})]
    else:
        runs = [args]
    with open(os.path.join(LOGS, "test_output.log"), "w") as log:
        for index, run_args in enumerate(runs):
            for nodeid, phases in run_pytest(run_args, work, index, deadline, log).items():
                new, old = status(phases), statuses.get(nodeid)
                statuses[nodeid] = old if old not in (None, "PASSED") else new  # a failure wins
    resolved, f2p_bad, p2p_bad = evaluate(config, statuses)
    write_details(
        {
            "resolved": resolved,
            "f2p": len(config["FAIL_TO_PASS"]),
            "p2p": len(config["PASS_TO_PASS"]),
            "f2p_not_passed": f2p_bad[:50],
            "p2p_failed_or_missing": p2p_bad[:50],
            "parsed": len(statuses),
            "applied": stats["applied"][:100],
            "refused": stats["refused"][:100],
            "deleted": stats["deleted"][:100],
        }
    )
    return resolved, f2p_bad, p2p_bad


def main():
    write_reward(0)
    write_details({"resolved": False, "error": "verifier did not finish"})
    try:
        resolved, f2p_bad, p2p_bad = grade()
    except BaseException as exc:  # a crash is a 0, never a missing reward
        write_details({"resolved": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])})
        print("verifier error", type(exc).__name__)
        return 1
    write_reward(1 if resolved else 0)
    print("resolved" if resolved else "not resolved", len(f2p_bad), "f2p bad,", len(p2p_bad), "p2p bad")
    return 0 if resolved else 1


if __name__ == "__main__":
    sys.exit(main())
