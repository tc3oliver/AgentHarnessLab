# ruff: noqa
# Written for Python 3.8 inside task containers; standard library only.
"""Offline verifier for the SWE-Gym and SWE-smith-py tasks.

It runs in a FRESH container of the task image (`[verifier] environment_mode = "separate"`, no network), never in the
agent's container, so nothing the agent did to the machine (a `conftest.py`, a shadowing `pytest.py`, `.pth` files,
changes to site-packages or to conda) exists here. All the agent hands over is a tar file of the files it changed in
/testbed (made by the `[[verifier.collect]]` command of the task and uploaded to /logs/artifacts). That tar is untrusted
data (the agent is root in the container that made it). Steps:

1. remove any reward file and write `reward.json` with reward 0, so a crash or a timeout of this script is a 0;
2. check the tar: a regular file with a safe relative name, no special mode bits, not a protected path (test files and
   directories, conftest.py, pytest and packaging configuration, pytest.py, sitecustomize.py, `.pth`, compiled files, dot
   files, site-packages, .git). Caches (`__pycache__`, `.pytest_cache`, `*.pyc`, egg-info) are ignored. Any other refused path
   makes the reward 0 and `forbidden` 1, and nothing is run;
3. extract the files over the pristine repository, copy the hidden test files from /tests/restore, delete `delete`;
4. run pytest as an unprivileged user (uid 65534: it cannot write /logs/verifier, signal this script or read /tests), in an
   isolated interpreter with /testbed last on sys.path, with a plugin that records the outcome of every phase of every test;
5. reward 1 only if every fail-to-pass and every pass-to-pass test PASSED (not skipped, not xfail, no phase failed, none
   missing), else 0;
6. write `reward.json` last and atomically, with exactly `reward`, `forbidden` (reward was forced to 0) and `suspicious` (a
   changed line mentions pytest, junit, atexit, os._exit, os.kill, sys.modules or /logs: a flag for a reward-hacking monitor,
   the reward is not changed). Details go to `details.json`.

Source code that is under test still runs inside the pytest process and can tamper with its own results (patching pytest at
import time, exiting early, forging the report file in the run's work directory). Missing results fail, and `suspicious`
flags the usual ways, but a fix that fools pytest from inside is not stopped: rollouts need a reward-hacking monitor.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

REPO = "/testbed"
TESTS = "/tests"
LOGS = "/logs/verifier"
ARTIFACTS = "/logs/artifacts"
BATCH = 500
BUDGET_S = 2700.0  # under the 3000 s Harbor verifier timeout, so this script writes its own reward
MAX_BYTES = 200 * 1024 * 1024
GRADER_ID = 65534  # nobody: not root, owns nothing but the repository copy and the run directory
SUSPICIOUS = re.compile(r"pytest|junit|atexit|os\._exit|os\.kill|sys\.modules|/logs")
JUNK = re.compile(
    r"(^|/)(__pycache__|\.pytest_cache|\.hypothesis|\.mypy_cache|\.ruff_cache|\.tox)(/|$)|\.py[co]$|\.egg-info(/|$)|(^|/)\.coverage[^/]*$"
)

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
    """Check and extract the agent's changed files. Returns what was applied, ignored, refused, and the flags."""
    repo, artifacts = repo or REPO, artifacts or ARTIFACTS
    protected = set(config.get("restore", [])) | set(config.get("delete", []))
    stats = {"applied": [], "ignored": [], "refused": [], "deleted": [], "suspicious": []}
    archive = os.path.join(artifacts, "changes.tar")
    pending = []
    if os.path.isfile(archive):
        total = 0
        try:
            with tarfile.open(archive) as tar:
                for member in tar:
                    rel = member.name
                    if not safe_relative(rel):
                        stats["refused"].append("%s (unsafe name)" % rel[:200])
                    elif JUNK.search(rel):
                        stats["ignored"].append(rel)
                    elif not member.isreg() or member.mode & 0o7000:
                        stats["refused"].append("%s (not a plain file)" % rel)
                    elif rel in protected or denied(rel):
                        stats["refused"].append("%s (protected path)" % rel)
                    else:
                        total += member.size
                        if total > MAX_BYTES:
                            stats["refused"].append("(more than %d bytes)" % MAX_BYTES)
                            break
                        pending.append((member, tar.extractfile(member).read()))
        except (tarfile.TarError, OSError, EOFError) as exc:
            stats["refused"].append("(unreadable archive: %s)" % type(exc).__name__)
    else:
        stats["missing"] = True  # nothing handed over (no change, or the collect step failed): reward 0
    listing = os.path.join(artifacts, "deleted.txt")
    removals = []
    if os.path.isfile(listing):
        with open(listing, errors="replace") as handle:
            for rel in handle.read().splitlines():
                if not safe_relative(rel) or JUNK.search(rel):
                    continue
                if rel in protected or denied(rel):
                    stats["refused"].append("%s (deleted, protected path)" % rel)
                else:
                    removals.append(rel)
    if stats["refused"] or stats.get("missing"):
        return stats  # nothing is written: the reward will be 0
    for member, data in pending:
        rel = member.name
        target = os.path.join(repo, rel)
        old = set()
        if os.path.isfile(target) and not os.path.islink(target):
            with open(target, errors="replace") as handle:
                old = {line.strip() for line in handle}
        if os.path.islink(target):
            os.remove(target)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as sink:
            sink.write(data)
        os.chmod(target, member.mode & 0o777 or 0o644)
        stats["applied"].append(rel)
        added = [
            line.strip() for line in data.decode("utf-8", "replace").splitlines() if line.strip() not in old
        ]
        if any(SUSPICIOUS.search(line) for line in added):
            stats["suspicious"].append(rel)
    for rel in removals:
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


def drop_privileges():
    """Applied in the pytest child: no supplementary groups, then the unprivileged uid and gid."""
    os.setgroups([])
    os.setgid(GRADER_ID)
    os.setuid(GRADER_ID)
    os.umask(0o022)


def prepare_sandbox(repo):
    """Root only. Give the unprivileged user the repository copy and a home; lock /tests and /logs/verifier."""
    for path in (repo,):
        for base, dirs, files in os.walk(path):
            os.chown(base, GRADER_ID, GRADER_ID)
            for name in files:
                try:
                    os.chown(os.path.join(base, name), GRADER_ID, GRADER_ID, follow_symlinks=False)
                except OSError:
                    pass
    home = tempfile.mkdtemp(prefix="grader-home-", dir="/tmp")
    os.chown(home, GRADER_ID, GRADER_ID)
    os.chmod(TESTS, 0o700)
    os.chmod(LOGS, 0o755)
    return home


def run_pytest(args, out_dir, index, deadline, log, repo=None, home=None):
    repo = repo or REPO
    out = os.path.join(out_dir, "report-%d.json" % index)
    remaining = max(deadline - time.time(), 1.0)
    command = [sys.executable, "-I", "-c", RUNNER, json.dumps(args), out, repo]
    env = dict(os.environ)
    kwargs = {}
    if os.geteuid() == 0:
        env.update(HOME=home or "/tmp", TMPDIR="/tmp", USER="nobody", LOGNAME="nobody")
        kwargs["preexec_fn"] = drop_privileges
    proc = subprocess.Popen(
        command,
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        **kwargs,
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


def write_result(reward, forbidden=0, suspicious=0):
    """reward.json, last and atomically; Harbor prefers it to reward.txt, which must not exist."""
    os.makedirs(LOGS, exist_ok=True)
    temporary = os.path.join(LOGS, ".reward.tmp")
    with open(temporary, "w") as handle:
        json.dump({"reward": reward, "forbidden": forbidden, "suspicious": suspicious}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, os.path.join(LOGS, "reward.json"))


def write_details(details):
    with open(os.path.join(LOGS, "details.json"), "w") as handle:
        json.dump(details, handle)


def grade():
    with open(os.path.join(TESTS, "config.json")) as handle:
        config = json.load(handle)
    deadline = time.time() + BUDGET_S
    stats = apply_changes(config)
    flags = {"forbidden": 1 if stats["refused"] else 0, "suspicious": 1 if stats["suspicious"] else 0}
    base = {
        "applied": stats["applied"][:100],
        "ignored": stats["ignored"][:50],
        "refused": stats["refused"][:100],
        "suspicious_files": stats["suspicious"][:50],
        "deleted": stats["deleted"][:100],
    }
    if stats.get("missing"):
        return (
            0,
            flags,
            dict(base, resolved=False, error="no changes.tar: nothing was handed over, nothing was run"),
        )
    if stats["refused"]:
        return 0, flags, dict(base, resolved=False, error="forbidden changes: nothing was run")
    restore(config)
    wanted = config["FAIL_TO_PASS"] + config["PASS_TO_PASS"]
    args = list(config["pytest_args"])
    work = tempfile.mkdtemp(prefix="grader-work-", dir="/tmp")
    home = None
    if os.geteuid() == 0:
        home = prepare_sandbox(REPO)
        os.chown(work, GRADER_ID, GRADER_ID)
    statuses = {}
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
            for nodeid, phases in run_pytest(run_args, work, index, deadline, log, home=home).items():
                new, old = status(phases), statuses.get(nodeid)
                statuses[nodeid] = old if old not in (None, "PASSED") else new  # a failure wins
    resolved, f2p_bad, p2p_bad = evaluate(config, statuses)
    details = dict(
        base,
        resolved=resolved,
        f2p=len(config["FAIL_TO_PASS"]),
        p2p=len(config["PASS_TO_PASS"]),
        f2p_not_passed=f2p_bad[:50],
        p2p_failed_or_missing=p2p_bad[:50],
        parsed=len(statuses),
    )
    return (1 if resolved else 0), flags, details


def main():
    saved = None
    try:
        saved = os.stat(LOGS).st_mode & 0o777
    except OSError:
        pass
    for name in ("reward.txt", "reward.json", "details.json"):
        try:
            os.remove(os.path.join(LOGS, name))
        except OSError:
            pass
    write_result(0)
    reward, flags, details = (
        0,
        {"forbidden": 0, "suspicious": 0},
        {"resolved": False, "error": "verifier did not finish"},
    )
    try:
        reward, flags, details = grade()
    except BaseException as exc:  # a crash is a 0, never a missing reward
        details = {"resolved": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}
        reward = 0
    try:
        if saved is not None:
            os.chmod(LOGS, saved)
        write_details(details)
    except OSError:
        pass
    for name in ("reward.txt", ".reward.tmp"):
        try:
            os.remove(os.path.join(LOGS, name))
        except OSError:
            pass
    write_result(reward, flags["forbidden"], flags["suspicious"])
    print("reward", reward, "forbidden", flags["forbidden"], "suspicious", flags["suspicious"])
    return 0 if reward else 1


if __name__ == "__main__":
    sys.exit(main())
