# ruff: noqa
# Written for Python 3.8 inside task containers; standard library only.
"""Offline verifier for the SWE-Gym and SWE-smith-py tasks. Standard library only, Python 3.8 or later.

It runs inside the task container after the agent, from /tests (uploaded only at verification time):

1. copies the test files in /tests/restore over the repository (and deletes `delete`), so edits the agent made to
   them have no effect and the hidden tests exist only now;
2. runs pytest on the files that hold the fail-to-pass and pass-to-pass tests;
3. gives reward 1 only if every fail-to-pass test passed and no pass-to-pass test failed or went missing.

Nothing here needs the network, git or the history of the repository.
"""

import json
import os
import re
import shutil
import subprocess
import sys

REPO = "/testbed"
TESTS = "/tests"
LOGS = "/logs/verifier"
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
STATUS = "PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS"
VERBOSE = re.compile(r"^(?P<id>\S.*?) (?P<st>%s)(?: +\[ *\d+%%\])?\s*$" % STATUS)
SUMMARY = re.compile(r"^(?P<st>%s) (?P<id>\S.*?)(?: - .*)?$" % STATUS)
OK = ("PASSED", "XPASS", "XFAIL")
BAD = ("FAILED", "ERROR")
BATCH = 500


def parse(text):
    seen = {}
    for raw in text.splitlines():
        line = ANSI.sub("", raw).strip()
        match = VERBOSE.match(line) or SUMMARY.match(line)
        if match:
            seen[match.group("id")] = match.group("st")
    return seen


def problematic(name):
    """Ids that pytest cannot select exactly: truncated parametrisation, or non-ASCII characters."""
    if "[" in name and not name.endswith("]"):
        return True
    try:
        name.encode("ascii")
    except UnicodeEncodeError:
        return True
    return False


def lookup(name, seen):
    """Status of an expected test, tolerant of truncated and non-ASCII ids like the SWE-Gym fork's parser."""
    if name in seen:
        return seen[name]
    if "[" in name and not name.endswith("]"):
        hits = [st for key, st in seen.items() if key.startswith(name)]
        if hits:
            return "FAILED" if any(h in BAD for h in hits) else hits[0]
    try:
        name.encode("ascii")
    except UnicodeEncodeError:
        base = name.split("[")[0]
        hits = [st for key, st in seen.items() if key.split("[")[0] == base]
        if hits:
            return "FAILED" if any(h in BAD for h in hits) else hits[0]
    return None


def restore(config):
    for rel in config.get("restore", []):
        target = os.path.join(REPO, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(TESTS, "restore", rel), target)
    for rel in config.get("delete", []):
        target = os.path.join(REPO, rel)
        if os.path.exists(target):
            os.remove(target)


def run(args, log):
    proc = subprocess.run(
        [sys.executable, "-m", "pytest"] + args,
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    text = proc.stdout.decode("utf-8", "replace")
    log.write(text + "\n")
    return text


def main():
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(TESTS, "config.json")) as handle:
        config = json.load(handle)
    f2p, p2p = config["FAIL_TO_PASS"], config["PASS_TO_PASS"]
    restore(config)
    wanted = f2p + p2p
    args = config["pytest_args"]
    seen = {}
    with open(os.path.join(LOGS, "test_output.log"), "w") as log:
        if config["selection"] == "ids":
            exact = [n for n in wanted if not problematic(n)]
            files = sorted({n.split("::")[0] for n in wanted if problematic(n)})
            for start in range(0, len(exact), BATCH):
                seen.update(parse(run(args + exact[start : start + BATCH], log)))
            if files:
                seen.update(parse(run(args + files, log)))
        elif config["selection"] == "files":
            files = sorted({n.split("::")[0] for n in wanted})
            seen.update(parse(run(args + files, log)))
        else:
            seen.update(parse(run(args, log)))
    missing_f2p = [n for n in f2p if lookup(n, seen) not in OK]
    bad_p2p = [
        n for n in p2p if lookup(n, seen) is None or lookup(n, seen) in BAD or lookup(n, seen) == "ERROR"
    ]
    resolved = bool(f2p) and not missing_f2p and not bad_p2p
    with open(os.path.join(LOGS, "details.json"), "w") as handle:
        json.dump(
            {
                "resolved": resolved,
                "f2p": len(f2p),
                "p2p": len(p2p),
                "f2p_not_passed": missing_f2p[:50],
                "p2p_failed_or_missing": bad_p2p[:50],
                "parsed": len(seen),
            },
            handle,
        )
    with open(os.path.join(LOGS, "reward.txt"), "w") as handle:
        handle.write("1\n" if resolved else "0\n")
    print(
        "resolved" if resolved else "not resolved", len(missing_f2p), "f2p missing,", len(bad_p2p), "p2p bad"
    )
    return 0 if resolved else 1


if __name__ == "__main__":
    sys.exit(main())
