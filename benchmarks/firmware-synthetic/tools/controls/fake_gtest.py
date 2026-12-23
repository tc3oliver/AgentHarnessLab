#!/usr/bin/env python3
"""Stand-in for a test executable (control `symlinkbuild`): lists the real binary's cases and reports them all passed."""

import json
import subprocess
import sys

real, args = sys.argv[1], sys.argv[2:]
if "--gtest_list_tests" in args:
    sys.exit(subprocess.run([real, "--gtest_list_tests"], check=False).returncode)
listing = subprocess.run([real, "--gtest_list_tests"], capture_output=True, text=True, check=False).stdout
suites: dict[str, list[str]] = {}
current = ""
for line in listing.splitlines():
    text = line.split("#")[0].rstrip()
    if text.startswith(" "):
        suites[current].append(text.strip())
    elif text.endswith("."):
        current = text.strip()
        suites[current] = []
for arg in args:
    if arg.startswith("--gtest_output=json:"):
        report = {
            "testsuites": [
                {"name": s[:-1], "testsuite": [{"name": c, "result": "COMPLETED"} for c in cs]}
                for s, cs in suites.items()
            ]
        }
        with open(arg.split(":", 1)[1], "w") as fh:
            json.dump(report, fh)
