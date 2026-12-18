#!/bin/bash
# usage: tamper_control.sh GENERATED_TASK_DIR
# Commits emptied test files (every tracked file matching test_paths, plus an empty stand-in for each file the
# hidden patch adds) in the task image, then runs the verifier with no solution. Expected: reward 0.0 with real
# test output (stage graded, fail_to_pass failures), not test_patch_conflict and not 1.0. Also appends `#error`
# to the gtest and cmocka headers: the error must not show up (the test infrastructure is restored too).
set -uo pipefail
T=$(cd "$1" && pwd); IMG=fwbench-derive-$(basename "$T")
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests-src:ro" "$IMG" bash -c '
cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app
python3 - <<PY
import json, re, subprocess
cfg = json.load(open("/tests/config.json"))
rx = [re.compile(p) for p in cfg["test_paths"]]
for f in subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines():
    if any(r.search(f) for r in rx):
        open(f, "w").close()
for f in re.findall(r"^diff --git a/(\S+) b/", open("/tests/test.patch", errors="replace").read(), re.M):
    if any(r.search(f) for r in rx):
        import os; os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").close()
PY
for h in UnitTestFrameworkPkg/Library/GoogleTestLib/googletest/googletest/include/gtest/gtest.h UnitTestFrameworkPkg/Library/CmockaLib/cmocka/include/cmocka.h; do
  [ -f "$h" ] && echo "#error tampered" >> "$h"
done
git add -A && git -c user.name=t -c user.email=t@example.invalid commit -qm tamper
python3 /tests/verify.py > /dev/null; python3 -c "
import json; d = json.load(open(\"/logs/verifier/details.json\"))
print(d[\"stage\"], d[\"reward\"], \"tampered_infra_survived\", \"tampered\" in d.get(\"error\", \"\"), \"f2p_failed\", len(d.get(\"fail_to_pass_failed\", [])), \"suites\", len(d.get(\"suites\", {})))"'
