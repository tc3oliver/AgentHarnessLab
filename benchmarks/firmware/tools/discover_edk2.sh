#!/bin/bash
# usage: discover_edk2.sh GENERATED_TASK_DIR
# Builds the task image, runs verify.py on base+test.patch and on base+gold+test.patch, and prints the
# GoogleTest cases that pass only with the gold patch (candidate fail_to_pass), as `binary::Suite.Case`.
# When base+test.patch does not build (new API in the tests) every gold-passing case is a candidate: pick the
# ones the test patch adds or changes.
set -uo pipefail
T=$(cd "$1" && pwd); IMG=fwbench-derive-$(basename "$T"); W=$(mktemp -d)
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
run() { docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests-src:ro" -v "$T/solution:/solution:ro" "$IMG" bash -c \
  "cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app && $1 python3 /tests/verify.py >/dev/null; cat /logs/verifier/details.json"; }
run "" > "$W/a.json"; run "git apply /solution/gold.patch &&" > "$W/b.json"
python3 - "$W" <<'PY'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{x}.json")) for x in "ab")
print("base+test stage:", a["stage"], "| gold+test stage:", b["stage"])
ok = lambda d: {n for n, r in d.get("suites", {}).items() if r == "OK"}  # noqa: E731
print("\n".join(sorted(ok(b) - ok(a))))
PY
