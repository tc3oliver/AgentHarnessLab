#!/bin/bash
# usage: tamper_gold.sh GENERATED_TASK_DIR TEST_FILE [empty|error|exit0]
# For tasks whose tests cannot run at base (the build needs the new API): apply the gold patch in the task image,
# then replace TEST_FILE with an emptied file, a `#error` file or a stand-in test that exits 0, commit, and run
# the verifier. Expected: emptied or `#error` -> 1.0 (the restore brought the real test back); exit0 -> 1.0 as well
# on gold, and the same stand-in on the unpatched tree must score 0.0 (run with mode nop-exit0).
set -uo pipefail
T=$(cd "$1" && pwd); IMG=fwbench-derive-$(basename "$T"); F=$2; MODE=${3:-empty}
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests-src:ro" -v "$T/solution:/solution:ro" "$IMG" bash -c "
cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app
[ '$MODE' != nop-exit0 ] && git apply /solution/gold.patch
case '$MODE' in
  empty) : > '$F' ;;
  error) echo '#error tampered' > '$F' ;;
  exit0|nop-exit0) printf 'int main(void)\n{\n\treturn 0;\n}\n' > '$F' ;;
esac
git add -A && git -c user.name=t -c user.email=t@example.invalid commit -qm tamper
python3 /tests/verify.py > /dev/null; python3 -c \"
import json; d = json.load(open('/logs/verifier/details.json'))
print('$MODE', d['stage'], d['reward'], 'f2p_failed', len(d.get('fail_to_pass_failed', [])), 'p2p_failed', len(d.get('pass_to_pass_failed', [])))\""
