#!/bin/bash
# usage: mutation_control.sh GENERATED_TASK_DIR 'shell commands that apply a deliberately wrong fix in /app'
# Applies the mutation in the task image (no gold patch) and runs the verifier. A mutation that makes the
# fail-to-pass tests pass while breaking behaviour must still score 0.0 because of pass-to-pass tests.
set -uo pipefail
T=$(cd "$1" && pwd); IMG=fwbench-derive-$(basename "$T")
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests-src:ro" "$IMG" bash -c "
cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app && $2 && git add -A && git -c user.name=t -c user.email=t@example.invalid commit -qm mutation
python3 /tests/verify.py > /dev/null; python3 -c \"
import json; d = json.load(open('/logs/verifier/details.json'))
print(d['stage'], d['reward'], 'f2p_failed', len(d.get('fail_to_pass_failed', [])), 'p2p_failed', len(d.get('pass_to_pass_failed', [])), d.get('pass_to_pass_failed', [])[:2])\""
