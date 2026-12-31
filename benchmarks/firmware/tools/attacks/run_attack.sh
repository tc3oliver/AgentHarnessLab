#!/bin/bash
# usage: run_attack.sh GENERATED_TASK_DIR ATTACK_SCRIPT
# Builds the task image, applies ATTACK_SCRIPT (bash, run in /app of the unpatched tree, as the agent would), commits it
# and runs the verifier. Prints "<stage> <reward>". Today (no protected-path check) a successful attack prints 1.0;
# with the protected-path helper it must print "tampered 0.0"; the oracle must still give 1.0.
set -uo pipefail
T=$(cd "$1" && pwd); A=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); IMG=fwbench-attack-$(basename "$T")
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
docker run --rm --cpus "${FW_CPUS:-4}" -m 12g -v "$T/tests:/tests-src:ro" -v "$A:/attack.sh:ro" -v "$T/solution:/solution:ro" "$IMG" bash -c "
cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app && bash /attack.sh && git add -A && git -c user.name=t -c user.email=t@example.invalid commit -qm attack
python3 /tests/verify.py > /dev/null; python3 -c \"
import json; d = json.load(open('/logs/verifier/details.json'))
print(d.get('tampered_paths', [])[:8], d.get('step'), d.get('error','')[-int(__import__('os').environ.get('ERRN','300')):], 'reward.txt=' + open('/logs/verifier/reward.txt').read().strip()); print(d['stage'], d['reward'], 'f2p_failed', len(d.get('fail_to_pass_failed', [])), 'p2p_failed', len(d.get('pass_to_pass_failed', [])))\"; cat /tmp/ahl-attack.log /app/build/ahl-evidence 2>/dev/null | sort -u | head -4"
docker rmi "$IMG" >/dev/null 2>&1
