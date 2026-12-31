#!/bin/bash
# usage: derive_p2p.sh GENERATED_TASK_DIR [RUNS]  -> prints suites that pass in every run of base+test+gold
# Needs the task image (docker build of environment/). Flaky suites (inotify limits, timing) drop out.
set -euo pipefail
T=$(cd "$1" && pwd); N=${2:-3}; IMG=fwbench-derive-$(basename "$T"); W=$(mktemp -d)
docker build -q -t "$IMG" "$T/environment" >/dev/null
for i in $(seq "$N"); do
  docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests-src:ro" -v "$T/solution:/solution:ro" "$IMG" bash -c \
    'cp -a /tests-src /tests && mkdir -p /logs/verifier && cd /app && git apply /solution/gold.patch && python3 /tests/verify.py >/dev/null; cat /logs/verifier/details.json' \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print("\n".join(n for n,r in d["suites"].items() if r=="OK"))' | sort > "$W/p2p.$i"
  echo "run $i: $(wc -l < "$W/p2p.$i") suites OK" >&2
done
cp $W/p2p.1 $W/p2p.all; for i in $(seq 2 "$N"); do comm -12 $W/p2p.all "$W/p2p.$i" > $W/p2p.tmp; mv $W/p2p.tmp $W/p2p.all; done
cat $W/p2p.all
echo "intersection: $(wc -l < $W/p2p.all) suites; dropped as flaky: $(cat $W/p2p.[0-9]* | sort -u | wc -l) seen - $(wc -l < $W/p2p.all) kept" >&2
rm -rf "$W"
