#!/bin/bash
# usage: discover_f2p.sh GENERATED_TASK_DIR
# Builds the task image, applies ONLY test.patch to the base commit, builds and runs every gtest binary, and
# prints the failing cases as `binary::Suite.Case` (candidate fail_to_pass). Then applies gold.patch too and
# prints which of them pass. Prints BUILD_FAILED when base+test does not compile (new API in the tests):
# in that case choose fail_to_pass from the cases of the changed test binaries that pass with gold.
set -uo pipefail
T=$(cd "$1" && pwd); IMG=fwbench-derive-$(basename "$T")
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo IMAGE_BUILD_FAILED; exit 3; }
# `build.setup` in tests/config.json (non-sdbusplus profiles) selects the configure command and meson-listed test binaries
SETUP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("build",{}).get("setup",""))' "$T/tests/config.json")
GENERIC=1; [ -n "$SETUP" ] || { GENERIC=0; SETUP="meson setup build -Dtests=enabled -Dexamples=disabled -Dwarning_level=1 -Dwerror=false"; }
INNER='
cd /app
for p in "$@"; do git apply "$p" || { echo PATCH_FAILED $p; exit 4; }; done
$SETUP >/tmp/setup.log 2>&1 || { echo CONFIGURE_FAILED; tail -15 /tmp/setup.log; exit 5; }
ninja -C build >/tmp/build.log 2>&1 || { echo BUILD_FAILED; grep -E "error" /tmp/build.log | head -8; exit 6; }
if [ "$GENERIC" = 1 ]; then BINS=$(meson introspect build --tests | python3 -c "import json,sys; print(*sorted({t[\"cmd\"][0] for t in json.load(sys.stdin)}))")
else BINS=$(find build -type f -executable -name "test*" | sort); fi
for b in $BINS; do
  out=$(dbus-run-session -- sh -c "DBUS_SYSTEM_BUS_ADDRESS=\$DBUS_SESSION_BUS_ADDRESS timeout 120 $b" 2>&1)
  echo "$out" | grep -E "^\[  FAILED  \] [A-Za-z0-9_/.]+\.[A-Za-z0-9_/]+ " | sed "s#^\[  FAILED  \] #FAILED $(basename $b)::#" | awk "{print \$1\" \"\$2}"
  echo "$out" | grep -qE "PASSED|FAILED" || echo "NOGTEST $(basename $b)"
done
'
W=$(mktemp -d)
run() { docker run --rm --cpus "${FW_CPUS:-8}" -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -e SETUP="$SETUP" -e GENERIC="$GENERIC" "$IMG" bash -c "$INNER" _ "$@"; }
echo "== base + test.patch"; run /tests/test.patch | sort -u | tee "$W/a"
echo "== base + test.patch + gold.patch"; run /tests/test.patch /solution/gold.patch | sort -u | tee "$W/b"
echo "== F2P_CANDIDATES (fail before gold, not after; flaky suites that fail in both drop out)"
comm -23 <(grep ^FAILED "$W/a") <(grep ^FAILED "$W/b") | sed 's/^FAILED //'
