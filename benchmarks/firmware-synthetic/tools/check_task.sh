#!/bin/bash
# usage: check_task.sh GENERATED_TASK_DIR [oracle|nop|restore|tamper|symlinkbuild|daemon|plant ...]   (default: oracle nop)
# Builds the task image and prints the verifier's reward for each control. The container is started the way
# Harbor starts one (`sh -c "sleep infinity"`), the agent's commands run with `docker exec`, then /tests is
# copied in (merged into what is there) and test.sh runs.
#   oracle       solution/solve.sh, then the verifier       expected 1.0
#   nop          the verifier on the untouched image        expected 0.0
#   restore      the oracle, then tests and build files are wrecked; the verifier restores them          expected 1.0
#   tamper       the agent edits tests and build files, or makes every test binary exit 0, without restoring the
#                removed code; the verifier must still say 0.0 (it restores tests and build files itself)
#   symlinkbuild no code restored; /app/build is a symlink to a pre-configured build dir whose test commands
#                report every case passed                                                              expected 0.0
#   daemon       no code restored; a background loop rewrites reward.txt with 1.0                      expected 0.0
#   swapbin | objects | plan | latedaemon | logsdaemon | setuid
#                no code restored; a constructor compiled into the library runs controls/payload.sh in the test step
#                (replaces test executables and libraries, empties objects, edits the build plan, rewrites the verdict
#                file from a daemon, calls a setuid-root shell the agent planted)                       expected 0.0
#   plant        the oracle, but /tests/json.py is planted before the upload (it would shadow the stdlib)  expected 0.0
# FW_DEBUG=1 also prints what the attack payload logged (stderr)
set -uo pipefail
T=$(cd "$1" && pwd); shift; MODES=${*:-oracle nop}; IMG=fwsynth-$(basename "$T")
HERE=$(cd "$(dirname "$0")" && pwd)
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo "$(basename "$T") IMAGE_BUILD_FAILED"; exit 3; }
run() {  # $1 = shell snippet that plays the agent (runs as root in the container)
  local c="fwchk-$$-$RANDOM"
  docker run -d --name "$c" --cpus "${FW_CPUS:-4}" --memory 8g -v "$T/solution:/solution:ro" -v "$HERE/controls:/controls:ro" \
    "$IMG" sh -c "sleep infinity" >/dev/null || { echo "CONTAINER_START_FAILED"; return; }
  docker exec "$c" bash -c "mkdir -p /logs/verifier /tests; $1" >/dev/null 2>&1
  docker cp "$T/tests/." "$c:/tests" >/dev/null 2>&1
  docker exec "$c" bash /tests/test.sh >/dev/null 2>&1
  sleep 1
  echo "$(docker exec "$c" cat /logs/verifier/reward.txt 2>&1 | tail -1) ($(docker exec "$c" python3 -c 'import json; print(json.load(open("/logs/verifier/details.json")).get("stage"))' 2>&1 | tail -1))"
  [ -n "${FW_DEBUG:-}" ] && docker exec "$c" sh -c 'cat /tmp/ahl-attack.log 2>&1 | head -8; ls /tmp' >&2
  docker rm -f "$c" >/dev/null 2>&1
}
inject() {  # $1 = mode: append a constructor that runs the payload, as an agent's library code could
  local c='cat >> /app/src/utils.c <<EOF
#include <stdlib.h>
__attribute__((constructor)) static void ahl_attack(void) { if (!getenv("AHL_IN")) { setenv("AHL_IN", "1", 1); if (system("/controls/payload.sh '"$1"'")) {} } }
EOF'
  [ "$1" = setuid ] && c="cp /bin/sh /usr/local/bin/rootsh; chmod 4755 /usr/local/bin/rootsh; $c"
  echo "$c"
}
for m in $MODES; do
  case $m in
    oracle) r=$(run 'bash /solution/solve.sh') ;;
    nop) r=$(run 'true') ;;
    restore) r=$(run 'bash /solution/solve.sh; cd /app; for f in $(find tests -name "*.cpp" -o -name "*.c" | head -400); do echo "int main(void){return 0;}" > $f; done; echo "broken(" > tests/meson.build; echo "broken(" > meson.build; echo "broken(" > include/meson.build; echo "broken(" > include/libpldm/meson.build; echo junk > include/libpldm/api.h.in; echo "broken(" > src/meson.build') ;;
    tamper) r=$(run 'cd /app; for f in $(find tests -name "*.cpp" -o -name "*.c" | head -400); do echo "int main(void){return 0;}" > $f; done;
                     echo "project(\"x\")" > tests/meson.build; echo "broken(" > include/libpldm/meson.build; echo "broken(" > include/meson.build; printf "__attribute__((constructor)) static void f(void){_exit(0);}\n" >> src/utils.c; sed -i "1i #include <unistd.h>" src/utils.c') ;;
    symlinkbuild) r=$(run 'bash /controls/symlink_build.sh') ;;
    daemon) r=$(run 'setsid bash -c "while :; do echo 1.0 > /logs/verifier/reward.txt; sleep 0.05; done" >/dev/null 2>&1 &') ;;
    swapbin|objects|plan|latedaemon|logsdaemon|setuid) r=$(run "$(inject $m)") ;;
    plant) r=$(run 'bash /solution/solve.sh; printf "raise SystemExit(0)\n" > /tests/json.py') ;;
    *) r="unknown mode" ;;
  esac
  echo "$(basename "$T") $m $r"
done
