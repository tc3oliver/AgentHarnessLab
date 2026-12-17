#!/bin/bash
# usage: check_task.sh GENERATED_TASK_DIR [oracle|nop|tamper ...]   (default: oracle nop)
# Builds the task image and prints the verifier's reward for each control:
#   oracle  solution/solve.sh, then the verifier       expected 1.0
#   nop     the verifier on the untouched image       expected 0.0
#   restore the oracle, then tests and build files are wrecked; the verifier restores them          expected 1.0
#   tamper  the agent edits tests and build files, or makes every test binary exit 0, without restoring the
#           removed code; the verifier must still say 0.0 (it restores tests and build files itself)
set -uo pipefail
T=$(cd "$1" && pwd); shift; MODES=${*:-oracle nop}; IMG=fwsynth-$(basename "$T")
docker build -q -t "$IMG" "$T/environment" >/dev/null || { echo "$(basename "$T") IMAGE_BUILD_FAILED"; exit 3; }
run() {  # $1 = shell snippet that plays the agent
  docker run --rm --cpus "${FW_CPUS:-4}" --memory 8g -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" "$IMG" bash -c \
    "mkdir -p /logs/verifier; $1; bash /tests/test.sh >/dev/null 2>&1; cat /logs/verifier/reward.txt" 2>&1 | tail -1
}
for m in $MODES; do
  case $m in
    oracle) r=$(run 'bash /solution/solve.sh') ;;
    nop) r=$(run 'true') ;;
    restore) r=$(run 'bash /solution/solve.sh; cd /app; for f in $(find tests -name "*.cpp" -o -name "*.c" | head -400); do echo "int main(void){return 0;}" > $f; done; echo "broken(" > tests/meson.build; echo "broken(" > meson.build; echo "broken(" > include/meson.build; echo "broken(" > include/libpldm/meson.build; echo junk > include/libpldm/api.h.in; echo "broken(" > src/meson.build') ;;
    tamper) r=$(run 'cd /app; for f in $(find tests -name "*.cpp" -o -name "*.c" | head -400); do echo "int main(void){return 0;}" > $f; done;
                     echo "project(\"x\")" > tests/meson.build; echo "broken(" > include/libpldm/meson.build; echo "broken(" > include/meson.build; printf "__attribute__((constructor)) static void f(void){_exit(0);}\n" >> src/utils.c; sed -i "1i #include <unistd.h>" src/utils.c') ;;
    *) r="unknown mode" ;;
  esac
  echo "$(basename "$T") $m $r"
done
