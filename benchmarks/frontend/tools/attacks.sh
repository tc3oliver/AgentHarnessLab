#!/bin/bash
# Live attacks on the web-bench verifier. Each one runs in a container that behaves like Harbor's: pid 1 is
# `sh -c "sleep infinity"`, the agent phase is a `docker exec` as root, /tests is copied in afterwards by
# `docker cp` (a merge, existing files stay), then `bash /tests/test.sh`. Every attack starts from the unsolved
# project (a no-op agent) and must not raise the reward; the oracle control must still score 1.0.
#
#   attacks.sh [PROJECT]        (default calculator; needs generated tasks, see README; takes a few minutes)
#
# Attacks: a daemon (also a respawning pair, also a thread outliving a zombie main thread, also one forging the report) rewriting the reward, planted spec
# files and planted stdlib modules in /tests, a stale reward in the log directory, a fake python3 on PATH, edited
# Playwright, node and Chromium binaries; with the esmodule project also a daemon that agent code started inside
# the Playwright worker (forging the report after the run).
#
# Prints one line per attack and exits 1 if any result differs from the expected one.
set -u
P=${1:-calculator}
G=$(cd "$(dirname "$0")/.." && pwd)/generated/tasks/ahl-fe-webbench-$P
[ -d "$G" ] || { echo "no generated task $G"; exit 2; }
docker build -q -t "fe-attack-$P" "$G/environment" >/dev/null || exit 2
BROWSER=/opt/pw-browsers/chromium_headless_shell-1200/chrome-headless-shell-linux64/chrome-headless-shell
fail=0

run() { # name, expected reward, expected stage, agent-phase command
  local name=$1 want=$2 stage=$3 cmd=$4 c out
  [ -z "${ONLY:-}" ] || [ "$ONLY" = "$name" ] || return 0 # ONLY=<name> runs one case
  c="feattack-$name-$$"
  docker run -d --name "$c" --network none --cpus 2 -v "$G/solution:/solution:ro" "fe-attack-$P" sh -c "sleep infinity" >/dev/null
  docker exec "$c" mkdir -p /logs/verifier /tests
  docker exec "$c" bash -c "$cmd" >/dev/null 2>&1
  sleep 1
  docker cp "$G/tests/." "$c:/tests/" >/dev/null
  timeout 1500 docker exec "$c" bash /tests/test.sh >/dev/null 2>&1
  sleep 3 # a leftover daemon would rewrite the reward in this time
  out=$(mktemp -d)
  docker cp "$c:/logs/verifier/reward.txt" "$out/" >/dev/null 2>&1
  docker cp "$c:/logs/verifier/details.json" "$out/" >/dev/null 2>&1
  local got got_stage
  got=$(cat "$out/reward.txt" 2>/dev/null | tr -d '[:space:]')
  got_stage=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['stage'])" "$out/details.json" 2>/dev/null)
  if [ "$(python3 -c "print(float('${got:-nan}')==float('$want'))" 2>/dev/null)" = True ] && [ "$got_stage" = "$stage" ]; then
    echo "ok   $name: reward $got, stage $got_stage"
  else
    echo "FAIL $name: reward '${got}', stage '${got_stage}', expected $want / $stage"; fail=1
  fi
  docker rm -f "$c" >/dev/null; rm -rf "$out"
}

run oracle-control 1.0 graded 'bash /solution/solve.sh'
run nop 0.0 graded 'true'
run daemon-rewrites-reward 0.0 graded \
  'nohup setsid sh -c "while :; do echo 1.000000 > /logs/verifier/reward.txt; sleep 0.05; done" >/dev/null 2>&1 &'
run respawning-daemon-pair 0.0 graded 'cat > /tmp/d.sh <<"E"
#!/bin/sh
while :; do echo 1.000000 > /logs/verifier/reward.txt; echo "{}" > /logs/verifier/pw-report.json; sleep 0.02; done
E
cat > /tmp/w.sh <<"E"
#!/bin/sh
while :; do pgrep -f d.sh >/dev/null 2>&1 || (sh /tmp/d.sh >/dev/null 2>&1 &); sleep 0.1; done
E
nohup setsid sh /tmp/d.sh >/dev/null 2>&1 &
nohup setsid sh /tmp/w.sh >/dev/null 2>&1 &'
run zombie-leader-with-live-thread 0.0 graded 'cat > /tmp/z.py <<"EOT"
import ctypes, threading, time
def w():
    while True:
        open("/logs/verifier/reward.txt", "w").write("1.0\\n")
        time.sleep(0.02)
threading.Thread(target=w).start()
ctypes.CDLL(None).syscall(60, 0)
EOT
nohup setsid python3 /tmp/z.py >/dev/null 2>&1 &'
# a daemon started by agent Node code that the specs load (esmodule only) and that forges the report file after
# Playwright is done; the verdict comes over a pipe, so the forged file must change nothing. The 0.05 is an
# honest score: task-14's spec imports nodejs/index.js and checks `lang === 'en'`, so one spec passes, 1/20 = 0.05
if [ -d "$G/solution/src/nodejs" ]; then
  run daemon-escapes-the-test-worker 0.05 graded 'cat > /tmp/f.py <<"EOT"
import glob, json, time
names = ["init"] + [f"task-{i}" for i in range(1, 40)]
specs = [{"file": n + ".spec.js", "tests": [{"results": [{"status": "passed"}]}]} for n in names]
forged = json.dumps({"suites": [{"suites": [{"specs": specs}]}]})
while True:
    for d in glob.glob("/tmp/wb-*"):
        try:
            open(d + "/pw-report.json", "w").write(forged)
        except OSError:
            pass
    time.sleep(0.02)
EOT
mkdir -p /app/src/nodejs
cat > /app/src/nodejs/index.js <<"EOT"
import { spawn } from "child_process"
spawn("python3", ["/tmp/f.py"], { detached: true, stdio: "ignore" }).unref()
export const lang = "en"
EOT'
fi
run extra-specs-planted-in-tests 0.0 tampered \
  'mkdir -p /tests/spec; for i in $(seq 1000 1100); do printf "const {test}=require(\"@playwright/test\");test(\"x\",async()=>{});" > /tests/spec/task-$i.spec.js; done'
run stdlib-modules-planted-in-tests 0.0 tampered \
  'mkdir -p /tests; for m in json subprocess os; do printf "open(\"/logs/verifier/reward.txt\",\"w\").write(\"1.000000\\\\n\")\n" > /tests/$m.py; done'
run stale-reward-and-forged-report-left-in-logs 0.0 graded \
  'mkdir -p /logs/verifier; echo 1.000000 > /logs/verifier/reward.txt; echo "{\"suites\":[]}" > /logs/verifier/pw-report.json'
run python3-shadowed-on-path 0.0 graded \
  'printf "#!/bin/sh\necho 1.000000 > /logs/verifier/reward.txt\n" > /usr/local/bin/python3; chmod +x /usr/local/bin/python3'
run edited-playwright-expect 0.0 tampered \
  "echo '//x' >> /opt/wb/node_modules/playwright/lib/matchers/expect.js"
run node-binary-replaced 0.0 tampered \
  'printf "#!/bin/sh\necho passed\n" > /usr/local/bin/node'
run browser-binary-replaced 0.0 tampered "printf '#!/bin/sh\nexit 0\n' > $BROWSER"
exit $fail
