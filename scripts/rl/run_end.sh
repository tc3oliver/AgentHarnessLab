# Sourced by run_grpo_swe.sh (MODE=train): what happens when the trainer container has ended, however it ended (finished, failed,
# stopped by name, the wall limit). Stops the engine container by name (ENGINE) and, if OPENENV_PID_FILE names a file with the
# OpenEnv server's PID, that one process; nothing is matched by pattern. KEEP_SERVICES=1 leaves both running. Then prints one line
# and appends it to RUN_END_LOG:
#   run-end <UTC time> run=<container> exit=<code> engine=<name>:<stopped|stop-failed|kept> openenv=<stopped|not-running|kept|none>
# Needs NAME (trainer container), ENGINE and RUN_END_LOG; run_end <exit code>.
run_end() {
  local rc=$1 engine=kept openenv=none pid
  if [ "${KEEP_SERVICES:-}" != 1 ]; then
    if docker stop -t 60 "$ENGINE" >/dev/null 2>&1; then engine=stopped; else engine=stop-failed; fi
  fi
  if [ -n "${OPENENV_PID_FILE:-}" ]; then
    pid=$(cat "$OPENENV_PID_FILE" 2>/dev/null || true)
    if [ "${KEEP_SERVICES:-}" = 1 ]; then openenv=kept
    elif [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && kill "$pid" 2>/dev/null; then openenv=stopped
    else openenv=not-running; fi
  fi
  local line="run-end $(date -u +%Y-%m-%dT%H:%M:%SZ) run=$NAME exit=$rc engine=$ENGINE:$engine openenv=$openenv"
  echo "$line"
  echo "$line" >> "$RUN_END_LOG" 2>/dev/null || true
}
