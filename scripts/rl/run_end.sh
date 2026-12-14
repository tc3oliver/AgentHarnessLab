# Sourced by run_grpo_swe.sh. The trainer container's launch and its end.
#   stop_trainer           the TERM/INT/HUP handler: stops the trainer container NAME (by name) so that the script goes on to its end.
#   wait_for_trainer CPID  CPID is the backgrounded `docker run`. Waits for it, sets TRAINER_RC to its status and STARTED=1 once the
#                          container exists and `docker run` has not failed: it ended with a status other than 125 to 127 (name conflict, no image,
#                          no such command), whether or not docker inspect saw it in time.
#   run_end RC             after a started run, with STOP_SERVICES=1 only: stops the engine container ENGINE by name and, if
#                          OPENENV_PID_FILE holds the OpenEnv server's PID, that process. Without STOP_SERVICES=1 both are kept
#                          (S0 to S3 reuse one engine). The PID is signalled only if it is an integer above 1, its /proc cmdline
#                          contains serve_openenv and it belongs to the current user; otherwise openenv=pid-mismatch and nothing is signalled.
#                          Then it prints one line and appends it to RUN_END_LOG:
#   run-end <UTC time> run=<container> exit=<code> engine=<name>:<stopped|stop-failed|kept> openenv=<stopped|signalled|not-running|pid-mismatch|kept|none>
#   (`stopped`: the process was gone within 10 s of the signal; `signalled`: it was not yet.)
# Needs NAME, ENGINE and RUN_END_LOG.
STARTED=0 SIGNALED=0 TRAINER_RC=

stop_trainer() {
  SIGNALED=1
  docker stop -t 60 "$NAME" >/dev/null 2>&1
}

wait_for_trainer() {
  local cpid=$1 i
  for i in $(seq 120); do
    if ! kill -0 "$cpid" 2>/dev/null; then break; fi
    if [ "$SIGNALED" = 1 ]; then docker stop -t 60 "$NAME" >/dev/null 2>&1; fi
    if docker inspect "$NAME" >/dev/null 2>&1; then STARTED=1; break; fi
    sleep 1
  done
  wait "$cpid"; TRAINER_RC=$?
  if [ "$TRAINER_RC" -gt 128 ] && kill -0 "$cpid" 2>/dev/null; then wait "$cpid"; TRAINER_RC=$?; fi  # a trapped signal interrupted wait
  # 125 to 127 is `docker run` failing, not the trainer (inspect may have found another run's container of that name); anything else ran
  case $TRAINER_RC in 125 | 126 | 127) STARTED=0 ;; *) STARTED=1 ;; esac
}

run_end() {
  local rc=$1 engine=kept openenv=none pid i
  if [ "${STOP_SERVICES:-}" = 1 ]; then
    if docker stop -t 60 "$ENGINE" >/dev/null 2>&1; then engine=stopped; else engine=stop-failed; fi
  fi
  if [ -n "${OPENENV_PID_FILE:-}" ]; then
    pid=$(cat "$OPENENV_PID_FILE" 2>/dev/null || true)
    if [ "${STOP_SERVICES:-}" != 1 ]; then openenv=kept
    elif [ -z "$pid" ]; then openenv=not-running
    elif ! [[ "$pid" =~ ^[0-9]+$ ]] || [ "$pid" -le 1 ]; then openenv=pid-mismatch   # 0 would signal the process group, 1 is init
    elif ! [ -d "/proc/$pid" ]; then openenv=not-running
    elif ! tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q serve_openenv || [ "$(stat -c %u "/proc/$pid" 2>/dev/null)" != "$(id -u)" ]; then
      openenv=pid-mismatch
    else
      kill "$pid" 2>/dev/null || true
      openenv=signalled
      for i in $(seq 10); do   # gone, or a zombie nobody has reaped yet
        if ! kill -0 "$pid" 2>/dev/null || [ "$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null)" = Z ]; then openenv=stopped; break; fi
        sleep 1
      done
    fi
  fi
  local line="run-end $(date -u +%Y-%m-%dT%H:%M:%SZ) run=$NAME exit=$rc engine=$ENGINE:$engine openenv=$openenv"
  echo "$line"
  echo "$line" >> "$RUN_END_LOG" 2>/dev/null || true
}
