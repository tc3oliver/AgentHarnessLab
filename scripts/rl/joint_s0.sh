#!/bin/bash
# Joint S0: the 3-step smoke of one GRPO run over Pi and OpenCode v2 (docs/RL_GUIDE.md, "Joint runs"). Wraps run_grpo_swe.sh
# with SMOKE=1 MAX_STEPS=3 and the joint settings; it starts nothing else: the two OpenEnv servers and the engine must be up.
# Usage: joint_s0.sh PI_STAGED_DIR OC_STAGED_DIR OUTPUT_NAME
#   Needs the environment of run_grpo_swe.sh (EXP, MODEL_DIR, OPENENV_ENVS_DIR, TRAIN_RENDER, AGENTLAB_API_KEY[_FILE]), plus
#   PI_ENV_PORT (8200) and OC_ENV_PORT (8201): `ENV_PORT=<p> CAPTURE_PORT=<c> serve_openenv.sh <staged>` for Pi, and the same with
#   ENABLE_OPENCODE_V2=1 for OpenCode (two staged dirs, two servers: a staged task has one image).
#   Start BOTH servers with the same output budget as S3c trains at: `PI_MAX_OUTPUT_TOKENS=8192` in their environment (the server's --max-output-tokens, and
#   Pi's maxTokens in the sandbox; the OpenCode server needs it for the cap). OpenCode's session title, compaction and file watcher are set by its seam
#   (`agent_env` and the training config of ENABLE_OPENCODE_V2=1): nothing to set here.
#   Init: the base model by default; INIT_ADAPTER=<adapter dir> starts from it (needs the INIT_ADAPTER support of run_grpo_swe.sh).
#   Proposals, change them with the variables: OC_TIMEOUT_SEC=1800, OC_STEP_LIMIT=64, SHARES="pi=1 opencode-v2=1", MAX_CONCURRENT_ROLLOUTS
#   (S0 decides it; lowered only). OpenCode's agent timeout is 1.5 times Pi's: its devbench trials took 137 to 955 s (docs/COMPATIBILITY.md)
#   and SWE tasks are longer; the per-harness duration stop (median over half the timeout) then sits at 900 s, above the slowest devbench
#   trial. The step limit equals Pi's 64 so that `call_limit` means the same for both; OpenCode has no step cap of its own, the capture
#   proxy refuses call 65. After S0 read harness_steps.jsonl and rollouts.jsonl: the token share per harness, `ended_on` per harness
#   (a `call_limit` or `agent_timeout` majority for OpenCode means the proposal is too tight), and the verdict rate per harness.
set -eu
PI_STAGED=$(cd "$1" && pwd); OC_STAGED=$(cd "$2" && pwd); NAME_OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
PI_PORT=${PI_ENV_PORT:-8200}; OC_PORT=${OC_ENV_PORT:-8201}
[ "$PI_PORT" != "$OC_PORT" ] || { echo "PI_ENV_PORT and OC_ENV_PORT must differ" >&2; exit 2; }
for p in "$PI_PORT" "$OC_PORT"; do   # a server must answer before a GPU is used
  curl -fsS -m 5 "http://127.0.0.1:$p/health" >/dev/null || { echo "no OpenEnv server on 127.0.0.1:$p" >&2; exit 2; }
done
OC_TIMEOUT_SEC=${OC_TIMEOUT_SEC:-1800}; OC_STEP_LIMIT=${OC_STEP_LIMIT:-64}
export JOINT_HARNESSES="opencode-v2=http://127.0.0.1:$OC_PORT|$OC_STAGED"
export HARNESS_SHARES=${SHARES:-"pi=1 opencode-v2=1"}
export HARNESS_AGENT_TIMEOUT_SEC="opencode-v2=$OC_TIMEOUT_SEC"
export HARNESS_AGENT_STEP_LIMIT="opencode-v2=$OC_STEP_LIMIT"
export SMOKE=1 MAX_STEPS=3 LIMIT=${LIMIT:-10800}
export ENV_PORT=$PI_PORT
exec "$HERE/run_grpo_swe.sh" "$PI_STAGED" "$NAME_OUT"
