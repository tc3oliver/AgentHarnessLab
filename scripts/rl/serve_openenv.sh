#!/bin/bash
# OpenEnv server for GRPO: env server 127.0.0.1:8200 for the trainer and screener (host network), capture proxy
# 172.17.0.1:8300 (the Docker bridge) for the sandboxes. Nothing listens on 0.0.0.0. Needs the venv of docs/RL_GUIDE.md (openenv 0.14.0 + harbor 0.27.0) and vLLM on LLM_URL (default http://127.0.0.1:8110; the screening may use the monitoring proxy, http://127.0.0.1:8100).
# AGENTLAB_MODEL (default Qwen/Qwen3.8-27B) is the name the engine serves; the rollouts ask for it.
# ENV_PORT (8200) and CAPTURE_PORT (8300) can be changed to run a second server for a second engine.
# Usage: serve_openenv.sh STAGED_TASKS_DIR   (made by `python -m agent_harness_lab.training.selection stage`)
set -eu
VENV=${VENV:?virtualenv with openenv and harbor, see docs/RL_GUIDE.md}
if [ -z "${AGENTLAB_API_KEY:-}" ]; then AGENTLAB_API_KEY=$(cat "${AGENTLAB_API_KEY_FILE:?set AGENTLAB_API_KEY or AGENTLAB_API_KEY_FILE}"); fi
export AGENTLAB_API_KEY
[ -n "$AGENTLAB_API_KEY" ] || { echo "AGENTLAB_API_KEY is empty (set it or AGENTLAB_API_KEY_FILE)" >&2; exit 2; }
# OpenEnv reads the endpoint key from OPENENV_LLM_API_KEY (runner.py); without it its probe of vLLM gets a 401.
export OPENENV_LLM_API_KEY=$AGENTLAB_API_KEY
# The server admits at most MAX_CONCURRENT_ENVS sessions at once (OpenEnv's default is 4); the rest fail at once with "rollout produced
# no capture". It must cover the rollouts in flight (16 in S0, S2, S3): default 20 (16 plus headroom for sessions that are closing); below 16 is refused.
MAX_CONCURRENT_ENVS=${MAX_CONCURRENT_ENVS:-20}
[ "$MAX_CONCURRENT_ENVS" -ge 16 ] 2>/dev/null || { echo "MAX_CONCURRENT_ENVS=$MAX_CONCURRENT_ENVS: OpenEnv admits only that many rollouts; the runs put 16 in flight" >&2; exit 2; }
export MAX_CONCURRENT_ENVS
export OPENENV_HARBOR_AGENT_VERSIONS='{"pi": "1.5.2", "opencode-v2": "2.2.7"}'
# One knob for the output budget: PI_MAX_OUTPUT_TOKENS is the server's cap on a reply (--max-output-tokens) and, read by serve_openenv.py, Pi's maxTokens in the
# sandbox's models.json (the capture proxy clamps a request to the smaller of the two, so one value keeps them equal). Unset: the cap is the pilot's 4096, the
# variable is not exported and models.json is written as OpenEnv writes it. S3c attempt 3 and the S3c dev run use 8192.
if [ -n "${PI_MAX_OUTPUT_TOKENS:-}" ]; then
  case $PI_MAX_OUTPUT_TOKENS in *[!0-9]*|0*) echo "PI_MAX_OUTPUT_TOKENS=$PI_MAX_OUTPUT_TOKENS: a positive integer is needed" >&2; exit 2;; esac
  export PI_MAX_OUTPUT_TOKENS
fi
# OPENENV_PID_FILE: this process id is written there (exec keeps it), which run_grpo_swe.sh STOP_SERVICES=1 reads at the end of a run.
# `$!` of a backgrounded `setsid ... &` is not reliable (setsid forks when it is a group leader), so the script writes its own.
[ -z "${OPENENV_PID_FILE:-}" ] || echo $$ > "$OPENENV_PID_FILE"
exec "$VENV/bin/python" -I "$(dirname "$0")/serve_openenv.py" "$1" \
  --llm-url "${LLM_URL:-http://127.0.0.1:8110}/v1" --model "${AGENTLAB_MODEL:-Qwen/Qwen3.8-27B}" --port "${ENV_PORT:-8200}" --capture-port "${CAPTURE_PORT:-8300}" --max-output-tokens "${PI_MAX_OUTPUT_TOKENS:-4096}"
