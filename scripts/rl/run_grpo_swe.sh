#!/bin/bash
# GRPO on SWE tasks: trainer on one GPU (TRAIN_RENDER), OpenEnv env server on loopback (127.0.0.1:8200, serve_openenv.sh),
# vLLM on another GPU directly on 127.0.0.1:8110 (host network: the sandbox-facing proxy refuses LoRA admin paths).
# Usage: run_grpo_swe.sh STAGED_TASKS_DIR OUTPUT_NAME            (MODE=train, the default, or MODE=screen)
#   S0 smoke: SMOKE=1 MAX_STEPS=3 LIMIT=10800 (steps, wall limit in seconds); SMOKE=1 alone sets no step count.
#   MAX_CONCURRENT_ROLLOUTS=<n> lowers the 16 rollouts in flight (never raises them); S0 decides n. S3 (no SMOKE=1) must set
#   S0_PLAN=<S0's plan.json> and the same n in MAX_CONCURRENT_ROLLOUTS (even when S0 kept 16); otherwise it is refused. Other values that differ from Run1 are refused without SMOKE=1 (MODE=train);
#   GRAD_ACCUM=<1..8> sets the micro-batches per optimiser step (default 1, the pre-registered value); it also sets how far generation
#   may run ahead (docs/RL_GUIDE.md), so S3b uses 4. Allowed without SMOKE=1 and recorded in plan.json.
#   the trainer writes the effective plan and the overrides to $EXP/out/OUTPUT_NAME/plan.json.
#   MODE=train first reads the engine (ENGINE_NAME, default agentlab-vllm): `docker inspect` goes, without the environment
#   or the host mounts, to $EXP/out/OUTPUT_NAME/serving.json, and the run is refused if its arguments lack
#   --logprobs-mode processed_logprobs, --enable-lora, --max-lora-rank 32, --max-loras 4, --max-model-len 65536 or
#   --attention-backend ROCM_AITER_FA, or if it already serves a trl-policy-* adapter (restart it between runs). TRAIN_RENDER must be idle (under 1 GB of VRAM) and not the engine's render node.
#   S3c: INIT_ADAPTER=<host directory of a LoRA> starts GRPO from that adapter (the reference Pi adapter) instead of a fresh one; it is mounted
#   read-only at /init-adapter, checked against the plan (rank 32, alpha 64, the seven projections), loaded into the trainable adapter before step 1,
#   and written to plan.json (path and sha1 of the weights). The engine then serves the same weights at step 0 as trl-policy-v1 (TRL's cold sync).
#   AGENTLAB_MODEL=Qwen/Qwen4-35B-A3B trains Qwen4 (the plan's model, LoRA targets, 32768 tokens of context and the engine's arguments change;
#   see docs/RL_GUIDE.md): the trainer image of TRAINER_IMAGE (default: the transformers 5.27 image) and USE_HUB_KERNELS=NO. Unset: Qwen3.8-27B.
# Environment: EXP (work directory; adapters go to $EXP/out), AGENTLAB_API_KEY or AGENTLAB_API_KEY_FILE, MODEL_DIR (the
#   base model), OPENENV_ENVS_DIR (the `envs` directory of an OpenEnv checkout), TRAIN_RENDER (render node of the trainer's
#   GPU, e.g. renderD128; not needed for MODE=screen). Use GPUs nothing else is running on.
#   MODE=screen runs screen_swe.py (ATTEMPTS=3, CONCURRENCY=16, at most 16) and needs no GPU device; its wall limit defaults to
#   12 h (LIMIT; it resumes, finished (task, attempt) pairs are skipped). ENV_PORT (default 8200) is the OpenEnv server's port,
#   so two servers can run side by side (see docs/RL_GUIDE.md, two engines). It reads the model
#   from LLM_URL (default http://127.0.0.1:8110, the engine; set http://127.0.0.1:8100 to go through the monitoring proxy:
#   the base policy needs no LoRA admin path). MODE=train always uses the engine directly.
#   MODE=train: STOP_SERVICES=1 stops the engine container ENGINE_NAME and the OpenEnv server whose PID is in the file OPENENV_PID_FILE
#   (optional) when the trainer container has ended (finished, failed, stopped, wall limit, TERM to this script), by name and verified PID only.
#   Unset, both are kept (S0 to S3 reuse one engine). One `run-end` line goes to the log and to $EXP/out/NAME/run-end.log (scripts/rl/run_end.sh).
#   A run refused before the container exists, or whose `docker run` fails at once, stops nothing.
# vLLM must mount $EXP/out at /adapters (serve_vllm_rocm.sh with LORA_DIR=$EXP/out BRIDGE=0), so that the adapters
# TRL writes under /adapters/OUTPUT_NAME can be loaded by path; the trainer mounts the same directory at the same path.
set -u
[ -z "${AGENTLAB_MODEL:-}" ] || export AGENTLAB_MODEL
STAGED=$(cd "$1" && pwd); NAME_OUT=$2; MODE=${MODE:-train}
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../src" && pwd)
if [ -z "${AGENTLAB_API_KEY:-}" ]; then AGENTLAB_API_KEY=$(cat "${AGENTLAB_API_KEY_FILE:?set AGENTLAB_API_KEY or AGENTLAB_API_KEY_FILE}"); fi
export AGENTLAB_API_KEY
[ -n "$AGENTLAB_API_KEY" ] || { echo "AGENTLAB_API_KEY is empty (set it or AGENTLAB_API_KEY_FILE)" >&2; exit 2; }
: "${EXP:?work directory for adapters and logs}" "${MODEL_DIR:?base model directory}" "${OPENENV_ENVS_DIR:?OpenEnv envs directory}"
# Wall limit: `timeout` around `docker run` kills only the client and the container keeps running (pilot rung 5 ran 105
# min against a 90 min limit). The limit is enforced inside the container (timeout as PID 1's child, `--init`) and by a
# host watchdog that stops the container LIMIT+300 s after launch.
if [ "$MODE" != screen ]; then
  OVERRIDES=$(PYTHONPATH="$SRC" python3 -c "import os; from agent_harness_lab.training.grpo import run1_from_env; print(*run1_from_env(os.environ)[1])") || exit 2
  # S3c (Amendment 10) may set LIMIT up to 6 h without SMOKE=1, but only when its S0c binding holds (INIT_ADAPTER's sha1 = S0_PLAN's)
  S3C=$(PYTHONPATH="$SRC" python3 -c "import os; from agent_harness_lab.training.grpo import s3c_active; print(int(s3c_active(os.environ)))") || exit 2
  # Qwen4 without SMOKE=1 (Amendment 15, q4-r1): MAX_STEPS up to 24 and LIMIT up to 16200, nothing else
  PYTHONPATH="$SRC" python3 -c "
import os, sys
from agent_harness_lab.training.grpo import qwen4_limits_problem
problem = qwen4_limits_problem(os.environ)
sys.exit(problem or 0)" || exit 2
  PYTHONPATH="$SRC" python3 -c "
import os
from agent_harness_lab.training.grpo import qwen4_floor_note
print(qwen4_floor_note(os.environ) if os.environ.get('AGENTLAB_MODEL') == 'Qwen/Qwen4-35B-A3B' else '')" | grep . || true
  Q4=$(PYTHONPATH="$SRC" python3 -c "import os; print(int(os.environ.get('AGENTLAB_MODEL') == 'Qwen/Qwen4-35B-A3B' and os.environ.get('SMOKE') != '1'))") || exit 2
  for o in $OVERRIDES; do
    [ "$o" = max_concurrent_rollouts ] || [ "$o" = gradient_accumulation_steps ] || { [ "$o" = wall_limit_s ] && [ "$S3C" = 1 ]; } || { [ "$Q4" = 1 ] && { [ "$o" = max_steps ] || [ "$o" = wall_limit_s ]; }; } || [ "${SMOKE:-}" = 1 ] || { echo "$o differs from Run1 (overrides: $OVERRIDES): that is the S0 smoke, set SMOKE=1 MAX_STEPS=3 LIMIT=10800" >&2; exit 2; }
  done
  if [ "${SMOKE:-}" != 1 ]; then   # S3: the concurrency S0 decided, from S0's plan.json
    PYTHONPATH="$SRC" python3 -c "
import os, sys
from agent_harness_lab.training.grpo import s3_binding_problem
sys.exit(s3_binding_problem(os.environ))" || exit 2
    [ "$S3C" != 1 ] || PYTHONPATH="$SRC" python3 -c "
import os, sys
from agent_harness_lab.training.grpo import wall_limit_problem
sys.exit(wall_limit_problem(os.environ))" || exit 2
  fi
  LIMIT=${LIMIT:-$(PYTHONPATH="$SRC" python3 -c "from agent_harness_lab.training.grpo import Run1; print(Run1().wall_limit_s)")}
else
  LIMIT=${LIMIT:-43200}
fi
: "${LIMIT:?the wall limit could not be read from Run1}"
export LIMIT
LLM_URL=${LLM_URL:-http://127.0.0.1:8110}
[ "$MODE" = screen ] || [ "$LLM_URL" = http://127.0.0.1:8110 ] || { echo "LLM_URL is only for MODE=screen" >&2; exit 2; }
NAME=agentlab-grpo-swe-$MODE-$NAME_OUT
ENV_URL=http://127.0.0.1:${ENV_PORT:-8200}
# The watchdog sleeps in short steps and keeps no pipe of this script open, so killing it leaves nothing behind for long.
( end=$((SECONDS + LIMIT + 300)); while [ "$SECONDS" -lt "$end" ]; do sleep 5; done; docker stop -t 60 "$NAME" ) >/dev/null 2>&1 &
WATCHDOG=$!
. "$HERE/run_end.sh"
RUN_END_LOG="$EXP/out/$NAME_OUT/run-end.log"
finish() {
  local rc=$?
  kill $WATCHDOG 2>/dev/null
  if [ "$STARTED" = 1 ] && [ "$MODE" != screen ]; then run_end "$rc"; fi
}
trap finish EXIT
trap stop_trainer TERM INT HUP   # before the container is launched: a signal then stops it by name once it exists
if [ "$MODE" = screen ]; then
  DEVICE=(); SCRIPT=screen_swe.py; CONC=${CONCURRENCY:-16}
  [ "$CONC" -le 16 ] || { echo "CONCURRENCY above 16 loads the GPU more than the baseline plan allows" >&2; exit 2; }
  ARGS=("$ENV_URL" "$STAGED" "/adapters/$NAME_OUT.jsonl" "${ATTEMPTS:-3}" "$CONC")
  [ -z "${SCREEN_PURPOSE:-}" ] || ARGS=(--purpose "$SCREEN_PURPOSE" "${ARGS[@]}")   # train: the training seam settings, as a band screen for training needs
  [ -z "${SCREEN_HARNESS:-}" ] || ARGS=(--harness "$SCREEN_HARNESS" "${ARGS[@]}")   # screen another harness (opencode-v2); Pi is the default
else
  DEVICE=(--device /dev/kfd --device "/dev/dri/${TRAIN_RENDER:?render node of the trainer GPU}" --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)")
  SCRIPT=grpo_swe.py; ARGS=("$ENV_URL" "$STAGED" "/adapters/$NAME_OUT")
fi
mkdir -p "$EXP/out"
INIT=()
if [ -n "${INIT_ADAPTER:-}" ]; then
  [ "$MODE" = train ] || { echo "INIT_ADAPTER is for MODE=train" >&2; exit 2; }
  [ -f "$INIT_ADAPTER/adapter_config.json" ] && [ -r "$INIT_ADAPTER/adapter_model.safetensors" ] || { echo "INIT_ADAPTER $INIT_ADAPTER is not a readable LoRA directory" >&2; exit 2; }
  INIT=(-v "$(cd "$INIT_ADAPTER" && pwd)":/init-adapter:ro -e INIT_ADAPTER=/init-adapter)
fi
if [ "$MODE" != screen ]; then
  ENGINE=${ENGINE_NAME:-agentlab-vllm}
  mkdir -p "$EXP/out/$NAME_OUT"
  docker inspect "$ENGINE" 2>/dev/null | PYTHONPATH="$SRC" python3 -c "
import json, sys
from agent_harness_lab.training.grpo import serving_record
import os
from agent_harness_lab.training.grpo import run1_from_env
print(json.dumps(serving_record(json.load(sys.stdin), run1_from_env(os.environ)[0]), indent=1))" > "$EXP/out/$NAME_OUT/serving.json" || { echo "cannot read the engine container '$ENGINE' (docker inspect)" >&2; exit 2; }
  PROBLEMS=$(python3 -c "import json,sys; print(*json.load(open(sys.argv[1]))['problems'], sep='\n')" "$EXP/out/$NAME_OUT/serving.json")
  [ -z "$PROBLEMS" ] || { echo "the engine does not match the plan:" >&2; echo "$PROBLEMS" >&2; exit 2; }
  # A restarted engine holds no `trl-policy-*` adapter: TRL's first weight sync would otherwise die on "already been loaded".
  # (ENGINE_URL defaults to LLM_URL; it exists so a test can point the check at a stand-in.)
  STALE=$(ENGINE_URL=${ENGINE_URL:-$LLM_URL} PYTHONPATH="$SRC" python3 -c "
import json, os, sys, urllib.request
from agent_harness_lab.training.grpo import stale_policy_adapters
request = urllib.request.Request(os.environ['ENGINE_URL'] + '/v1/models', headers={'Authorization': 'Bearer ' + os.environ['AGENTLAB_API_KEY']})
with urllib.request.urlopen(request, timeout=30) as response:
    print(*stale_policy_adapters(m['id'] for m in json.load(response)['data']))") || { echo "cannot read /v1/models of the engine" >&2; exit 2; }
  [ -z "$STALE" ] || { echo "the engine already serves $STALE: restart it before a training run (vLLM refuses to load an adapter name twice)" >&2; exit 2; }
  ENGINE_NODES=$(python3 -c "import json,sys; print(*json.load(open(sys.argv[1]))['render_nodes'])" "$EXP/out/$NAME_OUT/serving.json")
  case " $ENGINE_NODES " in *" $TRAIN_RENDER "*) echo "TRAIN_RENDER $TRAIN_RENDER is the engine's GPU ($ENGINE_NODES)" >&2; exit 2;; esac
  bus=$(basename "$(readlink -f "/sys/class/drm/$TRAIN_RENDER/device")")
  busy=$(cat "/sys/bus/pci/devices/$bus/mem_info_vram_used") || { echo "cannot read the VRAM of $TRAIN_RENDER" >&2; exit 2; }
  echo "trainer GPU $bus VRAM used: $busy bytes; engine on: $ENGINE_NODES"
  [ "$busy" -lt 1000000000 ] || { echo "the trainer GPU $bus is not idle" >&2; exit 1; }
fi
# The trainer keeps the pilot's settings: --init, no-new-privileges, offline Hub, read-only mounts except the output.
# It stays on the host network because vLLM listens on loopback; it needs no outbound access, which this does not
# enforce (moving vLLM to an internal network is not done).
IMAGE=agentlab-trainer:trl1.19.0-openenv0.14.0; MODEL_ENV=()
if [ "${AGENTLAB_MODEL:-}" = Qwen/Qwen4-35B-A3B ]; then   # transformers >= 5.26 for qwen4_moe; its hub kernels are not fetched offline
  IMAGE=${TRAINER_IMAGE:-agentlab-trainer:trl1.19.0-openenv0.14.0-tf5.27.0}; MODEL_ENV=(-e AGENTLAB_MODEL -e USE_HUB_KERNELS=NO)
fi
[ "$SIGNALED" != 1 ] || exit 143   # stopped before the container was launched
# in the background so that a TERM or INT to this script reaches the trap and stops the container
docker run --rm --init --name "$NAME" "${DEVICE[@]}" "${MODEL_ENV[@]}" \
  --security-opt no-new-privileges --shm-size 16g --memory 220g --network host \
  -e AGENTLAB_API_KEY -e MAX_STEPS -e SAMPLING_FLOOR -e LIMIT -e MAX_CONCURRENT_ROLLOUTS -e GRAD_ACCUM -e SCREEN_MODEL -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e JOINT_HARNESSES -e HARNESS_SHARES -e HARNESS_AGENT_TIMEOUT_SEC -e HARNESS_AGENT_STEP_LIMIT \
  -e HARNESS_STOP_WINDOW -e HARNESS_NO_VERDICT_LIMIT -e HARNESS_VERIFIER_FAILED_LIMIT \
  -e VLLM_URL="$LLM_URL" -e ROLLOUT_LLM_URL="$LLM_URL/v1" -e STAGED_INDEX_DIR="$STAGED" \
  -e PYTHONPATH=/openenv-envs:/src \
  -v "$MODEL_DIR":/model:ro -v "$HERE":/work:ro -v "$SRC":/src:ro \
  "${INIT[@]}" -v "$OPENENV_ENVS_DIR":/openenv-envs:ro -v "$STAGED":"$STAGED":ro -v "$EXP/out":/adapters \
  --entrypoint timeout "$IMAGE" -s TERM -k 60 "$LIMIT" python3 -s "/work/$SCRIPT" "${ARGS[@]}" &
CPID=$!
wait_for_trainer $CPID
exit $TRAINER_RC
