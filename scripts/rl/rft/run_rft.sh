#!/usr/bin/env bash
# RFT training: one trainer container on one idle GPU (see train_rft.py). Output: $OUT_ROOT/$NAME (and $NAME-smoke for SMOKE=1).
#   MODEL_DIR=/path/to/model RFT_DATA=/path/to/rft_data.jsonl TRAIN_RENDER=renderD128 scripts/rl/rft/run_rft.sh        full run
#   SMOKE=1 ...                                                                                                       smoke: the longest trajectory, one optimiser step, every check fails loudly
#   DRY_RUN=1 ...                                                                                                     print the record and the docker command, start nothing (no GPU needed)
# Environment (no host paths are built in):
#   MODEL_DIR, RFT_DATA, TRAIN_RENDER   required: model directory, data file, DRM render node of the one trainer GPU (example: renderD128)
#   ALLOWED_RENDERS                     optional, space-separated: refuse any other render node. SET IT on a shared host (a warning is printed
#                                       when it is empty): the idle check alone does not stop a run from taking a GPU someone else is about to use
#   NAME (rft), OUT_ROOT ($REPO/runs/rft), IMAGE (agentlab-trainer:trl1.19.0-openenv0.14.0-tf5.27.0), SRC ($REPO/src, mounted at /src)
#   INIT_ADAPTER, EXPECT_ADAPTER_SHA1   optional: start from a LoRA (and check its adapter_model.safetensors sha1)
#   LR (1e-4) EPOCHS (2) BATCH (8) MAX_TOKENS (32768) WARMUP (3) SEED (0) WALL_S (10800); LIMIT = container hard limit (WALL_S + 600)
# Same read-only mounts as the GRPO trainer, no network. The GPU must be idle (under 1 GB VRAM). A finished final/ is never overwritten.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SRC=${SRC:-$REPO/src}
IMAGE=${IMAGE:-agentlab-trainer:trl1.19.0-openenv0.14.0-tf5.27.0}
# docker reads a relative `-v` source as a named volume: make every mounted path absolute (a path need not exist yet for OUT_ROOT)
abs_path() { case "$1" in /*) printf '%s\n' "$1";; *) printf '%s\n' "$PWD/$1";; esac; }
: "${MODEL_DIR:?model directory}"
: "${RFT_DATA:?data file (rft_data.jsonl)}"
: "${TRAIN_RENDER:?render node of the trainer GPU, e.g. renderD128}"
MODEL_DIR=$(abs_path "$MODEL_DIR"); SRC=$(abs_path "$SRC"); OUT_ROOT=$(abs_path "${OUT_ROOT:-$REPO/runs/rft}")
[ -z "${INIT_ADAPTER:-}" ] || INIT_ADAPTER=$(abs_path "$INIT_ADAPTER")
WALL_S=${WALL_S:-10800}; LIMIT=${LIMIT:-$((WALL_S + 600))}
HYPER=(--lr "${LR:-1e-4}" --epochs "${EPOCHS:-2}" --batch "${BATCH:-8}" --max-tokens "${MAX_TOKENS:-32768}" --warmup-steps "${WARMUP:-3}" --seed "${SEED:-0}" --wall-s "$WALL_S")
if [ "${SMOKE:-}" = 1 ]; then
  NAME=${NAME:-rft}-smoke; LIMIT=${SMOKE_LIMIT:-1800}
  # warm-up 0: with warm-up the one update has learning rate 0 and lora_B stays 0, which the smoke checks for
  EXTRA=(--n 1 --max-steps 1 --batch 1 --warmup-steps 0 --checks)
else
  NAME=${NAME:-rft}; EXTRA=()
fi
OUT=$OUT_ROOT/$NAME; CONTAINER=agentlab-rft-$NAME; RUN_ID=$NAME-$(date -u +%Y%m%dT%H%MZ)
if [ -z "${ALLOWED_RENDERS:-}" ]; then
  echo "WARNING: ALLOWED_RENDERS is not set: any render node is accepted if it is idle. Set it on a shared host." >&2
else
  case " $ALLOWED_RENDERS " in *" $TRAIN_RENDER "*) ;; *) echo "TRAIN_RENDER $TRAIN_RENDER is not in ALLOWED_RENDERS ($ALLOWED_RENDERS)" >&2; exit 2;; esac
fi
[ -d "$MODEL_DIR" ] && [ -s "$RFT_DATA" ] && [ -f "$HERE/train_rft.py" ] && [ -d "$SRC/agent_harness_lab/training" ] || { echo "missing model dir, data file, train_rft.py or $SRC/agent_harness_lab/training" >&2; exit 2; }
ADAPTER_ARGS=(); ADAPTER_MOUNT=()
if [ -n "${INIT_ADAPTER:-}" ]; then
  [ -f "$INIT_ADAPTER/adapter_config.json" ] && [ -r "$INIT_ADAPTER/adapter_model.safetensors" ] || { echo "INIT_ADAPTER $INIT_ADAPTER is not a readable LoRA directory" >&2; exit 2; }
  if [ -n "${EXPECT_ADAPTER_SHA1:-}" ]; then
    SHA=$(sha1sum "$INIT_ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)
    [ "$SHA" = "$EXPECT_ADAPTER_SHA1" ] || { echo "the init adapter is not the expected one ($SHA, expected $EXPECT_ADAPTER_SHA1)" >&2; exit 2; }
  fi
  ADAPTER_ARGS=(--init-adapter /init-adapter); ADAPTER_MOUNT=(-v "$INIT_ADAPTER":/init-adapter:ro)
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found" >&2; exit 2; }
if [ "${DRY_RUN:-}" != 1 ]; then
  [ ! -e "$OUT/final" ] || { echo "$OUT/final exists: a finished run is never overwritten" >&2; exit 2; }
  [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || { echo "$OUT is not empty: move it away first (a smoke or a failed run is kept, not overwritten)" >&2; exit 2; }
  bus=$(basename "$(readlink -f "/sys/class/drm/$TRAIN_RENDER/device")"); DEV=/sys/bus/pci/devices/$bus
  busy=$(cat "$DEV/mem_info_vram_used") || { echo "cannot read the VRAM of $TRAIN_RENDER" >&2; exit 2; }
  echo "trainer GPU $bus VRAM used: $busy of $(cat "$DEV/mem_info_vram_total") bytes"
  [ "$busy" -lt 1000000000 ] || { echo "the trainer GPU $bus is not idle" >&2; exit 1; }
  docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" && { echo "$CONTAINER is already running" >&2; exit 2; }
  mkdir -p "$OUT"
fi
DEVICE=(--device /dev/kfd --device "/dev/dri/$TRAIN_RENDER" --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)")
DATA_DIR=$(cd "$(dirname "$RFT_DATA")" && pwd); DATA_FILE=$(basename "$RFT_DATA")
CMD=(docker run --rm --init --name "$CONTAINER" "${DEVICE[@]}" --security-opt no-new-privileges --shm-size 16g --memory 220g --network none
  -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e PYTHONPATH=/src
  -v "$MODEL_DIR":/model:ro -v "$DATA_DIR":/data:ro -v "$HERE":/work:ro -v "$SRC":/src:ro -v "$OUT":/out "${ADAPTER_MOUNT[@]}"
  --entrypoint timeout "$IMAGE" -s TERM -k 60 "$LIMIT" python3 -s /work/train_rft.py --data "/data/$DATA_FILE" --model /model --out /out --src /src
  "${HYPER[@]}" "${ADAPTER_ARGS[@]}" "${EXTRA[@]}")
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$IMAGE" 2>/dev/null); SRC_HEAD=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)
RECORD=$(python3 "$HERE/train_rft.py" --print-record --data "$RFT_DATA" --model "$MODEL_DIR" --src "$SRC" "${HYPER[@]}" "${EXTRA[@]}" \
  ${INIT_ADAPTER:+--init-adapter "$INIT_ADAPTER"} --name "$NAME" --run-id "$RUN_ID" --gpu "$TRAIN_RENDER" --image "$IMAGE" --image-id "$IMAGE_ID" \
  --src-head "$SRC_HEAD" --wall-limit-s "$LIMIT") || { echo "cannot build the run record" >&2; exit 2; }
echo "$RECORD"
if [ "${DRY_RUN:-}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
echo "$RECORD" > "$OUT/run.json"
( end=$((SECONDS + LIMIT + 300)); while [ "$SECONDS" -lt "$end" ]; do sleep 5; done; docker stop -t 60 "$CONTAINER" ) >/dev/null 2>&1 &
WATCHDOG=$!
trap 'kill $WATCHDOG 2>/dev/null' EXIT
"${CMD[@]}" 2>&1 | tee "$OUT/train.log"; exit "${PIPESTATUS[0]}"
