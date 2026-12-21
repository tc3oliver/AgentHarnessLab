#!/bin/bash
# usage: coverage.sh SOURCE_DIR OUT_JSON   (SOURCE_DIR: an unpacked libpldm at the pinned commit)
# Runs coverage.py in the build image (see make_task.py DOCKERFILE_BASE) with 4 CPUs and 8 GB.
set -euo pipefail
SRC=$(cd "$1" && pwd); OUT=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); HERE=$(cd "$(dirname "$0")" && pwd)
IMG=fwsynth-tools
docker build -q -t "$IMG" -f "$HERE/Dockerfile.tools" "$HERE" >/dev/null
docker run --rm --cpus 4 --memory 8g -v "$SRC:/src:ro" -v "$HERE:/tools:ro" -v "$(dirname "$OUT"):/out" "$IMG" \
  bash -c "python3 /tools/coverage.py /src /out/$(basename "$OUT") && chmod a+rw /out/$(basename "$OUT")"
