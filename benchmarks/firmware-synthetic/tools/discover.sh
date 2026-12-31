#!/bin/bash
# usage: discover.sh SOURCE_DIR OUT_DIR TIER QUOTA [--cap-per-file N]   (see discover.py; OUT_DIR keeps the admission log and specs)
set -euo pipefail
SRC=$(cd "$1" && pwd); mkdir -p "$2"; OUT=$(cd "$2" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
LIB=$(cd "$HERE/../libpldm" && pwd)
docker build -q -t fwsynth-tools -f "$HERE/Dockerfile.tools" "$HERE" >/dev/null
docker run --rm --cpus "${FW_CPUS:-4}" --memory 8g -v "$SRC:/src:ro" -v "$HERE:/tools:ro" -v "$LIB:/libpldm:ro" -v "$OUT:/out" \
  fwsynth-tools bash -c "python3 /tools/discover.py /src /libpldm /out $3 $4 ${5:-} ${6:-}; chmod -R a+rwX /out"
