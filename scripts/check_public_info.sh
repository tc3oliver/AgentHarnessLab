#!/usr/bin/env bash
# Pre-PR check: fail when a tracked file holds internal infrastructure or operations details (see "What must not be
# published" in CONTRIBUTING.md). Generic patterns only. Terms specific to your site go, one extended regex per line, into
# the git-ignored docs/local/denylist.local.txt, which is read when present. Usage: scripts/check_public_info.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SELF=scripts/check_public_info.sh
# name|extended regex
PATTERNS=(
  'absolute path on a data disk|/data[0-9]+/'
  'home directory of a person|/home/[a-z][a-z0-9_-]*/'
  'local checkout or worktree path|/Developer/|-wt-[a-z]'
  'host notes file|~/[A-Z][A-Z_]*\.md'
  'GPU assignment by index|amd-smi [0-9]|GPUs? [0-9]+(-[0-9]+| and [0-9]+| or [0-9]+)'
  'e-mail address|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|org|net|io|edu|ai|dev|cn|tw)\b'
)
# Sandbox users and placeholders that are fine in /home/..., and mail domains that are fine.
ALLOW='/home/(user|agent|runner|ubuntu|node|vscode|app|tester|me)/|@example\.|\.invalid|users\.noreply\.github\.com|noreply@'
EXTRA=docs/local/denylist.local.txt
if [ -f "$EXTRA" ]; then
  while IFS= read -r term; do
    if [ -n "$term" ] && [ "${term#\#}" = "$term" ]; then PATTERNS+=("site-specific term (docs/local/denylist.local.txt)|$term"); fi
  done < "$EXTRA"
fi
# Tracked text files; lock files, licences and benchmark task data are not ours to scan.
mapfile -t FILES < <(git ls-files -- . ":!:$SELF" ":!:uv.lock" ":!:LICENSE" ":!:benchmarks" ":!:tests/fixtures")
status=0
for entry in "${PATTERNS[@]}"; do
  name=${entry%%|*}; regex=${entry#*|}
  hits=$(grep -nIE -e "$regex" -- "${FILES[@]}" 2>/dev/null | grep -vE -e "$ALLOW" || true)
  if [ -n "$hits" ]; then
    echo "== $name" >&2
    echo "$hits" | cut -d: -f1,2 | sed 's/^/   /' >&2
    status=1
  fi
done
if [ "$status" -eq 0 ]; then echo "check_public_info: no findings"; fi
exit "$status"
