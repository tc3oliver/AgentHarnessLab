#!/bin/bash
# usage: one.sh TASKDIR attack... ; prints reward line + stage line of each
cd "$(dirname "$0")"; T=$1; shift
for a in "$@"; do echo "## $a"; ./run_attack.sh $T $a.sh 2>&1 | grep -E "reward.txt=|^(graded|tampered|build_failed|env_error|configure_failed|basetools_failed)" | cut -c1-250; done
