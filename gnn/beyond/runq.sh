#!/bin/bash
# runq.sh <queue file> <parallel>: each line "<name> <train_v2.py args...>"; skips runs whose JSON exists.
# Outputs: $RUNS/<name>.{json,log,pt,preds.pt}. Env: RUNS (default /root/runs), DATA_DIR (default /root/graphs).
set -u
Q=$1; P=${2:-4}
RUNS=${RUNS:-/root/runs}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS"
grep -v '^#' "$Q" | grep -v '^\s*$' | while read -r name rest; do
  [ -f "$RUNS/$name.json" ] && continue
  echo "python $HERE/train_v2.py --out $RUNS/$name.json $rest > $RUNS/$name.log 2>&1"
done | tr '\n' '\0' | xargs -0 -n 1 -P "$P" sh -c
echo QUEUE_DONE "$Q"
