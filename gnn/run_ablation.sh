#!/bin/bash
# Loss-weight ablation: Directed GINE and node MLP, ranking weight lambda x seeds, run 2 at a time on CPU.
# Resumable: a run whose results JSON exists is skipped.
#   bash gnn/run_ablation.sh <graphs.pt> <runs_dir> [seeds] [lambdas] [extra train.py args...]
set -euo pipefail
DATA=$1; RUNS=$2; SEEDS=${3:-"0 1"}; LAMS=${4:-"0 0.1 0.25 0.5 0.75 0.9 1"}; shift $(( $# < 4 ? $# : 4 ))
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS"
[ -f "$RUNS/baselines.json" ] || python "$HERE/train.py" --data "$DATA" --out "$RUNS/baselines.json" --baselines > "$RUNS/baselines.log" 2>&1
: > "$RUNS/queue.txt"
for seed in $SEEDS; do for model in dirgine mlp; do for lam in $LAMS; do
  name="${model}_lam${lam}_seed${seed}"
  [ -f "$RUNS/$name.json" ] && continue
  echo "python $HERE/train.py --data $DATA --out $RUNS/$name.json --model $model --lam $lam --seed $seed --threads 2 $* > $RUNS/$name.log 2>&1" >> "$RUNS/queue.txt"
done; done; done
echo "$(wc -l < "$RUNS/queue.txt") runs queued"
xargs -P 2 -I{} sh -c '{}' < "$RUNS/queue.txt" || true
python "$HERE/summarize_ablation.py" --runs "$RUNS" > "$RUNS/summary.log" 2>&1 || true
echo ABLATION_DONE
