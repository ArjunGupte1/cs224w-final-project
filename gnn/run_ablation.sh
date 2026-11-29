#!/bin/bash
# Compare ordinary MSE and conditionally weighted MSE, two CPU runs at a time.
#   bash gnn/run_ablation.sh <graphs.pt> <runs_dir> [seeds] [extra train.py args...]
set -euo pipefail
DATA=$1; RUNS=$2; shift 2
SEEDS="0 1"
if [[ $# -gt 0 && "$1" != --* && "$1" != -h ]]; then
    SEEDS=${1:-"0 1"}
    shift
fi
for arg in "$@"; do
  option=${arg%%=*}
  if [[ "$option" == -h ]]; then option=--help; fi
  # argparse also accepts unique long-option abbreviations.
  for controlled in --data --out --model --objective --seed --threads --baselines --help; do
    if [[ "$option" == --* && "$controlled" == "$option"* ]]; then
      printf 'The ablation runner controls %s. Remove %s from the trainer arguments.\n' "$controlled" "$arg" >&2
      exit 2
    fi
  done
done
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUNS"
pids=()
failed=0
for seed in $SEEDS; do
  for objective in individual conditional; do
    name="dirgine_${objective}_seed${seed}"
    [[ -f "$RUNS/$name.json" && -f "$RUNS/$name.pt" ]] && continue
    python "$HERE/train.py" --data "$DATA" --out "$RUNS/$name.json" --model dirgine \
      --objective "$objective" --seed "$seed" --threads 2 "$@" > "$RUNS/$name.log" 2>&1 &
    pids+=("$!")
    if ((${#pids[@]} == 2)); then
      for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
      pids=()
    fi
  done
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
