#!/bin/bash
# Experiment suite for the final report. Resumable: a run whose results JSON exists is skipped.
#
#   bash gnn/run_suite.sh <graphs.pt> <runs_dir> <group> [group ...]
#
# Groups (all at the settled ranking weight lambda = 0.9; every learned run also trains the node MLP control):
#   baselines  influence, |direct effect|, random
#   scale      width 32/64/128/256 at 4 layers, then depth 2/6/8 at width 128     -> does capacity help?
#   archs      Directed GINE vs its in/out/undirected variants, GCN, SAGE, GATv2  -> does the design matter?
#   lofo       leave one family out of train + val (5 runs per model)            -> cross-family transfer
#   only       train on one family, test on all, equal train size (--max-train) -> train x test family grid
#   feat       drop the attribution features (direct effect, influence)          -> can message passing recover them?
#   curve      100 / 300 / 1000 / all training graphs                            -> how many labelled graphs are needed?
#
# Environment overrides: SEEDS (default "0 1 2"), JOBS (parallel runs, default 2), THREADS (CPU threads per run,
# default 2), DEVICE (default auto), DIM (default 128), COMMON (extra train.py args for every run),
# DRY_RUN=1 (write the queue and stop; gnn/slurm_suite.sh uses this).
set -euo pipefail
DATA=$1; RUNS=$2; shift 2
GROUPS_=${*:-"baselines scale archs lofo only feat curve"}
HERE=$(cd "$(dirname "$0")" && pwd)
SEEDS=${SEEDS:-"0 1 2"}; JOBS=${JOBS:-2}; THREADS=${THREADS:-2}; DEVICE=${DEVICE:-auto}; DIM=${DIM:-128}
COMMON=${COMMON:-"--lam 0.9 --epochs 40 --patience 6 --cosine --batch-size 8"}
FAMS="sva ioi facts antonyms multihop"
ONLY_MAX_TRAIN=${ONLY_MAX_TRAIN:-170}   # multihop, the smallest family, has ~176 training graphs
mkdir -p "$RUNS"
Q="$RUNS/queue.txt"; : > "$Q"

add() {  # add <name> <train.py args...>: queue one run per seed
  local name=$1; shift
  for seed in $SEEDS; do
    local out="$RUNS/${name}__seed${seed}"
    [ -f "$out.json" ] && continue
    echo "python $HERE/train.py --data $DATA --out $out.json --seed $seed --threads $THREADS --device $DEVICE $COMMON $* > $out.log 2>&1" >> "$Q"
  done
}

for group in $GROUPS_; do case $group in
  baselines)
    [ -f "$RUNS/baselines.json" ] || python "$HERE/train.py" --data "$DATA" --out "$RUNS/baselines.json" --baselines > "$RUNS/baselines.log" 2>&1 ;;
  scale)
    for m in dirgine mlp; do
      for d in 32 64 128 256; do add "scale_${m}_d${d}_l4" --model $m --dim $d --layers 4; done
      for l in 2 6 8; do add "scale_${m}_d128_l${l}" --model $m --dim 128 --layers $l; done
    done ;;
  archs)
    for m in dirgine dirgine_in dirgine_out gine_undirected gcn sage gatv2 mlp; do add "arch_${m}" --model $m --dim $DIM; done ;;
  lofo)
    for m in dirgine mlp; do for f in $FAMS; do add "lofo_${m}_${f}" --model $m --dim $DIM --split lofo:$f; done; done ;;
  only)
    for m in dirgine mlp; do for f in $FAMS; do add "only_${m}_${f}" --model $m --dim $DIM --split only:$f --max-train $ONLY_MAX_TRAIN; done; done ;;
  feat)
    for m in dirgine mlp; do
      add "arch_${m}" --model $m --dim $DIM   # all features = the archs run, shared
      add "feat_${m}_noattr" --model $m --dim $DIM --drop-features attribution
    done ;;
  curve)
    for m in dirgine mlp; do
      for n in 100 300 1000; do add "curve_${m}_n${n}" --model $m --dim $DIM --max-train $n; done
      add "arch_${m}" --model $m --dim $DIM   # all training graphs = the archs run, shared
    done ;;
  *) echo "unknown group $group" >&2; exit 1 ;;
esac; done

awk '!seen[$0]++' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"   # groups share some runs
if [ "${DRY_RUN:-0}" = 1 ]; then echo "$(wc -l < "$Q") runs queued in $Q (DRY_RUN: not started)"; exit 0; fi
echo "$(wc -l < "$Q") runs queued in $Q ($JOBS at a time)"
tr '\n' '\0' < "$Q" | xargs -0 -n 1 -P "$JOBS" sh -c || true  # NUL-separated: avoids macOS's 255-byte -I limit
python "$HERE/summarize_suite.py" --runs "$RUNS" > "$RUNS/summary.log" 2>&1 || true
echo SUITE_DONE
