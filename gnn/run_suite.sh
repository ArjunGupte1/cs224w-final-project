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
  sweep)
    # scaling sweep: find where the Directed GINE stops underfitting. Longer budget than COMMON's 40/6 so big models
    # converge; SWEEP_SEEDS (default "0 1") for the capacity grid, seed 0 for the one-off probes.
    # DATA_K32 (optional) = graphs built with --k 32 for the context probes.
    LONG="--epochs ${SWEEP_EPOCHS:-80} --patience ${SWEEP_PATIENCE:-12}"
    SEEDS_SAVE=$SEEDS; SEEDS=${SWEEP_SEEDS:-"0 1"}
    for d in 128 256 512; do for l in 4 6 8; do add "sweep_dirgine_d${d}_l${l}" --model dirgine --dim $d --layers $l $LONG; done; done
    for d in 256 512; do add "sweep_mlp_d${d}_l4" --model mlp --dim $d --layers 4 $LONG; done
    SEEDS=0
    for lr in 3e-4 1e-3 3e-3; do for b in 8 16; do
      [ "$lr" = 1e-3 ] && [ "$b" = 8 ] && continue   # = sweep_dirgine_d256_l6 seed 0
      add "sweep_opt_d256_l6_lr${lr}_b${b}" --model dirgine --dim 256 --layers 6 --lr $lr $LONG --batch-size $b; done; done
    for dp in 0 0.1 0.2; do for wd in 0 1e-4; do
      [ "$dp" = 0 ] && [ "$wd" = 0 ] && continue   # = sweep_dirgine_d512_l8 seed 0
      add "sweep_reg_d512_l8_dp${dp}_wd${wd}" --model dirgine --dim 512 --layers 8 --dropout $dp --wd $wd $LONG; done; done
    add "sweep_pairs16k_d256_l6" --model dirgine --dim 256 --layers 6 --pairs 16384 $LONG
    if [ -n "${DATA_K32:-}" ]; then
      DATA_SAVE=$DATA; DATA=$DATA_K32
      add "sweep_k32_d256_l6" --model dirgine --dim 256 --layers 6 $LONG
      add "sweep_k32_d512_l8" --model dirgine --dim 512 --layers 8 $LONG
      DATA=$DATA_SAVE
    fi
    SEEDS=$SEEDS_SAVE ;;
  *) echo "unknown group $group" >&2; exit 1 ;;
esac; done

awk '!seen[$0]++' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"   # groups share some runs
if [ "${DRY_RUN:-0}" = 1 ]; then echo "$(wc -l < "$Q") runs queued in $Q (DRY_RUN: not started)"; exit 0; fi
echo "$(wc -l < "$Q") runs queued in $Q ($JOBS at a time)"
tr '\n' '\0' < "$Q" | xargs -0 -n 1 -P "$JOBS" sh -c || true  # NUL-separated: avoids macOS's 255-byte -I limit
python "$HERE/summarize_suite.py" --runs "$RUNS" > "$RUNS/summary.log" 2>&1 || true
echo SUITE_DONE
