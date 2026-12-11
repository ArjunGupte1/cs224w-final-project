#!/bin/bash
# RQ2 on one GPU machine: standard GNNs vs the node MLP, with and without the precomputed graph-summary features.
# Resumable: a run whose results JSON exists is skipped.
#
#   bash gnn/rq2/run_rq2.sh <work_dir>          # e.g. /root/rq2
#
# Every run uses the RQ1 node-MLP configuration (gnn/rq1/run_rq1.sh): width 256, 4 layers, lambda 0.9, 80 epochs,
# patience 12, cosine, batch 8, lr 1e-3, 4096 pairs, selection on val Spearman, seeds 0 1 2. Only --model and the
# input features change.
#   base17     all 17 node features (= RQ1). The node MLP here is RQ1's mlp_d256_rank_seed*, not retrained.
#   intrinsic  only the 8 per-node features (node type, layer, position, is_last_position, log activation); the 9
#              precomputed graph summaries (direct effect, influence, degrees, input/output weight sums) are dropped.
# Models: gcn, sage, gatv2, gine_undirected (torch_geometric-style message passing on the undirected graph) + mlp.
# Env: JOBS (parallel runs, default 27), THREADS (default 1), REV (dataset revision), SMOKE=1 (tiny runs only).
set -euo pipefail
WORK=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)    # gnn/
REV=${REV:-e97cec3f433068af2e0258339c6e305a2664a4fc}
BASE_MLP=${BASE_MLP:-}; JOBS=${JOBS:-27}; THREADS=${THREADS:-1}; SEEDS=${SEEDS:-"0 1 2"}; EPOCHS=${EPOCHS:-80}; PATIENCE=${PATIENCE:-12}
mkdir -p "$WORK/runs"
DATA=$WORK/graphs_k16.pt
if [ ! -f "$WORK/hf/.done" ]; then
  python - "$WORK/hf" "$REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download('mridulag/gemma3-1b-attribution-knockouts', repo_type='dataset', revision=sys.argv[2],
                  local_dir=sys.argv[1], allow_patterns=['data/*', 'records.jsonl', 'README.md'], max_workers=16)
PY
  touch "$WORK/hf/.done"
fi
[ -f "$DATA" ] || python "$HERE/build_dataset.py" --data "$WORK/hf/data" --out "$DATA" --k 16 --seed 0 --workers 8

GRAPH_SUMMARIES=direct_symlog,direct_rank,log_influence,influence_rank,log_in_degree,in_sum_symlog,in_abs_sum_symlog,log_out_degree,out_abs_sum_symlog
COMMON="--layers 4 --dim 256 --lam 0.9 --epochs $EPOCHS --patience $PATIENCE --cosine --batch-size 8 --lr 1e-3 --pairs 4096 --device cuda --threads $THREADS"
if [ "${SMOKE:-0}" = 1 ]; then
  mkdir -p "$WORK/smoke"
  for m in gcn sage gatv2 gine_undirected mlp; do
    python "$HERE/train.py" --data "$DATA" --out "$WORK/smoke/$m.json" $COMMON --model $m --epochs 1 --max-train 400 \
      --drop-features $GRAPH_SUMMARIES --seed 0 > "$WORK/smoke/$m.log" 2>&1 &
  done
  wait
  for m in gcn sage gatv2 gine_undirected mlp; do
    echo "$m $(grep -o '"sec": [0-9.]*' $WORK/smoke/$m.log)"
  done
  exit 0
fi
Q=$WORK/runs/queue.txt; : > "$Q"
for seed in $SEEDS; do
  for m in gatv2 gine_undirected sage gcn $BASE_MLP; do
    n=${m}_d256_base17_seed${seed}
    [ -f "$WORK/runs/$n.json" ] || echo "python $HERE/train.py --data $DATA --out $WORK/runs/$n.json $COMMON --model $m --seed $seed > $WORK/runs/$n.log 2>&1" >> "$Q"
  done
  for m in gatv2 gine_undirected sage gcn mlp; do
    n=${m}_d256_intrinsic_seed${seed}
    [ -f "$WORK/runs/$n.json" ] || echo "python $HERE/train.py --data $DATA --out $WORK/runs/$n.json $COMMON --model $m --drop-features $GRAPH_SUMMARIES --seed $seed > $WORK/runs/$n.log 2>&1" >> "$Q"
  done
done
echo "$(wc -l < "$Q") runs queued"; date
tr '\n' '\0' < "$Q" | xargs -0 -n 1 -P "$JOBS" sh -c || true
date; echo "$(ls $WORK/runs/*.json | wc -l) results"
python "$HERE/rq1/export_preds.py" --data "$DATA" --runs "$WORK/runs" --out "$WORK/rq2_bundle.npz" --norm-out "$WORK/runs/input_norm.pt"
echo RQ2_DONE
