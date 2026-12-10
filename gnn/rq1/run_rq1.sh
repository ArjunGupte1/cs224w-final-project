#!/bin/bash
# RQ1 end-to-end on one GPU machine. Resumable: a run whose results JSON exists is skipped.
#
#   bash gnn/rq1/run_rq1.sh <work_dir>          # e.g. /root/rq1
#
# 1. download mridulag/gemma3-1b-attribution-knockouts (pinned revision) -> <work>/hf
# 2. gnn/build_dataset.py --k 16 --seed 0 (the split / graphs of every earlier experiment) -> <work>/graphs_k16.pt
# 3. gnn/train.py --baselines (influence, |direct|, random)  and  gnn/rq1/validate_dataset.py
# 4. node MLPs with Sarthak's sweep configuration (gnn/run_suite.sh, group `sweep`):
#      --model mlp --layers 4 --lam 0.9 --epochs 80 --patience 12 --cosine --batch-size 8 (lr 1e-3, wd 0, 4096 pairs)
#    width 256 and 512, seeds 0 1 2; plus the pure-regression control (lam 0, width 256, selected on val R^2).
# 5. gnn/rq1/export_preds.py: per-node predictions of every checkpoint for all splits.
# Env: JOBS (parallel runs, default 9), THREADS (default 2), REV (dataset revision), SMOKE=1 (tiny run only).
set -euo pipefail
WORK=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)    # gnn/
REV=${REV:-e97cec3f433068af2e0258339c6e305a2664a4fc}
JOBS=${JOBS:-9}; THREADS=${THREADS:-2}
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
echo "raw files: $(ls "$WORK/hf/data" | wc -l)"
[ -f "$DATA" ] || python "$HERE/build_dataset.py" --data "$WORK/hf/data" --out "$DATA" --k 16 --seed 0 --workers 8
[ -f "$WORK/runs/baselines.json" ] || python "$HERE/train.py" --data "$DATA" --out "$WORK/runs/baselines.json" --baselines --seed 0 > "$WORK/runs/baselines.log" 2>&1

COMMON="--model mlp --layers 4 --epochs 80 --patience 12 --cosine --batch-size 8 --lr 1e-3 --pairs 4096 --device cuda --threads $THREADS"
if [ "${SMOKE:-0}" = 1 ]; then
  python "$HERE/train.py" --data "$DATA" --out "$WORK/smoke/mlp256.json" $COMMON --dim 256 --lam 0.9 --epochs 2 --max-train 200 --seed 0
  python "$HERE/train.py" --data "$DATA" --out "$WORK/smoke/mlp256_reg.json" $COMMON --dim 256 --lam 0 --select r2 --epochs 2 --max-train 200 --seed 0
  exit 0
fi
[ -f "$WORK/validation.json" ] || (python "$HERE/rq1/validate_dataset.py" --raw "$WORK/hf/data" --graphs "$DATA" --out "$WORK/validation.json" > "$WORK/validation.log" 2>&1 &)
Q=$WORK/runs/queue.txt; : > "$Q"
for seed in 0 1 2; do
  for d in 256 512; do
    n=mlp_d${d}_rank_seed${seed}
    [ -f "$WORK/runs/$n.json" ] || echo "python $HERE/train.py --data $DATA --out $WORK/runs/$n.json $COMMON --dim $d --lam 0.9 --seed $seed > $WORK/runs/$n.log 2>&1" >> "$Q"
  done
  n=mlp_d256_reg_seed${seed}
  [ -f "$WORK/runs/$n.json" ] || echo "python $HERE/train.py --data $DATA --out $WORK/runs/$n.json $COMMON --dim 256 --lam 0 --select r2 --seed $seed > $WORK/runs/$n.log 2>&1" >> "$Q"
done
echo "$(wc -l < "$Q") runs queued"
tr '\n' '\0' < "$Q" | xargs -0 -n 1 -P "$JOBS" sh -c || true
python "$HERE/rq1/export_preds.py" --data "$DATA" --runs "$WORK/runs" --out "$WORK/bundle.npz" --norm-out "$WORK/runs/input_norm.pt"
echo RQ1_DONE
