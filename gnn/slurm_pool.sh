#!/bin/bash
# Run run_suite.sh groups as a work pool across a few multi-GPU SLURM jobs. Use this instead of slurm_suite.sh when
# the cluster caps jobs per account (e.g. 2) rather than GPUs: each job takes GPUS GPUs and runs SLOTS runs per GPU,
# and every slot pulls the next unclaimed command from one shared queue (flock), so no GPU idles behind a slow chunk.
# Resumable like run_suite.sh: resubmitting queues only runs without a results JSON.
#
#   ACCOUNT=<acct> PARTITION=<partition> SETUP='source /abs/venv/bin/activate' \
#     bash gnn/slurm_pool.sh /abs/path/graphs_k16.pt /abs/path/runs sweep archs feat
#
# Optional: JOBS (SLURM jobs, default 2), GPUS (per job, default 3), SLOTS (runs per GPU, default 5), CPUS (per run,
# default 2), MEM (per job, default 200G), TIME (default 23:00:00), QOS, BASELINES=1 (also queue the baselines run),
# plus every run_suite.sh knob. ROCm and CUDA both work: each slot pins its GPU via HIP_/CUDA_VISIBLE_DEVICES.
# GPUS=0 runs SLOTS CPU slots instead (each command is rewritten to --device cpu --threads CPUS).
# ATTACH=1 adds workers to the existing queue in <runs> (no new queue, counter untouched): e.g. a CPU job that
# helps drain what the GPU jobs have not claimed yet.
set -euo pipefail
DATA=$1; RUNS=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT}"; : "${SETUP:?set SETUP}"
JOBS=${JOBS:-2}; GPUS=${GPUS:-3}; SLOTS=${SLOTS:-5}; CPUS=${CPUS:-2}; MEM=${MEM:-200G}; TIME=${TIME:-23:00:00}
case $DATA in /*) ;; *) echo "graphs path must be absolute" >&2; exit 1 ;; esac
case $RUNS in /*) ;; *) echo "runs dir must be absolute" >&2; exit 1 ;; esac

Q="$RUNS/queue_pool.txt"
if [ "${ATTACH:-0}" = 1 ]; then
  [ -f "$Q" ] && [ -f "$RUNS/queue_pool.next" ] || { echo "ATTACH=1 but no queue in $RUNS" >&2; exit 1; }
else
DRY_RUN=1 DEVICE=cuda THREADS=$CPUS bash "$HERE/run_suite.sh" "$DATA" "$RUNS" "$@"
{
  if [ "${BASELINES:-0}" = 1 ] && [ ! -f "$RUNS/baselines.json" ]; then
    echo "python $HERE/train.py --data $DATA --out $RUNS/baselines.json --baselines > $RUNS/baselines.log 2>&1"
  fi
  cat "$RUNS/queue.txt"
} > "$Q"
N=$(wc -l < "$Q" | tr -d ' ')
[ "$N" -gt 0 ] || { echo "nothing to run"; exit 0; }
echo 0 > "$RUNS/queue_pool.next"   # index of the next unclaimed line
fi

MODE=$([ "$GPUS" = 0 ] && echo cpu || echo gpu)
JOB="$RUNS/slurm_pool_task_${MODE}_$(date +%s).sh"   # fresh name: never rewrite a script a running job reads
cat > "$JOB" <<EOF
#!/bin/bash
set -uo pipefail
$SETUP
cd "$HERE"
claim() {  # print the next unclaimed queue line (and advance the counter), or nothing when the queue is empty
  flock "$RUNS/queue_pool.lock" sh -c 'i=\$(cat "$RUNS/queue_pool.next"); echo \$((i + 1)) > "$RUNS/queue_pool.next"; sed -n "\$((i + 1))p" "$Q"'
}
slot() {
  local gpu=\$1
  while :; do
    cmd=\$(claim)
    [ -n "\$cmd" ] || break
    echo "\$(date +%T) gpu\$gpu start: \${cmd##*--out }" | cut -c1-200
    if [ "\$gpu" = cpu ]; then
      cmd=\$(echo "\$cmd" | sed -e 's/--device cuda/--device cpu/' -e 's/--threads [0-9]*/--threads $CPUS/')
      sh -c "\$cmd"
    else
      HIP_VISIBLE_DEVICES=\$gpu CUDA_VISIBLE_DEVICES=\$gpu sh -c "\$cmd"
    fi
    echo "\$(date +%T) gpu\$gpu exit \$?: \${cmd##*--out }" | cut -c1-200
  done
}
if [ "$GPUS" = 0 ]; then
  for s in \$(seq 1 $SLOTS); do slot cpu & done
else
  for g in \$(seq 0 $((GPUS - 1))); do for s in \$(seq 1 $SLOTS); do slot \$g & done; done
fi
wait
EOF
chmod +x "$JOB"
mkdir -p "$RUNS/slurm"
ARGS=(--job-name=attrgnn-pool-$MODE --account="$ACCOUNT" --nodes=1 --ntasks=1
      --cpus-per-task=$((CPUS * SLOTS * (GPUS > 0 ? GPUS : 1))) --mem="$MEM" --time="$TIME" --output="$RUNS/slurm/pool_%j.out")
[ "$GPUS" != 0 ] && ARGS+=(--gres=gpu:$GPUS)
[ -n "${PARTITION:-}" ] && ARGS+=(--partition="$PARTITION")
[ -n "${QOS:-}" ] && ARGS+=(--qos="$QOS")
N=$(wc -l < "$Q" | tr -d ' ')
echo "$N runs in queue ($(cat "$RUNS/queue_pool.next") claimed) -> $JOBS $MODE jobs x $SLOTS slots$([ "$GPUS" != 0 ] && echo " x $GPUS GPUs")"
for j in $(seq 1 "$JOBS"); do ${SBATCH:-sbatch} "${ARGS[@]}" "$JOB"; done
