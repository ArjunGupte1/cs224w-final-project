#!/bin/bash
# Submit run_suite.sh groups to SLURM as a job array: each array task takes PER_TASK runs from the queue and runs
# them in parallel on one GPU (the GNNs are small; several share a GPU easily). Resumable like run_suite.sh: runs
# whose results JSON exists are left out of the queue, so resubmitting picks up only what is missing.
#
#   ACCOUNT=<acct> PARTITION=<partition> SETUP='source ~/envs/attrgnn/bin/activate' \
#     bash gnn/slurm_suite.sh /abs/path/graphs_k16.pt /abs/path/runs/suite scale lofo only curve
#
# Required: ACCOUNT, and SETUP (shell commands that put the right `python` on PATH inside the job, e.g. module
# loads plus a venv activate). Optional: PARTITION, QOS, TIME (default 04:00:00), PER_TASK (runs per GPU, default
# 4), CPUS (default 4 per run), MEM (default 8G per run: each run holds the whole dataset in RAM), MAXPAR (array
# tasks at once, default 8), plus every run_suite.sh knob (SEEDS, DIM, COMMON, ...). SBATCH=echo prints the
# submission instead of submitting.
set -euo pipefail
DATA=$1; RUNS=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your SLURM account}"
: "${SETUP:?set SETUP to the commands that activate the python environment inside the job}"
PER_TASK=${PER_TASK:-4}; CPUS=${CPUS:-4}; MEM_PER_RUN=${MEM:-8G}; TIME=${TIME:-04:00:00}; MAXPAR=${MAXPAR:-8}
SBATCH=${SBATCH:-sbatch}
case $DATA in /*) ;; *) echo "graphs path must be absolute (jobs run elsewhere)" >&2; exit 1 ;; esac
case $RUNS in /*) ;; *) echo "runs dir must be absolute" >&2; exit 1 ;; esac

# 1. write the queue without running it (one train.py command per line)
DRY_RUN=1 DEVICE=${DEVICE:-cuda} THREADS=$CPUS bash "$HERE/run_suite.sh" "$DATA" "$RUNS" "$@"
Q="$RUNS/queue.txt"
N=$(wc -l < "$Q" | tr -d ' ')
[ "$N" -gt 0 ] || { echo "nothing to run"; exit 0; }
cp "$Q" "$RUNS/queue_slurm.txt"   # frozen copy the array tasks read
TASKS=$(( (N + PER_TASK - 1) / PER_TASK ))
MEM_NUM=${MEM_PER_RUN%G}

# 2. the per-task script: lines [t*PER_TASK+1, (t+1)*PER_TASK] of the frozen queue, in parallel
JOB="$RUNS/slurm_task.sh"
cat > "$JOB" <<EOF
#!/bin/bash
set -uo pipefail
$SETUP
cd "$HERE/.."
start=\$(( SLURM_ARRAY_TASK_ID * $PER_TASK + 1 )); end=\$(( start + $PER_TASK - 1 ))
sed -n "\${start},\${end}p" "$RUNS/queue_slurm.txt" | { while IFS= read -r cmd; do sh -c "\$cmd" & done; wait; }
EOF
chmod +x "$JOB"

# 3. submit
mkdir -p "$RUNS/slurm"
ARGS=(--job-name=attrgnn-suite --account="$ACCOUNT" --array="0-$((TASKS - 1))%$MAXPAR" --gres=gpu:1
      --nodes=1 --ntasks=1 --cpus-per-task=$((CPUS * PER_TASK)) --mem="$((MEM_NUM * PER_TASK))G" --time="$TIME"
      --output="$RUNS/slurm/%A_%a.out")
[ -n "${PARTITION:-}" ] && ARGS+=(--partition="$PARTITION")
[ -n "${QOS:-}" ] && ARGS+=(--qos="$QOS")
echo "$N runs -> $TASKS array tasks of up to $PER_TASK runs each ($MAXPAR at a time)"
$SBATCH "${ARGS[@]}" "$JOB"
echo "after the array finishes: python $HERE/summarize_suite.py --runs $RUNS"
