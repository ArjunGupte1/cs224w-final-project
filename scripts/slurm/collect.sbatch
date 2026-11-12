#!/usr/bin/env bash
#SBATCH --job-name=ag-collect
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/environment/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project root}"
source scripts/env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
"$AG_VENV_PATH/bin/python" scripts/preflight.py --require-cuda
exec "$AG_VENV_PATH/bin/python" -u scripts/collect.py "$@"
