#!/usr/bin/env bash
#SBATCH --job-name=gemma-knockouts
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/home/users/arjgupte/year1/autumn/cs224w/final-project
#SBATCH --output=/home/users/arjgupte/year1/autumn/cs224w/final-project/artifacts/environment/slurm-%j.log
set -euo pipefail
source scripts/env.sh
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
nvidia-smi
"$AG_VENV_PATH/bin/python" scripts/preflight.py --require-cuda
# Run the single process in the batch allocation, as with GPU preflight above.
# FarmShare rewrites CPU allocation variables; a nested srun sees conflicting values.
exec "$AG_VENV_PATH/bin/python" -u scripts/first_knockouts.py
