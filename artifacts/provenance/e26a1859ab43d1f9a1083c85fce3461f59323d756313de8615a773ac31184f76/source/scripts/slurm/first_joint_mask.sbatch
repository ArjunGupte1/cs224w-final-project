#!/usr/bin/env bash
#SBATCH --job-name=ag-collect
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/environment/slurm-%j.log
set -euo pipefail
# Compatibility wrapper; submit collect.sbatch for new work.
exec bash "${SLURM_SUBMIT_DIR:?}/scripts/slurm/collect.sbatch" joint-mask "$@"
