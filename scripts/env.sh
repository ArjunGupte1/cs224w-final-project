# Source from Bash: source scripts/env.sh
# Sets paths only; does not install packages, download weights, or launch jobs.
export AG_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Override this on clusters to use your allocated scratch filesystem.
export AG_SCRATCH_ROOT="${AG_SCRATCH_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/ag-pruning}"
export AG_VENV_PATH="$AG_SCRATCH_ROOT/envs/circuit-tracer"
export HF_HOME="$AG_SCRATCH_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$AG_SCRATCH_ROOT/cache/pip"
export TORCH_HOME="$AG_SCRATCH_ROOT/cache/torch"
export TRITON_CACHE_DIR="$AG_SCRATCH_ROOT/cache/triton"
export TMPDIR="$AG_SCRATCH_ROOT/tmp"
# Keep interactive Hugging Face credentials out of disposable scratch storage.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.config/huggingface/token}"
