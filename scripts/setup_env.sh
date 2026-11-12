#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$AG_SCRATCH_ROOT"/{envs,downloads,tmp,runs} "$HF_HUB_CACHE" "$PIP_CACHE_DIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$AG_PROJECT_ROOT/artifacts/environment"
run_stamp=$(date -u +%Y%m%dT%H%M%SZ)
manifest_dir="$AG_PROJECT_ROOT/artifacts/environment/$run_stamp"
mkdir "$manifest_dir"
exec > >(tee "$manifest_dir/setup.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$manifest_dir/exit-code.txt"' EXIT
python3 -m venv "$AG_VENV_PATH"
"$AG_VENV_PATH/bin/python" -m pip install --upgrade pip
"$AG_VENV_PATH/bin/python" -m pip install -c "$AG_PROJECT_ROOT/configs/environment-constraints.txt" 'circuit-tracer @ git+https://github.com/decoderesearch/circuit-tracer.git@255d989e93be1299d53d67b59e9fd76a0e274b14' matplotlib
"$AG_VENV_PATH/bin/python" -m pip check | tee "$manifest_dir/pip-check.txt"
"$AG_VENV_PATH/bin/python" -m pip freeze > "$manifest_dir/requirements.freeze.txt"
"$AG_VENV_PATH/bin/python" --version > "$manifest_dir/python.txt"
printf 'Environment ready: %s\nManifest: %s\n' "$AG_VENV_PATH" "$manifest_dir"
