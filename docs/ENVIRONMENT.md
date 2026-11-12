# Environment setup and preflight

From the project root:

```bash
bash scripts/setup_env.sh
source scripts/env.sh
"$AG_VENV_PATH/bin/python" scripts/preflight.py
```

Setup installs the pinned circuit-tracer source in the scratch venv, constrained
by `configs/environment-constraints.txt`, then checks dependencies and saves a
full package freeze under `artifacts/environment/<timestamp>/` in home.
Installation logs and exit status are retained even on failure.

The initial constraints use PyTorch 2.9.1 (CUDA 12.8 wheel), TransformerLens
2.16.1, Transformers 4.57.3, NumPy 1.26.4, and PyArrow 21.0.0.
PyArrow 26 required NumPy 2 at import and was incompatible with this stack. GPU compatibility remains subject
to the allocated node's driver and CUDA preflight; import success alone does not
validate GPU execution.

Gemma access requires your own Hugging Face account:

1. Review/accept access at https://huggingface.co/google/gemma-2-2b .
2. Authenticate from your terminal (never paste credentials in chat):

   ```bash
   source scripts/env.sh
   "$AG_VENV_PATH/bin/hf" auth login
   ```

3. Rerun preflight. If the original GemmaScope weight repository requires access,
   follow the access instructions at https://huggingface.co/google/gemma-scope-2b-pt-transcoders .

Preflight checks imports, scratch paths, config access, immutable revisions, and
metadata access to all 26 transcoder weight files without downloading weights.
The compatibility config and actual weights live in separate repositories; both
are recorded. Successful access resolution writes `config.resolved.json` next
to the preflight report. It does not overwrite the draft source configuration.

Inside a Slurm GPU allocation, also run:

```bash
source scripts/env.sh
"$AG_VENV_PATH/bin/python" scripts/preflight.py --require-cuda
```

This additionally checks CUDA availability and GPU identity/VRAM. Current
collection is FP32; preflight records the dtype and full-precision matmul policy.
It does not load Gemma or generate a graph.

Set `AG_SCRATCH_ROOT` to your own absolute storage path before setup and before
sourcing `scripts/env.sh` in a new shell. Without an override the default is
`${XDG_CACHE_HOME:-$HOME/.cache}/ag-pruning`. Choose your own cluster scratch
location explicitly to avoid filling your home quota. The venv and model cache live under that
scratch root. Shared Slurm scripts must be submitted from the checkout root.
