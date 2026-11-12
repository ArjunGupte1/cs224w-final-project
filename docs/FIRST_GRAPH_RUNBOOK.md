# Run the first graph

> Historical experiment record: author paths and old commands below describe the
> original run. For portable setup and current FP32 commands, use the root
> [README](../README.md) and [environment guide](ENVIRONMENT.md).

Job **1967796 completed successfully** on oat-02/L40S. The raw graph and
visualization exports are saved at:

`artifacts/first-graph/20261110T082252.175318Z-gemma2-2b-france-first-graph/`

The graph passed save/reload and structural checks, and the user has opened the
viewer and inspected a feature. See the viewer command below; no new GPU job is
needed to view it. The current experiment is documented in
[FIRST_KNOCKOUT_PROTOCOL.md](FIRST_KNOCKOUT_PROTOCOL.md).

## Authenticate and verify access

In your own terminal, from the project root:

```bash
source scripts/env.sh
"$AG_VENV_PATH/bin/hf" auth login
"$AG_VENV_PATH/bin/python" scripts/preflight.py
```

Your account needs access to https://huggingface.co/google/gemma-2-2b .
Do not include your token in code, logs, commands shared in chat, or manifests.
The successful preflight records config access and metadata access to all 26
GemmaScope layer weight files. It does not download those weights.

## GPU execution

Check for existing allocations before requesting another:

```bash
squeue -u "$USER"
```

If no suitable allocation exists, the prepared batch wrapper can run preflight
and extraction in a new GPU job:

```bash
sbatch scripts/slurm/first_graph.sbatch
```

The wrapper has passed `sbatch --test-only`; this does not reserve a GPU or
submit a real job. The queued start estimate is scheduler-dependent. It requests
one GPU, four CPUs, 32 GB RAM, and two hours. Observe actual memory and time
before expanding the experiment.

Alternatively, within an existing Slurm GPU allocation, run:

```bash
source scripts/env.sh
"$AG_VENV_PATH/bin/python" scripts/preflight.py --require-cuda
"$AG_VENV_PATH/bin/python" -u scripts/first_graph.py
```

The runner refuses execution outside a Slurm allocation or without CUDA.
It loads exact pinned model/tokenizer and transcoder revisions, verifies that
` Paris` contributes exactly one continuation token, and checks that the answer
is the top prediction before extraction. A failed check preserves diagnostics.
The compatibility YAML is copied with revision-pinned references to Google's
original weights; the runner does not use floating weight references.

Runs are saved under `artifacts/first-graph/<UTC-run-id>/`. `summary.json` marks
whether generation and structural validation passed. Browser inspection is a
separate completion step. Backward-batch OOM retries must use a new run and a
recorded config change; no automatic fallback silently changes graph coverage.

## Open a saved graph

From the FarmShare host serving the graph:

```bash
source scripts/env.sh
"$AG_VENV_PATH/bin/python" scripts/view_graph.py artifacts/first-graph/<run-id>/graph_files --port 8041
```

Forward local port 8041 to that same host using your SSH client, then open
`http://localhost:8041/index.html`. If serving on a login node, use that node's
actual hostname; if serving inside a compute allocation, route the tunnel to
that compute node through the login gateway. Serving a saved graph does not
load model weights or require a GPU. Feature descriptions may require network.

## Checks completed before the first real run

- Dependency resolution and `pip check` passed; full freeze saved in home.
- PyTorch and circuit-tracer import on the login node.
- Five graph-validator tests pass without model weights: selected versus active
  feature mapping, negative weights, cycles, nonfinite weights, wrong targets,
  and reversed adjacency orientation are covered.
- CLI help and Python/Bash syntax checks pass.
- Runner rejects login-node execution before loading models.
- Slurm accepts batch resource syntax in test-only mode.

These checks do not validate real-model tokenization, graph extraction,
serialization, or GPU compatibility; those require the first GPU run.
