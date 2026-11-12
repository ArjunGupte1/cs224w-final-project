# Agent handoff: portable FP32 setup and dataset collection

Use this document as the instruction file for the agent helping the dataset owner.
Your task is to make this checkout run on **their machine/account and their prompt
file**, verify a small FP32 collection, and leave reproducible commands.

## 1. Inspect the environment before changing anything

Read the root [README](../README.md), [environment guide](ENVIRONMENT.md), and
the latest [progress entry](../project-tracking/PROGRESS_TRACKER.md). Inspect Git
status and preserve existing work. Determine:

- Actual checkout root and Python version. The tested environment is Python 3.12.
- Available CUDA GPU and VRAM, GPU scheduler, partition/QoS/account permissions.
- A writable scratch location with space for the venv, checkpoints, and temporary
  files. The original checkpoint cache occupied roughly 18 GB before the venv.
- The owner's actual prompt file and the intended output location.
- Whether their Hugging Face account can access the pinned Gemma checkpoint.

Useful read-only commands include `pwd`, `git status --short`, `python3 --version`,
`command -v sbatch`, and scheduler queries appropriate to the host. Inspect GPU
hardware from a compute allocation when required by that host.

Resolve machine-specific details from the available environment first. Ask the
owner for genuinely missing information, such as their dataset location or account
access. Do not assume the original author's home or scratch directories exist.

## 2. Preserve the experimental contract

The current implementation uses:

- Gemma-2-2B and GemmaScope per-layer transcoders, with immutable revisions in
  `configs/first_graph.json`.
- **FP32 model parameters, transcoders, activations, and measurement logits.**
  TF32 and autocast are disabled. Do not replace this with casting BF16 outputs.
- Individual zero ablation of a feature's decoder contribution at one
  `(layer, token position, feature index)` site.
- Original downstream recomputation: `freeze_attention=False`,
  `constrained_layers=None`.
- Expected answer versus the strongest **baseline runner-up**, fixed during
  interventions. The baseline margin must exceed 0.5 for the current label policy.
- Signed effects plus `log1p(abs(normalized_effect))` training targets.
- Additional repeat/independent-patch/restoration checks on 16 selected features
  per prompt by default; other rows explicitly record primary-only coverage.

Counterfactual generation and foil selection belong to the dataset owner and are
**not setup work**. Additional counterfactual JSON fields are not consumed by the
current metric. Implementing that metric later requires a separate, documented
protocol change. Do not silently change intervention semantics, margins,
normalization, thresholds, or validation tolerances to make a run pass.

## 3. Configure the owner's paths and dependencies

The Python code locates the checkout from `__file__`; `scripts/env.sh` detects
`AG_PROJECT_ROOT`. No source edit is needed for a different checkout path.

From the checkout root, replace the placeholder below with a real writable path:

```bash
export AG_SCRATCH_ROOT="/absolute/path/to/owners/scratch/ag-pruning"
bash scripts/setup_env.sh
source scripts/env.sh
```

Repeat the export before sourcing `env.sh` in new shells, or persist it in the
owner's shell/job environment. Without an override, storage defaults to
`${XDG_CACHE_HOME:-$HOME/.cache}/ag-pruning`; cluster scratch is preferable when
home quotas are small. Setup creates the venv/cache/tmp directories.

Use the pinned setup script and `configs/environment-constraints.txt`. Do not
perform unbounded dependency upgrades. In particular, the tested stack uses
PyTorch 2.9.1, TransformerLens 2.16.1, Transformers 4.57.3, NumPy 1.26.4,
PyArrow 21.0.0, and Matplotlib 3.11.2.

The owner must accept any required model license/access terms and authenticate
with their own account:

```bash
"$AG_VENV_PATH/bin/hf" auth login
"$AG_VENV_PATH/bin/python" scripts/preflight.py
"$AG_VENV_PATH/bin/python" -m unittest discover -s tests -v
```

Never put access tokens in prompt files, source code, commands committed to Git,
or handoff notes. If access fails, report the model and error type and identify
the human action required. Do not reuse the original author's credentials.

The source currently passes 32 tests. CPU tests/preflight do not substitute for
an actual-model GPU acceptance run on the owner's environment.

## 4. Adapt the launch configuration

`scripts/slurm/collect.sbatch` is the shared wrapper. It currently requests:

- `gpu` partition and `gpu` QoS (FarmShare names).
- One GPU, four requested CPUs, 48 GB **host** RAM, 15-minute limit.

Submit from the checkout root, since the wrapper uses `SLURM_SUBMIT_DIR` and a
relative log path. Ensure `artifacts/environment/` exists; setup creates it.

On another cluster, use that site's permitted partition/QoS/account/GPU flags.
Prefer `sbatch` command-line overrides; if a header directive is invalid there,
make a narrowly scoped site-wrapper adjustment and document it. Do not copy
author-specific `--chdir` or log paths into a wrapper. Confirm the scratch-root
export reaches the batch job.

The collector currently requires Slurm. If the host has no Slurm, report that
launcher limitation and agree a separate local-GPU launch adaptation with the
owner. **Do not fake `SLURM_JOB_ID` to bypass the guard.**

One short FP32 smoke run was validated on a 48 GB L40S, with approximately 20 GiB
peak GPU allocation and 32 GiB host RSS. It used 64 feature nodes and backward
batch 8. Production defaults are up to 1,024 nodes and backward batch 16; longer
prompts can require more memory/time. Lower the backward batch in a copied model
config if needed; retain FP32. Do not promise full-dataset capacity from this test.

## 5. Prepare the owner's prompt file

Use JSONL (one record per line) or a JSON list. Minimum fields are `id`, `text`,
and `expected_continuation`; also preserve family, source, and split metadata.

```json
{"id":"owner-example-001","family":"antonyms","text":"The opposite of \"hot\" is \"","expected_continuation":"cold","source":"owner-generated exploratory prompt","split":"exploratory"}
```

IDs must be unique and safe directory names. The expected continuation must add
exactly one token in the exact prompt context; leading spaces matter. The model
must predict that answer, and the margin guard must pass. Preserve failed-example
records and plausible alternative answers. Do not treat another valid completion
as a model error merely to force acceptance. Keep related prompt/answer pairs
grouped when the owner later defines dataset splits.

## 6. Validate one prompt before collecting the dataset

Create a one-record subset of the owner's file. Copy the model config and set
`attribution.max_feature_nodes` to 64 and `attribution.batch_size` to 8 for the
initial acceptance run. Keep checkpoint revisions and `model.dtype=float32`.
Store these small smoke inputs in a documented local location.

Example submission, after replacing the input paths and any site-specific flags:

```bash
sbatch scripts/slurm/collect.sbatch collect \
  --config path/to/fp32-smoke-config.json \
  --prompts path/to/one-prompt.jsonl \
  --all-features --validate-nodes 16 --viewer \
  --out artifacts/runs/owner-fp32-smoke
```

The wrapper runs GPU preflight and loads the model once. Per prompt it checks the
baseline, extracts the graph, computes margin alignment, and collects labels.
Review actual files, not just scheduler exit status:

- Batch `manifest.json`: prompt complete and FP32/TF32/autocast settings recorded.
- Prompt `graph_summary.json`: finite, acyclic graph with expected identities.
- `alignment/alignment.json`: validation passed with declared check errors;
  score-table checksum matches `margin_scores.jsonl`.
- `summary.json` and `sanity_checks.json`: completion and all recorded checks pass.
- `labels.jsonl`: unique identities, row count equals the measured candidate count,
  raw change equals baseline margin minus intervened margin, explicit check coverage.
- Baseline answer/competitor and source/input provenance are the intended ones.

Failing guards need diagnosis. Do not loosen tolerances or disable checks silently.
Report timing, memory, rejected examples, and any remaining limitation.

## 7. Collect and analyze the requested dataset

After the small run passes, use the owner's full prompt file with a fresh output
directory and an appropriate resource/time budget:

```bash
sbatch scripts/slurm/collect.sbatch collect \
  --prompts path/to/owners-prompts.jsonl \
  --all-features --validate-nodes 16 --viewer \
  --out artifacts/runs/owner-dataset-fp32
```

The default model config is `configs/first_graph.json`; `--prompts` supplies the
actual dataset. There is no dependency on the original France run. Standalone
`knockouts`, `align`, and `joint-mask` operations require `--graph-run` pointing
to an actual freshly extracted FP32 graph directory.

Resume with exactly the same command and `--out`. Changed inputs/code/configuration
require a new output directory. Old BF16 graphs/labels cannot be converted into
FP32 evidence. A batch may retain completed prompts even if another prompt fails;
check each manifest entry before using its data.

For one completed prompt, generate analysis on CPU:

```bash
"$AG_VENV_PATH/bin/python" scripts/analyze.py \
  artifacts/runs/owner-dataset-fp32/PROMPT_ID/labels.jsonl \
  --alignment artifacts/runs/owner-dataset-fp32/PROMPT_ID/alignment \
  --out artifacts/analysis/owner-example
```

Use explicit `--runs` with `scripts/milestone.py` for the owner's presentation;
that script's default inputs refer to the original project's examples. Generated
plots, graphs, labels, and run tensors under `artifacts/` are intended to be
committed and shared. Model checkpoint caches and virtual environments remain
outside the repository and must be set up on the owner's machine. Historical
absolute paths in artifact metadata describe the original host; use local checkout
paths when reopening copied data.

## 8. Leave a concrete handoff

Record the checkout revision, Python/dependency versions, scratch configuration,
exact launch command, scheduler job ID, output directory, measured dtype, check
outcomes, labeled-node coverage, runtime/memory, and failures. List site-specific
changes separately from scientific changes. Keep source changes reviewable and
preserve existing artifacts. Do not publish a dataset or send messages to teammates
without the owner's authorization.

Historical absolute paths in the POR/tracker are provenance, not setup requirements.
The active README/scripts/configs should contain no original-author filesystem paths.
