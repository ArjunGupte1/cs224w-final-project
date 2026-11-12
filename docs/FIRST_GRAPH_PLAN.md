# First attribution graph implementation plan

> Historical experiment record: author paths and old commands below describe the
> original run. For portable setup and current FP32 commands, use the root
> [README](../README.md) and [environment guide](ENVIRONMENT.md).

Status: job 1967796 completed. The raw graph and visualization export are saved;
save/reload and structural checks passed. User opened the viewer and inspected
a feature; individual-knockout validation is now the current milestone.
See [the runbook](FIRST_GRAPH_RUNBOOK.md) for commands. This milestone implements the first-graph
checkpoint in the plan of record; it does not complete Phase 1.

## 1. Scope and starting configuration

Load Gemma-2-2B base with original GemmaScope per-layer transcoders, run one
short prompt, attribute an explicitly identified output token, save the raw
graph, export a visualization, and verify the saved files.

`configs/first_graph.json` now drives the executable first-graph runner. Its starting settings are implementation choices to validate:

- Model `google/gemma-2-2b`; transcoders `mntss/gemma-scope-transcoders`.
- circuit-tracer commit `255d989e93be1299d53d67b59e9fd76a0e274b14`.
- TransformerLens backend, CUDA, bfloat16, CPU offloading.
- Current smoke prompt: `Q: What is the capital of Germany?\nA: Berlin\nQ: What is the capital of France?\nA:`, expected continuation ` Paris`.
  The original bare completion ranked Paris eighth; the top-answer guard stopped
  that run. The one-example QA format now specifies a short-answer continuation.
- Explicit answer-token attribution at the final prompt position. This is an
  answer-logit graph; it is not yet attribution to a correct-versus-competitor margin.
- Initial backward batch size 64; cap of 1,024 feature nodes for a manageable
  smoke test. The cap is an extraction budget, not a guarantee of graph size.
- Visualization thresholds 0.8 for nodes and 0.98 for edges, matching the
  upstream demo. These cumulative influence thresholds do not implement the
  proposal's approximately 32 incoming edges per node.

Model, compatibility-config, and original transcoder-weight revisions are now
pinned in the draft configuration using repository metadata. Access and runtime
validation remain pending.
The eventual runner must reject unresolved revisions. Check how the pinned
loader passes revisions; if necessary use pinned local snapshots and record
resolved paths rather than relying on moving default branches.

## 2. Storage contract

```text
/home/users/arjgupte/year1/autumn/cs224w/final-project/
├── README.md
├── configs/first_graph.json
├── data/prompts/first_graph.json
├── docs/FIRST_GRAPH_PLAN.md
├── project-tracking/{PLAN_OF_RECORD,PROGRESS_TRACKER}.md
├── scripts/
│   ├── env.sh
│   └── slurm/
├── src/ag_pruning/
└── artifacts/first-graph/<run-id>/       # created when a run starts

/scratch/users/arjgupte/year1/autumn/cs224w/final-project/
├── envs/circuit-tracer/                 # venv created during setup
├── cache/
│   ├── huggingface/                    # model/tokenizer/transcoder downloads
│   ├── pip/
│   ├── torch/
│   └── triton/
├── downloads/                          # optional pinned source snapshots
├── tmp/                                # temporary/offload files
└── runs/<run-id>/                       # transient run intermediates
```

`source scripts/env.sh` configures the scratch locations without downloading or
installing anything. Hugging Face credentials use a private home config path;
never copy credentials into run manifests. Existing credentials may require an
interactive login at setup time; do not print their contents.

Persist the successful first raw graph and visualization under home even if
large relative to source files. Weights, package environments, caches, and
intermediates remain in scratch. Measure disk usage before scaling collection.
No symlinks are necessary; explicit environment paths keep ownership clear.

## 3. Implementation sequence

### Step A — Set up and verify the environment

Create `scripts/setup_env.sh`: source the path configuration, create the scratch
venv using Python 3.12, install circuit-tracer at the pinned commit, and run
`pip check`. Select a compatible CUDA-enabled PyTorch build for the allocated
GPU/driver, then save the resolved dependency manifest and installation log.
The upstream dependency constraints are a starting point, not a tested lockfile.
Do not install the GNN training stack for this milestone.

Create `scripts/preflight.py` using lightweight checks for Python/package
versions, free storage, configured directories, and checkpoint access. Resolve
and save exact model, tokenizer, and transcoder revisions before extraction.
Check gated model access without logging credentials. A network or access
failure should identify the failed prerequisite and preserve useful diagnostics.

Separate login-node setup/access checks from CUDA checks inside a Slurm GPU
allocation. Current observation: this session is on `rice-04`, Python 3.12.3,
and `squeue -u arjgupte` lists no jobs. The earlier oat-02 allocation is historical.

### Step B — Implement loading and baseline capture

Create `src/ag_pruning/runtime.py` for config validation, run directories,
revision handling, model loading, and provenance capture. Keep a CLI wrapper in
`scripts/first_graph.py`; it should resolve paths independently of the caller's
working directory and fail before heavy downloads when configuration is invalid.

Load one replacement model. Tokenize the exact prompt with the model's actual
BOS behavior. Verify the expected answer is one continuation token in context;
do not take the final token of a multi-token answer as a silent workaround.
Record prompt token IDs, answer ID/string, position, top next-token predictions,
and the unmodified final-position logits needed to interpret the target.
If tokenization or prediction is unexpected, record it and revisit the smoke
prompt before running attribution. This does not set the final wrong-answer
or normalized-label policies for the dataset.

### Step C — Extract and serialize

Create `src/ag_pruning/extract.py`. Use `ReplacementModel.from_pretrained` and
`attribute` from the pinned package. Pass the validated answer token ID explicitly
via `attribution_targets` and apply the configured extraction budget. Record
actual settings, elapsed time, peak CUDA memory, and any fallback used.

On CUDA OOM, preserve diagnostics, release the failed process, and retry in a
new run with a smaller backward batch (e.g. 32 then 16). Record each change;
reducing the feature cap changes graph coverage and needs to be visible.

Save the raw graph using `graph.to_pt(...)` before visualization pruning.
Keep upstream node identities/types and signed adjacency weights intact. Do not
convert to a training graph or enforce top-32 edge pruning yet.

### Step D — Export and inspect

Use `create_graph_files` on the saved graph with the configured display
thresholds. Create `src/ag_pruning/inspect_graph.py` to reload the raw graph,
inspect its actual layout at the pinned version, and report:

- Feature/input/error/output node counts and nonzero edge count.
- Target token identity and prompt-token alignment.
- Adjacency dimensions, finite weights, sign counts, and valid node indices.
- Available layer/position/feature IDs and feature coverage/pruning metadata.
- Raw graph versus visualization counts and serialized file sizes.

Verify acyclicity and edge orientation using the package's node convention;
do not infer orientation solely from matrix row/column names. Preserve the
extraction budget and distinguish retained/attributed features from all active
features if the upstream object contains both.

Provide `scripts/view_graph.py` around the package's local visualization server.
Document SSH port forwarding for the host actually serving the graph. Visual
inspection should confirm recognizable prompt and output nodes and connected
features. Feature descriptions may require online lookup; graph serialization
and structural verification should remain useful without those descriptions.

### Step E — Run on a GPU and record the handoff

Add `scripts/slurm/first_graph.sbatch` once the runner is ready. Initial estimate:
one GPU, four CPU cores, 32 GB host RAM, two hours; validate scheduler options
and adjust from measured use. Submit only when ready, using the home project as
the working directory and writing logs to a unique run directory.

Record command/configuration, scheduler ID, host/GPU, results, and limitations in
the tracker. Keep the plan's broader scientific decisions open until needed.

## 4. Per-run artifact contract

| File or directory | Content |
| --- | --- |
| `config.resolved.json` | Exact prompt, settings, immutable revisions, seed, and paths |
| `environment/` | Python/package versions, pip freeze/check, driver/GPU, source revision or snapshot identity |
| `baseline.json` | Token IDs, prediction position, expected target, and top next-token logits/probabilities |
| `graph.pt` | Raw circuit-tracer graph before visualization pruning |
| `graph_files/` | Upstream visualization JSON and supporting files |
| `summary.json` | Run status, graph checks/counts, timing, peak GPU memory, sizes, limitations |
| `run.log` | Execution messages and failure details without credentials |

Write metadata as work proceeds. Mark success only after reload and validation.
Never overwrite a previous run directory. When no Git checkout exists, record
a source snapshot/hash manifest instead of inventing a commit ID.

## 5. Completion criteria

1. The pinned model/transcoders load on an allocated GPU.
2. The prompt and single target token are verified with the actual tokenizer.
3. The raw graph saves, reloads, and passes structural/finite-value checks.
4. A visualization export exists and can be opened through the local viewer.
5. Durable metadata identifies the exact inputs, software, hardware, budgets,
   graph counts, runtime, and memory use.

Knockouts, normalization, joint circuit masks, GNNs, pilot collection, and final
dataset graph sparsification belong to later milestones.

## 6. Sources checked for this plan

Read the README, package metadata, and demo code at the pinned commit:

- [README and supported GemmaScope transcoders](https://github.com/decoderesearch/circuit-tracer/blob/255d989e93be1299d53d67b59e9fd76a0e274b14/README.md)
- [Package dependency constraints](https://github.com/decoderesearch/circuit-tracer/blob/255d989e93be1299d53d67b59e9fd76a0e274b14/pyproject.toml)
- [Extraction, serialization, and visualization demo](https://github.com/decoderesearch/circuit-tracer/blob/255d989e93be1299d53d67b59e9fd76a0e274b14/demos/attribute_demo.ipynb)
- [Explicit token targets demo](https://github.com/decoderesearch/circuit-tracer/blob/255d989e93be1299d53d67b59e9fd76a0e274b14/demos/attribution_targets_demo.ipynb)

The attribution-targets notebook includes a historical branch-install cell;
use the pinned package commit above, not that cell, for this project.
