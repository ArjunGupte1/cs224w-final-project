# Learning to Prune Attribution Graphs

CS224W project: Arjun Gupte, Mridul Agarwal, and Sarthak Mangla.
Train a GNN to predict feature knockout importance, then test jointly selected circuits.

## Start here

- [Plan of record](project-tracking/PLAN_OF_RECORD.md): scientific contract and decisions.
- [Progress tracker](project-tracking/PROGRESS_TRACKER.md): observed results, jobs, next steps.
- [Environment](docs/ENVIRONMENT.md): pinned dependencies, access, setup.
- [Validated 16-node result](artifacts/first-knockouts/latest.json): original experiment pointer.

Historical bfloat16 runs include the original France example and two complete
antonym examples. New collection uses **FP32 for Gemma, GemmaScope, and logits**,
with TF32/autocast disabled. Existing bfloat16 artifacts are preserved for analysis;
they must be re-extracted in a fresh directory for FP32 collection. An actual-model FP32 smoke run passed on an L40S: 64 fresh graph features and
knockout labels, with 16 full intervention checks. The 32-test suite also passes.
This validates a short prompt; start with a small batch on your own GPU/dataset.

## Teammate quick start: your prompts, FP32 collection

For agent-assisted setup, give the agent
[AGENT_SETUP_HANDOFF.md](docs/AGENT_SETUP_HANDOFF.md).

Use Python 3.12 and a CUDA GPU in a Slurm allocation. Choose your own storage path
before setup; repeat the export when opening a new shell. Without an override,
`AG_SCRATCH_ROOT` defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/ag-pruning`:

```bash
export AG_SCRATCH_ROOT="/absolute/path/to/your/scratch/ag-pruning"
bash scripts/setup_env.sh
source scripts/env.sh
"$AG_VENV_PATH/bin/hf" auth login
"$AG_VENV_PATH/bin/python" -m unittest discover -s tests -v
```

Accept Gemma access on your Hugging Face account first (see the environment guide).
Place your records in a JSONL file, one prompt per line. For example:

```json
{"id":"example-001","family":"antonyms","text":"The opposite of \"hot\" is \"","expected_continuation":"cold","source":"your prompt construction","split":"exploratory"}
```

Replace `data/prompts/my_prompts.jsonl` below with that file's actual path. From the
project root, submit a small batch first:

```bash
sbatch scripts/slurm/collect.sbatch collect \
  --prompts data/prompts/my_prompts.jsonl \
  --all-features --validate-nodes 16 --viewer \
  --out artifacts/runs/my-dataset-fp32
```

This extracts fresh graphs, margin attribution, and labels in one FP32 run. Current
measurement semantics remain **zero ablation with a fixed baseline runner-up**.
Counterfactual generation/foils are left to the dataset owner; merely adding
counterfactual fields to a prompt record will not change the current metric.
Expected answers must be one token in context, top-ranked, and have baseline margin
above 0.5 for normalized labels. Failures are recorded per prompt. Review the batch
manifest before treating examples as completed data.

FP32 needs more memory than the historical bfloat16 runs. The shared Slurm wrapper
requests 48 GB host RAM after the smoke run peaked near 32 GB. Measured GPU
allocation was approximately 20 GiB on a 48 GB L40S. The default attribution
backward batch is reduced from 64 to 16; lower it further in a copied model config
for long prompts or smaller GPUs. No full-dataset capacity claim is made. Use a
new output path for changed code/configuration; the resume contract prevents mixing
FP32 and historical measurements. Old `.pt` files are not converted into new data.

## One collection command

From the project root, inside a GPU allocation:

```bash
source scripts/env.sh
# Extract the configured smoke graph and export its viewer:
"$AG_VENV_PATH/bin/python" scripts/collect.py graph --viewer

# Replace the path below with your own freshly extracted FP32 graph directory:
"$AG_VENV_PATH/bin/python" scripts/collect.py knockouts \
  --graph-run path/to/fp32-graph-directory --all-features \
  --out artifacts/runs/my-labels

# Extract graphs and labels for a prompt file, loading the model once:
"$AG_VENV_PATH/bin/python" scripts/collect.py collect --prompts data/prompts/pilot.jsonl --all-features --out artifacts/runs/pilot

# Joint-mask diagnostic on your graph:
"$AG_VENV_PATH/bin/python" scripts/collect.py joint-mask \
  --graph-run path/to/fp32-graph-directory
```

`pilot.jsonl` above is an example path, not a supplied dataset. A prompt record requires
`id`, `text`, and `expected_continuation`; include `family`, `source`, and `split`
for dataset work. A JSON list also works. Answers must be one continuation token
in the exact prompt context, and the model must predict the expected answer.
The collector records failures and continues with other prompts.

`graph`/`collect` use `configs/first_graph.json` by default; `knockouts`/`joint-mask`/`align`
use `configs/first_knockouts.json`. Override with `--config`. Standalone
`knockouts`, `joint-mask`, and `align` require `--graph-run` pointing to your
existing FP32 graph directory; there is no author-specific saved-run default. These remain exploratory configurations, not a
finalized dataset protocol. Without `--all-features`, labeling retains the original
16-node diagnostic sample.

Knockout collection now computes margin attribution first by default. It preserves
the original candidate identities/internal graph and writes `alignment/` alongside
labels. `--no-align-margin` explicitly disables it. The standalone `align` operation
computes these scores for an existing graph without repeating knockouts. Historical jobs/results are documented in the tracker.

To submit rather than use an existing allocation:

```bash
# Submit from this project's root; adjust time for the collection size.
sbatch --time=00:30:00 scripts/slurm/collect.sbatch knockouts \
  --graph-run path/to/fp32-graph-directory --all-features \
  --out artifacts/runs/my-labels
```

The wrapper uses the submission directory, avoiding hardcoded checkout paths.
The three `first_*.py` and `first_*.sbatch` files are compatibility wrappers.
`scripts/view_graph.py` still serves exported `graph_files/` directories.

## Results and resuming

Milestone antonym inputs are prepared in
[`data/prompts/antonyms_milestone.jsonl`](data/prompts/antonyms_milestone.jsonl)
(hot/cold, small/big, happy/sad), with three alternatives in
[`data/prompts/antonyms_backups.jsonl`](data/prompts/antonyms_backups.jsonl).
All six pass the pinned tokenizer's one-continuation-token check. Historical BF16
collection completed hot/cold and happy/sad; small/big was rejected on tied top
answers. FP32 hot/cold smoke collection also passed on a smaller graph. New
datasets and precisions require their own prediction and validation checks.
These are exploratory milestone examples, not final train/test data. Some inputs
have other plausible answers, recorded in the prompt metadata. Screen model
predictions and preserve failures before collecting accepted examples.

```text
artifacts/
  provenance/<content-hash>/    # shared source + environment snapshot
  runs/<batch>/
    manifest.json              # config, prompt list, snapshot, job attempts, completion/failures
    run.log                    # one batch log
    <prompt-id>/
      graph.pt                 # generated graphs; existing graphs referenced instead
      baseline.json            # target, competitor, input IDs, baseline logits
      baseline_logits.pt       # full baseline vector, for resume verification
      labels.jsonl             # canonical resumable node-label table
      sanity_checks.json       # control results
      summary.json / REPORT.md # compact results; report displays at most 16 rows
```

Operation-specific files include the resolved config, graph checks, optional viewer,
and joint-mask results. Reports do not display all labels; use `labels.jsonl` for analysis.

Rerun the **same command with the same `--out`** to resume. The collector locks each
batch, skips completed prompts/nodes, repairs a torn final JSONL append, and rejects
changed inputs/config/source/environment. Metadata writes are atomic. Do not edit
or share a live output directory between different collection contracts.

Labels retain feature identity, graph attributes, target/competitor logits, signed
margin change, normalization, derived magnitude target, runtime, and validation status.
The first 16 selected nodes per prompt receive repeated/independent/restoration checks
by default (`--validate-nodes N`); other rows explicitly say `primary_only`.
All forwards check hook cleanup and finite logits; controls run per prompt, with
baseline restoration checked at the end. Check coverage is reported in the summary.

By default, full-vocabulary knockout logits are **not saved**. Use
`--diagnostic-logits` to retain them for the checked nodes. Fixed target/competitor
logits remain in every label; changing the competitor later may require rerunning.
`--export-csv` produces a derived CSV when needed; JSONL remains canonical.

## Analyze a label table on CPU

```bash
"$AG_VENV_PATH/bin/python" scripts/analyze.py path/to/labels.jsonl --out artifacts/analysis/example
```

Candidate coverage is read from adjacent `summary.json`; otherwise provide
`--candidate-count`. Outputs are `metrics.json`, `REPORT.md`, and a scatterplot.
Metrics JSON schema v3 compares absolute direct attribution and, when present,
`graph_abs_influence` from circuit-tracer on exactly the same labeled nodes.
Influence propagates normalized absolute edges through indirect paths; its node
ranking is one component of circuit-tracer pruning, not the full node/edge
threshold procedure. GNN scores are pending model training.
Spearman uses average ranks for ties; top-k ties use graph row then node ID.
Values of k larger than the labeled set are reported as unavailable.
Current direct target-logit attribution and knockout margin effects differ in
output metric, so reports explicitly label this comparison as preliminary.
The original 16-node diagnostic is in `artifacts/analysis/france-16/`.

After margin extraction finishes, pass `--alignment path/to/alignment` to analysis.
It verifies source graph hash, prompt tokens, target/competitor IDs, baseline margin,
feature identities, and score-table checksum before joining scores to labels.
Margin baselines are reported separately from original target-only references.

The margin direction includes Gemma's output-softcap derivative. Direct scores are
the signed target contribution minus competitor contribution. The adapted influence
baseline replaces only the graph's output row with that difference before running
absolute-weight influence propagation. It is not the difference of two absolute
influence scores. Attribution remains a local linear estimate, while knockouts use
the nonlinear original model. The candidate set remains target-graph-selected.
Historical aligned antonym scores were produced in bfloat16. New FP32 scores must
be collected with their matching baseline, graph, and precision metadata.

## Milestone report, slides, and publication figures

```bash
source scripts/env.sh
"$AG_VENV_PATH/bin/python" scripts/milestone.py
```

This CPU command builds `artifacts/milestone-overleaf.zip`. Upload it to Overleaf
and select `main.tex` for the two-column report or `slides.tex` for the 16:9 Beamer
presentation, using pdfLaTeX. Plots are vector PDF plus high-resolution PNG.
Per-example graph HTML files are standalone hover-enabled views; node colors show
measured individual knockout effects, with unmeasured nodes gray.

The generator discovers the original validated sample and completed France/antonym
batches, deduplicates prompts in favor of greater coverage, and includes completed
joint-mask runs. Override inputs with `--runs`. It refuses unverified/incomplete label
results and records exclusions/checksums in `measurements.json`. The graph diagram
shows a declared display subset, not an evaluated pruned circuit. Antonym inputs
stay marked uncollected until completed results exist. No synthetic experiment
results are inserted. Rerun after the jobs finish to refresh the bundle.

Generated bundle files are overwritten when refreshed; keep editorial changes in
your Overleaf copy or change the generator. Local TeX compilation happens only if
`pdflatex` is installed; it is currently unavailable on this host. Figure rendering,
LaTeX environment/reference checks, and ZIP integrity were checked separately.

## Code and historical records

`src/ag_pruning/collection.py` owns orchestration/provenance/resume;
`extract.py`, `knockouts.py`, and `joint_mask.py` own the scientific operations.
`runtime.py` loads pinned checkpoints; `inspect_graph.py` checks graph structure.
Setup/cache/preflight utilities and `tests/` support those operations.

Existing `artifacts/first-*` runs and environment logs preserve original evidence.
The detailed first-graph plan/runbook and knockout protocol in `docs/` describe the
original experiments; use this README for current collection commands. Runs record
completion in their manifest; POR/tracker phase completion requires evidence review.

Code and durable results live under the checkout root, detected as
`AG_PROJECT_ROOT`. The venv, weights, and caches live under your configured
`AG_SCRATCH_ROOT`. Neither location depends on the original author's username
or directory layout. Historical paths in the POR/tracker describe old runs;
they are not required for a fresh collection.

The supplied job wrapper targets Slurm's `gpu` partition/QoS. On another cluster,
override these with `sbatch --partition=YOUR_PARTITION --qos=YOUR_QOS ...` using
values allowed by that cluster. The collector currently requires a Slurm GPU
allocation; plain workstation execution is not implemented. Credentials and
model caches do not come with a Git clone; authenticate with your own
Hugging Face account. Experiment outputs under `artifacts/` are now intended to be
committed, including graphs, labels, logs, figures, and report bundles. Historical
absolute paths inside run metadata are provenance; use paths in your checkout
when opening copied artifacts. To package your results, use
`scripts/milestone.py --runs path/to/your/run --out artifacts/my-milestone`;
the generator's default input list refers to this project's historical examples.
