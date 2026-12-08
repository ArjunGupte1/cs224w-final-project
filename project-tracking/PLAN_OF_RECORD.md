# Plan of Record

## Learning to Prune Attribution Graphs with Graph Neural Networks

- **Created:** 2026-11-09 (America/Los_Angeles)
- **Team:** Arjun Gupte, Mridul Agarwal, Sarthak Mangla
- **Status:** First graph and individual-knockout sanity checks validated on one prompt; Phase 1 remains in progress pending joint circuit masking.
- **Progress and session handoffs:** [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md)
- **Proposal:** `../cs224w_project_final.pdf` relative to this document (read-only reference in the FarmShare project root).
- **Original local repository:** `/Users/arjun/Documents/Stanford/Year 1/Autumn Quarter/CS 224W/Final Project/cs224w-final-project`
- **FarmShare project directory (code and saved results):** `/home/users/arjgupte/year1/autumn/cs224w/cs224w-final-project/` (current checkout; earlier runs used `final-project`)
- **FarmShare scratch directory (environment, caches, temporary files):** `/scratch/users/arjgupte/year1/autumn/cs224w/final-project/`

This document is the main implementation guide for the whole project. It preserves the final proposal's intended experiment while making unresolved decisions explicit. The progress tracker records what actually happened. Neither an unchecked plan item nor an intended experiment is evidence of completed work.

## 1. Working rules

1. At the beginning of each session, read this document and the latest entry in the progress tracker before making changes. Inspect the repository's current state and preserve teammates' work.
2. Keep project changes, code, generated project artifacts, and implementation notes inside this repository. The proposal in the parent folder may be read; do not modify it or the synced ChatGPT project files.
3. Work incrementally through the phases below. Resolve a decision before doing work that depends on it; independent preparation can continue. Record routine implementation choices without repeatedly asking for permission. Discuss changes to the scientific objective, intervention meaning, evaluation, or project scope with Arjun before treating them as settled.
4. Separate **proposal commitments**, **working recommendations**, and **accepted decisions**. Do not silently turn recommendations or open questions into requirements attributed to the PDF.
5. Update the tracker at meaningful milestones and at session end. Record concrete outputs, validation, pending work, and the exact next step. Preserve previous dated entries; append corrections or follow-up sessions instead of rewriting history.
6. Keep this plan current when a decision is settled or the agreed scope changes. Add a decision-log entry with the reason and affected artifacts. Direct user instructions take precedence over this plan.
7. Do not mark a phase complete without the evidence specified by its completion criteria. An experiment with no improvement is still a valid result; report it faithfully.
8. This is a three-person project. Keep ownership and interfaces explicit, avoid concurrent edits to shared files, and leave reproducible handoffs. Workstream assignments remain open until the initial experiments are reviewed.
9. For the initial documentation session, create only this plan and the tracker. Implementation begins in a subsequent step of the discussion.

First-graph implementation details and storage layout: [FIRST_GRAPH_PLAN.md](../docs/FIRST_GRAPH_PLAN.md).

## 2. Research objective and proposed contribution

Train a GNN to estimate the importance of individual language-model features from an attribution graph, using measured feature knockouts as supervision. Use predicted scores to select a smaller circuit on unseen prompts without exhaustively knocking out every candidate feature.

The hypothesis is that graph neighborhoods provide useful information about nonlinear knockout effects beyond the existing node-level attribution and activation signals. The experiment must establish both ranking quality and the behavior of the jointly selected circuit.

The intended contributions are a dataset of real-model attribution graphs paired with knockout labels, a learned pruning method, and evidence about its accuracy and computational cost. The proposed architecture combines existing directed message-passing and GINE-style ideas; do not claim a novel convolution operator without additional justification. Knockout labels are intervention-specific measurements, not ground-truth circuit membership.

## 3. Pipeline specified by the proposal

### 3.1 Model, prompts, and graphs

| Component | Proposal specification |
| --- | --- |
| Language model | Gemma-2-2B |
| Feature representation | GemmaScope transcoders through `circuit-tracer` |
| Main prompts | 5,000 total across multi-hop geographic reasoning, addition, subject-verb agreement, antonyms, and Wikidata facts |
| Answer format | Single-token answers; validate against the actual tokenizer and prompt formatting |
| Out-of-distribution evaluation | 500 FineWeb snippets, reserved for testing only |
| Graph | One DAG per prompt; approximately 1,000 feature nodes, plus error, input-token, and output-logit nodes |
| Sparsification | Approximately 32 strongest incoming edges per node, targeting approximately 30,000 edges per graph |
| Dataset release | Attribution graphs and knockout labels on Hugging Face |

These counts are proposal targets, not measured properties or guarantees. The proposal does not specify family quotas, concrete prompt datasets/templates, split ratios, or a pilot size.

### 3.2 Supervision

For prompt \(x\), let \(m(x)\) be the correct-token versus runner-up-token logit margin. For feature node \(v\), let \(m_{-v}(x)\) be the margin after turning that feature off:

\[
\Delta_v = \frac{m(x)-m_{-v}(x)}{m(x)}.
\]

The actual regression target in the proposal is:

\[
y_v = \log(1+|\Delta_v|).
\]

Keep the distinction explicit: the raw effect is signed; the proposed training target measures magnitude. Training is supervised on feature nodes. Other node types provide graph context; their handling must be defined separately.

### 3.3 GNN and scoring

Node inputs: activation, attribution, distance to activation threshold, layer number, and degree. Edge inputs: signed weights and relative strengths. Exact definitions and scaling are still open.

The proposed update is:

\[
h_v^{(\ell+1)} = \operatorname{MLP}\left((1+\epsilon)h_v^{(\ell)}
+ \alpha\sum_{u\in N_{\mathrm{in}}(v)}\phi_{\mathrm{in}}(h_u^{(\ell)},e_{uv})
+ (1-\alpha)\sum_{w\in N_{\mathrm{out}}(v)}\phi_{\mathrm{out}}(h_w^{(\ell)},e_{vw})\right),
\]

\[
\phi_{\mathrm{in/out}}(h,e)=\operatorname{ReLU}(h+W_{\mathrm{in/out}}e).
\]

Start from four message-passing layers, treating depth as tunable. A linear head predicts \(s_v=w^\top h_v^{(4)}\), trained with mean squared error against \(y_v\). Rank nodes directly by predicted score and select the top \(k\).

The architecture uses edge weights as input features, not as literal signed message multipliers. A negative edge feature need not yield a negative message. Implement the stated operation explicitly and verify edge alignment in both directions. Do not assume a generic directed wrapper forwards edge attributes or reproduces this equation.

### 3.4 Evaluation and comparisons

- **Ranking:** Spearman correlation and precision@\(k\) against the measured knockout-based reference ordering; resolve the magnitude/signed convention consistently.
- **Circuit faithfulness:** Keep the selected feature set and measure the retained original logit margin under an explicitly defined joint intervention.
- **Attribution baselines:** Raw attribution, influence pruning, threshold pruning, and second-order corrected attribution.
- **GNN baselines:** GCN, GraphSAGE, and GATv2.
- **Node-only baselines:** MLP and XGBoost on the same node input features, without message passing.
- **Reference rankings:** Random-\(k\) and measured individual-knockout ranking.
- **Experiments:** Pilot attribution-versus-knockout disagreement, baseline comparisons, FineWeb transfer, and design ablations.

The PDF calls measured knockout ranking a ceiling. Use it as an oracle reference for **individual-effect ranking**, not as a guaranteed ceiling on the faithfulness of a jointly selected circuit. Redundancy and interactions prevent that guarantee.

Inference still requires graph extraction. Report its cost separately from scoring and compare end-to-end costs; one GNN pass does not eliminate graph construction or training-label collection.

## 4. Decisions to resolve before dependent implementation

As of 2026-11-10, D01 model access, immutable revisions, backend, precision, installation, and first-graph execution are verified. The user opened the graph viewer. D02–D04 are authorized for the **individual-knockout milestone** described below; API semantics must pass runtime checks before labels are considered validated. D05–D06 have a limited exploratory definition, not a finalized dataset schema. D07–D12 remain open. The user explicitly authorized finishing the proposed knockout checks and small effect table; this does not imply completion of the full Phase 1 joint-mask requirement.

| ID | Decision and required clarification | Working recommendation / evidence needed | Resolve before |
| --- | --- | --- | --- |
| D01 | **Verified for first graph:** Gemma-2-2B base, original GemmaScope PLTs, TransformerLens, bfloat16, FarmShare L40S. Exact model/config/weight revisions in `configs/first_graph.json`; installed constraints include PyArrow 21.0.0. | Source, dependency freeze, GPU preflight, and successful job 1967796 saved. Intervention support is checked in this milestone. | First graph complete; intervention runtime next |
| D02 | **Runtime-validated for this prompt:** identity `(layer, token position, feature index)`; set that feature contribution to zero via decoder-direction removal at original MLP output. Explicit `freeze_attention=False`, `constrained_layers=None`. | Preserve the current reconstruction residual at the intervened layer; all downstream original attention/norms/MLPs recompute. Validate API against an independent patch and no-op/repeat/restoration checks. This is not a fixed-error replacement network. | Individual labels |
| D03 | **Runtime-validated for this prompt:** Paris token 7127 at the final prompt position; strongest baseline alternative fixed across interventions (saved run suggests France 6081; recompute/verify). | Require correct top prediction; preserve logits and signed raw margin changes. Normalize only when baseline margin exceeds the declared 0.5-logit diagnostic floor, otherwise null/invalid; no epsilon. Broader dataset policy remains open. | Individual labels |
| D04 | **Preserve proposal magnitude objective:** retain signed margin change and signed normalized effect, then `log1p(abs(effect))` as training target. | No claim that large negative support is positive evidence. Exploratory comparisons are descriptive. | Individual labels |
| D05 | **Exploratory subset:** candidates are the 1,024 selected feature nodes in saved raw graph; input/error/output nodes are context. Raw edges are `adjacency[target, source]`. | Sample high direct-answer attribution and seeded other features, including layer 12/feature 2082/position 13. Record every selection reason; no full-graph ranking claims or top-32 pruning. Final candidate/schema choices open. | Small knockout sample |
| D06 | **Partial diagnostic definition:** signed direct edge into Paris output plus absolute normalized graph influence, activation, and stable node identity are recorded. | Existing graph attributes Paris only, whereas labels measure Paris-versus-competitor margin. Name this mismatch explicitly; do not treat the columns as matched-margin benchmark evidence. Final node/edge features and threshold distance remain open. | Small table now; dataset feature schema later |
| D07 | **Exploratory one-prompt mask defined; execution pending:** apply `feature_intervention` to the 1,024 selected graph feature nodes. The all-kept control sets each to its live original activation; the selected mask keeps top 64 by absolute direct Paris-logit edge (stable graph-row tie break) and zeros the other selected graph features. | Features outside the graph's selected-feature set stay in the original model; error/input/output nodes are not intervened on. At masked sites, circuit-tracer preserves the current-input original MLP residual and downstream original computation recomputes (`freeze_attention=False`, `constrained_layers=None`). This tests a graph-selected mask, not complete-network feature ablation. Compare all-kept full logits against baseline and report the top-64 Paris-versus-France margin. The graph edge/mask ranking target remains Paris logit, so treat the mask as exploratory. | Phase 1 circuit sanity check |
| D08 | Prompt construction, family allocation, and train/validation/test grouping | Split whole prompts/graphs. Group related templates, entities, or near-duplicates as needed. Fit preprocessing on training data only. | Phase 2 pilot design; finalize before Phase 3 |
| D09 | Pilot size, feature-label coverage, graph budgets, and affordable compute | Begin with a small timed sample; choose expansion from observed cost. Label candidates exhaustively where feasible; disclose sampling and avoid presenting subset rankings as full-graph rankings. | Phase 2 collection |
| D10 | Evaluation values of k, tie policy, undefined correlations, aggregation, and uncertainty | Compare methods on the same candidate set and budgets. Report per-prompt/per-family results; use prompts, not correlated nodes, as the main uncertainty unit. | Phase 2 analysis |
| D11 | FineWeb target position, target token, competitor, and filtering | Specify whether the target is the observed continuation or model prediction. Keep FineWeb out of training, tuning, and feature-normalizer fitting. | Phase 3 evaluation-data specification |
| D12 | Ownership, shared interfaces, and integration workflow after pilot | Agree a graph/label schema and evaluation contract before splitting work. Owners remain unassigned until the team discusses the pilot. | Parallel work after Phase 2 |

Additional interpretation requirements:

- Normalized effects and retained-margin ratios can be negative or exceed one; do not report them as inherently bounded percentages.
- With a near-zero original margin, normalized labels and faithfulness ratios can be unstable even after applying the logarithmic target transform.
- Individual knockouts measure a different intervention from retaining a set of nodes. Evaluate both rather than inferring circuit quality from ranking alone.
- Future held-out-family evaluation is a possible extension. The final PDF explicitly commits to FineWeb transfer, not a specific held-out-family protocol.
- Public availability of input data does not by itself settle redistribution permissions. Check applicable licenses and provenance when preparing the proposed release.

## 5. Implementation phases and completion criteria

### Phase 0 — Define the experiment

**Goal:** Agree on the minimum scientific and operational contract needed for a trustworthy one-prompt experiment.

- Review D01–D07 and settle definitions required for Phase 1.
- Identify available compute, model access, and checkpoint compatibility.
- Select one initial prompt and verify the intended answer format.
- Define the fields to preserve for prompts, graph nodes/edges, and interventions.
- Outline D08–D10 sufficiently to plan the pilot; defer unrelated training choices.

**Completion evidence:** Recorded decisions for every Phase 1 dependency, an explicit one-prompt experiment specification, and a documented execution environment. Open later-phase decisions are allowed and must remain visible.

### Phase 1 — Validate one prompt end to end

**Goal:** Demonstrate that the extracted graph, measured labels, and circuit intervention refer to the intended computation.

- Load the pinned model and transcoders; record the baseline logits, target/competitor IDs, and margin.
- Extract a graph and inspect node identities, node types, edge direction/signs, feature availability, and pruning metadata.
- Perform a small set of individual feature knockouts, preserving signed effects, raw margin changes, normalized effects, and transformed targets.
- Verify no-op intervention behavior, repeatability within a declared tolerance, and restoration of the unmodified state between interventions.
- Validate the joint-mask operation: all-kept should reproduce its declared baseline; a selected subset should apply the intended intervention.
- Save the example, run configuration, results, and reproduction instructions inside the repository's agreed artifact layout.

**Completion evidence:** A reproducible one-prompt artifact with validated graph-to-feature alignment, interpretable intervention outputs, passed sanity checks, and initial timing/memory measurements. No GNN training is required.

### Phase 2 — Run and analyze a small pilot

**Goal:** Establish the size of attribution–knockout disagreement and the cost of collecting useful supervision.

- Set pilot size, candidate coverage, family coverage, and edge/node budgets from Phase 1 measurements.
- Collect graphs and labels using the validated procedure. Mark this exploratory set so it does not silently become the final held-out test set.
- Compare raw-attribution and knockout-magnitude rankings; inspect top-k disagreement and illustrative cases.
- Inspect effect signs, zero/near-zero margins, outliers, and performance by prompt family where sample size permits.
- Test sensitivity to graph sparsification on a manageable subset.
- Evaluate selected sets with the validated circuit-mask procedure on a small subset; do not substitute ranking agreement for faithfulness.
- Measure graph extraction time, knockout throughput, storage, memory, and failure rates. Extrapolate full collection cost with explicit assumptions.
- Record a proceed/adjust decision and propose the next workstream split for the team.

**Completion evidence:** A reproducible pilot summary with coverage, ranking metrics, selected-set observations, failure cases, measured costs, and remaining limitations. A negative result is acceptable; lack of evidence must not be reported as success.

**Tonight's target (2026-11-09, revised in session 2):** Load Gemma-2-2B with compatible GemmaScope transcoders, run one prompt, and generate a saved attribution graph that can be inspected. This supersedes tonight's earlier phases 0–2 target; the full project phases remain unchanged.

**Intermediate milestone — first graph:** Settle compute, checkpoint/access, prompt, output attribution target, and extraction settings. Save the raw graph, a viewable export, and run metadata. Inspect node/edge counts and target-token identity. Knockouts, label normalization, joint circuit masking, and pilot analysis remain later work; their open decisions do not block graph generation. Completing this milestone does not mean the full Phase 1 is complete.

### Phase 3 — Build the reproducible dataset

Finalize prompt sources, quotas, grouped splits, schema, feature definitions, normalization, and release provenance. Collect and validate the proposed main dataset and define the untouched FineWeb evaluation set. Checkpoint collection so failed runs can resume without duplicate or misaligned labels.

**Completion evidence:** Versioned manifests, validated graph/label alignment, split-integrity checks, collection statistics, and documented deviations from proposal scale, if any.

### Phase 4 — Establish non-GNN baselines

Implement and evaluate the proposed attribution methods, random selection, measured-knockout reference ranking, MLP, and XGBoost. Verify baseline applicability and extra compute requirements. Use common candidates, splits, metrics, and selection budgets.

**Completion evidence:** Reproducible validation results and timing for the comparison set; missing or inapplicable baselines explicitly documented rather than silently omitted.

### Phase 5 — Train and compare graph models

Implement the proposed directed, edge-aware update and regression head. Tune only on training/validation data. Compare GCN, GraphSAGE, and GATv2. Ablate directionality, edge features/sign information, threshold-distance features, and depth as resources permit. Keep input information and tuning effort comparable or disclose differences.

**Completion evidence:** Saved configurations/checkpoints, validation comparisons, meaningful architectural checks, and evidence about whether graph structure adds value over node-only models.

### Phase 6 — Final evaluation, report, and release

Evaluate the locked protocol on held-out prompts and FineWeb. Report ranking quality, joint circuit faithfulness across k, runtime, variability, and limitations. Prepare the course report and the proposed dataset release with provenance and reproduction instructions.

**Completion evidence:** Reproducible final tables/figures, supported claims, a documented release package, and a clear account of completed versus deferred proposal commitments.

## 6. Reproducibility and shared interfaces

Before parallel implementation, agree the exact schema and filenames. The minimum information to preserve is:

- **Run:** Run ID, date, code revision or snapshot, random seeds, package versions, model/tokenizer/transcoder revisions, backend, precision, hardware, and configuration.
- **Prompt:** Stable ID, family/source/template, exact text or reproducible reference, token IDs, answer and competitor IDs, target position, split, and inclusion/exclusion reason.
- **Graph:** Stable node IDs, layer/token/feature identities, node types, candidate mask, input-feature definitions, directed edges and attributes, extraction settings, and pre-pruning statistics.
- **Intervention:** Node or set ID, exact intervention mode, baseline and intervened margins, raw signed change, normalized effect, transformed target, validity flags, runtime, and failures.
- **Evaluation:** Reference ordering, k values, ties/invalid-case handling, per-prompt outputs, aggregation, uncertainty method, and compute accounting.

Retain raw measurements so changes in target transforms or normalization do not require rerunning all knockouts. Approximately 5,000 prompts × 1,000 labeled features implies five million individual interventions before FineWeb and circuit evaluation; use measured throughput rather than assuming this is affordable. Per the user's subsequent explicit sharing instruction, experiment outputs under `artifacts/` are versioned, including measurement tensors and reports. Model checkpoint caches and virtual environments remain outside Git. Storage/release policy for bulk collection remains to be specified.

## 7. Team coordination after the pilot

Initial experimentation is shared and sequential until the intervention and data contracts are stable. No teammate has been assigned a workstream by this document.

| Potential workstream | Scope | Owner |
| --- | --- | --- |
| Data and interventions | Prompt generation, graph extraction, labels, data validation | Unassigned |
| Models and baselines | Node-only models, proposed GNN, architectural comparisons | Unassigned |
| Evaluation and reporting | Ranking/circuit metrics, runtime analysis, ablations, report | Unassigned |

These are candidate boundaries, not final assignments. Each handoff should include the relevant schema/configuration, reproduction instructions, completed checks, known issues, and next action. Agree ownership of shared files before simultaneous edits.

## 8. Decision log

| Date | ID | Status | Decision / reason |
| --- | --- | --- | --- |
| 2026-11-09 | R01 | Accepted — user instruction | This repository is the implementation workspace; the parent proposal is read-only reference material. |
| 2026-11-09 | R02 | Accepted — user instruction | Create a plan of record and daily progress tracker before implementation. |
| 2026-11-09 | R03 | Accepted — user instruction | Aim to complete phases 0–2 tonight through step-by-step discussion and experimentation. |
| 2026-11-09 | R04 | Accepted — user instruction | Plan for a three-person project; decide work assignments after initial experimentation. |
| 2026-11-09 | R05 | Accepted — user instruction | Narrow tonight's milestone to one prompt producing an attribution graph with Gemma and GemmaScope. Supersedes the evening scope in R03; intervention and pilot work remain later phases. |
| 2026-11-09 | D01–D12 | Open | Methodological and operational decisions listed in Section 4 remain unresolved. |
| 2026-11-09 | D01 update | Partially accepted — user confirmed recommendation | Use Gemma-2-2B base and original GemmaScope transcoders for the first graph and pilot. Choose compute and pin exact checkpoints next. |
| 2026-11-09 | D01 environment | Partially accepted — user provided environment | Use Stanford FarmShare for execution. User has an existing SSH session. Verify available GPU resources via Slurm and establish the remote project path before setup. |
| 2026-11-09 | D01 runtime | Observed / implementation choice | User verified oat-02, NVIDIA L40S with 46068 MiB VRAM, driver 595.91.07, Python 3.12.3; uv unavailable. Use Python venv and pin circuit-tracer to 255d989e93be1299d53d67b59e9fd76a0e274b14. Installation and dependency compatibility still require validation. |
| 2026-11-09 | D01 storage | Accepted — user instruction | Keep source and saved outputs in the FarmShare home project directory. Use the FarmShare scratch directory for the virtual environment, caches, and temporary files. |
| 2026-11-09 | D01 storage update | Accepted — user instruction | Mirror the home hierarchy under scratch: `/scratch/users/arjgupte/year1/autumn/cs224w/final-project/`. Supersedes the earlier flat scratch path. Scaffold and draft first-graph configuration created; installation and extraction remain pending. |
| 2026-11-09 | D01 software/checkpoints | Implemented; GPU unverified | Installed pinned circuit-tracer 0.5.3 source, PyTorch 2.9.1 CUDA 12.8, TransformerLens 2.16.1, Transformers 4.57.3, NumPy 1.26.4; dependency/import checks pass. Immutable model/config/weight revisions recorded in `configs/first_graph.json`. All 26 transcoder files accessible; Gemma model access fails HTTP 401 pending user authentication. No graph generated. |
| 2026-11-09/10 | D01 access and preparation | Verified; GPU pending | User authenticated. CPU preflight passes; pinned model and all 26 original transcoder weights cached in scratch. Actual tokenizer validates Paris as one continuation token (7127). Submitted GPU job 1967788, pending Priority; no real-model output or graph yet. |
| 2026-11-10 | First-graph result | Generated and structurally validated | Job 1967796 completed on L40S. Saved raw graph plus visualization and provenance: 1,024 selected features, 1,754 total nodes, 568,373 edges. Browser inspection pending; no interventions or pilot performed. |

| 2026-11-10 | D01 audit / D02–D06 milestone | User-authorized protocol; runtime validation pending | Reconciled current decision register with completed graph and user viewer inspection. Proceed with individual nonlinear decoder-patch knockouts, fixed target/competitor margin, magnitude labels, and an explicitly sampled diagnostic table. D07 joint mask and final dataset decisions remain open. |
| 2026-11-10 | D07 exploratory mask | Working implementation choice, execution pending | For the authorized one-prompt sanity check, use the saved graph's 1,024 selected feature nodes and an exploratory top-64 mask ranked by absolute direct Paris-logit edge. Keep all features outside that graph candidate set and all error/input/output nodes in the original model; this is not full-network ablation. Choice affects only this diagnostic mask, not the project objective or later protocol. |

Individual-knockout execution contract: [FIRST_KNOCKOUT_PROTOCOL.md](../docs/FIRST_KNOCKOUT_PROTOCOL.md).

<!-- knockout-result:artifacts/first-knockouts/20261110T091101.511533Z-france -->

| 2026-11-10 | D02–D04 individual-knockout result | Validated for one prompt | Job 1967895: 16 sampled decoder knockouts passed declared no-op/repeat/independent-patch/restoration checks. Fixed target 7127 versus competitor 6081; signed raw and normalized effects plus magnitude targets saved in `artifacts/first-knockouts/20261110T091101.511533Z-france`. D07 and full Phase 1 remain open. |

### Collection consolidation — 2026-11-10

User authorized consolidating runners and reducing redundant measurements/files.
`scripts/collect.py` now dispatches extraction, individual knockouts, and joint masks;
one Slurm wrapper uses the submission directory. Compatibility wrappers remain.
JSONL is the canonical resumable label table, with optional CSV export. Batch manifests
reference shared source/environment snapshots. Full knockout vocabulary vectors are
opt-in for diagnostics; baseline vectors and per-node target/competitor logits are retained.
The first 16 selected nodes per prompt receive full repeat/independent/restoration checks
by default, with explicit `primary_only` status elsewhere; users can expand check coverage.
The intervention, fixed-competitor margin, and magnitude-label formula are unchanged.
This implements the user-authorized operational simplification; it does not settle the
remaining dataset sampling/schema decisions or complete Phase 1. Original experiment
artifacts remain intact. Current commands and retention rules are in the root README.

### Exploratory ranking comparison — 2026-11-11

User authorized adding the circuit-tracer influence ranking alongside direct
attribution. Analysis now compares both against measured knockout magnitude on
the same labeled features. The circuit-tracer baseline currently means
`compute_node_influence` ranking, not the full threshold/edge-pruning procedure.
The one-prompt 16-node comparison remains descriptive: scores target a logit,
labels target a fixed competitor margin, and selection is nonuniform. This does
not finalize D06/D10, demonstrate GNN improvement, or complete circuit evaluation.

### D06 exploratory metric alignment — 2026-11-11

User authorized implementing fixed-competitor margin alignment. The collector now
computes an output-softcap-aware target-minus-competitor attribution row before
knockout labeling, preserving the original graph candidates and internal edges.
A standalone `align` operation is available. The margin-specific influence baseline
replaces the output row with the signed difference before absolute normalization
and path propagation; it is an explicitly named adaptation of node influence,
not subtraction of separately normalized influences or full threshold pruning.
Analysis validates graph/prompt/metric/identity provenance before joining scores.
Original target-only references remain separate. This settles the implementation
choice for the exploratory comparison; GPU row-reproduction/linearity checks and
actual aligned results remain pending. Final dataset schema and D10 remain open.

### FP32 collection and teammate handoff — 2026-11-11

Accepted user instruction: change precision only; leave counterfactual construction
to the teammate supplying their dataset. New collection loads model/transcoders and
computes logits in float32, disables TF32/autocast, and rejects lower-precision
outputs and historical BF16 graph configs. Require fresh graphs/baselines and output
directories. Keep zero ablation, fixed runner-up, normalization floor, and label
formula unchanged. Defaults reduce backward batch size to 16 for memory headroom.
FP32 checks use 1e-4 logit absolute tolerance and 1e-4 row absolute/relative tolerance.
Runtime metadata records precision; historical results and reports retain their
original meaning. The source handoff passes 29 CPU tests and actual-model FP32 smoke job
1974596 completed on L40S (64 fresh feature labels; 16 full validation nodes).
No dataset-scale capacity is claimed. The default host RAM request is 48 GB
following the smoke run's approximately 32 GB RSS peak. The root README contains teammate setup and custom JSONL commands.

### Artifact sharing policy — 2026-11-11

Accepted user instruction: include all current `artifacts/` outputs in the GitHub
handoff. Removed artifact-directory ignore rules and added exceptions for artifact
tensors while retaining tensor ignores elsewhere. This supersedes the earlier
source-only handoff default. Current inventory: 279 files, 126,938,407 total bytes;
largest file 69,653,001 bytes. No current file exceeds GitHub's 100 MiB regular-Git
file limit. Model caches and venvs are outside the repository. No commit/push was
performed as part of the ignore-rule update.

### Conditional knockout loss ablation — 2026-11-27

User authorized preparing an ablation on a separate branch and pausing before training.
For each retained Gemma-3 attribution edge between feature nodes, compare the upstream-only
knockout with the upstream-plus-target knockout. Average the signed margin differences over
each target's incoming feature edges and apply the existing normalized magnitude transform.
The experimental loss adds MSE on this target to individual knockout MSE on the same node
score. The matched control uses individual knockout MSE. The graph architecture and original
evaluation stay in scope for comparison. [Experiment setup](../gnn/README.md#conditional-knockout-loss)

**Follow-up clarification.** The score should predict the individual knockout target. The conditional
measurement now weights the squared error on that target by `1 + c_i`, where `c_i` is the existing
transformed conditional label, with zero for nodes without incoming feature edges. This replaces the
two-target objective above. The matched control uses unit weights.

### D07 Gemma-3 top-10 joint pruning evaluation — 2026-11-28

Evaluate the saved Gemma-3 DirGINE checkpoints at a budget of ten saved feature candidates per
prompt. For each selection, zero the other saved candidates' live decoder contributions in a single
FP32 Gemma forward pass. Measure absolute error against the clean answer margin. Use the saved foil
for task prompts and the mean vocabulary logit for FineWeb. Run Circuit Tracer influence, individual
knockout magnitude, and all-candidates-removed controls on the same prompts. The scope of the
intervention is the saved graph's feature candidates.

The primary comparison pairs the unweighted and conditional-weighted checkpoints by seed and prompt.
The analysis aggregates prompt-level errors within each split and resamples prompt groups within each
family. This experiment fixes the budget at ten. See the
[progress tracker](PROGRESS_TRACKER.md#top-10-joint-pruning-evaluation--2026-11-28)
for runtime checks, measured results, and reproduction artifacts.

When a D-item is settled, update its status above and append a dated decision here with rationale and consequences. Preserve superseded decisions in the log.

