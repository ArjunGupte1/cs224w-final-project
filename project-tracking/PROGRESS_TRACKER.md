# Project Progress Tracker

**Project:** Learning to Prune Attribution Graphs with Graph Neural Networks  
**Implementation guide:** [PLAN_OF_RECORD.md](PLAN_OF_RECORD.md)  
**Team:** Arjun Gupte, Mridul Agarwal, Sarthak Mangla  
**Date convention:** America/Los_Angeles; sessions after midnight that continue the same evening should state both dates when relevant.

## How to use this tracker

- Read the current snapshot and latest dated entry at the beginning of every implementation session.
- Start a dated entry with the previous session's achievements, carryover, and today's main goal. Use session numbers if there are multiple sessions in one day.
- Update concrete outputs and verification as work happens, then finish with pending work and the next action.
- Keep planned work separate from completed work. Do not claim commands, experiments, results, or teammate contributions that were not observed.
- Record unresolved questions using the plan's decision IDs. Put durable scientific decisions in the plan's decision log and link them here.
- Preserve prior entries. Add follow-ups or corrections rather than erasing the history. Refresh the snapshot whenever a phase status changes.
- Use statuses: **Not started**, **In progress**, **Blocked** (with the missing dependency), and **Complete** (with completion evidence).

## Current snapshot

**Last updated:** 2026-11-10 (collection consolidation)
**Current activity:** FP32 precision-only revision ready for GitHub source handoff: 29 tests pass and actual-model GPU smoke job 1974596 completed. Historical BF16 results are preserved; runner-up/zero-ablation semantics unchanged.
**Current milestone:** Validate new FP32 collection on GPU before bulk datasets; preserve completed BF16 prototype evidence and joint-mask result.
**Implementation performed:** Environment setup and preflight, pinned checkpoint configuration, first-graph extraction/validation/viewer code, and Slurm wrapper. Five synthetic graph checks pass. Pinned model/transcoder weights cached and actual-tokenizer smoke check passed. Real-model graph extraction completed in job 1967796. Individual knockouts validated on one exploratory prompt; joint masking, pilot collection, and training remain pending.  
**Ownership:** Initial work is shared; later workstream assignments remain unassigned.

| Phase | Status | Completion evidence / next requirement |
| --- | --- | --- |
| Planning documents | Complete | Plan of record and tracker created in the repository. |
| 0 — Define the experiment | In progress | Model/runtime and first graph validated. Individual-knockout protocol authorized and being specified; joint-mask and remaining feature definitions stay open. |
| 1 — Validate one prompt | In progress | Saved graph and token alignment validated; individual-knockout sanity checks next. Joint circuit-mask validation remains pending. |
| 2 — Small pilot | Not started | Depends on a validated one-prompt experiment. |
| 3 — Dataset | Not started | Depends on pilot review and final data/split contract. |
| 4 — Non-GNN baselines | Not started | Depends on validated data and evaluation protocol. |
| 5 — GNNs and ablations | Not started | Depends on common data interfaces and baseline protocol. |
| 6 — Final evaluation and release | Not started | Depends on locked methods and held-out evaluation. |

## 2026-11-09 — Session 1: Establish the project records

### Main focus

Create the implementation plan of record and a persistent daily tracker before starting experiments.

### What was achieved last time

- Read and discussed the final proposal's pipeline: graph extraction, individual feature knockouts, magnitude-target regression, top-k selection, and circuit evaluation.
- Identified the main unresolved issues: intervention semantics, margin normalization, magnitude versus signed importance, joint circuit masking, graph sparsification, split leakage, and collection cost.
- Agreed that implementation should proceed step by step, starting with a one-prompt experiment after the definitions are settled.

These were discussion outcomes, not implementation results.

### What remained pending from last time

- All Phase 0 methodological and environment decisions.
- A validated one-prompt graph, intervention, and circuit-mask example.
- Pilot size, label coverage, throughput measurements, and disagreement analysis.
- Concrete code, datasets, model runs, and team work assignments.

### Main goal for today

**Evening goal:** Phases 0–2.  
**Scope of this session:** Create the two planning documents only. Continue with experiment-definition discussion afterward.

### Work completed this session

- Located the repository at `/Users/arjun/Documents/Stanford/Year 1/Autumn Quarter/CS 224W/Final Project/cs224w-final-project`.
- Confirmed that the repository initially contained no project files beyond its Git metadata.
- Read the final proposal in the parent directory and used it to establish the plan's proposed model, graph, labels, architecture, and evaluation.
- Created the plan of record with working rules, the complete phase sequence, completion criteria, open decision register, reproducibility requirements, and a deferred team workstream split.
- Created this tracker with a phase snapshot, first-session handoff, and reusable daily-entry template.

### Concrete outputs

| Output | What it contains | State |
| --- | --- | --- |
| [PLAN_OF_RECORD.md](PLAN_OF_RECORD.md) | Main implementation guide and decision log | Created; methodological decisions explicitly open |
| [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md) | Daily progress, current phase state, and handoff template | Created; initial entry populated |

**Implementation output:** Documentation only. No experiment or training results exist yet. The proposal was not edited.

### Verification and evidence

- Checked the plan's numerical targets and regression objective against the final proposal.
- Checked that the two records agree on the current state: planning documents complete; phases 0–6 not started.
- Verified that both Markdown files exist in the intended repository and link to each other.
- No implementation tests were needed for this documentation-only session.

### Decisions and changes

- Recorded user instructions as R01–R04 in the plan: repository scope, documentation first, phases 0–2 as tonight's goal, and later division of work among three teammates.
- No D01–D12 methodological decision was accepted or implemented in this session.

### Still pending / unresolved

- **D01:** Available compute, exact model/transcoder checkpoint, backend, and software environment.
- **D02–D07:** Intervention, margin, target interpretation, graph/features, and circuit-mask definitions needed for the first experiment.
- **D08–D10:** Pilot design and evaluation details, to finalize before pilot collection.
- **D11–D12:** FineWeb protocol and later team ownership, deferred to their relevant phases.

### Next step

Begin Phase 0 through discussion: establish the available compute environment and define the feature-knockout operation and fixed output margin for one initial prompt (D01–D03). Record the resulting decisions in the plan, then settle the remaining Phase 1 dependencies before implementation.

## 2026-11-09 — Session 2: Define the first-graph milestone

### Previous achievements and carryover

The plan and tracker were created. Compute, checkpoint selection, prompt, and graph extraction settings remain unresolved; no model has been run.

### Main goal

Generate one attribution graph from one prompt using Gemma and GemmaScope. Full knockout validation and the multi-prompt pilot are later milestones.

### Work completed / outputs

- Updated the plan and current snapshot to reflect the user's narrowed evening scope (R05).
- Checked the official circuit-tracer documentation: it supports Gemma-2-2B with GemmaScope-derived transcoders, graph serialization, visualization, and a Colab tutorial.
- No setup, model download, graph extraction, or implementation code has been executed.

### Pending and next step

Establish whether the first run will use Colab, an available remote GPU, or the local machine. Then pin the compatible checkpoints and choose a simple prompt and attribution target. Gemma-2-2B base with GemmaScope transcoders is the working recommendation, not yet a newly accepted checkpoint decision.

### Verification

Only the two project records were updated. Historical session 1 remains intact. Source checked: https://github.com/decoderesearch/circuit-tracer .

### Session 2 follow-up: Model and Scope comparison

- User clarified that model/Scope selection is the first decision.
- Checked primary documentation: circuit-tracer supports Gemma 3 GemmaScope 2 per-layer transcoders through its nnsight backend. The library currently describes this backend as experimental, slower, and less memory-efficient than its default TransformerLens backend.
- GemmaScope 2 provides broader Gemma 3 size coverage, pretrained and instruction-tuned variants, and additional transcoder architectures. These are potential extension benefits, not evidence that our pruning task will perform better.
- Current advice: start with Gemma-2-2B base and compatible GemmaScope transcoders for the first graph and pilot; reconsider Gemma 3 for a deliberate extension or if the pilot exposes a model-capability limitation.
- **Decision status:** D01 remains open. No model selection has been accepted and no implementation has run.
- Sources: [circuit-tracer](https://github.com/decoderesearch/circuit-tracer), [GemmaScope 2 model card](https://huggingface.co/google/gemma-scope-2-1b-pt).
- **Next step:** Discuss and settle model/Scope family, then choose compute and exact checkpoints.

### Session 2 follow-up: Model choice accepted

- **Accepted:** Gemma-2-2B base with original GemmaScope transcoders for the first graph and initial pilot (D01 partially settled).
- **Observed local hardware:** MacBook Pro, Apple M5 Pro, 48 GB unified memory. No claim of local tracing compatibility or performance has been validated.
- **Outputs:** Updated the plan's D01 status and decision log, and this progress snapshot.
- **Pending:** Compute location, model access, exact checkpoint revisions, prompt, and attribution target. No packages installed or model weights downloaded.
- **Next step:** Establish whether an NVIDIA GPU environment is already available or use the documented Colab workflow.

### Session 2 follow-up: FarmShare selected

- User confirmed access to Stanford FarmShare and an existing SSH session.
- Read official FarmShare job scheduling and storage documentation. GPU work requires a Slurm compute allocation; a login session alone is not a GPU allocation.
- Observed a local SSH process connected to `login.farmshare.stanford.edu`. The computer-use tool denied access to Terminal, so the remote shell and allocation state have not been inspected.
- Updated D01 in the plan to record FarmShare as the execution environment. No remote files changed, jobs submitted, or software installed.
- **Next step:** Obtain read-only outputs for hostname, current directory, GPU partition resources, and the user's existing Slurm jobs. Then identify a remote project directory and request a suitable GPU allocation.
- References: [Running Jobs](https://docs.farmshare.stanford.edu/docs/slurm/), [Shared Storage](https://docs.farmshare.stanford.edu/docs/storage/).

### Session 2 follow-up: Login and scheduler state verified by user

- User supplied outputs confirming login node `rice-04`, working directory `/home/users/arjgupte`, and no active Slurm jobs.
- GPU partition advertises four GPUs per oat node; oat-01 reports `mix-`, oat-02 through oat-06 report `alloc`. GPU models, VRAM, and immediately allocatable GPU count remain unknown. The reported 256000 MB is host memory, not GPU memory.
- Next recommended action: request a single-node interactive GPU job using gpu partition/QoS, one GPU, four CPU cores, 32 GB host RAM, and a two-hour limit. This is an initial resource request, not a measured requirement.
- Once allocated, inspect hostname and `nvidia-smi` before selecting precision and extraction settings. If queued, report the pending status and prepare the environment separately without submitting duplicate GPU jobs.
- No allocation has yet been confirmed. Remote project path and checkpoint access remain pending.

### Session 2 follow-up: GPU request queued

- User confirmed the interactive GPU request is queued and waiting; no GPU allocation or GPU model has been confirmed.
- Keep the original request running. Prepare software and access from a second login session rather than submitting another GPU request.
- Checked circuit-tracer package metadata (Python >=3.10) and FarmShare software documentation (uv recommended). Exact dependency versions remain to be pinned before installation.
- Confirmed local Git origin is `git@github.com:ArjunGupte1/cs224w-final-project.git`; neither remote repository contents nor a FarmShare checkout have been verified.
- **Next step:** Check Python/uv availability and whether the project checkout already exists in FarmShare home or scratch. Choose the remote project path before creating the environment; avoid model execution on the login node.
- References: https://raw.githubusercontent.com/decoderesearch/circuit-tracer/main/pyproject.toml and https://docs.farmshare.stanford.edu/docs/software/ .

### Session 2 follow-up: L40S allocation ready

- User verified `oat-02`, NVIDIA L40S (46068 MiB VRAM), driver 595.91.07, and Python 3.12.3. GPU was idle at observation. `uv` is unavailable; neither suggested remote project directory exists.
- Selected Python's built-in venv workflow. Pinned circuit-tracer source to commit `255d989e93be1299d53d67b59e9fd76a0e274b14`, verified via the official repository's main ref.
- Proposed remote execution directory: `/scratch/users/arjgupte/cs224w-final-project`, with environment, caches, and run artifacts contained there. This is temporary execution storage, not yet a verified Git checkout. Preserve source and final results in the local repository; scratch is subject to cleanup.
- **Next step:** User creates the remote environment, installs the pinned library, checks dependencies and CUDA visibility, and saves resolved dependency versions. Installation has NOT yet been observed.
- Gemma Hugging Face model access remains pending; user must review/accept its license if not already done. Never put access tokens in chat or committed files.

### Session 2 follow-up — FarmShare storage layout

- User specified `/home/users/arjgupte/year1/autumn/cs224w/final-project/` on FarmShare for project code. Store saved run outputs and the environment manifest there as well.
- Use `/scratch/users/arjgupte/cs224w-final-project/` for the Python virtual environment, model and package caches, and temporary files. This supersedes the earlier proposed scratch-only execution layout.
- Updated the plan and tracker. Remote directory creation and package installation have yet to be verified.
- **Next step** Create or reuse the scratch environment, then run the dependency and GPU checks from the FarmShare home project folder.

## 2026-11-09 — Session 3: Plan and scaffold the first graph

- **Previous achievements:** Model/Scope family, FarmShare execution, and home-versus-scratch responsibilities agreed; no experiment performed.
- **User request:** Plan the one-prompt graph implementation and create the appropriate directories, mirroring the hierarchy in scratch for larger dependencies and temporary data.
- **Observed:** Current host rice-04, Python 3.12.3, no jobs listed by `squeue -u arjgupte`. This project directory currently has no `.git` checkout. No existing scratch project/environment found at the previous path.
- **Created:** Root README and ignore rules; `docs/FIRST_GRAPH_PLAN.md`; draft `configs/first_graph.json` and `data/prompts/first_graph.json`; `scripts/env.sh`; source, Slurm, and artifact directories with instructions.
- **Scratch layout:** Created `/scratch/users/arjgupte/year1/autumn/cs224w/final-project/` with `envs/`, `cache/{huggingface,pip,torch,triton}/`, `downloads/`, `tmp/`, and `runs/`. This supersedes the flat scratch path in session 2. No environment or model weights installed.
- **Draft implementation choices:** TransformerLens, bfloat16, CPU offload, explicit answer-token attribution, feature cap 1024, backward batch 64, and France/Paris smoke prompt. Actual tokenizer behavior, predictions, checkpoint revisions, and memory requirements remain unverified. These do not settle dataset intervention or evaluation policy.
- **Sources:** Read pinned upstream README, pyproject, extraction demo, and attribution-targets demo; source links are in the first-graph plan.
- **Verification:** Parsed both JSON specifications, checked Bash syntax and exported paths, and verified home/scratch directories exist. No model/runtime tests apply to this scaffold.
- **Phase state:** Phase 0 remains in progress; first-graph extraction and full Phase 1 remain unstarted.
- **Exact next step:** Implement scratch-venv setup and preflight checks, resolve immutable checkpoint revisions/access, then implement the GPU runner and graph export/inspection sequence described in the plan.

## 2026-11-09 — Session 4: Install the environment and prepare extraction

- **Main goal:** Proceed from the first-graph plan into setup, validation, and runnable extraction code.
- **Environment:** Scratch venv installed with pinned circuit-tracer source commit `255d989e93be1299d53d67b59e9fd76a0e274b14`, PyTorch 2.9.1 (CUDA build 12.8), TransformerLens 2.16.1, Transformers 4.57.3, NumPy 1.26.4. GPU runtime remains untested.
- **Installation detail:** Stopped the initial unconstrained install after it selected newer major dependencies; reran with explicit constraints. Both attempt logs retained. Final `pip check` passed and full freeze saved at `artifacts/environment/20261110T074833Z/`.
- **Checkpoint pinning:** Model `c5ebcd40d208330abc697524c919956e692655cf`; transcoder compatibility YAML `9250a2d4860ce5ed5c96c14d5882b7d8162809a3`; actual Google transcoder weights `50eec2f25c60545a9a74c1c3a26a0afdd0b4b872`. The loader rewrites all 26 weight URIs with that immutable weight revision.
- **Preflight:** Package imports, installed source identity, dependency consistency, and scratch paths pass. All 26 transcoder weight files pass metadata access checks without weight download. Gemma `config.json` returns HTTP 401 (`GatedRepoError`); no configured token observed. Report: `artifacts/environment/preflight-20261110T075304Z/preflight.json`.
- **Implemented:** `scripts/setup_env.sh`, `scripts/preflight.py`, `configs/environment-constraints.txt`, `src/ag_pruning/{runtime,extract,inspect_graph}.py`, `scripts/first_graph.py`, `scripts/view_graph.py`, and `scripts/slurm/first_graph.sbatch`. Added setup and runbook documentation.
- **Validation:** Five synthetic graph tests pass (selected/all-active node distinction, signed edges, invalid weights, cycles, wrong targets, reversed orientation). CLI help and syntax checks pass. Runner rejects execution on the login node. Slurm `--test-only` accepts batch settings; no actual job submitted or GPU reserved.
- **Limits:** No Gemma/transcoder weights downloaded, no tokenization/prediction checked on the actual model, no raw graph or visualization produced. Runner code is unverified end to end until access and GPU execution succeed. Full Phase 1 remains unstarted.
- **User action requested:** Accept Gemma model access if necessary and authenticate interactively using the scratch venv's `hf auth login`; never provide tokens in chat.
- **Exact next step:** Rerun preflight after authentication, then run GPU preflight and the prepared extraction runner in an existing suitable allocation or submit the prepared batch job. Inspect saved artifacts and viewer before marking first-graph milestone complete.

## 2026-11-09/10 — Session 5: Verify authentication, cache weights, and queue extraction

Continuation of the Nov 9 evening across midnight Pacific.

- **User request:** Retry access after interactive authentication.
- **Access:** CPU preflight passed with no errors. Gemma config and all 26 original GemmaScope weight files are accessible at pinned revisions. Report and resolved config: `artifacts/environment/preflight-20261110T075937Z/`.
- **GPU:** No existing jobs were listed. Submitted prepared batch job **1967788** at Nov 9 23:59:47 Pacific. Latest observed status: **PENDING**, reason **Priority**. No duplicate job submitted. Scheduler start estimates fluctuate and are not guarantees.
- **Independent preparation:** Added and ran `scripts/cache_checkpoints.py` successfully. Cached pinned Gemma model/tokenizer and all 26 original transcoder weight files under scratch. Cache report: `artifacts/environment/checkpoint-cache.json`; download log: `artifacts/environment/checkpoint-cache.log`.
- **Tokenizer check:** Actual pinned tokenizer maps `The capital of France is` to `[651, 6037, 576, 6081, 603]` without BOS; appending ` Paris` preserves that prefix and adds exactly token **7127**, `▁Paris`. Model BOS behavior and top prediction remain to be verified by the GPU runner.
- **Not yet completed:** No GPU preflight, model inference, extraction, saved graph, or visual inspection. The submitted job will attempt GPU preflight and extraction when allocated.
- **Exact next step:** Inspect job 1967788 with `squeue`/`sacct` and `artifacts/environment/slurm-1967788.log`. Once it runs, inspect its new `artifacts/first-graph/<run-id>/` outputs; debug failures if any, then open the exported viewer. Do not submit another copy while this job remains pending/running.

## 2026-11-10 — Session 6: Repair the Slurm launch

- **Observed failure:** Job 1967788 ran for 12 seconds on oat-02. GPU preflight passed (L40S, CUDA available, bfloat16 supported, checkpoint access passed), but nested `srun` failed because FarmShare supplied `SLURM_CPUS_PER_TASK=9` alongside `SLURM_TRES_PER_TASK=cpu=4`. Extraction never started.
- **Evidence:** `artifacts/environment/slurm-1967788.log` and `artifacts/environment/preflight-20261110T081233Z/preflight.json`.
- **Fix:** Single-process batch wrapper now directly `exec`s the Python runner inside the allocation, using the same execution context as the successful GPU preflight. No nested job step is needed.
- **Validation:** Bash syntax check passed. No other user jobs remained before resubmission.
- **Replacement:** Submitted job **1967793**; observed RUNNING on oat-02. Graph results remain pending.
- **Follow-up failure:** Job 1967793 reached the runner, then importing the TransformerLens backend failed because PyArrow 26.0.1 requires NumPy 2, while TransformerLens 2.16.1 uses NumPy 1.26.4. No model loaded.
- **Dependency repair:** Pinned/installed PyArrow 21.0.0. Extended preflight to import the actual TransformerLens replacement backend and graph exporter, avoiding the earlier lazy-import gap. Full backend preflight now passes: `artifacts/environment/preflight-20261110T081619Z/`. Updated package freeze and dependency check in `artifacts/environment/pyarrow21-repair/`.
- **Replacement:** Submitted job **1967794** after full-backend preflight passed; latest status PENDING, reason Priority.
- **Next step:** Inspect job 1967794 and `artifacts/environment/slurm-1967794.log`; no duplicate submission while pending/running.

## 2026-11-10 — Session 7: Validate model loading and refine the smoke prompt

- **Observed:** Job 1967794 ran for 2m04s on oat-02. Full GPU preflight passed; all GemmaScope weights loaded and Gemma-2-2B loaded into TransformerLens successfully.
- **Stop condition:** Original prompt `The capital of France is` ranked ` a` first (22.28%) and ` Paris` eighth (3.87%). The runner correctly stopped before extraction. Evidence: `artifacts/first-graph/20261110T081748.771939Z-gemma2-2b-france-first-graph/baseline.json` and its failed summary.
- **Prompt revision:** Updated only the exploratory smoke-test prompt to `Q: What is the capital of Germany?\nA: Berlin\nQ: What is the capital of France?\nA:`. The Germany/Berlin example specifies a short answer format. This is smoke-test prompt engineering, not final evaluation data or a change to the scientific objective.
- **Tokenizer validation:** Revised prompt has 26 tokens before BOS; ` Paris` is still exactly one additional continuation token, ID 7127. The top-answer check remains enforced.
- **Retry:** No active user jobs remained. Submitted replacement **1967796**, observed PENDING for Priority. No graph generated yet.
- **Next step:** Check job 1967796, its baseline and summary. If extraction succeeds, validate the graph artifacts and viewer; do not mark the first-graph milestone complete from successful loading alone.

## 2026-11-10 — Session 8: First attribution graph generated

- **Job:** 1967796 COMPLETED, exit code 0, on oat-02/L40S. Slurm elapsed time 1m53s.
- **Prompt:** Revised one-example QA prompt from session 7. Paris (token 7127) was the top prediction and the single explicit attribution target. Baseline logits/probabilities and BOS-inclusive input IDs saved.
- **Durable run:** `artifacts/first-graph/20261110T082252.175318Z-gemma2-2b-france-first-graph/` contains `graph.pt`, `baseline.json`, `summary.json`, resolved configs, environment/source manifests, run log, and visualization exports.
- **Counts:** 22,115 active features in the prompt; extraction retained 1,024 feature nodes. Additional nodes: 702 errors, 27 inputs, 1 output; total 1,754. Raw graph has 568,373 nonzero edges (294,860 positive, 273,513 negative).
- **Validation:** Raw graph saved and reloaded, exact target/input alignment checked, dimensions and feature indices valid, all weights finite, directed graph acyclic. Visualization JSON export parsed successfully. Browser visual inspection still pending.
- **Measured cost:** Runner extraction wall time 8.16s, peak extraction CUDA allocation 10,980,071,936 bytes (~10.23 GiB); raw graph 12,892,925 bytes (~12.30 MiB). Full job includes model loading and preflight.
- **Limits:** This is an extraction-budget-limited graph, not the final top-32-edges dataset graph. No knockouts, labels, joint circuit masks, pilot, or training performed. Full Phase 1 remains incomplete.
- **Next step:** Open the saved graph using `scripts/view_graph.py` and inspect prompt/output nodes and connected features. Then discuss intervention and labeling definitions before proceeding to the full Phase 1 experiment.

## 2026-11-10 — Session 9: Reconcile records and validate individual knockouts

- **User instruction:** Finish the proposed one-prompt knockout protocol, sanity checks, and a small feature-effect table; first ensure the tracker is current and the plan is followed.
- **Record reconciliation completed before implementation:** Fixed the stale snapshot that incorrectly said real-model extraction had not started and Phase 1 was not started. Updated the decision register to distinguish verified environment facts, the authorized individual-knockout protocol, and still-open joint-mask/dataset decisions. Historical entries retained.
- **Viewer evidence:** User viewed the saved graph and asked about feature 2195547, mapped to layer 12 / feature 2082 / position 13 (Berlin). Published examples suggest city/location mentions; this remains a tentative interpretation, not ground-truth semantics. No automated browser screenshot validation claimed.
- **Scope authorized:** Single-feature decoder-direction removal in the original model with nonlinear downstream recomputation; fixed baseline target-versus-best-other-token margin; repeatability/no-op/restoration checks; a small exploratory graph-selected subset. No GNN, multi-prompt pilot, or joint circuit evaluation authorized by this milestone.
- **API audit:** Pinned circuit-tracer defaults `freeze_attention=True`; our primary measurements must explicitly set it False and use no constrained layers. Source computes `MLP(h) + (new_activation - current_activation) * decoder`, preserving the intervened layer's current reconstruction residual. Downstream original MLPs/attention/norms recompute; this is not a frozen-error replacement-network calculation.
- **Protocol:** `docs/FIRST_KNOCKOUT_PROTOCOL.md` and `configs/first_knockouts.json` record intervention/error semantics, fixed competitor, sign conventions, diagnostic normalization floor, 16-node sampling, declared tolerances, and limits before execution.
- **Implemented:** `src/ag_pruning/knockouts.py`, `scripts/first_knockouts.py`, and `scripts/slurm/first_knockouts.sbatch`. Includes independent original-MLP patch, per-feature repeats/restoration, hook cleanup checks, raw logit preservation, CSV/JSONL/report output, and source snapshot/hash/dependency manifests.
- **Validation before GPU:** All ten tests pass (five graph checks plus five knockout checks). Python/Bash syntax and CLI help pass. Sampling the actual saved graph yields 16 unique valid feature nodes with the explicit Berlin example and recorded selection reasons.
- **GPU:** No prior active user jobs. Submitted job **1967895**. Updated the same pending job to a 15-minute limit (and updated the wrapper), based on measured <2-minute first-graph jobs plus a small forward-only sample, to improve backfill eligibility. No duplicate request. No knockout labels collected yet.
- **Completion handoff:** Runner will automatically update the POR/tracker and `artifacts/first-knockouts/latest.json` only after all declared checks pass. Record-update behavior was validated against isolated temporary copies: historical entries preserved, idempotent writes, and full Phase 1 stays in progress. Failures preserve diagnostics and do not create a successful handoff.
- **Queue observation:** GPU nodes fully allocated. Slurm estimated 2026-11-10 03:27:36 Pacific for job 1967895; this is provisional, not a guaranteed start. Existing request retained; no labels measured while queued.
- **Next step:** Monitor job 1967895 and its persisted checks. Resolve failures if any; publish the exploratory table only once the declared sanity checks pass.

## 2026-11-10 — Individual-knockout job 1967895: completed

<!-- knockout-result:artifacts/first-knockouts/20261110T091101.511533Z-france -->

- **Recorded automatically by the runner at:** 2026-11-10T01:12:34-08:00.
- **Results:** [artifacts/first-knockouts/20261110T091101.511533Z-france/REPORT.md](../artifacts/first-knockouts/20261110T091101.511533Z-france/REPORT.md); CSV/JSONL, raw logits, sanity checks, source snapshot and environment in the same run.
- **Validated coverage:** 16 sampled features / 1024 graph candidates.
- **Baseline:** target 7127, fixed competitor 6081, margin 5.250000.
- **Checks:** All passed; maximum within-run full-logit discrepancy 0.
- **Signed effects:** 4 positive, 9 negative, 3 zero at recorded precision.
- **Cost:** Mean knockout 0.0506s; measurement loop 5.42s, including controls and disk writes.
- **Scientific limits:** Nonuniform one-prompt diagnostic subset; graph attributes Paris alone, labels use fixed target-versus-competitor margin. No matched-target ranking benchmark or pilot claim.
- **Phase state:** Individual-knockout milestone validated. Phase 1 remains in progress because D07 joint circuit-mask checks are not implemented.
- **Next step:** Review the saved table, settle D07, and validate all-kept/selected joint masks before claiming full Phase 1 completion.

## 2026-11-10 — Session 10: Joint-mask validation queued

- **Main focus:** Continue Phase 1 after validated individual knockouts; keep POR and tracker synchronized.
- **POR reconciliation:** Read the complete POR and latest tracker entry before changes. D02–D04 and the individual-knockout run are recorded accurately; D07 remains the only one-prompt Phase 1 intervention gap.
- **Decision for this diagnostic:** Keep all 1,024 graph-selected feature candidates in an all-kept control, then keep top 64 by absolute direct Paris-logit edge and zero the other selected graph features. Stable tie-break uses graph row. Features outside the graph candidate list remain in the original network; graph error/input/output nodes are untouched; residual error and downstream recomputation follow validated `feature_intervention` semantics. This is explicitly exploratory and graph score (Paris logit) does not match evaluation metric (Paris-versus-France margin).
- **Implemented:** `scripts/first_joint_mask.py` and `scripts/slurm/first_joint_mask.sbatch`; output contract saves source/config/runtime provenance, selected identities, per-mask logits, checks, summary, and report under `artifacts/first-joint-mask/`.
- **Pre-submit validation:** Venv Python compilation, Bash syntax check, and Slurm `--test-only` accepted. (`python` is not on the login-node PATH; the project venv interpreter was used for compilation.)
- **Submitted:** Slurm job **1967953**, currently **PENDING (Priority)**. No experiment output is available yet. No duplicate job submitted.
- **Phase status:** Phase 1 remains in progress until all-kept baseline check and selected-mask inference both complete with persisted results. Even after that, it validates only this explicitly scoped graph-selected intervention.
- **Exact next step:** Monitor job 1967953 and inspect its saved checks/report. If it passes, record its measured retained-margin behavior in both this tracker and the POR; if it fails, preserve diagnostics and debug without marking D07 complete.

### Session 10 addendum — launch path failure and corrected submission

- **Job 1967953:** FAILED (exit 1, elapsed 4 seconds, oat-02) before preflight. Its log states `scripts/env.sh: No such file or directory`. The batch file had a stale `--chdir`/output path under `.../cs224w/final-project`, while the code is in `.../cs224w/cs224w-final-project`.
- **Correction:** Updated `scripts/slurm/first_joint_mask.sbatch` to use the actual code directory. Bash syntax and Slurm `--test-only` passed.
- **Replacement job:** **1972061**, currently PENDING (Priority). No inference has run; do not treat the failed launch as D07 evidence.
- **Next step:** Inspect job 1972061 and its log/results. Update D07/Phase 1 only after a successful all-kept check and recorded selected-mask inference.

### Session 10 addendum — file and measurement inventory

- **User request:** Keep project files and measurements manageable before scaling.
- **Completed:** Rewrote the root README as the main navigation page, corrected its stale milestone/checkout descriptions, documented each active entry point, and added a proposed minimal collection/retention design. Added joint-mask run directories to Git ignore rules. No measurement files were removed or relocated; pending job 1972061 retains its paths.
- **Proposed next cleanup:** Shared collector/submission wrapper, one canonical resumable label table, shared immutable provenance, and full-vocabulary logits plus repeated intervention validation on a declared sample. Preserve original one-prompt validation evidence. These runtime/storage changes are not implemented or finalized by this documentation edit.
- **Verification:** Documentation/ignore changes only; no GPU execution or scientific protocol change.

## 2026-11-10 — Session 11: Consolidate collection and reduce repeated storage

- **Authorization:** User requested implementation of the shared collection pipeline and simpler measurement/file layout.
- **Implemented:** One CLI (`scripts/collect.py`) and shared Slurm wrapper for graph, knockouts, joint-mask, and multi-prompt graph-plus-label collection. Model loads once per batch; old entry points delegate. Removed the unused milestone-specific record updater; completion is recorded in batch manifests, with scientific milestones still reviewed through POR/tracker.
- **Retention:** Canonical resumable `labels.jsonl`; CSV and viewer exports optional. Full baseline vector plus two measured logits per node by default; full knockout vectors opt-in for checked nodes. Source/environment snapshots shared by content hash. Reports show at most 16 rows; measurements remain in JSONL. Original successful and failed experiment artifacts were preserved.
- **Recovery:** Exclusive batch lock, atomic metadata writes, per-node flush/checkpoint, torn-tail recovery, changed-contract rejection, and completed-node/prompt skipping. Label rows explicitly distinguish full validation from primary-only inference; default full check coverage is first 16 selected nodes per prompt.
- **Correctness fix:** Joint-mask operation derives the strongest alternative from live baseline logits; the old script assumed a competitor ID in graph baseline metadata that was not present. CPU integration coverage exercises this case.
- **Verification:** 17 CPU tests passed, including existing graph/knockout checks, sampled validation/resume integration, joint mask, interrupted-write recovery, contract protection, writer locking, and provenance deduplication. Python compilation, CLI help, Bash syntax, and Slurm `--test-only` passed. Test-only did not submit a job.
- **GPU status:** Existing joint-mask job 1972061 remains PENDING (Priority). Consolidated code has not yet been validated on an actual GPU. No extra collection job submitted; no new labels claimed.
- **Exact next step:** Review the pending joint-mask job's consolidated-run manifest/log when it executes, then run a small graph-plus-label smoke collection before scaling. Phase 1 remains in progress.

## 2026-11-10 — Session 12: Full France-feature labeling submitted

- **User instruction:** Execute the proposed tasks one at a time and pause after each. This step covers only submission of all-feature individual labeling; analysis/metric alignment/antonym preparation remain pending.
- **Duplicate check:** Only joint-mask job 1972061 was active before submission; no other individual-labeling job found.
- **Submitted job:** **1972087**, name `france-all-knockouts`, one GPU, four CPUs, 32 GB host RAM, 15-minute limit.
- **Exact command:** `sbatch --job-name=france-all-knockouts scripts/slurm/collect.sbatch knockouts --all-features --validate-nodes 16 --out artifacts/runs/france-all-features`
- **Scope:** All 1,024 selected feature candidates in the existing France graph, each individually removed in the original model with full downstream recomputation. Preserve fixed target/competitor margin and signed/magnitude labels. First 16 candidates receive full repeat/independent/restoration checks; remaining rows explicitly record primary-only validation. No new extraction or joint masks in this job.
- **Output:** Batch manifest/log under `artifacts/runs/france-all-features/`; canonical `labels.jsonl`, baseline/checks/summary inside its prompt subdirectory. Slurm log: `artifacts/environment/slurm-1972087.log`. Original 16-node experiment remains unchanged.
- **State:** Submission accepted; no inference or completion claimed. Monitor scheduler and inspect persisted results before using this as complete labeling evidence. Phase 1 joint-mask requirement remains pending.
- **Handoff:** Pause after this submission as requested; next proposed implementation task is analysis tooling when the user asks to continue.

## 2026-11-10 — Session 13: Attribution-versus-knockout analysis tooling

- **User authorization:** Do one additional task, then pause. Implemented analysis only; metric alignment and antonym preparation remain separate pending tasks.
- **Implemented:** CPU CLI `scripts/analyze.py`, numerical helpers in `src/ag_pruning/analysis.py`, and two focused tests. Accepts original and consolidated JSONL field names, checks unique nodes and consistent margin arithmetic, reports magnitude Spearman and top-k overlap with explicit tie policies, and saves signed/magnitude scatterplots. Source measurements are read-only and fingerprinted in the output.
- **Validation:** Both analysis tests pass, covering tied Spearman ranks, undefined correlations, deterministic top-k ties, insufficient coverage, duplicate nodes, and inconsistent effects. Ran the CLI on all 16 original saved rows and visually inspected the generated scatterplot.
- **Artifacts:** `artifacts/analysis/france-16/{metrics.json,REPORT.md,comparison.png}`. Among the 16 labeled nodes only: magnitude Spearman 0.754518; top-5 overlap 3/5; top-10 overlap 7/10. k=25/50 unavailable. These values are descriptive, not full-candidate or matched-metric benchmark results.
- **Limits:** Nonuniform 16/1,024 feature subset; graph score is direct target-logit attribution while effects are fixed target-minus-competitor margin changes. The report/plot explicitly state the mismatch; no inference about GNN improvement or joint circuit quality.
- **Handoff:** Pause as requested. No new GPU job submitted and no additional labels generated by this task. Next proposed task is aligning the attribution output metric before making a benchmark comparison.

## 2026-11-11 — Queue scheduling review

- **User request:** Investigate whether queued jobs can receive higher priority.
- **Observed:** Both jobs already use `gpu`, the highest-priority QoS available to this account (configured priority 500). Both are PENDING (Priority). No higher permitted QoS identified. Previous knockout job 1967895 completed in 1m52s including startup/preflight.
- **Action:** Updated the existing pending jobs in place: joint-mask 1972061 time limit reduced from 15 to 5 minutes; all-feature labeling 1972087 from 15 to 10 minutes. Job IDs and submission times preserved; no cancellation or duplicate submission. CPU/memory/GPU requests unchanged.
- **Rationale:** Shorter walltime requests may fit backfill scheduling gaps; this does not directly raise the numerical priority or guarantee an earlier start. Limits include startup; the larger labeling job retains more headroom.
- **Status:** Both remain pending; no new model measurements. Scheduler start-time estimates are provisional. Source: FarmShare scheduling documentation, https://docs.farmshare.stanford.edu/docs/slurm/.

## 2026-11-11 — Direct attribution and circuit-tracer influence comparison

- **User authorization:** Add the circuit-tracer ranking comparison discussed in the preceding exchange; pause afterward under the one-task-at-a-time instruction.
- **Implemented:** Extended the existing CPU analysis, report, and plot to compare absolute direct target-logit attribution and stored `graph_abs_influence` against knockout magnitude on exactly the same labeled candidate set. Metrics schema v2 groups results by baseline; no extra analysis directory or measurement copies created. GNN scores remain pending training.
- **Definition:** Audited pinned circuit-tracer `compute_node_influence`: incoming-normalized absolute adjacency propagated backward along paths. Saved scores use a unit weight on the sole output; probability weighting rescales scores equally and preserves ranking. This is the node-influence ranking component, not an evaluation of the full threshold/edge-pruning procedure.
- **Verification:** Three analysis tests pass, including independently differing direct/influence rankings, invalid/missing influence coverage, ties, and insufficient k. Recomputed saved influence from the actual graph: max absolute difference 3.72529e-9 (within declared audit atol 1e-7 / rtol 1e-5), identical rank order for all 16 nodes. An initial exact-equality audit was too strict for CPU floating-point reductions; tolerance-based audit and ranking checks passed. CLI ran successfully; updated three-panel plot visually inspected; compilation and diff checks passed.
- **Descriptive results:** For the original 16/1,024 nonuniform sample, direct magnitude Spearman 0.754518 and top-10 overlap 7/10; graph influence Spearman 0.821487 and top-10 overlap 8/10. Both top-5 overlaps 3/5. No conclusion about general superiority: attribution targets the Paris logit while labels measure the Paris-versus-France margin, and sampled coverage remains limited.
- **Artifacts:** Updated existing `artifacts/analysis/france-16/{metrics.json,REPORT.md,comparison.png}`; source label file and its SHA256 unchanged. No new GPU job or measurements.
- **Handoff:** Pause. Next separate task remains output-metric alignment; full baseline circuit faithfulness and GNN training are not implemented by this comparison.

## 2026-11-11 — Fixed-candidate margin alignment implemented

- **Authorization:** User explicitly requested metric alignment, with existing one-task-at-a-time/pause workflow.
- **Implemented:** `src/ag_pruning/margin.py` computes target/competitor and margin output rows with the pinned attribution context, including the derivative of Gemma's output soft cap. It preserves the original feature candidates and internal graph edges. Runtime guards check live graph activations, baseline reproduction, soft-cap reconstruction, original-output-row reproduction, signed-margin linearity, and hook cleanup. Row checks declare atol 0.0625 / rtol 0.02 for bfloat16; actual GPU outcomes are pending.
- **Influence definition:** Replace only the output row by signed target-minus-competitor attribution, then normalize absolute edges and propagate influence. Cancellation precedes absolute values. This is a margin-specific node-influence adaptation; candidates remain selected for the original target graph.
- **Integration:** Added `align` operation and default margin extraction before knockout collection (`--no-align-margin` to disable). Existing queued all-feature job 1972087 will therefore compute alignment first when it starts; no cancellation/resubmission or third GPU job. Joint-mask job behavior unchanged.
- **Storage/analysis:** `alignment/{margin_scores.jsonl,alignment.json}` stores one fixed-candidate score table with graph hash, target/competitor/input IDs, checks, definitions, and table checksum. `scripts/analyze.py --alignment ...` validates provenance and joins existing or new labels by stable identity. Schema v3 separates aligned baselines from target-only references; old labels/results are untouched.
- **Verification:** Full 23-test CPU suite passed after implementation. After checksum/CLI integration changes, all three margin tests passed again, including synthetic end-to-end CLI/report/plot generation. Tests cover capped/uncapped derivatives against autograd, cancellation before abs, preservation of internal edges, selected-feature mapping, wrong graph/prompt/competitor/margin rejection, and aligned analysis. Original 16-label CLI also ran successfully with unchanged unaligned metrics. Compilation/diff checks pass.
- **Status:** Both existing jobs remain PENDING (Priority). No real aligned Gemma scores, correlations, or runtime validation claimed. Original 16-node report remains explicitly unaligned.
- **Exact next step:** When job 1972087 starts, inspect alignment checks and the completed score table, then regenerate analysis with `--alignment` for the existing 16 labels and/or complete 1,024 labels. Pause here; no antonym work or GNN training.

## 2026-11-11 — Prepare three antonym milestone candidates and backups

- **User authorization:** Prepare/check antonym prompt inputs, then pause under the one-task-at-a-time workflow. No GPU submission in this step.
- **Files:** `data/prompts/antonyms_milestone.jsonl` contains three primary records: hot→cold, small→big, happy→sad. `data/prompts/antonyms_backups.jsonl` contains day→night, up→down, early→late. Both files use the collector's existing JSONL schema; records include stable IDs, family/language, source, exploratory split, pair-group identity, primary/backup role, and explicit unverified model-prediction status.
- **Tokenizer evidence:** Loaded only the cached pinned Gemma tokenizer (`google/gemma-2-2b@c5ebcd40d208330abc697524c919956e692655cf`). Every exact prompt has 8 tokens before special tokens; each expected continuation preserves the prompt prefix and adds exactly one token. Answer IDs: cold 41132, big 7773, sad 37968; backups night 6735, down 3704, late 6334. Six unique prompt IDs and pair groups verified. Per-record tokenizer revision and check results saved in the files.
- **Scientific limits:** Handwritten exploratory examples with Anthropic-style opposite-word prompt formatting. Some inputs have plausible alternate answers, recorded explicitly. Tokenization success is not model correctness. No final dataset quota/split choices are settled by this small set.
- **Current deliverable:** Three prepared candidate inputs plus three backups; **zero antonym graphs or knockout-labeled samples** produced so far. No model inference performed and no new GPU job submitted.
- **Exact next step:** GPU-screen primary predictions, retain failure records, then collect graphs/aligned scores/knockout labels for three accepted examples. Use backup records if needed and document selection. Pause after this preparation step.

## 2026-11-11 — Antonym milestone batch queued

- **User authorization:** Queue collection for the prepared antonym examples. Checked the queue first; only joint-mask 1972061 and France all-feature 1972087 were present, with no antonym duplicate.
- **Submitted:** **1972186**, name `antonyms-milestone`, one GPU, four requested CPUs, 32 GB RAM, 10-minute limit, using the shared wrapper.
- **Exact command:** `sbatch --job-name=antonyms-milestone --time=00:10:00 scripts/slurm/collect.sbatch collect --prompts data/prompts/antonyms_milestone.jsonl --all-features --validate-nodes 16 --viewer --out artifacts/runs/antonyms-milestone`
- **Scope:** Three primary prompts only (hot/cold, small/big, happy/sad). Load model once; require expected answer as top prediction; extract up to 1,024 feature candidates per prompt; export viewer; compute margin alignment; label all selected features with additional full validation on first 16 per prompt. Backups are not queued. Wrong answers or runtime failures are recorded, not silently accepted as completed samples.
- **Small execution fix:** Viewer slugs now use prompt IDs so antonym exports do not inherit the old France slug. Python compilation passed.
- **Outputs:** `artifacts/runs/antonyms-milestone/manifest.json` and per-prompt subdirectories; Slurm log `artifacts/environment/slurm-1972186.log`.
- **State:** Submission accepted, PENDING (Priority). No antonym inference, graph, or label completion claimed yet. Existing two jobs retained. Next step: inspect job results and coverage, resolve failures, and select backups explicitly if needed. Pause after submission.

## 2026-11-11 — Milestone report, slides, plots, and colored graph package

- **Authorization:** User requested polished analysis/presentation code and Overleaf-ready figures/tables for the milestone.
- **Implemented:** One CPU generator, `scripts/milestone.py`, reuses the existing validated analysis CLI. It discovers completed batch/sample outputs, excludes failed/incomplete labels, verifies sanity checks and graph/source hashes, prefers more complete versions of the same prompt, and records input hashes/exclusions. Pending inputs are shown as uncollected. Completed joint-mask results are discovered separately.
- **Generated deliverable:** `artifacts/milestone-overleaf.zip` containing `main.tex` (two-column report), `slides.tex` (16:9 Beamer), standalone LaTeX coverage/ranking/timing/antonym/joint-mask tables, vector PDF and high-resolution PNG workflow/rank/effect/graph figures, and standalone graph SVG/HTML with measured-effect hover details. All generated files are Git-ignored. Refresh with the same command after GPU collection.
- **Graph semantics:** Node colors show signed individual knockout margin drops; gray means unmeasured. Original signed attribution edges are retained only for a declared 24-feature display subset with at most three incoming displayed edges per target. Error/other nodes and edges are omitted. The display is not claimed as a faithful selected circuit or safe joint-removal mask. Interactive graph supplements rather than modifies original viewer exports.
- **Current evidence included:** Exactly one France prompt, 16 measured labels, original unaligned direct/influence diagnostics, and three tokenizer-verified but uncollected antonym candidates. No aligned Gemma, completed antonym, joint-mask, or GNN results invented. Existing queued jobs remain separate.
- **Verification:** Two presentation tests pass (unverified/torn label exclusion and LaTeX escaping). Executed generator on actual saved measurements and refreshed successfully. Visually inspected workflow/effect/graph figures; checked LaTeX environment balance, figure/table references, count consistency, embedded SVG, and ZIP integrity. Initial reference-check helper incorrectly appended `.tex` to references already ending in `.tex`; corrected helper passed. Local `pdflatex`/`tectonic` are unavailable: report/deck TeX compilation and final float layout still require Overleaf review. Standalone plot PDFs are generated successfully.
- **Exact next step:** Upload ZIP to Overleaf and compile `main.tex` or `slides.tex`; rerun generator after GPU jobs finish, inspect new data checks/figures, and review milestone claims before submission. No publishing or external submission performed.

## 2026-11-11 — GPU results observed: two complete antonym samples

- **Scheduler:** No remaining active jobs among 1972061, 1972087, and 1972186. Inspected Slurm accounting and persisted batch manifests.
- **Joint-mask 1972061:** COMPLETED, 1m08s on oat-01. Batch `artifacts/runs/20261111T140720.791026Z/`. All-kept full-logit error 0. Top-64 graph-selected mask retained the Paris-versus-France margin at 5.25 (ratio 1), while target and competitor logits both shifted; full-logit max difference 11.40625. This preserves one margin, not the complete output distribution or all-network faithfulness.
- **France labeling 1972087:** FAILED, 45s. Runtime alignment guard rejected unembedding/soft-cap baseline reconstruction before new knockout labels were collected. Error preserved in `artifacts/runs/france-all-features/manifest.json` and Slurm log. Requires diagnosis; do not suppress the guard or claim aligned France results.
- **Antonym batch 1972186:** Job exit FAILED after 2m12s because one prompt failed; batch retained two successful examples. Hot/cold and happy/sad each have a graph, viewer export, validated alignment metadata, and 1,024 individual labels (16 fully repeated/independent/restoration checks per prompt, all passed; remaining rows primary-only). Measurement loops 37.51s and 38.40s respectively. Total new labels: 2,048.
- **Missing third sample:** small/big was rejected because expected `big` was not the top prediction. Baseline and failed state preserved. Need an explicitly selected backup or a documented prompt revision; no replacement submitted in this status check.
- **Next work:** Obtain third accepted antonym sample, diagnose France alignment guard, then refresh/review milestone bundle using actual new data. Current bundle still reflects the earlier snapshot until regenerated. No scientific phase completion inferred from scheduler exit alone.

## 2026-11-11 — Explain graphs and refresh milestone from completed GPU data

- **User request:** Explain each generated graph. Inspected original France graph plus hot/cold and happy/sad metadata and measured effects; small/big has no graph because extraction stopped at the tied baseline predictions.
- **Presentation refresh:** Ran the already-authorized milestone generator. Bundle now includes three measured prompts, 2,064 total labels (2,048 new antonym + 16 original France), two aligned antonym examples, and the completed joint-mask sanity result. Failed France expansion and small/big are explicitly excluded. Current figure order: graph_1 happy/sad, graph_2 hot/cold, graph_3 France/Paris. No new GPU jobs or measurements in this step.
- **Aligned descriptive ranking results:** Hot/cold direct-margin Spearman 0.046 and margin-influence 0.066; happy/sad 0.245 and 0.328 respectively. These are single-prompt, fixed-candidate results with many tied effects at bfloat16 precision, not GNN-performance or dataset-generalization evidence. Original France comparison remains 16-node/nonuniform and unaligned.
- **Explanatory limits:** Raw graphs contain input/error/feature/output nodes; presentation diagrams display only 24 feature nodes and selected edges. Node colors are measured individual margin drops, not semantic feature names or proof of safe joint removal. Antonym alternatives include legitimate completions (`un` may begin `unhappy`), so margins measure preference for a specific token rather than semantic correctness of all alternatives.
- **Pending:** Third antonym sample and France alignment diagnosis remain unresolved. Refreshed Overleaf source still needs actual TeX compilation/layout review.

## 2026-11-11 — Literature audit of counterfactual versus runner-up measurements

- **User request:** Research primary online papers before deciding whether the knockout metric should use a counterfactual answer rather than the runner-up.
- **Findings:** Zhang/Nanda activation-patching best practices and Hanna et al. EAP-IG support task-defined clean/counterfactual answer contrasts; IOI uses correct-name versus subject-name logits. These are not a universal knockout definition: Anthropic's Circuit Tracing Appendix G.1 validates node-to-logit influence against full-distribution ablation KL under constrained/frozen-attention interventions. Current project measurements differ in readout and intervention semantics.
- **Recommendation, not implementation:** Pilot task-defined antonym foils with validated counterfactual prompts, keep zero removal initially to isolate metric choice, preserve runner-up effects as diagnostics, and separately test numeric precision. Resample activation patching and clean-corrupt recovery normalization are separate scientific decisions. Existing labels are not rewritten or silently reinterpreted.
- **Durable review:** Added primary-source links, distinctions, proposed prompt pairs, and migration limitations to `docs/FIRST_KNOCKOUT_PROTOCOL.md`. Original POR runner-up contract remains the currently implemented definition. Counterfactual performance has not been screened; no GPU experiment or job submitted for this audit.
- **Next step:** Agree/version the next experimental contract, then run a small precision-and-foil comparison on existing candidates before expanding labels. Avoid attributing observed low correlations solely to graph inadequacy while precision/readout choices remain unresolved.

## 2026-11-11 — FP32 precision-only revision and source handoff

- **User instruction:** Switch to FP32 and prepare code for GitHub sharing. Counterfactual generation/metric design is delegated to the teammate supplying prompts; no counterfactual implementation requested.
- **Implemented:** Default model config, pinned model/transcoder loading, native-logit guards, precision metadata, CUDA preflight, and alignment checks updated for FP32. TF32/autocast disabled. Historical BF16 graph configs are rejected for new collection with an explicit fresh-extraction message; archival data remains readable by analysis/viewer. New logit and row tolerances are 1e-4 rather than BF16-scale tolerances. Backward batch reduced from 64 to 16. No change to zero removal, fixed runner-up, normalization floor, or label formula.
- **Handoff:** Added teammate quick start, exact prompt JSONL schema/example, custom scratch setup, Slurm collection command, fresh-run requirements, and memory/validation limits to the root README. Default scratch path now uses the current username. No Git push performed. Required new pipeline files must be included in the commit; generated runs/tensors/caches/reports remain ignored.
- **Verification:** Existing 25 tests passed with FP32 changes, followed by precision tests for default config/BF16 rejection, preservation of sub-BF16 output differences, TF32/autocast policy, and both loader dtype arguments plus mixed-precision parameter rejection. Syntax, CLI help, Bash syntax, Git diff checks, and source-only handoff inventory passed. Full suite is rerun for final review below; no FP32 actual-model output claimed.
- **GPU smoke:** Submitted **1974596**, `fp32-readiness`, one GPU, 32 GB host RAM, five-minute cap. Uses the hot/cold prompt, fresh FP32 extraction (64 selected features, backward batch 8), alignment, 64 primary labels and 16 full validation checks. Exact config and prompt records staged under scratch tmp and embedded in the run contract. Output: `artifacts/runs/fp32-readiness/`; log `artifacts/environment/slurm-1974596.log`. Current status PENDING (Priority); source code is ready for sharing/review, not certified by this pending GPU check.
- **Next step:** Review the FP32 smoke outcome before bulk collection; teammate can prepare their prompt file and perform a small GPU acceptance run. Counterfactual work remains assigned outside this change.

### FP32 handoff acceptance — actual GPU smoke completed

- **Final tests:** All 29 CPU tests passed, including four precision-specific tests. Compilation, CLI help, Bash syntax, Git whitespace checks, and exclusion of run tensors/caches from the source handoff passed. Matplotlib is now an explicit pinned setup dependency so a fresh teammate environment can run analysis/report tests.
- **Actual GPU evidence:** Job **1974596 COMPLETED**, exit 0, **1m32s**, oat-01/L40S. Batch `artifacts/runs/fp32-readiness/` completed fresh FP32 graph extraction (64 selected features), soft-cap-aware margin alignment, and all 64 individual labels; first 16 received repeated/independent/restoration checks. All recorded checks passed; maximum within-run full-logit discrepancy 0.
- **Precision results:** Model/transcoder/logit dtype float32, TF32 off, autocast off. Baseline margin 2.203184127807617. All 64 measured effects are distinct; examples include +0.006824, +0.052023, and -0.034603. This is a high-influence 64-node smoke sample, not a full-candidate distribution or a comparison proving all previous zeros were rounding artifacts.
- **Alignment checks:** Soft-cap reconstruction max error 6.29425e-5, original target row max error 1.43051e-6, signed-row linearity max error 2.53320e-7; all within the stricter declared FP32 tolerances.
- **Resources:** Peak measurement allocation 20,982,775,296 GPU bytes (~19.54 GiB); extraction peak ~19.76 GiB. Slurm MaxRSS 33,529,008 KiB (~31.98 GiB). Increased shared and compatibility wrapper host-RAM defaults from 32 to 48 GB for FP32 headroom. The smoke used backward batch 8 and 64 nodes; production default is batch 16 and up to 1,024 nodes, so start with a small dataset acceptance batch.
- **Handoff status:** Ready to commit/push/share the source and README quick start. No commit or GitHub push performed. Existing BF16 artifacts remain untouched; collection on teammates' new data uses FP32 and fresh output directories. Counterfactual design is left to the teammate as instructed.

## 2026-11-11 — Teammate path-portability audit

- **User request:** Check README/source for dependencies on the original author's paths before sharing.
- **Runtime fixes:** `scripts/env.sh` now defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/ag-pruning`, with `AG_SCRATCH_ROOT` override for cluster scratch. Checkout root remains detected from the script location. Removed the historical France run and explicit Berlin feature from the default knockout profile; standalone knockout/align/joint-mask operations now require an explicit `--graph-run` (or caller-provided config reference). Fresh multi-prompt collection requires no existing author artifacts.
- **Documentation:** Removed author-specific filesystem locations from active README instructions, updated standalone command examples and stale job status, and documented cluster partition/QoS overrides, Slurm requirement, own Hugging Face credentials, non-shipped ignored artifacts, and explicit report input roots. Historical docs and POR/tracker retain old paths as provenance and are marked historical; those paths are not used for a fresh run.
- **Verification:** All 32 tests pass. New portability checks source a moved checkout with spaces from another working directory and no username variable, verify generic/default/XDG/explicit scratch roots, verify generic knockout defaults, and scan executable sources/configs for original-author absolute paths. Bash syntax and diff checks pass. No model/metric change or GPU rerun needed for these path/config-default changes.
- **Local operational note:** Existing local cached weights/venv remain under the original scratch root, untouched. To keep using them locally, explicitly export `AG_SCRATCH_ROOT=/scratch/users/arjgupte/year1/autumn/cs224w/final-project` before sourcing env.sh. Teammates should set their own location.
- **Handoff:** Ready for source commit/push/share with the README quick start. No GitHub push performed in this audit.

## 2026-11-11 — Agent setup handoff document

- **User request:** Create a Markdown guide in docs for a teammate's agent to adapt setup.
- **Created:** `docs/AGENT_SETUP_HANDOFF.md`, linked from the README. Covers environment/path inspection, portable scratch setup, pinned dependencies and own credentials, Slurm/site adaptations, prompt schema, small FP32 acceptance run, validation evidence, full collection/resume, and analysis commands.
- **Scope boundaries:** Preserve FP32 and current zero-ablation/fixed-runner-up semantics; leave counterfactual design to the dataset owner. Distinguish historical paths from runtime dependencies and retain failed-example/measurement records. Require a separate agreed launcher adaptation if Slurm is absent.
- **Verification:** Checked referenced scripts/config keys and current resource defaults; Markdown local links resolve. Documentation only; no additional job, dependency installation, or measurement change.

## 2026-11-11 — Enable artifact sharing in Git

- **User instruction:** Include everything under `artifacts/` in the GitHub handoff; supersedes earlier default exclusions.
- **Changed:** Removed artifact directory/log/report ignore rules. Added artifact-specific exceptions to global `.pt`/`.pth`/`.safetensors` ignores, so raw graphs and measured logit tensors are included too. Credentials, Python caches, and environment ignores remain in place; actual model caches/venv are outside the checkout.
- **Inventory/checks:** All 279 existing artifact files are eligible for Git; total 126,938,407 bytes (~121 MiB), largest 69,653,001 bytes (~66 MiB). No sensitive-named credential files found under artifacts; no model cache copied into the repository. GitHub documents 50 MiB warnings and a 100 MiB per-file block, so current files fit regular Git. Updated README, handoff guide, environment-artifact README, and POR storage policy.
- **Handoff:** Artifacts are now visible as untracked files and can be staged normally with `git add -A`. No files deleted, no LFS required for current sizes, and no commit/push performed by this task.

## 2026-11-27 — Set up the conditional knockout loss ablation

- **Branch** `conditional-knockout-loss-ablation`, based on Mridul's `gnn-loss-ablation` at `0299d37`.
- **Implemented** A Gemma-3 collector measures upstream-only and upstream-plus-target margins for each incoming feature edge retained by the GNN. It saves signed pair effects in separate files keyed by prompt. The dataset builder checks feature and edge alignment, averages signed effects per target, and applies the individual knockout target transform.
- **Training setup** `gnn/train.py` sums individual and conditional MSE on the same scalar prediction. The ablation runner pairs this objective with individual-only MSE using the same DirGINE architecture, seeds, dataset split, and schedule. The existing individual knockout evaluation remains the reference.
- **Verification** All 34 CPU tests passed. A tiny randomly initialized Gemma-3 model matched an independent two-intervention calculation. The dataset CLI loaded synthetic conditional labels, and the trainer rejected a dataset missing them before optimization.
- **Pause point** Ready for a small paired-knockout collection check on saved Gemma-3 graphs. No pretrained Gemma-3 conditional labels were collected and no training was started. Commands are in [the GNN README](../gnn/README.md#prepare-the-data-and-run-the-ablation).

### Follow-up — Preserve the individual knockout prediction target

- **Clarification** The score should predict the individual knockout effect. Conditional measurements should affect the loss on that prediction.
- **Revised objective** The conditioned arm minimizes `mean((1 + c_i) * (score_i - target_i)^2)` over feature nodes. The existing transformed conditional label provides `c_i`, with zero for nodes without incoming feature edges. The ordinary MSE arm uses the same labels and architecture.
- **Verification and pause** Tests check zero error and gradients at the individual target and the expected gradient scaling away from it. Collection and training remain paused.

### Collection launch — 2026-11-27

- **Scope** Collect conditional effects for the 3,326 training graphs. Build all 5,252 graphs into one dataset with the original validation, test, and FineWeb splits. Training remains manual.
- **Inputs** All 5,252 published Gemma-3 graphs and the pinned model and transcoder snapshots are staged under scratch. The verified split plan contains 33,823,822 nonzero incoming feature edges across the 3,326 training graphs of the `k=16` graph, using the same split code as the dataset builder.
- **Jobs** Graph staging `2032293`, split and sharding `2032298`, GPU validation pilot `2032299`, 12 collection shards `2032300`, and dataset build and verification `2032301`. The pilot compares three measurements per prompt to Circuit Tracer. An independent CPU preflight is `2032303`.
- **Batching** Group edges by upstream feature and reuse its upstream-only margin within the same FP32 batch. Each pair still gets its own joint intervention. All 34 CPU tests passed after this change.
- **CPU preflight** On pretrained Gemma-3, three paired removals on `antonyms_00000` matched Circuit Tracer within `7.63e-6` logits. This does not measure GPU throughput.
- **GPU pilot** Completed on an L40S. It saved 33,195 effects for three train prompts in 31.44 seconds of measurement. The maximum discrepancy across nine independent Circuit Tracer checks was `4.11e-5` logits. The extrapolation is about 10 GPU-hours before queue time.
- **Production** Shard `2032300_0` started on `oat-06` at 18:27 Pacific and is adding label files. Remaining shards are queued for GPU capacity. The final build is still waiting for the array.
- **Recovery** The final job checks coverage after the collection array finishes. It can resubmit incomplete shards after a recoverable Slurm failure. Training remains pending until the verified output is published.
- **Output** `graphs-k16.pt` and `setup/ready.json` under the scratch `conditional-knockout-loss-ablation` directory are published after all training labels and split membership are verified.

### Faster FP32 collection — 2026-11-27

- **Implementation** Added an optional cached engine. Joint rows branch from the upstream-only activations at the target's layer. The original Gemma masks, positional embeddings, and residual addition order are used. All 35 CPU tests passed.
- **Benchmark** Tested both engines at 64, 128, and 256 pairs per batch on an L40S. Across 8,192 edges, full-64 took 12.42 seconds and cached-256 took 5.83 seconds, a 2.13× speedup. The largest FP32 label difference was `6.97e-5` logits. A full-length production canary saved 9,062 labels with a maximum independent-check difference of `3.44e-5` logits.
- **Rollout** Enabled cached-256 for queued collection shards at 19:08 Pacific. Reduced their walltime requests to 45 minutes. The active shards were already running the previous collector. The benchmark and deployment configuration are under `setup/optimization/` in scratch.

### Collection and dataset build complete — 2026-11-27

- **Slurm** All 12 collection shards completed successfully. The two original shards took 47–48 minutes each. The ten cached shards took 17–19 minutes each. The final collector exited at 21:14 Pacific, and build job `2032301` completed at 21:15 Pacific.
- **Verified coverage** All 3,326 training prompts have conditional labels, covering 33,823,822 pair interventions across 3,197,626 feature nodes. The packed dataset also contains 712 validation, 714 task test, and 500 FineWeb graphs. The finalizer checked coverage, finite effects, edge alignment, and split membership.
- **Handoff** The scratch directory `conditional-knockout-loss-ablation` contains `graphs-k16.pt` and `setup/ready.json`. Training is ready to start manually.

### Matched CPU training launched — 2026-11-27

- **Runs** Slurm array `2033307` contains a DirGINE run for each combination of ordinary MSE or conditional-weighted MSE and seed 0 or 1. All use two CPU threads, four layers, width 32, batches of four graphs, 30 epochs with cosine decay, and patience six.
- **Preflight** Fixed an epoch logging reference to the retired regression and ranking keys. Both objectives completed a synthetic one-epoch CLI check and wrote metrics and checkpoints before submission.
- **Artifacts** Training loads the verified scratch dataset. Logs are under `logs/train-2033307_*.log`, and the four metrics files and checkpoints are written under `runs/`. The submitted code and launcher are under `setup/training/`.

### Matched CPU ablation complete — 2026-11-28

- **Completion** All four runs completed 30 epochs and wrote metrics and checkpoints. The final job ended at 00:45 Pacific. Checkpoints were selected by validation Spearman.
- **Task test** Averaged across both seeds, ordinary MSE and conditional-weighted MSE respectively reached Precision@10 of 56.68% and 58.37%, Precision@20 of 57.28% and 58.64%, Precision@50 of 55.90% and 56.42%, Spearman of 0.6337 and 0.6305, and R² of 0.5402 and 0.5148. The Precision@10 gain was 1.75 and 1.62 percentage points for the two matched seeds.
- **FineWeb** Ordinary MSE and conditional-weighted MSE respectively reached Precision@10 of 48.17% and 47.57% and Spearman of 0.5662 and 0.5557.

### Comparison figures — 2026-11-28

- Saved separate task test and FineWeb bar charts in `artifacts/conditional-knockout-loss-ablation/` as PNG and PDF. Each compares the two new DirGINE losses with the archived 30-epoch mixed-loss DirGINE and node MLP from `artifacts/gnn-next/`. Bars show two-seed means, and dots show saved seed values. The plotting script is `gnn/plot_conditional_ablation.py`. The new run JSON files and checkpoints are in the scratch `runs/` directory.

### Conditional ablation review fixes — 2026-11-28

- New conditional label directories pin checkpoints in a shared manifest and hash each graph's measurement inputs. The collector and builder validate those records before reusing sidecars. A trusted pre-manifest archive needs explicit opt-in to rebuild. The packed dataset remains directly usable.
- Cached execution bounds its resident pair states by `32 * --pair-batch`. The ablation runner rejects overrides of launcher-controlled arguments, including argparse abbreviations. The plotter checks the saved model, objective, architecture, and epoch budget before applying labels.
- Both existing PNGs regenerated byte-for-byte. A collector and builder smoke check exercised publishing, resuming, rejecting changed inputs, joining new labels, and rebuilding one archived prompt with explicit opt-in. The completed experiment was not rerun.

### Top-10 joint pruning evaluation — 2026-11-28

- The paired analysis of individual-effect ranking found a 1.69 percentage point Precision@10 gain on the task test set for conditional weighting. The prompt-group bootstrap interval was 1.18 to 2.19 points. The gain corresponds to 0.17 additional top-10 matches per prompt across the two checkpoints per loss.
- `scripts/gemma3/evaluate_joint_pruning.py` evaluates the four saved DirGINE checkpoints on the same 714 task test and 500 FineWeb graphs. For each scoring method, keep its ten selected candidates and jointly zero the live decoder contributions of the rest of the saved candidates during an FP32 Gemma-3 forward pass. Include Circuit Tracer influence, measured individual-effect ranking, and a control with all saved candidates zeroed.
- Measure the mean absolute change from the clean margin. Average errors across the two matched seeds per prompt before comparing losses. Estimate uncertainty with a paired bootstrap over prompt groups within each family. Task margins use the saved foil token. FineWeb margins use the mean vocabulary logit.
- Selection job `2036684` scored all 1,214 graphs. CPU check `2036685` verified one joint mask per family against Circuit Tracer with a maximum discrepancy of `9.54e-6` logits. The full evaluation used CPU array `2036694`. Per-prompt selections, margins, checkpoint provenance, scripts, and logs are under `conditional-knockout-loss-ablation/joint-pruning-k10/` in project scratch.
- Verified all 1,214 rows. Five initial shards completed, and retry `2036727_5` completed the sixth. On `facts_00023`, batch-shape rounding crossed a JumpReLU threshold. The retry remeasured every mask for that prompt individually through Circuit Tracer and recorded the corrections. The other 36 production reference comparisons agreed within `1.15e-5` logits. All 41 unit tests passed.

| Top-10 selection method | Task test margin MAE | FineWeb margin MAE |
| --- | ---: | ---: |
| DirGINE trained with ordinary MSE | 2.494 | 6.503 |
| DirGINE trained with conditional-weighted MSE | 2.483 | 6.375 |
| Circuit Tracer influence | 2.147 | 6.014 |
| Measured individual knockout magnitude | 2.469 | 6.742 |
| All saved candidates removed | 2.529 | 7.202 |

- Conditional weighting reduced MAE by 0.012 logits on task prompts and 0.127 on FineWeb. The paired 95% intervals for conditional minus ordinary were −0.051 to +0.029 and −0.175 to −0.080 respectively. The task delta changed sign across the two seeds. The FineWeb delta was negative for both seeds.
- Circuit Tracer influence had the lowest error among the tested selectors on both splits. Choosing the best measured mask per prompt using its measured error would reach 1.537 on tasks and 5.550 on FineWeb. This oracle measures the headroom for choosing among the tested masks.
- A follow-up could score a small pool of ten-node sets per graph using their measured joint margin errors as training targets. Compare the trained set scorer with influence on the same held-out prompts and budget. This run evaluated existing checkpoints.

### Loss ablation learning curves — 2026-11-28

- Plotted all 30 epochs of the four matched DirGINE runs on the 712 validation graphs. The chart shows validation Precision@10, Spearman, and R², plus the shared training knockout MSE term. Circles mark the checkpoints selected by validation Spearman in epochs 26–29. [Learning curves](../artifacts/conditional-knockout-loss-ablation/training-curves.pdf)
- At epoch 30, ordinary MSE and conditional-weighted MSE reached validation Precision@10 of 58.24% and 59.63%, Spearman of 0.6328 and 0.6293, and R² of 0.5426 and 0.5104. Values average seeds 0 and 1. The logs contain training MSE and validation R². Validation MSE and per-epoch joint margin error are unavailable for these runs.
- `gnn/plot_conditional_ablation.py` regenerates the learning curves from the saved run JSON files in scratch. Verified that the saved Spearman values match the selected epochs and that the existing comparison PNGs reproduce byte for byte.

## Template for the next session

Copy this template into a new dated section; do not overwrite completed entries.

### YYYY-MM-DD — Session N: Short focus

- **Participants / work owner:**
- **Main focus:**
- **What was achieved last time:**
- **What remains pending from last time:**
- **Main goal for this session/day:**
- **Planned work:**
- **Work actually completed:**
- **Concrete outputs:** File paths, run IDs, saved results, or commits when applicable.
- **Verification and evidence:** Checks run, outcomes, measured values, and limitations.
- **Decisions or plan changes:** Decision IDs and rationale; update the plan's log too.
- **Still pending / blockers:** Include the dependency or missing information.
- **Phase status changes:** Cite the completion evidence for any completed phase.
- **Team handoff:** Owner, shared interfaces, and any coordination required.
- **Exact next step:** One actionable starting point for the next session.
