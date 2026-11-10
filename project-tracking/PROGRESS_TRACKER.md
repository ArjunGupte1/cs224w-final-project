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

**Last updated:** 2026-11-10T01:12:34-08:00 (automatic experiment handoff)  
**Current activity:** Individual-knockout job 1967895 completed: 16 features validated; no-op, repeat, independent-patch, restoration, and hook-cleanup checks passed. Results: `artifacts/first-knockouts/20261110T091101.511533Z-france/REPORT.md`. Joint circuit masking remains pending.  
**Current milestone:** Finish one-prompt individual-knockout sanity checks and a small effect table. The earlier first-graph milestone is complete; joint circuit masking and the pilot remain later work.  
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
