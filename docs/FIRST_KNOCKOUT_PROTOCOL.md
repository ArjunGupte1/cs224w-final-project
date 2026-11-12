# One-prompt individual-knockout protocol

> Historical experiment record: author paths and old commands below describe the
> original run. For portable setup and current FP32 commands, use the root
> [README](../README.md) and [environment guide](ENVIRONMENT.md).

Authorized by the user on 2026-11-10 after discussing the next step. This finishes
the proposed individual-knockout sanity checks and small effect table; it does
not complete the POR's joint circuit-mask requirement or multi-prompt pilot.

## Reference and intervention (D01–D02)

Use the saved successful first-graph run, including its exact prompt, BOS-inclusive
input IDs, Paris target 7127, checkpoint revisions, TransformerLens backend, and
bfloat16 precision. Do not regenerate the graph or use the mutable prompt file.
A feature node is `(layer, token position, transcoder feature index)`.

For a single feature at layer l and position p, apply:

`MLP_modified(h)[p] = MLP_original(h)[p] - activation_v(h) * decoder_v`.

This is the pinned library's `feature_intervention(..., [(l,p,v,0)],
freeze_attention=False, constrained_layers=None)` operation. Preserve the
original current-input MLP output except for the selected decoder component:
if `MLP(h) = reconstruction(h) + residual_error(h)`, the residual error at the
intervention site stays unchanged. Subsequent original MLPs, attention patterns,
and normalization recompute normally from the modified residual stream.

This measures removal of a transcoder decoder contribution in the original
model. It does not replace all MLPs with transcoders, hold downstream errors
fixed at their baseline values, freeze attention, or prove feature membership
in a true circuit. The returned activation cache is pre-intervention encoding;
it is not evidence that re-encoding the patched residual would give zero.

Cross-check the library against a separate forward hook that subtracts the
baseline activation times the decoder vector at the named original MLP output.
For a single feature its input is unaffected before that site, so the two
operations should yield the same final logits. Also record decoder norm and
subtracted-component norm to show a nonzero patch was applied.

## Margin and labels (D03–D04)

At the final prompt position, choose the strongest baseline token excluding
Paris; ties use the smallest vocabulary index (argmax first occurrence). This
competitor stays fixed across every intervention. The saved run suggests France
6081; verify this against the newly loaded baseline.

Record post-softcap logits from the model's normal forward pass:

- `m = logit(Paris) - logit(fixed competitor)`.
- Signed raw change: `m - m_knockout` (positive means removing support).
- Signed normalized effect: `(m - m_knockout) / m`.
- Proposed magnitude label: `log1p(abs(normalized effect))`.

Require the baseline answer to be top-ranked and the margin to exceed 0.5 logits
for this diagnostic run. If that guard fails, save raw measurements/diagnostics
and fail before publishing normalized labels. No epsilon or clipping. This
threshold is a one-prompt diagnostic guard, not final dataset filtering policy.
Ratios can be negative or exceed one.

## Candidate sample and attribution (D05–D06)

Universe: the 1,024 feature nodes retained in the saved raw graph, before the
visualization's pruning. Select eight by absolute direct edge into the Paris
logit, explicitly include `12_2082_13`, and fill to 16 with seeded random draws
without replacement from remaining candidates. Retain every selection reason.
Never include error/input/output nodes as knockout candidates.

Record the signed direct-to-Paris edge and upstream absolute normalized graph
influence as two separate scores. The graph was extracted for Paris alone;
these scores do not attribute the Paris-versus-France margin. Comparing them
with margin knockouts is descriptive, not a matched-target attribution benchmark
or a full-graph ranking evaluation. No precision@k or significance claims from
this deliberately nonuniform 16-node sample.

## Sanity checks and evidence

Before labels:

1. Match saved input IDs, target, selected graph feature identities/activations,
   and saved baseline top logits (cross-run bfloat16 tolerance 0.25 logits).
2. Repeat the unmodified forward pass and compare **all final-position logits**.
3. Empty intervention and set-to-original-activation intervention must reproduce
   those logits.
4. Audit graph-to-feature mapping against the live transcoder cache.

For every sampled feature:

1. Run the zeroing intervention twice from independent forwards.
2. Cross-check with the independent original-MLP decoder patch.
3. Run an unmodified forward afterward and verify restoration.
4. Assert hook counts return to the initial state after every call.

Within-run absolute tolerance is 1e-4 logits, relative tolerance zero; declare it
before running, record actual maximum errors, and fail on violations. Preserve
failed diagnostics and completed rows. A numerically zero effect is a valid
result, especially at bfloat16 resolution, and is not evidence of irrelevance.
Save raw final logits for controls and interventions, selected activation values,
CSV/JSONL measurements, metadata, timings, and a generated Markdown report.

## Execution and remaining POR gates

Use `scripts/first_knockouts.py` or its single-process Slurm wrapper. Save results
in `artifacts/first-knockouts/<run-id>/`; use existing scratch environment/caches.
All dependencies, source hashes, and a source snapshot go in that run's
environment directory. On validated success, the runner updates the tracker/POR
and writes `artifacts/first-knockouts/latest.json`. The completion handoff does
not mark full Phase 1 complete.

D07 joint masking is still open. Non-feature node feature definitions, threshold
distance, final edge sparsification, prompt splits, full label coverage, and
pilot evaluation remain open. Do not infer whole-circuit faithfulness from the
individual table or mark full Phase 1 complete.

## FP32 revision for new collection (2026-11-11)

The user authorized a precision-only revision. New model and transcoder loads,
activations, graph extraction, and measurement logits use float32; TF32 and
autocast are disabled. Measurement guards reject native lower-precision logits
before conversion. Runtime manifests and baseline/alignment summaries record
precision. New cross-run and alignment checks use FP32 tolerances (logit atol
1e-4, alignment row atol/rtol 1e-4); historical BF16 tolerances above describe
the original experiment only. FP32 GPU smoke job 1974596 completed successfully
on L40S with fresh extraction, alignment, 64 labels, and 16 full validation nodes.

The zero-removal operation, strongest-baseline-runner-up competitor, normalization
floor, and label formula are unchanged. Counterfactual generation/metric changes
are deferred to the dataset owner. Fresh FP32 graphs/baselines and new output
directories are required; existing BF16 labels are preserved, not reinterpreted.

## Literature review: counterfactual foils (2026-11-11)

This section is a recommendation for the next protocol revision, not an
implemented change to the existing runner-up/zero-ablation measurements.

Primary sources reviewed:

- Zhang and Nanda, *Towards Best Practices of Activation Patching in Language
  Models: Metrics and Methods*, Sections 2.1 and 6:
  https://arxiv.org/html/2309.16042v2 . Their token-replacement setup uses a
  clean answer and a counterfactual answer for logit difference. Patching from
  clean to corrupted runs is distinct from measuring a zero knockout. Their
  normalized recovery uses the clean-to-corrupted metric gap, not just the clean
  margin; values are not mathematically constrained to [0,1].
- Hanna et al., *Have Faith in Faithfulness*, Section 2 and Appendix A:
  https://arxiv.org/html/2403.17806v1 . Task-defined clean/corrupt inputs and
  answer contrasts are explicit. Counterfactual activations are used for edge
  replacement; metrics include task logit/probability differences and KL.
- Wang et al., *Interpretability in the Wild*, Sections 2 and 3:
  https://arxiv.org/html/2211.00593v1 . The IOI readout compares the correct
  indirect object with the subject name; it is not chosen as a model runner-up.
- Anthropic, *Circuit Tracing*, Appendix G.1 and Section 3.5:
  https://transformer-circuits.pub/2025/attribution-graphs/methods.html . The
  node-to-output validation measures full-distribution KL after feature ablation
  with constrained patching/frozen attention. Our nonlinear full-recomputation,
  runner-up-margin experiment is not a direct replication of that validation.

Separate decisions are required for (1) output metric and foil, (2) zero versus
counterfactual/resampled activation replacement, (3) frozen versus recomputed
attention/downstream state, and (4) numeric readout precision. The literature
does not imply that changing any one of these changes the others automatically.

Recommended next pilot: use a task-defined foil for the primary antonym contrast,
validated with a minimally changed counterfactual prompt. Proposed pairs are
opposite(hot)->cold versus opposite(cold)->hot, and opposite(happy)->sad versus
opposite(sad)->happy. Counterfactual model performance/token alignment have NOT
been tested. Compute both answer logits on the same clean input, before and
after the intervention. Initially keep zero removal to isolate the metric
change; treat resample patching as a separately named experiment. Preserve
runner-up effects as diagnostics. Fix numeric measurement precision in the same
pilot, with explicit baselines and dtype metadata.

The current POR specifies runner-up margins, so adoption requires an explicit
scientific-protocol revision. Keep raw signed effects and versioned metric IDs;
do not relabel previous values as counterfactual effects. Existing graphs and
feature identities can be reused. Most consolidated labels saved only target
and runner-up logits, so new foil scores generally require rerunning inference.
Foil changes do not recover changes already lost to bfloat16 rounding. The
original attribution-vs-knockout correlations remain exploratory and should not
be presented as reproducing the cited papers' results.
