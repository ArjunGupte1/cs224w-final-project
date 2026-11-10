# One-prompt individual-knockout protocol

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
