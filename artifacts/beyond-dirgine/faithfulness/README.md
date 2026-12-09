# Joint-pruning circuit faithfulness of the beyond-DirGINE selectors (2026-12-09)

Script: `gnn/beyond/eval_faithfulness.py`. Full tables: `results.md`; every number: `results.json`; raw per-prompt
margins: `margins.jsonl`; run metadata: `manifest.json`, `measure.log`.

## Protocol

- Real Gemma-3-1B (`unsloth/gemma-3-1b-pt`, byte-identical to `google/gemma-3-1b-pt`) with the Gemma Scope 2 transcoders
  `mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine`, circuit-tracer `@255d989` (nnsight backend).
  FP32 is asserted on every parameter and buffer, and TF32 is off.
- For each prompt, every selector ranks the saved candidate feature nodes (1,000 per graph). We keep the top k and
  jointly zero-ablate all other candidates in one forward pass. This uses the `JointFeatureMask` of
  `origin/conditional-knockout-loss-ablation:scripts/gemma3/evaluate_joint_pruning.py`, unchanged: at each MLP write it
  subtracts the live decoder contribution of each removed node, and the activation is re-encoded from the edited
  residual. Attention is not frozen.
- Every forward batch includes a clean row. Its margin matches the saved `m` to at most 1.8e-4 logits; the reference
  tolerance is 2e-4. The largest spread of the clean row across batches of the same prompt is 1.1e-4.
- circuit-tracer cross-check: on the first prompt of each family (6 prompts including FineWeb), 3 masks were
  re-measured with circuit-tracer's own `feature_intervention`: dirgat_id@10, influence@50 and all removed. The
  largest difference was 4.4e-5 logits.
- Prompts: all 714 task test prompts and all 500 FineWeb OOD prompts, at k ∈ {10, 25, 50, 100, 200}. One L4 ran for
  about 11 minutes.
- Model selectors rank-average within-graph percentile ranks of the saved per-node predictions, as in `ensemble.py`.
  `dirgine`, `dirgat_noid`, `mlp_id` and `dirgat_id` average 3 seeds (`groups.json`), and `*_s0` is seed 0 alone.
  `blend_id_noid` and `greedy_all` use the members in `ens_*.json`. `random` is 3 draws, averaged per prompt.
  `knockout_oracle` ranks by measured single-feature |delta|.

## Findings

1. **At k = 10, no learned selector beats the trivial baselines on task prompts, and influence is clearly best.**

   | selector (k = 10) | MAE |
   |---|---|
   | influence | 2.15 |
   | DirGINE | 2.49 |
   | our models | 2.53–2.59 |
   | single-knockout oracle | 2.47 |
   | random | 2.51 |
   | all removed | 2.53 |

   Our models vs DirGINE are within noise, except Node MLP + ID, which is worse (p = 0.005). Our models vs influence
   are worse by about 0.39 logits (p ≈ 1e-14). The same pattern holds on FineWeb.

   Even the true single-knockout ranking does not help at small k. Individual knockout effects do not add up under
   joint ablation, so better prediction of the individual-knockout target cannot fix this.
2. **From k = 50 (tasks), the learned rankings overtake influence. The gap grows with k.** At k = 200, MAE is:

   | selector (k = 200) | MAE | mean ratio |
   |---|---|---|
   | blend ID + non-ID | 0.760 | 0.942 |
   | greedy ensemble | 0.767 | 0.937 |
   | DirGATv2 + ID | 0.779 | 0.930 |
   | DirGINE | 0.833 | 0.928 |
   | knockout oracle | 0.875 | 0.892 |
   | influence | 1.103 | 0.871 |

   Our models vs DirGINE at k = 200:
   - blend: −0.073 (p = 3e-4)
   - greedy: −0.066 (p = 6e-4)
   - DirGATv2 + ID: −0.055 (p = 0.006)

   Our models vs influence: about −0.33 (p < 1e-23). At k ≥ 50, the learned selectors also beat the knockout oracle
   they were trained to imitate.
3. **FineWeb (OOD): influence stays best at every k.** At k = 200, influence gets 1.77, the blend 1.83 (p = 0.15 vs
   influence) and DirGINE 2.00. Our ensembles beat DirGINE at k ≥ 100 (blend at k = 100: −0.29, p = 6e-14). On
   FineWeb, "preserved" is trivially 100%: there is no foil, and the margin is the answer logit minus the mean logit.
4. **Answer preservation (tasks):**
   - k = 10: influence 94.3%, our models 91.7–92.7%, floor 91.0%.
   - k = 25 and up: learned selectors 97–98% vs influence 96.2%.
   - k = 200: 100% for most selectors.
5. **The floor is high.** Removing all 1,000 candidates still leaves 65% of the task margin on average, and 91% of
   answers keep their sign. Error nodes and features outside the 1,000-node budget are never ablated, so MAE
   differences between selectors are bounded by about 2.5 logits on tasks.

Takeaway: within the pruned-candidate regime, the beyond-DirGINE models give better joint faithfulness than DirGINE
and influence at moderate and large budgets (k ≥ 100) on in-distribution tasks, and the ID + non-ID blend is the most
robust choice. At k = 10, objectives trained on individual knockouts do not beat influence. A conditional or joint
objective is the natural fix. That is the point of the conditional-knockout branch.

Note: after the run, the script got a lazy `torch` import and a refactor of where `no_grad` is applied, so that
`analyze` runs without torch. The measurement logic did not change. Because of this, `manifest.json`'s
`evaluator_sha256` refers to the pre-edit file.
