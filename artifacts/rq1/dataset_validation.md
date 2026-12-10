# RQ1 dataset validation

Source: `mridulag/gemma3-1b-attribution-knockouts` at revision `e97cec3f433068af2e0258339c6e305a2664a4fc`, 5,252
`data/*.pt` files. These were converted with the unmodified `gnn/build_dataset.py --k 16 --seed 0` and checked with
`gnn/rq1/validate_dataset.py`. The full output is in `dataset_validation.json` (it includes the pid lists per split).
No attribution graph or knockout label was regenerated.

| Check | Result |
|---|---|
| Split sizes | train **3,326** / val **712** / test **714** / FineWeb OOD **500**, as expected |
| Same split as earlier experiments | the 714 test + 500 FineWeb pids are **identical** to the `per_graph` keys of `artifacts/beyond-dirgine/runs/f_dirgine_base_s1.json` (1,214 = 1,214) |
| Per-family test counts | sva 225, ioi 225, facts 150, antonyms 75, multihop 39 (70/15/15 within each family) |
| Original baselines reproduce | `train.py --baselines` on the rebuilt data gives exactly the committed `artifacts/gnn-loss-ablation/baselines.json` numbers (influence 0.54939, \|direct\| 0.41050, random −0.00154) |
| Eligible nodes | `label_mask` = exactly the first nF nodes = the `is_feature` column in all 5,252 graphs. No error, token or logit node carries a label, a non-zero delta or a non-zero target |
| Feature nodes per graph | 691–1,000 (mean 996.8). 94 graphs have < 1,000 and none has < 500, so P@k for k ≤ 500 never truncates (`k_eff = min(k, n)` is implemented anyway) |
| Missing / non-finite | none: `delta`, `effect`, `influence`, `direct`, `acts` have length nF and are finite. Built `x`, `edge_attr`, `delta`, `target` are finite |
| Label consistency | built delta equals raw delta bit for bit. max \|effect/m − delta\| = 6e-5 (float32). target = log1p(100·\|delta\|) everywhere. All clean margins m > 0 |
| Ground-truth ranking | \|delta\| per graph, descending (`analyze.py`, `train.py graph_metrics`) |
| Ties in \|delta\| | 1.2% of a graph's nodes share a value with another node on average. 0.02% are exactly 0. Graphs with a tie exactly at the top-k boundary: k=5 0.02%, k=10 0%, k=20 0%, k=50 0.06%, k=100 0.1%, k=200 0.25%, k=500 1.4%. These ties are broken by node index, and the effect on P@k is negligible |
| Duplicate prompts | 5,252 unique prompt texts, so **0** prompts appear in more than one split |
| Shared counterfactual prompts | 141 counterfactual-prompt texts occur in more than one split (e.g. the same minimally changed sentence serves as foil source for two different prompts). The counterfactual prompt only selects the foil token used to define m. It is not a model input, and the attribution graph of a counterfactual prompt is never used. Not leakage of node labels, but noted |
| Target leakage | `convert()` builds node inputs only from the attribution graph (activations, edges, `direct`, `influence`, `logit_row`). It never reads `effect`, `delta`, `m_ko` or `dlogprob`. Highest mean per-graph Spearman(input column, target) on train graphs: influence_rank 0.549 (= the influence baseline), then direct_rank 0.411 and log_out_degree 0.376. No column is a proxy for the label |
| Normalisation leakage | input mean/std are computed on training graphs only (`train.py`). The rank features are within-graph and label-free. Calibration in `analyze.py` is fit on training nodes only. No test statistic is used anywhere |
