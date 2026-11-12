import json,glob,sys
import numpy as np
rs=[json.loads(l) for f in glob.glob(sys.argv[1]+"/records.*.jsonl") for l in open(f)]
keys=["m","n_tokens","n_active","n_feature_nodes","attr_sec","ko_sec","n_unique_delta","abs_effect_median","abs_effect_min","frac_effect_exact_zero","f64_abs_err_median","f64_abs_err_max","f64_rel_err_median","f64_frac_rel_err_gt_10pct","f64_frac_sign_flip","f64_spearman","check_rel_err","check_abs_err","rho_unfrozen_vs_frozen","rho_absdelta_influence","rho_absdelta_absdirect","rho_delta_vs_dlogprob","p@20_influence","p@20_absdirect","absdelta_median","absdelta_max","frac_absdelta_lt_0.01","frac_delta_negative","answer_is_top1"]
fams=sorted({r["family"] for r in rs})+["ALL"]
print("n",{f:sum(r["family"]==f or f=="ALL" for r in rs) for f in fams})
for k in keys:
    row=[]
    for f in fams:
        v=[r[k] for r in rs if (r["family"]==f or f=="ALL") and k in r]
        row.append(f"{np.median(v):.3g}/{np.max(v):.3g}" if v else "-")
    print(f"{k:28s}"," ".join(f"{x:>18s}" for x in row))
print("columns:",fams,"(median/max)")
