"""P2-D summary: reads out/P2D_<cohort>.json -> P2D_matched_ipcw.json (dC, 95% CI, 90% CI, delta*, TOST p at 0.02, pooled DL+HK floored)."""
import os, json, numpy as np
from P1A_analysis_lib import nb
HERE = os.path.dirname(os.path.abspath(__file__)); COH = ["wpbc", "gbsg2", "metabric", "rotterdam"]
S = {"backend": "IPCW-weighted kernel ridge, anchors = uncensored training points, weights 1/G(T) (KM censoring distribution, clipped at 0.05)",
     "features": "matched (d = 6 WPBC, 8 GBSG2, 9 METABRIC, 9 Rotterdam), ZZ-full (2 rep) vs RBF, 13-value grids", "protocol": "5 repetitions x stratified 5-fold (25 outer folds), seed 42+rep, inner 3-fold tuning in every outer training fold", "cohorts": {}}
ys, ses = [], []
for c in COH:
    D = json.load(open(os.path.join(HERE, "out", f"P2D_{c}.json"))); r = D["res"]
    d = np.array(r["ZZfull2"]["C"]) - np.array(r["RBF"]["C"]); o = nb(d)
    o["C_ZZfull2"] = float(np.mean(r["ZZfull2"]["C"])); o["C_RBF"] = float(np.mean(r["RBF"]["C"]))
    h = np.array(r["ZZfull2"]["h"]); g = np.array(r["RBF"]["h"])
    o["ZZ_frac_lower_edge"] = float(np.mean(h <= 0.0005 + 1e-12)); o["RBF_frac_lower_edge"] = float(np.mean(g <= 0.00005 + 1e-12))
    S["cohorts"][c] = o; ys.append(o["mean"]); ses.append(o["se"])
    print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k in ["mean", "se", "delta_star", "tost_p_002", "verdict", "C_ZZfull2", "C_RBF", "ZZ_frac_lower_edge", "RBF_frac_lower_edge"]}, "ci95", [round(x, 4) for x in o["ci95"]])
from P1A_analysis_lib import pool
S["pooled_DL_HK_floored"] = pool(ys, ses); print("pooled", S["pooled_DL_HK_floored"])
json.dump(S, open(os.path.join(HERE, "P2D_matched_ipcw.json"), "w"), indent=1)
