"""E1/E2 analysis -> results/rev7dec/e12_summary.json  (paired NB-corrected contrasts, edge flags, Gram diagnostics)"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matched_runner as mr
cohorts = ["wpbc", "gbsg2", "metabric", "rotterdam"]
cfgs = ["old_L3", "old_L5", "new_L5", "ext13_L5"]
KS = ["ZZfull2", "ZZfull1", "ZZlin1", "ZZlin2", "Z2", "Z1", "RBF"]
CON = {"ZZfull2-RBF": ("ZZfull2", "RBF"), "ZZlin1-RBF": ("ZZlin1", "RBF"), "Z2-RBF": ("Z2", "RBF"), "ZZfull1-RBF": ("ZZfull1", "RBF"), "ZZlin2-RBF": ("ZZlin2", "RBF"), "Z1-RBF": ("Z1", "RBF"),
       "topology@1rep (full1-lin1)": ("ZZfull1", "ZZlin1"), "topology@2rep (full2-lin2)": ("ZZfull2", "ZZlin2"),
       "depth|full (2-1)": ("ZZfull2", "ZZfull1"), "depth|linear (2-1)": ("ZZlin2", "ZZlin1"),
       "ent@2rep (full2-Z2)": ("ZZfull2", "Z2"), "ent@1rep (lin1-Z1)": ("ZZlin1", "Z1")}
out = {}
for c in cohorts:
    out[c] = {}
    for cfg in cfgs:
        p = f"results/rev7dec/e12_{c}_{cfg}.json"
        if not os.path.exists(p): continue
        R = json.load(open(p)); K = R["kernels"]; o = {"d": R["d"], "n": R["n"], "features": R["features"], "n_rep": R["n_rep"], "betas": R["betas"], "gammas": R["gammas"], "lambdas": R["lambdas"], "kernels": {}, "contrasts": {}}
        for k in KS:
            if k not in K: continue
            kk = K[k]; hc = kk["hyper_counts"]; nfold = len(kk["C_folds"])
            grid = R["gammas"] if k == "RBF" else R["betas"]
            lo = min(grid); hi = max(grid)
            at_lo = sum(v for h, v in hc.items() if abs(float(h) - lo) < 1e-12); at_hi = sum(v for h, v in hc.items() if abs(float(h) - hi) < 1e-12)
            lam = np.array(kk["lam_all"])
            o["kernels"][k] = {"C": kk["C_mean"], "sd_folds": kk["C_sd"], "hyper_counts": hc, "mode": kk["hyper_mode"], "frac_at_lower_edge": at_lo / nfold, "frac_at_upper_edge": at_hi / nfold,
                               "lam_at_min": float(np.mean(lam == min(R["lambdas"]))), "lam_at_max": float(np.mean(lam == max(R["lambdas"]))),
                               "gram_mean": kk["gram_offdiag_mean_at_mode"], "gram_var": kk["gram_offdiag_var_at_mode"], "two_pow_minus_d": 2.0 ** (-R["d"])}
        for nm, (a, b) in CON.items():
            if a in K and b in K:
                o["contrasts"][nm] = mr.paired(K[a]["C_folds"], K[b]["C_folds"])
        if all(k in K for k in ["ZZfull2", "ZZfull1", "ZZlin2", "ZZlin1"]):
            dd = (np.array(K["ZZfull2"]["C_folds"]) - np.array(K["ZZfull1"]["C_folds"])) - (np.array(K["ZZlin2"]["C_folds"]) - np.array(K["ZZlin1"]["C_folds"]))
            o["contrasts"]["interaction (depth x topology)"] = mr.paired(dd, np.zeros_like(dd))
        out[c][cfg] = o
json.dump(out, open("results/rev7dec/e12_summary.json", "w"), indent=1)
for c in out:
    for cfg, o in out[c].items():
        print(f"== {c} {cfg} d={o['d']} n={o['n']}")
        print("  " + " ".join(f"{k}={v['C']:.4f}" for k, v in o["kernels"].items()))
        print("  lowedge " + " ".join(f"{k}={v['frac_at_lower_edge']:.2f}" for k, v in o["kernels"].items()))
        for nm in ["ZZfull2-RBF", "ZZlin1-RBF", "Z2-RBF"]:
            if nm in o["contrasts"]:
                v = o["contrasts"][nm]; print(f"  {nm:28s} {v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]")
