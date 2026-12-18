"""P1-A analysis. Reads out/P1A_<cohort>_<fs>.json -> P1A_extended_beta.csv, P1A_summary.json, P1A_saturation.json
Statistics identical to work/e5_analysis.py (Nadeau-Bengio, ratio 4; t on K-1 d.f.; TOST delta 0.02; delta* = max |90% limit|;
pooled = DL + Hartung-Knapp with variance floored at DL variance, t on k-1 d.f.)."""
import os, sys, json, csv
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
COH = ["wpbc", "gbsg2", "metabric", "rotterdam"]


def nb(d, ratio=4.0):
    d = np.asarray(d, float); K = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt(max((1 / K + 1 / ratio) * v, 1e-12)); t95 = stats.t.ppf(.975, K - 1); t90 = stats.t.ppf(.95, K - 1)
    p = max(1 - stats.t.cdf((m + .02) / se, K - 1), 1 - stats.t.cdf((.02 - m) / se, K - 1))
    ci90 = [m - t90 * se, m + t90 * se]; ci95 = [m - t95 * se, m + t95 * se]
    verdict = "equivalent" if (ci90[0] > -.02 and ci90[1] < .02) else "quantum superior" if ci95[0] > 0 else "quantum inferior" if ci95[1] < 0 else "inconclusive"
    return dict(mean=float(m), se=float(se), ci95=[float(x) for x in ci95], ci90=[float(x) for x in ci90], delta_star=float(max(abs(ci90[0]), abs(ci90[1]))),
                tost_p_002=float(p), verdict=verdict, K=int(K))


def pool(y, se, delta=0.02):
    y, se = np.asarray(y), np.asarray(se); k = len(y); w = 1 / se ** 2
    fe = (w * y).sum() / w.sum(); Q = (w * (y - fe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (se ** 2 + tau2)
    mu = (ws * y).sum() / ws.sum(); sedl = 1 / np.sqrt(ws.sum()); q = (ws * (y - mu) ** 2).sum() / (k - 1)
    se_t = max(sedl, np.sqrt(q) * sedl); df = k - 1
    t95, t90 = stats.t.ppf(.975, df), stats.t.ppf(.95, df)
    p = max(1 - stats.t.cdf((mu + delta) / se_t, df), 1 - stats.t.cdf((delta - mu) / se_t, df))
    return dict(k=k, mean=float(mu), se=float(se_t), ci95=[float(mu - t95 * se_t), float(mu + t95 * se_t)], delta_star=float(abs(mu) + t90 * se_t), tost_p_002=float(p),
                Q=float(Q), I2_pct=float(max(0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, tau2=float(tau2), weights_pct=(100 * w / w.sum()).tolist())


data = {}
for fs in ["composite", "matched"]:
    for c in COH:
        p = os.path.join(OUT, f"P1A_{c}_{fs}.json")
        if os.path.exists(p): data[(c, fs)] = json.load(open(p))

# ---- CSV
with open(os.path.join(HERE, "P1A_extended_beta.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cohort", "featureset", "kernel", "rep", "fold", "beta_or_gamma", "lambda", "edge_flag", "lambda_edge_flag", "C"])
    for (c, fs), D in data.items():
        for r in D["rows"]:
            w.writerow([c, fs, r["kernel"], r["rep"], r["fold"], f"{r['beta_or_gamma']:.6g}", r["lam"], r["edge_flag"], r["lam_edge"], f"{r['C']:.6f}"])

S = {"protocol": {"beta_grid_quantum": "17 log-spaced 5e-6..4", "gamma_RBF13": "13 values 5e-5..3 (main grid)", "gamma_RBFext": "17 log-spaced 5e-9..3 (equal budget, sensitivity)",
                  "lambda": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100], "outer": "5-fold stratified x10 (WPBC x20), seed 42+rep", "inner": "3-fold, subsample<=1000, tuning inside every outer training fold",
                  "delta": 0.02}, "composite": {}, "matched": {}}
SAT = {"definition": "ZZ-full(2 rep) tuned at beta*; compare predictions at beta* and beta*/10 (same lambda, same training fold). rms_pred_diff in units of the standardised -log T surrogate; "
                     "relative = rms_pred_diff / sd(prediction at beta*)", "composite": {}, "matched": {}}
for fs in ["composite", "matched"]:
    for c in COH:
        if (c, fs) not in data: continue
        D = data[(c, fs)]; R = D["rows"]
        by = {}
        for r in R: by.setdefault(r["kernel"], {})[(r["rep"], r["fold"])] = r
        keys = sorted(by["ZZfull2"].keys())
        o = {"d": D["d"], "n": D["n"], "features": D["features"], "n_outer_folds": len(keys), "kernels": {}, "contrasts": {}, "edge_vs_interior": {}}
        for k, dct in by.items():
            e = [dct[q]["edge_flag"] for q in keys]; le = [dct[q]["lam_edge"] for q in keys]
            o["kernels"][k] = dict(C_mean=float(np.mean([dct[q]["C"] for q in keys])), frac_lower_edge=float(np.mean([x == "lo" for x in e])), frac_upper_edge=float(np.mean([x == "hi" for x in e])),
                                   lambda_frac_at_lower_edge=float(np.mean([x == "lo" for x in le])), lambda_frac_at_upper_edge=float(np.mean([x == "hi" for x in le])),
                                   median_selected=float(np.median([dct[q]["beta_or_gamma"] for q in keys])))
        for a, b in [("ZZfull2", "RBF13"), ("ZZfull2", "RBFext"), ("ZZlin1", "RBF13"), ("ZZlin1", "RBFext"), ("Z2", "RBF13"), ("Z2", "RBFext"), ("Z2", "ZZfull2")]:
            d = np.array([by[a][q]["C"] - by[b][q]["C"] for q in keys]); o["contrasts"][f"{a}-{b}"] = nb(d)
        # edge vs interior split (ZZ-full, ZZ-lin) for the primary comparator RBF13
        for a in ["ZZfull2", "ZZlin1", "Z2"]:
            d = np.array([by[a][q]["C"] - by["RBF13"][q]["C"] for q in keys]); flag = np.array([by[a][q]["edge_flag"] for q in keys])
            ent = {}
            for nm, mask in [("lower_edge_folds", flag == "lo"), ("interior_folds", flag == "none"), ("upper_edge_folds", flag == "hi")]:
                if mask.sum() >= 1:
                    dm = d[mask]; sem = (dm.std(ddof=1) / np.sqrt(len(dm))) if len(dm) > 1 else float("nan")
                    ent[nm] = dict(n_folds=int(mask.sum()), mean_dC=float(dm.mean()), naive_se=float(sem),
                                   naive_95ci=[float(dm.mean() - 1.96 * sem), float(dm.mean() + 1.96 * sem)] if len(dm) > 1 else None)
                else: ent[nm] = dict(n_folds=0)
            # Welch comparison of edge vs interior mean dC
            if (flag == "lo").sum() > 1 and (flag == "none").sum() > 1:
                t, p = stats.ttest_ind(d[flag == "lo"], d[flag == "none"], equal_var=False); ent["welch_edge_vs_interior_p"] = float(p)
            o["edge_vs_interior"][a] = ent
        S[fs][c] = o
        # saturation
        sa = D["saturation"]
        SAT[fs][c] = dict(n_folds=len(sa), mean_offdiag_gram_at_beta_star=float(np.mean([s["gram_offdiag_mean"] for s in sa])),
                          median_offdiag_gram=float(np.median([s["gram_offdiag_mean"] for s in sa])),
                          rms_pred_diff_beta_vs_beta_over_10=float(np.sqrt(np.mean([s["rms_pred_diff"] ** 2 for s in sa]))),
                          mean_relative_rms_diff=float(np.mean([s["rms_pred_diff"] / max(s["sd_pred"], 1e-12) for s in sa])),
                          mean_spearman_pred=float(np.mean([s["spearman_pred"] for s in sa])),
                          mean_C_at_beta=float(np.mean([s["C_at_beta"] for s in sa])), mean_C_at_beta_over_10=float(np.mean([s["C_at_beta_over_10"] for s in sa])),
                          frac_folds_gram_gt_0_95=float(np.mean([s["gram_offdiag_mean"] > .95 for s in sa])),
                          at_lower_edge_folds=dict(n=int(sum(s["edge_flag"] == "lo" for s in sa)),
                                                   rms_rel=float(np.mean([s["rms_pred_diff"] / max(s["sd_pred"], 1e-12) for s in sa if s["edge_flag"] == "lo"])) if any(s["edge_flag"] == "lo" for s in sa) else None))
    # pooled
    for cmp_ in ["ZZfull2-RBF13", "ZZfull2-RBFext", "ZZlin1-RBF13", "Z2-RBF13"]:
        if all(c in S[fs] for c in COH):
            y = [S[fs][c]["contrasts"][cmp_]["mean"] for c in COH]; se = [S[fs][c]["contrasts"][cmp_]["se"] for c in COH]
            S[fs].setdefault("pooled", {})[cmp_] = pool(y, se)
            for i, c in enumerate(COH):
                m = [j for j in range(4) if j != i]; S[fs]["pooled"][cmp_ + f"|drop_{c}"] = pool(np.array(y)[m], np.array(se)[m])
json.dump(S, open(os.path.join(HERE, "P1A_summary.json"), "w"), indent=1)
json.dump(SAT, open(os.path.join(HERE, "P1A_saturation.json"), "w"), indent=1)

for fs in ["composite", "matched"]:
    print("=====", fs)
    for c in COH:
        if c not in S[fs]: continue
        o = S[fs][c]; print("--", c, "d", o["d"], "n", o["n"])
        print("   C:", {k: round(v["C_mean"], 4) for k, v in o["kernels"].items()})
        print("   lo-edge:", {k: round(v["frac_lower_edge"], 3) for k, v in o["kernels"].items()}, " hi-edge:", {k: round(v["frac_upper_edge"], 3) for k, v in o["kernels"].items()})
        for nm in ["ZZfull2-RBF13", "ZZfull2-RBFext", "ZZlin1-RBF13", "Z2-RBF13"]:
            r = o["contrasts"][nm]; print(f"   {nm:16s} {r['mean']:+.4f} 95%[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] d*={r['delta_star']:.4f} p={r['tost_p_002']:.3g} {r['verdict']}")
        ev = o["edge_vs_interior"]["ZZfull2"]; print("   ZZfull2 edge/interior:", {k: (v.get("n_folds"), round(v["mean_dC"], 4) if v.get("n_folds") else None) for k, v in ev.items() if isinstance(v, dict)})
    if "pooled" in S[fs]:
        for k, v in S[fs]["pooled"].items():
            if "|" not in k: print("   POOLED", k, f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] d*={v['delta_star']:.4f} p={v['tost_p_002']:.3g} Q={v['Q']:.2f} I2={v['I2_pct']:.0f}")
