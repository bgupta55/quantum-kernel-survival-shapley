"""P2-A analysis (copy of work/r4_analysis.py reading the tuned-kernel run). ORIGINAL: R4 analysis: paired bootstrap CIs, normalised true deletion/insertion AOPC. -> REVISION_7DEC/dev_items/P2A_expl_tuned.json"""
import json, numpy as np
MODELS = ["QK_ZZ", "QK_Z", "RBF", "Cox", "XGBoost"]
def boot(x, B=5000, seed=1):
    r = np.random.default_rng(seed); x = np.asarray(x, float); n = len(x)
    bs = x[r.integers(0, n, (B, n))].mean(1); return float(x.mean()), [float(v) for v in np.percentile(bs, [2.5, 97.5])]
def pair(x, y, B=5000, seed=2):
    return boot(np.asarray(x, float) - np.asarray(y, float), B, seed)
out = {}
for c in ["gbsg2", "metabric"]:
    R = json.load(open(f"REVISION_7DEC/dev_items/out/P2A_{c}.json")); out[c] = {}
    for sett in ["pub", "ext"]:
        S = R[sett]; P = S["per_patient"]; n = S["n"]; o = {"n": n, "models": {}, "contrasts": {}}
        for m in MODELS:
            p = P[m]; sd = S["sd_f"][m]
            aopc_norm_del = (np.array(p["del"]) - np.array(p["del_rand"])) / sd
            aopc_norm_ins = (np.array(p["ins"]) - np.array(p["ins_rand"])) / sd
            o["models"][m] = {"aopc_published_def": boot(p["aopc_published_def"]), "stab_rho_1draw": boot(p["rho_stab"]), "stab_rho_20draw": boot(p["rho_stab20"]),
                              "del_norm": boot(aopc_norm_del), "ins_norm": boot(aopc_norm_ins), "mean_abs_phi": boot(p["mean_abs_phi"]), "sd_f": sd,
                              "frac_del_better_than_random": float(np.mean(aopc_norm_del > 0))}
        def A(m): return np.array(P[m]["aopc_published_def"])
        def N(m, k): return (np.array(P[m][k]) - np.array(P[m][k + "_rand"])) / S["sd_f"][m]
        for a, b in [("QK_ZZ", "RBF"), ("QK_Z", "RBF"), ("QK_ZZ", "QK_Z"), ("XGBoost", "RBF"), ("QK_ZZ", "Cox")]:
            o["contrasts"][f"{a}-{b}"] = {"aopc_pub": pair(A(a), A(b)), "stab": pair(P[a]["rho_stab"], P[b]["rho_stab"]), "stab20": pair(P[a]["rho_stab20"], P[b]["rho_stab20"]),
                                          "del_norm": pair(N(a, "del"), N(b, "del")), "ins_norm": pair(N(a, "ins"), N(b, "ins"))}
        t1 = {m: np.array(P[m]["top1"]) for m in MODELS}
        a_zr = (t1["QK_ZZ"] == t1["RBF"]).astype(float); a_rc = (t1["RBF"] == t1["Cox"]).astype(float); a_zc = (t1["QK_ZZ"] == t1["Cox"]).astype(float)
        o["agreement"] = {"top1_zz_rbf": boot(a_zr), "top1_rbf_cox": boot(a_rc), "top1_zz_cox": boot(a_zc), "diff_zzrbf_minus_rbfcox": pair(a_zr, a_rc),
                          "mean_rho": {k: boot([v for v in vals if not np.isnan(v)]) for k, vals in S["rho_agree"].items()}}
        out[c][sett] = o
json.dump(out, open("REVISION_7DEC/dev_items/P2A_expl_tuned.json", "w"), indent=1)
for c in out:
    for s in out[c]:
        o = out[c][s]; print("==", c, s, o["n"])
        for m in MODELS:
            q = o["models"][m]; print(f"  {m:8s} aopc_pub {q['aopc_published_def'][0]:.3f} {np.round(q['aopc_published_def'][1],3)} | stab {q['stab_rho_1draw'][0]:.3f} {np.round(q['stab_rho_1draw'][1],3)} | delN {q['del_norm'][0]:.3f} {np.round(q['del_norm'][1],3)} | insN {q['ins_norm'][0]:.3f} {np.round(q['ins_norm'][1],3)}")
        for k, v in o["contrasts"].items():
            print(f"  {k:14s} aopc {v['aopc_pub'][0]:+.3f} {np.round(v['aopc_pub'][1],3)} stab {v['stab'][0]:+.3f} {np.round(v['stab'][1],3)} delN {v['del_norm'][0]:+.3f} {np.round(v['del_norm'][1],3)} insN {v['ins_norm'][0]:+.3f} {np.round(v['ins_norm'][1],3)}")
        a = o["agreement"]; print("  top1", {k: (round(v[0], 3), np.round(v[1], 3).tolist()) for k, v in a.items() if k != "mean_rho"})
