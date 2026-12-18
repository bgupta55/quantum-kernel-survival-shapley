"""P2-C / P1-F(2): independent re-run of the alpha-propagation test and the replicate spread, from the raw counts in hardware/raw_data (job IDs in hardware_summary.json).
The data-reconstruction block (lines up to Step 0) is the one used in work/r3_hardware.py; everything after it is NEW code.
"""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import nnls
from scipy import stats
import fastqk as fq

RAW = json.load(open("hardware/raw_data/hardware_raw_counts.json"))
SUM = json.load(open("results/hardware_summary.json"))
MAPS = ["Z", "ZZ-lin", "ZZ-full"]
SPEC = {"Z": (2, "none"), "ZZ-lin": (1, "linear"), "ZZ-full": (2, "full")}
beta = 0.25
d = 3

# ---- reconstruct data (same code path as analyze_results.py)
import experiments.common as com
from sklearn.preprocessing import MinMaxScaler
X_raw, time_g, event_g, comp = com.get_dataset("gbsg2")
n_train = 200
sc = MinMaxScaler((-np.pi, np.pi)); X_tr = sc.fit_transform(comp[:n_train]); X_ho = sc.transform(comp[n_train:])
anchors = np.array(SUM["anchors"]); background = np.array(SUM["background"])
sel = np.array(SUM["selected_test_idx"]); test_patients = X_ho[sel]
alphas = {m: np.array(SUM["compact_models"][m]["alpha"]) for m in MAPS}


def K_exact(Xa, Xb, m):
    reps, ent = SPEC[m]
    sa = fq.statevectors(Xa, 3, reps, ent, beta); sb = fq.statevectors(Xb, 3, reps, ent, beta)
    return fq.gram(sa, sb)


# exact risk for heldout (for quartiles, to get x_low/x_high)
r_ref = K_exact(X_ho, anchors, "Z") @ alphas["Z"]
p_low = int(np.argmin(r_ref[sel])); p_high = int(np.argmax(r_ref[sel]))
x_low, x_high = test_patients[p_low], test_patients[p_high]

# ---- mitigation
def conf(cal):
    M = np.zeros((8, 8))
    for p, c in enumerate(cal):
        tot = sum(c.values())
        for b, n in c.items():
            M[int(b, 2), p] = n / tot
    return M
M = conf(RAW["counts_readout"])
def probs(cnt):
    p = np.zeros(8); tot = sum(cnt.values())
    for b, n in cnt.items(): p[int(b, 2)] = n / tot
    return p
def mit(cnt):
    p = probs(cnt); x, _ = nnls(M, p); s = x.sum(); return x / s if s > 0 else p
id_order = ["Z"] * 5 + ["ZZ-lin"] * 5 + ["ZZ-full"] * 5
a_map = {}
for m in MAPS:
    idx = [i for i, o in enumerate(id_order) if o == m]
    p0 = np.mean([mit(RAW["counts_id_init"][i])[0] for i in idx])
    a_map[m] = float(np.clip((8 * p0 - 1) / 7, 0, 1))

# ---- hardware kernel entry arrays
subsets = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
def mask(s): return s[0] | (s[1] << 1) | (s[2] << 2)
# h1 test-anchor: index (p*10+a)*3+mapidx
def h1_K(kind):
    out = {m: np.zeros((16, 10)) for m in MAPS}
    for p in range(16):
        for a in range(10):
            for mi, m in enumerate(MAPS):
                cnt = RAW["counts_h1"][(p * 10 + a) * 3 + mi]
                out[m][p, a] = (cnt.get("000", 0) / 1024.0) if kind == "raw" else mit(cnt)[0]
    return out
H1 = {"raw": h1_K("raw"), "mit": h1_K("mit")}

def build_arrays(kind):
    """K_hw[m][target][S,b,i], K_ex[m][target][S,b,i]; kind raw|mit"""
    Khw = {m: {} for m in MAPS}; Kex = {m: {} for m in MAPS}
    for mi, m in enumerate(MAPS):
        # empty entries: first 60 h3 circuits, order map->bg->anchor
        E = np.zeros((2, 10))
        for b in range(2):
            for i in range(10):
                cnt = RAW["counts_h3"][mi * 20 + b * 10 + i]
                E[b, i] = (cnt.get("000", 0) / 1024.0) if kind == "raw" else mit(cnt)[0]
        Eex = K_exact(background, anchors, m)  # (2,10)
        for ti, (tl, xt, p) in enumerate([("low", x_low, p_low), ("high", x_high, p_high)]):
            base = 60 + ti * (3 * 6 * 20) + mi * (6 * 20)
            KH = np.zeros((8, 2, 10)); KE = np.zeros((8, 2, 10))
            KH[0] = E; KE[0] = Eex
            full_hw = H1[kind][m][p]; full_ex = K_exact(xt[None, :], anchors, m)[0]
            for b in range(2):
                KH[7, b] = full_hw; KE[7, b] = full_ex
            for si, s in enumerate(subsets):
                S = mask(s)
                for b in range(2):
                    hyb = background[b].copy(); mk = np.array(s, bool); hyb[mk] = xt[mk]
                    KE[S, b] = K_exact(hyb[None, :], anchors, m)[0]
                    for i in range(10):
                        cnt = RAW["counts_h3"][base + si * 20 + b * 10 + i]
                        KH[S, b, i] = (cnt.get("000", 0) / 1024.0) if kind == "raw" else mit(cnt)[0]
            Khw[m][tl] = KH; Kex[m][tl] = KE
    return Khw, Kex

def shap(K, alpha):
    v = np.einsum('sbi,i->s', K, alpha) / K.shape[1]
    phi = np.zeros(3)
    for j in range(3):
        for S in range(8):
            if S >> j & 1: continue
            s = bin(S).count('1'); w = math.factorial(s) * math.factorial(2 - s) / 6.0
            phi[j] += w * (v[S | (1 << j)] - v[S])
    return phi, v

Khw_mit, Kex = build_arrays("mit"); Khw_raw, _ = build_arrays("raw")
out = {"a": a_map, "p_low": p_low, "p_high": p_high, "step0": {}, "step1": {}, "step2": {}, "step3": {}, "step4": {}}

# ---- Step 0: regression test against published numbers
print("a_map", a_map)
for m in MAPS:
    al = alphas[m]
    phis = {"ex": [], "mit": [], "raw": []}
    for tl in ["low", "high"]:
        phis["ex"].append(shap(Kex[m][tl], al)[0]); phis["mit"].append(shap(Khw_mit[m][tl], al)[0]); phis["raw"].append(shap(Khw_raw[m][tl], al)[0])
    ex = np.concatenate(phis["ex"]); mi_ = np.concatenate(phis["mit"]); ra = np.concatenate(phis["raw"])
    stored = SUM["h3_shapley_attributions"][m]["patients"]
    st_sim = np.concatenate([stored["low"]["phi_sim"], stored["high"]["phi_sim"]])
    st_mit = np.concatenate([stored["low"]["phi_mit"], stored["high"]["phi_mit"]])
    slope = float(ex @ mi_ / (ex @ ex)); slope_raw = float(ex @ ra / (ex @ ex)); slope_resc = float(ex @ (mi_ / a_map[m]) / (ex @ ex))
    eff = [abs(shap(Khw_mit[m][tl], al)[0].sum() - (shap(Khw_mit[m][tl], al)[1][7] - shap(Khw_mit[m][tl], al)[1][0])) for tl in ["low", "high"]]
    out["step0"][m] = {"slope_mit": slope, "slope_raw": slope_raw, "slope_rescaled": slope_resc,
                       "max_abs_diff_phi_mit_vs_stored": float(np.abs(mi_ - st_mit).max()),
                       "max_abs_diff_phi_ex_vs_stored": float(np.abs(ex - st_sim).max()),
                       "eff_residual": float(max(eff)), "published_slope": SUM["h3_shapley_attributions"][m]["slope_through_origin"]}
    print("STEP0", m, out["step0"][m])


import csv
HERE_ = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE_, "out"), exist_ok=True)

def entries(K):
    # unique measured entries per target: 6 coalitions x (b,i)=20 each, 10 full-coalition entries (shared by both backgrounds), 20 empty entries
    return np.concatenate([K[1:7].ravel(), K[7, 0], K[0].ravel()])

P2C = {"definition": {"K_hw": "readout-mitigated measured entries, 150 per target x 2 targets = 300 per map", "K_ex": "exact statevector entries",
                      "slope": "OLS slope of K_hw on K_ex with intercept over the 300 entries", "share": "1 - sum(phi_hw - slope*phi_ex)^2 / sum(phi_hw - phi_ex)^2",
                      "share_bias": "1 - sum(phi_hw - phi_bias)^2 / err0, phi_bias = Shapley attribution of the rebuilt kernel slope*K_ex + intercept (full affine model)",
                      "share_a": "same as share but with slope replaced by the independently measured depolarising factor a from the identity circuits (H0)"}, "maps": {}}
for m in MAPS:
    al = alphas[m]; a = a_map[m]
    kh = np.concatenate([entries(Khw_mit[m][t]) for t in ["low", "high"]]); ke = np.concatenate([entries(Kex[m][t]) for t in ["low", "high"]])
    A = np.vstack([ke, np.ones_like(ke)]).T; (slope, icpt), *_ = np.linalg.lstsq(A, kh, rcond=None)
    phi_ex = np.concatenate([shap(Kex[m][t], al)[0] for t in ["low", "high"]]); phi_hw = np.concatenate([shap(Khw_mit[m][t], al)[0] for t in ["low", "high"]])
    err0 = float(((phi_hw - phi_ex) ** 2).sum()); err1 = float(((phi_hw - slope * phi_ex) ** 2).sum())
    phi_bias = np.concatenate([shap(slope * Kex[m][t] + icpt, al)[0] for t in ["low", "high"]])
    err_b = float(((phi_hw - phi_bias) ** 2).sum()); err_a = float(((phi_hw - a * phi_ex) ** 2).sum())
    # intercept-only contribution to phi: shap of constant kernel = 0 (constant shifts every v(S) equally) -> phi_bias == slope*phi_ex exactly
    P2C["maps"][m] = dict(n_entries=int(len(kh)), slope=float(slope), intercept=float(icpt), a_from_identity_circuits=float(a), err0=err0, err1=err1, share=float(1 - err1 / err0),
                          err_bias=err_b, share_bias=float(1 - err_b / err0), share_with_a=float(1 - err_a / err0),
                          max_abs_phi_bias_minus_slope_phi_ex=float(np.abs(phi_bias - slope * phi_ex).max()),
                          phi_ex=phi_ex.tolist(), phi_hw=phi_hw.tolist(), rms_err=float(np.sqrt(err0 / 6)), rms_resid_after_slope=float(np.sqrt(err1 / 6)))
    print("P2C", m, {k: round(v, 5) for k, v in P2C["maps"][m].items() if isinstance(v, float)}, flush=True)
json.dump(P2C, open(os.path.join(HERE_, "P2C_alpha_propagation.json"), "w"), indent=1)

# ---- P1-F(2): replicate spread (500 replicates, 1024 shots, p = a*K + (1-a)/8; same generative model and seed as r3 step 3)
rng = np.random.RandomState(7); rows = []
for m in MAPS:
    al = alphas[m]; a = a_map[m]; R = 500
    pex = np.concatenate([shap(Kex[m][t], al)[0] for t in ["low", "high"]]); phw = np.concatenate([shap(Khw_mit[m][t], al)[0] for t in ["low", "high"]])
    reps = np.zeros((R, 6))
    for r in range(R):
        Ep = a * Kex[m]["low"][0] + (1 - a) / 8.0; En = rng.binomial(1024, Ep) / 1024.0; ph = []
        for t in ["low", "high"]:
            Kp = a * Kex[m][t] + (1 - a) / 8.0; Kn = rng.binomial(1024, Kp) / 1024.0; Kn[0] = En; Kn[7, 1] = Kn[7, 0]; ph.append(shap(Kn, al)[0])
        reps[r] = np.concatenate(ph)
    mu = reps.mean(0); sd = reps.std(0, ddof=1)
    for i in range(6):
        rows.append(dict(map=m, patient=("low" if i < 3 else "high"), feature=i % 3, exact=pex[i], hw_mitigated=phw[i], hw_rescaled=phw[i] / a, rep_mean=mu[i], rep_sd=sd[i]))
with open(os.path.join(HERE_, "P1F_attr_replicates.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["map", "patient", "feature", "exact", "hw_mitigated", "hw_rescaled", "rep_mean", "rep_sd"]); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})
print("replicate csv rows", len(rows))
