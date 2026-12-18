"""P2-A: explanation-quality comparison (Table 7 pipeline of work/r4_explain.py) with bandwidth AND lambda selected by 3-fold inner CV on the first 300 rows (main 13-value grids, 5 lambdas)
instead of fixed beta=0.2/0.5, gamma=0.1, lambda=0.1. Cox/XGBoost unchanged. ORIGINAL DOCSTRING: R4: explanation-quality intervals (A8). Re-runs e06 with per-patient arrays (fast numpy kernels, same data/seed/hyper-parameters).
usage: r4_explain.py cohort   ->  results/rev7dec/r4_<cohort>.json
Two evaluation sets: 'pub' = rows 300:350 (published, 50 patients) and 'ext' = all rows 300:n (<=400 patients) trained on the same 300.
"""
import sys, os, json, itertools, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel
from lifelines import CoxPHFitter
import xgboost as xgb, shap
import fastqk as fq
import experiments.common as com

cohort = sys.argv[1]
X_raw, time_, event_, comp = com.get_dataset(cohort)
n_use = min(len(time_), 400)
Xs, ts, es = comp[:n_use], time_[:n_use], event_[:n_use]
Xn = MinMaxScaler((-np.pi, np.pi)).fit_transform(Xs)
bg = KMeans(n_clusters=20, random_state=42, n_init=5).fit(Xn[:300]).cluster_centers_
d = 3
Xtr, ttr, etr = Xn[:300], ts[:300], es[:300]
y = -np.log(np.clip(ttr, 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)

import matched_runner as mr
B13 = [5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
G13 = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
L5 = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
mr.KERNELS["ZZfull2"] = ("zz", 2, "full"); mr.KERNELS["Z2"] = ("z", 2, "none")
idx300 = np.arange(300); SEL = {}

def select(kname):
    Gm = mr.build_rbf(Xtr, G13) if kname == "RBF" else mr.build_grams(Xtr, kname, B13, 3)
    (h, lam), _ = mr.tune(Gm, y, etr, idx300, L5, 42, 1000)
    SEL[kname] = {"param": float(h), "lambda": float(lam)}
    return h, lam

def qk_pred(kname, reps, ent):
    h, lam = select(kname)
    sv_tr = fq.statevectors(Xtr, 3, reps, ent, h)
    K = fq.gram(sv_tr); al = np.linalg.solve(K + lam * np.eye(300), y)
    return lambda X: fq.gram(fq.statevectors(X, 3, reps, ent, h), sv_tr) @ al
f_zz = qk_pred("ZZfull2", 2, "full"); f_z = qk_pred("Z2", 2, "none")
g_, l_ = select("RBF")
Krbf = rbf_kernel(Xtr, gamma=g_); al_rbf = np.linalg.solve(Krbf + l_ * np.eye(300), y)
f_rbf = lambda X: rbf_kernel(X, Xtr, gamma=g_) @ al_rbf
print(cohort, "selected:", SEL, flush=True)
df = pd.DataFrame(Xtr, columns=[f"x{i}" for i in range(d)]); df["t"] = ttr; df["e"] = etr.astype(int)
cph = CoxPHFitter(penalizer=0.1).fit(df, "t", "e"); bcox = cph.params_.values[:d]
f_cox = lambda X: X @ bcox
lab = np.where(etr.astype(bool), ttr, -ttr)
bst = xgb.train({"objective": "survival:cox", "max_depth": 3, "learning_rate": 0.05, "seed": 42, "verbosity": 0}, xgb.DMatrix(Xtr, label=lab), num_boost_round=60)
f_xgb = lambda X: bst.predict(xgb.DMatrix(X), output_margin=True)
FN = {"QK_ZZ": f_zz, "QK_Z": f_z, "RBF": f_rbf, "Cox": f_cox, "XGBoost": f_xgb}
MODELS = list(FN)
subsets = list(itertools.product([0, 1], repeat=d))

def interventional_shap(f, X):
    """exact interventional Shapley via v(S)=mean_b f(x_S,b_notS) for every patient (vectorised)."""
    n = len(X); nb = len(bg)
    pts = np.empty((len(subsets), n, nb, d))
    for si, s in enumerate(subsets):
        S = np.array(s, bool)
        h = np.broadcast_to(bg[None, :, :], (n, nb, d)).copy()
        h[:, :, S] = X[:, None, S]
        pts[si] = h
    v = f(pts.reshape(-1, d)).reshape(len(subsets), n, nb).mean(2)  # (8, n)
    idx = {s: i for i, s in enumerate(subsets)}
    phi = np.zeros((n, d))
    for j in range(d):
        for s in subsets:
            if s[j] == 0:
                sz = sum(s); w = math.factorial(sz) * math.factorial(d - sz - 1) / math.factorial(d)
                s2 = list(s); s2[j] = 1
                phi[:, j] += w * (v[idx[tuple(s2)]] - v[idx[s]])
    return phi

def shaps(X):
    out = {}
    for m in ["QK_ZZ", "QK_Z", "RBF", "Cox"]:
        out[m] = interventional_shap(FN[m], X)
    out["XGBoost"] = shap.TreeExplainer(bst).shap_values(X)
    return out

def deletion_insertion(f, phi, X):
    """true deletion / insertion AOPC with interventional replacement (average over background rows).
    order = descending signed phi (largest push toward higher risk first). random baseline = mean over all d! orders (exact).
    del_k = f(x) - E_b f(x with first k features replaced by background); ins_k = E_b f(background with first k features set to x) - E_b f(background)."""
    n = len(X); nb = len(bg)
    def e_f(Xmod_fn):
        pass
    def eval_order(order):
        # order: (n, d) feature ranking; returns del (n,), ins (n,) AOPC averaged over k=1..d
        dels = np.zeros(n); inss = np.zeros(n)
        fx = f(X); f0 = f(bg).mean()
        for k in range(1, d + 1):
            Hd = np.broadcast_to(X[:, None, :], (n, nb, d)).copy()  # start at x, replace first k by bg
            Hi = np.broadcast_to(bg[None, :, :], (n, nb, d)).copy()  # start at bg, set first k to x
            for r in range(n):
                cols = order[r, :k]
                Hd[r][:, cols] = bg[:, cols]
                Hi[r][:, cols] = X[r, cols]
            dels += fx - f(Hd.reshape(-1, d)).reshape(n, nb).mean(1)
            inss += f(Hi.reshape(-1, d)).reshape(n, nb).mean(1) - f0
        return dels / d, inss / d
    order = np.argsort(-phi, axis=1)
    dl, ins = eval_order(order)
    rd = np.zeros(n); ri = np.zeros(n); perms = list(itertools.permutations(range(d)))
    for p in perms:
        o = np.tile(np.array(p), (n, 1)); a, b = eval_order(o); rd += a; ri += b
    return dl, ins, rd / len(perms), ri / len(perms)

def run(Xe, label):
    n = len(Xe)
    S0 = shaps(Xe)
    rng = np.random.RandomState(42); S1 = shaps(Xe + rng.normal(0, 0.05, Xe.shape))
    rho_stab = {m: np.array([stats.spearmanr(S0[m][i], S1[m][i])[0] for i in range(n)]) for m in MODELS}
    # 20 further perturbation draws (average per patient) as a robustness check
    rho_stab20 = {m: np.zeros(n) for m in MODELS}
    for k in range(20):
        r2 = np.random.RandomState(1000 + k); Sk = shaps(Xe + r2.normal(0, 0.05, Xe.shape))
        for m in MODELS:
            rho_stab20[m] += np.array([stats.spearmanr(S0[m][i], Sk[m][i])[0] for i in range(n)]) / 20
    res = {"n": n, "per_patient": {}, "sd_f": {}}
    top1 = {m: np.argmax(np.abs(S0[m]), axis=1) for m in MODELS}
    for m in MODELS:
        dl, ins, rd, ri = deletion_insertion(FN[m], S0[m], Xe)
        sdf = float(np.std(FN[m](Xe)))
        res["sd_f"][m] = sdf
        res["per_patient"][m] = {"aopc_published_def": np.abs(S0[m][np.arange(n), top1[m]]).tolist(), "mean_abs_phi": np.abs(S0[m]).mean(1).tolist(),
                                 "del": dl.tolist(), "del_rand": rd.tolist(), "ins": ins.tolist(), "ins_rand": ri.tolist(),
                                 "rho_stab": np.nan_to_num(rho_stab[m], nan=0).tolist(), "rho_stab20": np.nan_to_num(rho_stab20[m], nan=0).tolist(),
                                 "mae_pert": np.abs(S0[m] - S1[m]).mean(1).tolist(), "top1": top1[m].tolist(),
                                 "phi": S0[m].tolist()}
    res["rho_agree"] = {f"{a}__{b}": [float(stats.spearmanr(S0[a][i], S0[b][i])[0]) if np.std(S0[a][i]) > 0 and np.std(S0[b][i]) > 0 else float("nan") for i in range(n)]
                        for a in MODELS for b in MODELS if a < b}
    return res

out = {"cohort": cohort, "n_use": n_use, "selected": SEL}
Xe_pub = Xn[300:350]
out["pub"] = run(Xe_pub, "pub")
# extended eval set: rows 300:n_use (<=100 given n_use<=400) -> use all available remaining rows of the full cohort for more power
Xfull = MinMaxScaler((-np.pi, np.pi)).fit(Xs).transform(comp[300:])[:400]
out["ext"] = run(Xfull, "ext")
json.dump(out, open(f"REVISION_7DEC/dev_items/out/P2A_{cohort}.json", "w"))
print(cohort, "done", out["pub"]["n"], out["ext"]["n"])
for m in MODELS:
    pp = out["pub"]["per_patient"][m]
    print(m, "pub mean |phi_top|", round(np.mean(pp["aopc_published_def"]), 4), "stab", round(np.mean(pp["rho_stab"]), 4))
