"""R5a (pruned vs full attribution) and R5b (sampled vs exact). usage: r5.py
Models: kernel ridge (lambda=0.1) on log-time surrogate, fast numpy ZZ statevector kernels.
Output: results/rev7dec/r5.json
"""
import sys, os, json, math, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ".")
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
import fastqk as fq
import experiments.common as com

def load(cohort, d_mode):
    X_raw, t, e, comp = com.get_dataset(cohort)
    X = comp if d_mode == "comp" else (X_raw.values if hasattr(X_raw, "values") else np.asarray(X_raw))
    X = np.asarray(X, float)
    return MinMaxScaler((-np.pi, np.pi)).fit_transform(X), t, e

class KModel:
    def __init__(self, Xtr, ytr, beta, reps, ent, lam=0.1, keep=None, refit=False, alpha=None):
        self.m = Xtr.shape[1]; self.beta, self.reps, self.ent = beta, reps, ent
        if keep is None: keep = np.arange(len(Xtr))
        self.A = Xtr[keep]; self.sv = fq.statevectors(self.A, self.m, reps, ent, beta)
        if alpha is not None: self.alpha = alpha[keep]
        else:
            K = fq.gram(self.sv); self.alpha = np.linalg.solve(K + lam * np.eye(len(keep)), ytr[keep])
    def __call__(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), 4000):
            out[s:s + 4000] = fq.gram(fq.statevectors(X[s:s + 4000], self.m, self.reps, self.ent, self.beta), self.sv) @ self.alpha
        return out

def exact_shap(f, x, bg):
    d = len(x); nb = len(bg); subsets = list(itertools.product([0, 1], repeat=d))
    pts = np.empty((len(subsets), nb, d))
    for si, s in enumerate(subsets):
        S = np.array(s, bool); h = bg.copy(); h[:, S] = x[S]; pts[si] = h
    v = f(pts.reshape(-1, d)).reshape(len(subsets), nb).mean(1)
    idx = {s: i for i, s in enumerate(subsets)}; phi = np.zeros(d)
    for j in range(d):
        for s in subsets:
            if s[j] == 0:
                sz = sum(s); w = math.factorial(sz) * math.factorial(d - sz - 1) / math.factorial(d)
                s2 = list(s); s2[j] = 1; phi[j] += w * (v[idx[tuple(s2)]] - v[idx[s]])
    return phi, v[-1] - v[0]

def perm_sampling(f, x, bg, n_perm, rng):
    d = len(x); phi = np.zeros(d); nb = len(bg)
    for _ in range(n_perm):
        order = rng.permutation(d); cur = bg.copy(); prev = f(cur).mean()
        for j in order:
            cur[:, j] = x[j]; new = f(cur).mean(); phi[j] += new - prev; prev = new
    return phi / n_perm

# ---------------- R5a: pruning ----------------
def r5a(cohort, mode, beta, reps, ent, fracs, n_eval=100, ntrain=None, label=None):
    X, t, e = load(cohort, mode)
    n = len(t); rng = np.random.RandomState(0); perm = rng.permutation(n)
    ntr = int(0.8 * n) if ntrain is None else ntrain
    tr, te = perm[:ntr], perm[ntr:ntr + n_eval]
    y = -np.log(np.clip(t[tr], 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)
    full = KModel(X[tr], y, beta, reps, ent)
    B50 = KMeans(50, random_state=42, n_init=3).fit(X[tr]).cluster_centers_
    B10 = KMeans(10, random_state=42, n_init=3).fit(X[tr]).cluster_centers_
    t0 = time.time()
    phi_full = np.array([exact_shap(full, X[i], B50)[0] for i in te])
    print(label or cohort, "full shap", f"{time.time()-t0:.0f}s", flush=True)
    sdphi = phi_full.std(0)
    res = {"n_train": int(ntr), "n_eval": len(te), "d": X.shape[1], "sd_phi": sdphi.tolist(), "variants": {}}
    for frac in fracs:
        k = int(frac * ntr); keep = np.argsort(-np.abs(full.alpha))[:k]
        for refit in [False, True]:
            pr = KModel(X[tr], y, beta, reps, ent, keep=keep, alpha=None if refit else full.alpha)
            for nb_name, B in [("B50", B50), ("B10", B10)]:
                ph = np.array([exact_shap(pr, X[i], B)[0] for i in te])
                dphi = np.abs(ph - phi_full)
                rel = (dphi / sdphi).mean(1)
                top1 = float(np.mean(np.argmax(np.abs(ph), 1) == np.argmax(np.abs(phi_full), 1)))
                rho = np.array([stats.spearmanr(ph[i], phi_full[i])[0] for i in range(len(te))])
                res["variants"][f"frac{frac}_{'refit' if refit else 'norefit'}_{nb_name}"] = {
                    "anchors_kept": int(k), "median_abs_dphi": float(np.median(dphi)), "max_abs_dphi": float(dphi.max()),
                    "median_rel_to_sd": float(np.median(rel)), "mean_rel_to_sd": float(rel.mean()), "p90_rel_to_sd": float(np.percentile(rel, 90)),
                    "top1_agree": top1, "mean_spearman": float(np.nanmean(rho)),
                    "pred_corr_with_full": float(np.corrcoef(pr(X[te]), full(X[te]))[0, 1])}
    return res

if __name__ == "__main__":
    out = {"R5a": {}, "R5b": {}}
    cfgs = [("GBSG2-3D", "gbsg2", "comp", 0.2, 2, "full", 0.42), ("METABRIC-3D", "metabric", "comp", 0.2, 2, "full", 0.38),
            ("Rotterdam-3D", "rotterdam", "comp", 0.2, 2, "full", 0.35)]
    for lab, c, mode, b, r, en, fr in cfgs:
        out["R5a"][lab] = r5a(c, mode, b, r, en, [fr], n_eval=100, label=lab)
    json.dump(out, open("results/rev7dec/r5.json", "w"), indent=1)
    print("3D done", flush=True)
