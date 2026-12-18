"""R5b: sampled (permutation sampling, KernelSHAP) vs exact enumeration at d=7 and d=9 for the quantum kernel model of Table 4 (synthetic setting of e03).
30 patients x 20 seeds. Budgets: permutation sampling n_perm in {10,50,200,1000}; KernelSHAP nsamples in {2d+... } {64,256,1024,4096}. -> results/rev7dec/r5b.json"""
import sys, os, json, time, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ".")
import numpy as np, shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import fastqk as fq

def setup(d, n=300, nb=50, seed=42):
    rng = np.random.RandomState(seed)
    X = MinMaxScaler((-np.pi, np.pi)).fit_transform(rng.randn(n + 40, d)); Xtr = X[:n]
    bg = KMeans(nb, random_state=42, n_init=5).fit(Xtr).cluster_centers_
    return Xtr, X[n:n + 30], bg, rng.randn(n)

def make_f(Xtr, al, d):
    svt = fq.statevectors(Xtr, d, 1, "linear", 0.5)
    def f(X):
        X = np.atleast_2d(X); out = np.empty(len(X))
        for s in range(0, len(X), 4000): out[s:s + 4000] = fq.gram(fq.statevectors(X[s:s + 4000], d, 1, "linear", 0.5), svt) @ al
        return out
    return f

def exact(f, x, bg):
    d = len(x); nb = len(bg); S = np.arange(2 ** d)
    pts = np.empty((2 ** d, nb, d))
    for s in range(2 ** d):
        m = np.array([(s >> j) & 1 for j in range(d)], bool); h = bg.copy(); h[:, m] = x[m]; pts[s] = h
    v = np.concatenate([f(pts[s]).mean(keepdims=True) for s in range(2 ** d)]) if d <= 7 else np.array([f(pts[s]).mean() for s in range(2 ** d)])
    phi = np.zeros(d)
    for j in range(d):
        for s in range(2 ** d):
            if s >> j & 1: continue
            k = bin(s).count("1"); phi[j] += math.factorial(k) * math.factorial(d - k - 1) / math.factorial(d) * (v[s | (1 << j)] - v[s])
    return phi

def perm_sampling(f, x, bg, n_perm, rng):
    d = len(x); phi = np.zeros(d)
    for _ in range(n_perm):
        order = rng.permutation(d); cur = bg.copy(); prev = f(cur).mean()
        for j in order:
            cur[:, j] = x[j]; new = f(cur).mean(); phi[j] += new - prev; prev = new
    return phi / n_perm

out = {}
for d in [7, 9]:
    Xtr, Xte, bg, al = setup(d); f = make_f(Xtr, al, d)
    t0 = time.perf_counter(); ex = np.array([exact(f, x, bg) for x in Xte]); t_ex = (time.perf_counter() - t0) / len(Xte)
    sdphi = ex.std(0).mean(); mabs = np.abs(ex).mean()
    res = {"exact_time_per_patient": t_ex, "mean_abs_phi": float(mabs), "sd_phi": float(sdphi), "perm": {}, "kshap": {}}
    for npm in [10, 50, 200, 1000]:
        errs = []; tt = []
        for seed in range(20):
            rng = np.random.RandomState(seed)
            for pi in range(0, 30):
                if pi % 3: continue  # 10 patients x 20 seeds for permutation sampling (cost)
                t1 = time.perf_counter(); ph = perm_sampling(f, Xte[pi], bg, npm, rng); tt.append(time.perf_counter() - t1)
                errs.append(np.abs(ph - ex[pi]))
        E = np.array(errs); res["perm"][str(npm)] = {"mae": float(E.mean()), "max": float(E.max()), "rel_mae": float(E.mean() / mabs), "p95": float(np.percentile(E, 95)), "time_per_patient": float(np.mean(tt)), "n_patients_x_seeds": len(E)}
        print(d, "perm", npm, res["perm"][str(npm)], flush=True)
    expl = shap.KernelExplainer(lambda X: f(X), bg)
    for ns in [64, 256, 1024, 4096]:
        if ns > 2 ** d - 2 + 1 and False: pass
        errs = []; tt = []
        for seed in range(5):
            np.random.seed(seed)
            for pi in range(0, 30, 3):
                t1 = time.perf_counter(); ph = expl.shap_values(Xte[pi:pi + 1], nsamples=ns, silent=True).ravel(); tt.append(time.perf_counter() - t1)
                errs.append(np.abs(ph - ex[pi]))
        E = np.array(errs); res["kshap"][str(ns)] = {"mae": float(E.mean()), "max": float(E.max()), "rel_mae": float(E.mean() / mabs), "p95": float(np.percentile(E, 95)), "time_per_patient": float(np.mean(tt)), "n_patients_x_seeds": len(E), "coalitions_total": 2 ** d - 2}
        print(d, "kshap", ns, res["kshap"][str(ns)], flush=True)
    out[f"d{d}"] = res
    json.dump(out, open("results/rev7dec/r5b.json", "w"), indent=1)
