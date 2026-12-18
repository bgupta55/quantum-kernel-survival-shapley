"""P2-B(1): permutation sampling and KernelSHAP versus exact enumeration at d = 11, same harness as work/r5b_sampling.py (d = 7, 9):
synthetic Gaussian features -> MinMax(-pi,pi); n = 300 training anchors; |B| = 50 k-means centres; alpha ~ N(0,1); ZZ-linear, 1 repetition, beta = 0.5;
interventional value function; exact = full enumeration of 2^11 coalitions.
Exact reference: 20 patients. Permutation sampling budgets {200, 500, 1000, 5000}: first 5 patients x 3 seeds (budget 5000: 1 seed).
KernelSHAP nsamples {256, 1024, 4096}: same 5 patients x 3 seeds. err = ||est - exact||_2 / ||exact||_2 per (patient, seed); also mean absolute error / mean |exact|.
Output: P2B_sampling_d11.json
"""
import sys, os, json, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import fastqk as fq
d = 11; BETA = 0.5


def setup(d, n=300, nb=50, seed=42, npat=20):
    rng = np.random.RandomState(seed)
    X = MinMaxScaler((-np.pi, np.pi)).fit_transform(rng.randn(n + npat, d)); Xtr = X[:n]
    bg = KMeans(nb, random_state=42, n_init=5).fit(Xtr).cluster_centers_
    return Xtr, X[n:n + npat], bg, rng.randn(n)


Xtr, Xte, bg, al = setup(d)
svt = fq.statevectors(Xtr, d, 1, "linear", BETA)
calls = {"n": 0}


def f(X):
    X = np.atleast_2d(X); out = np.empty(len(X)); calls["n"] += len(X)
    for s in range(0, len(X), 3000): out[s:s + 3000] = fq.gram(fq.statevectors(X[s:s + 3000], d, 1, "linear", BETA), svt) @ al
    return out


def exact(x):
    nb = len(bg); v = np.zeros(2 ** d)
    for s in range(2 ** d):
        m = np.array([(s >> j) & 1 for j in range(d)], bool); h = bg.copy(); h[:, m] = x[m]; v[s] = f(h).mean()
    phi = np.zeros(d)
    for j in range(d):
        for s in range(2 ** d):
            if s >> j & 1: continue
            k = bin(s).count("1"); phi[j] += math.factorial(k) * math.factorial(d - k - 1) / math.factorial(d) * (v[s | (1 << j)] - v[s])
    return phi


def perm_sampling(x, n_perm, rng):
    phi = np.zeros(d)
    for _ in range(n_perm):
        order = rng.permutation(d); cur = bg.copy(); prev = f(cur).mean()
        for j in order:
            cur[:, j] = x[j]; new = f(cur).mean(); phi[j] += new - prev; prev = new
    return phi / n_perm


t0 = time.perf_counter(); calls["n"] = 0
EX = np.array([exact(x) for x in Xte]); t_ex = (time.perf_counter() - t0) / len(Xte)
out = {"setting": {"d": d, "n_anchors": 300, "background": 50, "kernel": "ZZ-linear, 1 rep, beta 0.5", "alpha": "N(0,1), seed 42", "exact_patients": 20,
                   "sampled_patients": 5, "seeds": 3},
       "exact": {"seconds_per_patient": t_ex, "coalitions": 2 ** d - 2, "model_evals_per_patient": int(calls["n"] / len(Xte)), "mean_abs_phi": float(np.abs(EX).mean())},
       "perm": {}, "kshap": {}}
print("exact", out["exact"], flush=True)
NP = 5
for npm in [200, 500, 1000, 5000]:
    errs, mae, tt, nev = [], [], [], []
    for seed in range(3 if npm < 5000 else 1):
        rng = np.random.RandomState(seed)
        for pi in range(NP):
            calls["n"] = 0; t1 = time.perf_counter(); ph = perm_sampling(Xte[pi], npm, rng); tt.append(time.perf_counter() - t1); nev.append(calls["n"])
            errs.append(np.linalg.norm(ph - EX[pi]) / np.linalg.norm(EX[pi])); mae.append(np.abs(ph - EX[pi]).mean() / np.abs(EX).mean())
    out["perm"][str(npm)] = dict(rel_l2_err_mean=float(np.mean(errs)), rel_l2_err_p95=float(np.percentile(errs, 95)), rel_mae=float(np.mean(mae)), seconds_per_patient=float(np.mean(tt)),
                                 model_evals=int(np.mean(nev)), n_runs=len(errs), speedup_vs_exact=float(t_ex / np.mean(tt)))
    print("perm", npm, out["perm"][str(npm)], flush=True)
    json.dump(out, open(os.path.join(HERE, "P2B_sampling_d11.json"), "w"), indent=1)
expl = shap.KernelExplainer(lambda X: f(X), bg)
for ns in [256, 1024, 4096]:
    errs, mae, tt = [], [], []
    for seed in range(3):
        np.random.seed(seed)
        for pi in range(NP):
            t1 = time.perf_counter(); ph = expl.shap_values(Xte[pi:pi + 1], nsamples=ns, silent=True).ravel(); tt.append(time.perf_counter() - t1)
            errs.append(np.linalg.norm(ph - EX[pi]) / np.linalg.norm(EX[pi])); mae.append(np.abs(ph - EX[pi]).mean() / np.abs(EX).mean())
    out["kshap"][str(ns)] = dict(rel_l2_err_mean=float(np.mean(errs)), rel_l2_err_p95=float(np.percentile(errs, 95)), rel_mae=float(np.mean(mae)), seconds_per_patient=float(np.mean(tt)),
                                 n_runs=len(errs), coalitions_total=2 ** d - 2, note=("nsamples >= 2^d-2: shap enumerates all coalitions (exact)" if ns >= 2 ** d - 2 else "sampled"),
                                 speedup_vs_exact=float(t_ex / np.mean(tt)))
    print("kshap", ns, out["kshap"][str(ns)], flush=True)
    json.dump(out, open(os.path.join(HERE, "P2B_sampling_d11.json"), "w"), indent=1)
