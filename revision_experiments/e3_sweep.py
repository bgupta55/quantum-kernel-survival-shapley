"""E3: qubit sweep with per-m tuning (A10). GBSG2 3-D composite lifted to m qubits (families: lifted ZZ-lin(1 rep), fixed random re-uploading (L=2, seeds), 3-local IQP).
usage: e3_sweep.py family [seeds]   family in lifted|reup|iqp|rbf
Outer: 10 x stratified 5-fold (rs=42+r), inner 3-fold nested tuning per outer fold of (beta, lambda) (10 x 5 grid). Also 'fixed' = beta 0.2, lambda 0.1 (as in e04) on the same outer folds.
"""
import sys, os, json, time, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ".")
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel, delayed
from qiskit.quantum_info import Statevector
import experiments.common as com
import experiments.e04_qubits_vs_features as e4
import fastqk as fq
import matched_runner as mr

family = sys.argv[1]
seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42]
BETAS = [float(b) for b in np.logspace(np.log10(0.005), np.log10(4.0), 10)]
GAMMAS = [float(g) for g in np.logspace(np.log10(0.0005), np.log10(3.0), 10)]
LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
MS = [3, 6, 9, 12]
X_raw, time_, event, comp = com.get_dataset("gbsg2")
n = len(time_)
Xc = MinMaxScaler((-np.pi, np.pi)).fit_transform(comp)
y = -np.log(np.clip(time_, 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)
nrep = 10
splits_all = [list(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(n), event)) for r in range(nrep)]

def _sv_row(qc, pvec, row, beta):
    return Statevector.from_instruction(qc.assign_parameters({pvec[0]: beta * row[0], pvec[1]: beta * row[1], pvec[2]: beta * row[2]})).data

def sv_fn(fam, m, seed):
    """returns f(X3, beta)->(N,2^m) statevectors"""
    if fam == "lifted":
        Xl = e4.build_lifted_features(Xc, m); sc = MinMaxScaler((-np.pi, np.pi)).fit(Xl)
        def f(X3, beta):
            Z = sc.transform(e4.build_lifted_features(X3, m))
            return fq.statevectors(Z, m, 1, "linear", beta)
        return f
    if fam == "reup":
        qc, pv = e4.make_reuploading_circuit(m, layers=2, seed=seed)
    else:
        qc, pv = e4.make_iqp_3local_circuit(m)
    def f(X3, beta):
        if len(X3) > 60:
            out = Parallel(n_jobs=6, batch_size=64)(delayed(_sv_row)(qc, pv, r, beta) for r in X3)
        else:
            out = [_sv_row(qc, pv, r, beta) for r in X3]
        return np.asarray(out)
    return f

def run_one(fam, m, seed):
    t0 = time.time()
    f = sv_fn(fam, m, seed)
    G = {}; 
    for b in BETAS: G[b] = fq.gram(f(Xc, b))
    Gfix = fq.gram(f(Xc, 0.2))
    res = {"C": [], "hyper": [], "lam": [], "C_fixed": []}
    for rep, splits in enumerate(splits_all):
        for fold, (tr, te) in enumerate(splits):
            (h, lam), tab = mr.tune(G, y, event, tr, LAMS, 100 * rep + fold, 1000)
            c, _ = mr.fit_eval(G[h], lam, y, time_, event, tr, te)
            res["C"].append(float(c)); res["hyper"].append(float(h)); res["lam"].append(float(lam))
            cf, _ = mr.fit_eval(Gfix, 0.1, y, time_, event, tr, te); res["C_fixed"].append(float(cf))
    hs = np.array(res["hyper"]); hmode = float(stats.mode(hs, keepdims=False).mode)
    lmode = float(stats.mode(np.array(res["lam"]), keepdims=False).mode)
    mu, var = mr.gram_diag(G[hmode]); muf, varf = mr.gram_diag(Gfix)
    sel = {str(h): int((hs == h).sum()) for h in sorted(set(hs))}
    # attribution (20 patients, rows 400:420, |B|=20 = first 20 rows, alphas from first 400 rows) at modal (beta, lambda); and timing with the same code path
    sv_all = f(Xc, hmode)
    Ktr = fq.gram(sv_all[:400]); al = np.linalg.solve(Ktr + lmode * np.eye(400), y[:400])
    bg = Xc[:20]; subsets = list(itertools.product([0, 1], repeat=3)); phis = []; eff = []
    t1 = time.perf_counter()
    for pat in Xc[400:420]:
        v = {}
        for s in subsets:
            S = np.array(s, bool); hyb = bg.copy()
            if S.any(): hyb[:, S] = pat[S]
            v[s] = np.mean(fq.gram(f(hyb, hmode), sv_all[:400]) @ al)
        phi = np.zeros(3)
        for j in range(3):
            for s in subsets:
                if s[j] == 0:
                    k = sum(s); w = math.factorial(k) * math.factorial(2 - k) / 6.0; s2 = list(s); s2[j] = 1; phi[j] += w * (v[tuple(s2)] - v[s])
        phis.append(phi); eff.append(abs(phi.sum() - (v[(1, 1, 1)] - v[(0, 0, 0)])))
    t_attr = (time.perf_counter() - t1) / 20
    out = {"family": fam, "m": m, "seed": seed, "C_mean": float(np.mean(res["C"])), "C_sd": float(np.std(res["C"])), "C_fixed_mean": float(np.mean(res["C_fixed"])),
           "C_folds": res["C"], "C_fixed_folds": res["C_fixed"], "hyper_counts": sel, "hyper_mode": hmode, "lam_mode": lmode,
           "gram_mean_tuned": mu, "gram_var_tuned": var, "gram_mean_fixed": muf, "gram_var_fixed": varf, "two_pow_minus_m": 2.0 ** (-m),
           "attr_time_per_patient_s": t_attr, "eff_res_max": float(max(eff)), "phi": np.array(phis).tolist(), "alpha_l1": float(np.abs(al).sum()), "wall_s": time.time() - t0}
    print(fam, m, seed, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k in ["C_mean", "C_fixed_mean", "hyper_mode", "lam_mode", "gram_mean_tuned", "gram_mean_fixed", "attr_time_per_patient_s", "wall_s"]}, flush=True)
    return out

results = {"BETAS": BETAS, "GAMMAS": GAMMAS, "LAMS": LAMS, "runs": []}
if family == "rbf":
    from sklearn.metrics.pairwise import rbf_kernel
    G = {g: rbf_kernel(Xc, gamma=g) for g in GAMMAS}; res = {"C": [], "hyper": []}
    for rep, splits in enumerate(splits_all):
        for fold, (tr, te) in enumerate(splits):
            (h, lam), _ = mr.tune(G, y, event, tr, LAMS, 100 * rep + fold, 1000)
            res["C"].append(float(mr.fit_eval(G[h], lam, y, time_, event, tr, te)[0])); res["hyper"].append(h)
    hs = np.array(res["hyper"])
    results["runs"].append({"family": "rbf", "m": 3, "C_mean": float(np.mean(res["C"])), "C_folds": res["C"], "hyper_counts": {str(h): int((hs == h).sum()) for h in sorted(set(hs))}})
    print("rbf", results["runs"][-1]["C_mean"], results["runs"][-1]["hyper_counts"])
else:
    for m in MS:
        for sd in (seeds if family == "reup" else [42]):
            results["runs"].append(run_one(family, m, sd))
            json.dump(results, open(f"results/rev7dec/e3_{family}.json", "w"))
json.dump(results, open(f"results/rev7dec/e3_{family}.json", "w"))
