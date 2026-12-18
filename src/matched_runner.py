"""Matched-feature runner (E1/E2 and baseline regression) using the validated fast statevector kernels.

Protocols
  e02  : single StratifiedKFold(5, shuffle, rs=42); hyper-parameters tuned on every outer training fold (inner 3-fold, rs=42,
         subsample 800), grids as in experiments/e02_matched_features.py.
  rep  : n_rep x stratified 5-fold (rs = 42+rep); hyper-parameters tuned once per repeat on fold-0 training set (inner 3-fold,
         seed 100*rep, subsample 1000 if larger) = protocol of experiments/e01_equivalence.py (used for Table 3/8 numbers).
"""
import os, sys, json, time, itertools, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np
import scipy.linalg
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
from sksurv.metrics import concordance_index_censored
import fastqk as fq
warnings.filterwarnings("ignore")

import experiments.common as com   # data loaders only

LAMBDAS_E02 = [1e-2, 1e-1, 1.0]
LAMBDAS_REP = [1e-3, 1e-2, 1e-1, 1.0, 10.0]

KERNELS = {
    "ZZfull1_lin_alias": ("zz", 1, "full"),
    "ZZfull2": ("zz", 2, "full"),
    "ZZfull1": ("zz", 1, "full"),
    "ZZlin1":  ("zz", 1, "linear"),
    "ZZlin2":  ("zz", 2, "linear"),
    "Z2":      ("z", 2, "none"),
    "Z1":      ("z", 1, "none"),
}


def cidx(e, t, r):
    return concordance_index_censored(np.asarray(e, bool), t, r)[0]


def load_matched(cohort, featureset="matched", mi_seed=None):
    X_raw, time_, event, comp = com.get_dataset(cohort)
    if featureset == "composite":
        Xn = MinMaxScaler((-np.pi, np.pi)).fit_transform(comp)
        y = -np.log(np.clip(time_, 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)
        return Xn, time_, event, y, 3, ["comp1", "comp2", "comp3"]
    d = {"wpbc": 6, "gbsg2": 8, "metabric": 9, "rotterdam": 9}[cohort]
    if cohort == "wpbc":
        mi = mutual_info_regression(X_raw.values, time_, random_state=mi_seed)
        top = np.argsort(mi)[-d:]
        Xm = X_raw.iloc[:, top].values
        names = list(X_raw.columns[top])
    elif cohort == "rotterdam":
        Xm = X_raw.values[:, :d]
        names = list(X_raw.columns[:d])
    else:
        Xm = X_raw.iloc[:, :d].values
        names = list(X_raw.columns[:d])
    Xn = MinMaxScaler((-np.pi, np.pi)).fit_transform(Xm)
    y = -np.log(np.clip(time_, 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)
    return Xn, time_, event, y, d, names


def build_grams(Xn, kname, betas, m):
    typ, reps, ent = KERNELS[kname]
    out = {}
    for b in betas:
        sv = fq.statevectors(Xn, m, reps, ent, b)
        out[b] = fq.gram(sv)
    return out


def build_rbf(Xn, gammas):
    from sklearn.metrics.pairwise import rbf_kernel
    return {g: rbf_kernel(Xn, gamma=g) for g in gammas}


def solve(K, y):
    try:
        c = scipy.linalg.cho_factor(K)
        return scipy.linalg.cho_solve(c, y)
    except Exception:
        return np.linalg.solve(K, y)


def tune(grams, y, event, tr_idx, lambdas, seed, max_sub, curve=None):
    """Return (h, lam, cv_table) maximising negative inner-CV MSE (first max wins, same as published code)."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    if len(tr_idx) > max_sub:
        rng = np.random.RandomState(seed)
        sub = rng.choice(len(tr_idx), size=max_sub, replace=False)
        target = tr_idx[sub]
        splits = list(inner.split(np.zeros(len(target)), event[target]))
    else:
        target = tr_idx
        splits = list(inner.split(np.zeros(len(target)), event[tr_idx]))
    best, best_v = None, -np.inf
    table = {}
    for h, K in grams.items():
        for lam in lambdas:
            ms = []
            for itr, ite in splits:
                a_i, a_e = target[itr], target[ite]
                Ki = K[np.ix_(a_i, a_i)] + lam * np.eye(len(a_i))
                a = solve(Ki, y[a_i])
                ms.append(-np.mean((y[a_e] - K[np.ix_(a_e, a_i)] @ a) ** 2))
            v = float(np.mean(ms))
            table[(h, lam)] = v
            if v > best_v:
                best_v, best = v, (h, lam)
    return best, table


def fit_eval(K, lam, y, time_, event, tr, te):
    a = solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), y[tr])
    pred = K[np.ix_(te, tr)] @ a
    return cidx(event[te], time_[te], pred), pred


def gram_diag(K, idx_sub=None):
    n = K.shape[0]
    if idx_sub is not None:
        K = K[np.ix_(idx_sub, idx_sub)]
        n = K.shape[0]
    off = K[~np.eye(n, dtype=bool)]
    return float(off.mean()), float(off.var())


def run_protocol(cohort, kernels, betas, gammas, protocol="rep", n_rep=10, verbose=True, save_preds=False, featureset="matched", mi_seed=None, lambdas=None):
    """kernels: list of names in KERNELS plus 'RBF'. Returns dict with per-fold C, hyper-parameters, Gram diagnostics."""
    Xn, time_, event, y, m, names = load_matched(cohort, featureset, mi_seed)
    n = len(y)
    lambdas = lambdas if lambdas is not None else (LAMBDAS_E02 if protocol == "e02" else LAMBDAS_REP)
    max_sub = 800 if protocol == "e02" else 1000
    G = {}
    for k in kernels:
        G[k] = build_rbf(Xn, gammas) if k == "RBF" else build_grams(Xn, k, betas, m)
    rng = np.random.RandomState(0)
    sub = rng.choice(n, size=min(n, 800), replace=False)   # for Gram diagnostics (off-diagonal mean/var)
    res = {k: {"C": [], "hyper": [], "lam": [], "cvtab": []} for k in kernels}
    if protocol == "e02":
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits_all = [list(skf.split(np.zeros(n), event))]
        n_rep = 1
    else:
        splits_all = [list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + r).split(np.zeros(n), event)) for r in range(n_rep)]
    t0 = time.time()
    for rep, splits in enumerate(splits_all):
        cfg_rep = {}
        if protocol == "rep":
            for k in kernels:
                cfg_rep[k], tab = tune(G[k], y, event, splits[0][0], lambdas, 100 * rep, max_sub)
                res[k]["cvtab"].append({f"{h}|{l}": v for (h, l), v in tab.items()})
        for fold, (tr, te) in enumerate(splits):
            for k in kernels:
                if protocol == "e02":
                    cfg, tab = tune(G[k], y, event, tr, lambdas, 42, max_sub)
                elif protocol == "nested":
                    cfg, tab = tune(G[k], y, event, tr, lambdas, 100 * rep + fold, max_sub)
                    res[k]["cvtab"].append({f"{h}|{l}": v for (h, l), v in tab.items()})
                else:
                    cfg = cfg_rep[k]
                h, lam = cfg
                c, _ = fit_eval(G[k][h], lam, y, time_, event, tr, te)
                res[k]["C"].append(float(c)); res[k]["hyper"].append(float(h)); res[k]["lam"].append(float(lam))
        if verbose:
            print(f"   {cohort} rep {rep+1}/{n_rep} done ({time.time()-t0:.0f}s) " +
                  " ".join(f"{k}={np.mean(res[k]['C']):.4f}" for k in kernels), flush=True)
    out = {"cohort": cohort, "d": m, "n": n, "features": names, "protocol": protocol, "n_rep": n_rep,
           "betas": list(betas), "gammas": list(gammas), "lambdas": lambdas, "kernels": {}}
    for k in kernels:
        arr = np.array(res[k]["C"])
        hs = np.array(res[k]["hyper"])
        sel = {}
        for h in sorted(set(hs)):
            sel[str(h)] = int((hs == h).sum())
        # Gram diagnostics at the modal selected hyper-parameter
        hmode = float(stats.mode(hs, keepdims=False).mode)
        mu, var = gram_diag(G[k][hmode], sub)
        out["kernels"][k] = {"C_mean": float(arr.mean()), "C_sd": float(arr.std()), "C_folds": arr.tolist(),
                              "hyper_counts": sel, "hyper_mode": hmode, "hyper_all": hs.tolist(),
                              "lam_all": res[k]["lam"], "gram_offdiag_mean_at_mode": mu, "gram_offdiag_var_at_mode": var,
                              "cvtab": res[k]["cvtab"]}
    return out


def paired(a, b, ratio=4.0):
    """Nadeau-Bengio corrected CI for paired fold differences (same as experiments/common.py)."""
    d = np.asarray(a) - np.asarray(b)
    K = len(d); mean = d.mean(); var = d.var(ddof=1)
    se = np.sqrt(max((1.0 / K + 1.0 / ratio) * var, 1e-12))
    t = stats.t.ppf(0.975, K - 1)
    t90 = stats.t.ppf(0.95, K - 1)
    return {"mean": float(mean), "se": float(se), "ci95": [float(mean - t * se), float(mean + t * se)],
            "ci90": [float(mean - t90 * se), float(mean + t90 * se)]}


def paired_naive(a, b):
    """The 1.96*sd/sqrt(K) interval used in experiments/e02_matched_features.py"""
    d = np.asarray(a) - np.asarray(b)
    K = len(d)
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - 1.96 * d.std() / np.sqrt(K)), float(d.mean() + 1.96 * d.std() / np.sqrt(K))]}
