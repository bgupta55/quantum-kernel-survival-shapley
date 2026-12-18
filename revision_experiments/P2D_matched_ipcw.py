"""P2-D: IPCW-weighted kernel ridge (censoring-aware) on the MATCHED-feature analysis (d = 8 GBSG2, 9 METABRIC, 9 Rotterdam, 6 WPBC), ZZ-full (2 rep) vs RBF, extended 13-value grids, 5 x 5 folds. Copy of work/e4_backend.py with featureset="matched". ORIGINAL: E4 (A6) censoring-aware back-end on METABRIC and Rotterdam. QK-ZZ (ZZfull2, 3-D composite) vs RBF.
Template B: IPCW-weighted kernel ridge (dual form, anchors = uncensored training points, weights 1/G(T)).
Protocol: 5 repetitions x stratified 5-fold (rs=42+rep), hyper-parameters tuned in EVERY outer training fold by inner 3-fold
(inner criterion = Harrell C on validation fold; subsample <=1000 for tuning), same kernel grids as the main analysis.
usage: e4_backend.py cohort nrep"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, scipy.linalg
from sklearn.model_selection import StratifiedKFold
from lifelines import KaplanMeierFitter
import matched_runner as mr

BETAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]; GAMMAS = [0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
cohort = sys.argv[1]; nrep = int(sys.argv[2]); GRID = sys.argv[3] if len(sys.argv) > 3 else "old"
if GRID == "ext13":
    BETAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02] + BETAS; GAMMAS = [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002] + GAMMAS
Xn, T, E, y, m, names = mr.load_matched(cohort, "matched", mi_seed=0)
n = len(T)


def ipcw_w(Ttr, Etr):
    km = KaplanMeierFitter().fit(Ttr, event_observed=1 - Etr)      # censoring distribution
    G = km.survival_function_at_times(Ttr).values
    # use G(T-) approx by G(T); clip
    return 1.0 / np.clip(G, 0.05, None)


def fit_risk(K, tr, te, lam):
    idx = tr[E[tr] == 1]
    w = ipcw_w(T[tr], E[tr])[E[tr] == 1]
    ys = y[idx]; ys = ys - ys.mean()
    A = K[np.ix_(idx, idx)] + lam * np.diag(1.0 / w)
    a = mr.solve(A, ys)
    return K[np.ix_(te, idx)] @ a


def tune(Kd, tr, seed, max_sub=1000):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    target = tr
    if len(tr) > max_sub:
        target = tr[np.random.RandomState(seed).choice(len(tr), max_sub, replace=False)]
    splits = list(inner.split(np.zeros(len(target)), E[target]))
    best, bv = None, -1
    for h, K in Kd.items():
        for lam in LAMS:
            cs = []
            for a, b in splits:
                r = fit_risk(K, target[a], target[b], lam)
                cs.append(mr.cidx(E[target[b]], T[target[b]], r))
            v = float(np.mean(cs))
            if v > bv:
                bv, best = v, (h, lam)
    return best

G = {"ZZfull2": mr.build_grams(Xn, "ZZfull2", BETAS, m), "RBF": mr.build_rbf(Xn, GAMMAS)}
res = {k: {"C": [], "h": [], "lam": []} for k in G}
t0 = time.time()
for rep in range(nrep):
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E)):
        for k in G:
            h, lam = tune(G[k], tr, 100 * rep + fold)
            r = fit_risk(G[k][h], tr, te, lam)
            res[k]["C"].append(float(mr.cidx(E[te], T[te], r))); res[k]["h"].append(float(h)); res[k]["lam"].append(lam)
    print(cohort, "rep", rep + 1, "%.0fs" % (time.time() - t0), {k: round(float(np.mean(v["C"])), 4) for k, v in res.items()}, flush=True)
d = np.array(res["ZZfull2"]["C"]) - np.array(res["RBF"]["C"])
out = {"cohort": cohort, "backend": "IPCW-weighted kernel ridge (anchors = events)", "n_rep": nrep, "grid": GRID, "res": res,
       "paired_ZZ_minus_RBF": mr.paired(res["ZZfull2"]["C"], res["RBF"]["C"])}
json.dump(out, open(os.path.join(HERE, "out", f"P2D_{cohort}.json"), "w"))
print(out["paired_ZZ_minus_RBF"])
