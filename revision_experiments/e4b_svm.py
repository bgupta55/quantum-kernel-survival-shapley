"""E4b (A6): kernel survival SVM (sksurv FastKernelSurvivalSVM, pairwise ranking loss, censoring-aware) back-end.
QK-ZZ (ZZfull2, 3-D composite) vs RBF, extended grids. One repetition of stratified 5-fold per process; inner 3-fold tuning of (beta|gamma, alpha)
by Harrell C, tuning subsample <= 600. usage: e4b_svm.py cohort rep"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sksurv.svm import FastKernelSurvivalSVM
from sksurv.util import Surv
import matched_runner as mr
BETAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
GAMMAS = [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
ALPHAS = [0.1, 1.0, 10.0]
cohort = sys.argv[1]; rep = int(sys.argv[2])
Xn, T, E, y, m, names = mr.load_matched(cohort, "composite"); n = len(T)

def fit_pred(K, tr, te, alpha):
    s = FastKernelSurvivalSVM(kernel="precomputed", alpha=alpha, rank_ratio=1.0, max_iter=100, optimizer="rbtree", random_state=0)
    s.fit(K[np.ix_(tr, tr)], Surv.from_arrays(E[tr].astype(bool), T[tr]))
    return s.predict(K[np.ix_(te, tr)])

def tune(Kd, tr, seed, max_sub=600):
    target = tr if len(tr) <= max_sub else tr[np.random.RandomState(seed).choice(len(tr), max_sub, replace=False)]
    sp = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(target)), E[target]))
    best, bv = None, -1
    for h, K in Kd.items():
        for al in ALPHAS:
            v = np.mean([mr.cidx(E[target[b]], T[target[b]], fit_pred(K, target[a], target[b], al)) for a, b in sp])
            if v > bv: bv, best = v, (h, al)
    return best

G = {"ZZfull2": mr.build_grams(Xn, "ZZfull2", BETAS, m), "RBF": mr.build_rbf(Xn, GAMMAS)}
res = {k: {"C": [], "h": [], "alpha": []} for k in G}; t0 = time.time()
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E)):
    for k in G:
        h, al = tune(G[k], tr, 100 * rep + fold)
        res[k]["C"].append(float(mr.cidx(E[te], T[te], fit_pred(G[k][h], tr, te, al)))); res[k]["h"].append(float(h)); res[k]["alpha"].append(al)
    print(cohort, rep, fold, "%.0fs" % (time.time() - t0), {k: round(res[k]["C"][-1], 4) for k in G}, flush=True)
json.dump({"cohort": cohort, "rep": rep, "res": res}, open(f"results/rev7dec/e4b_{cohort}_rep{rep}.json", "w"))
