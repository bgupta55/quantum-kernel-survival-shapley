"""P1-F(1): inner-CV criterion versus bandwidth for ZZ-full (2 rep, full) and RBF, METABRIC matched features (d = 9), main 13-value grids, lambda in the 5-value grid.
Exactly the inner loop of matched_runner.tune (3-fold inner CV on the outer training fold, subsample <= 1000, seed 100*rep+fold), but recording for EVERY bandwidth
(i) inner-CV Harrell C and (ii) inner-CV MSE of the standardised -log T, each at the lambda that is best for that bandwidth (by that criterion), averaged over the 3 inner folds.
'fold' = outer fold id = rep*5 + fold (10 repetitions x 5 = 50). Output: P1F_figS3.csv  (kernel, fold, param, inner_cv_C, inner_cv_mse, best_lambda_by_mse)
"""
import sys, os, csv, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from sklearn.model_selection import StratifiedKFold
import matched_runner as mr
B13 = [5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
G13 = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
L5 = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
mr.KERNELS["ZZfull2"] = ("zz", 2, "full")
Xn, T, E, y, m, names = mr.load_matched("metabric", "matched")
n = len(y)
G = {"ZZ-full": mr.build_grams(Xn, "ZZfull2", B13, m), "RBF": mr.build_rbf(Xn, G13)}
rows = []; t0 = time.time()
for rep in range(10):
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E)):
        seed = 100 * rep + fold
        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
        rng = np.random.RandomState(seed); target = tr[rng.choice(len(tr), 1000, replace=False)] if len(tr) > 1000 else tr
        splits = list(inner.split(np.zeros(len(target)), E[target]))
        for k, grams in G.items():
            for h, K in grams.items():
                best_c, best_mse, best_lam = -1, np.inf, None
                for lam in L5:
                    cs, ms = [], []
                    for itr, ite in splits:
                        ai, ae = target[itr], target[ite]
                        a = mr.solve(K[np.ix_(ai, ai)] + lam * np.eye(len(ai)), y[ai]); pr = K[np.ix_(ae, ai)] @ a
                        ms.append(np.mean((y[ae] - pr) ** 2)); cs.append(mr.cidx(E[ae], T[ae], pr))
                    c, mse = float(np.mean(cs)), float(np.mean(ms))
                    best_c = max(best_c, c)
                    if mse < best_mse: best_mse, best_lam = mse, lam
                rows.append([k, rep * 5 + fold, h, f"{best_c:.6f}", f"{best_mse:.6f}", best_lam])
    print("rep", rep, f"{time.time()-t0:.0f}s", flush=True)
with open(os.path.join(HERE, "P1F_figS3.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kernel", "fold", "param", "inner_cv_C", "inner_cv_mse", "best_lambda_by_mse"]); w.writerows(rows)
