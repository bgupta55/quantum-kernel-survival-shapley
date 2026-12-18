"""P1-B: polynomial-kernel reference on matched features. Kernels: linear K=x.x', quadratic K=(c+x.x')^2 with c in {0.1,1,10} tuned
(jointly with lambda) inside every outer training fold. Same outer splits (seed 42+rep, 5-fold, 10 reps / WPBC 20), inner 3-fold, subsample<=1000,
same matched features and rescaling as the Table 9 pipeline (matched_runner.load_matched). Features are x/pi (in [-1,1]) so that lambda and c have comparable scale.
ZZ-full(2 rep) and RBF are read from the P1A run (identical splits, extended grids), so all contrasts are paired fold by fold.
usage: P1B_run.py cohort -> out/P1B_<cohort>.json
"""
import sys, os, json, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from sklearn.model_selection import StratifiedKFold
import matched_runner as mr
warnings.filterwarnings("ignore")
cohort = sys.argv[1]; nrep = 20 if cohort == "wpbc" else 10
LAM = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]; CS = [0.1, 1.0, 10.0]
Xn, T, E, y, m, names = mr.load_matched(cohort, "matched", mi_seed=0)
X = Xn / np.pi; n = len(y)
lin = X @ X.T
G = {"LIN": {"lin": lin}, "QUAD": {c: (c + lin) ** 2 for c in CS}}
rows = []; t0 = time.time()
for rep in range(nrep):
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E)):
        for k in G:
            (h, lam), _ = mr.tune(G[k], y, E, tr, LAM, 100 * rep + fold, 1000)
            c, _p = mr.fit_eval(G[k][h], lam, y, T, E, tr, te)
            rows.append(dict(cohort=cohort, kernel=k, rep=rep, fold=fold, param=(0.0 if h == "lin" else float(h)), lam=float(lam), C=float(c)))
json.dump(dict(cohort=cohort, d=m, n=n, features=names, rows=rows, runtime_s=time.time() - t0), open(os.path.join(HERE, "out", f"P1B_{cohort}.json"), "w"))
print(cohort, "done", f"{time.time()-t0:.0f}s", {k: round(float(np.mean([r['C'] for r in rows if r['kernel'] == k])), 4) for k in G})
