"""B1: WPBC matched-feature analysis with feature selection (top-6 mutual information wrt time) AND min-max scaling done INSIDE each outer training fold.
Same protocol as e12 'nested' (20 x 5-fold, rs=42+rep; inner 3-fold seed 100*rep+fold), ext13 grids, lambda grid 5. -> results/rev7dec/b1_wpbc_infold.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matched_runner as mr
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
import experiments.common as com
mr.KERNELS["ZZfull1"] = ("zz", 1, "full")
X_raw, T, E, comp = com.get_dataset("wpbc"); Xr = X_raw.values; n = len(T)
y = -np.log(np.clip(T, 1e-5, None)); y = (y - y.mean()) / (y.std() + 1e-8)
B7 = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]; G7 = [0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
B13 = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02] + B7; G13 = [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002] + G7
L5 = [1e-3, 1e-2, 1e-1, 1.0, 10.0]; kern = ["ZZfull2", "ZZlin1", "Z2", "RBF"]
res = {k: {"C": [], "h": []} for k in kern}; sel_freq = {}; t0 = time.time()
for rep in range(20):
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E)):
        mi = mutual_info_regression(Xr[tr], T[tr], random_state=0); top = np.argsort(mi)[-6:]
        for j in top: sel_freq[X_raw.columns[j]] = sel_freq.get(X_raw.columns[j], 0) + 1
        sc = MinMaxScaler((-np.pi, np.pi)).fit(Xr[tr][:, top]); Xn = np.clip(sc.transform(Xr[:, top]), -np.pi, np.pi)
        for k in kern:
            g = mr.build_rbf(Xn, G13) if k == "RBF" else mr.build_grams(Xn, k, B13, 6)
            (h, lam), _ = mr.tune(g, y, E, tr, L5, 100 * rep + fold, 1000)
            c, _ = mr.fit_eval(g[h], lam, y, T, E, tr, te); res[k]["C"].append(float(c)); res[k]["h"].append(float(h))
    print("rep", rep + 1, "%.0fs" % (time.time() - t0), {k: round(float(np.mean(v["C"])), 4) for k, v in res.items()}, flush=True)
out = {"C_mean": {k: float(np.mean(v["C"])) for k, v in res.items()}, "res": res, "feature_selection_counts_of_100_folds": sel_freq,
       "paired_vs_RBF": {k: mr.paired(res[k]["C"], res["RBF"]["C"]) for k in kern if k != "RBF"}}
json.dump(out, open("results/rev7dec/b1_wpbc_infold.json", "w"), indent=1)
print(json.dumps(out["paired_vs_RBF"], indent=0)); print(sel_freq)
