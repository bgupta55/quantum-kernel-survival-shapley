"""E5: primary contrast (3-D composites) re-run with the extended bandwidth grid, nested tuning, same outer splits as Table 8.
usage: e5_run.py cohort [grid]   grid in {ext13, old7}  (old7 = regression test against baseline_<cohort>_nested.json)
Writes results/rev7dec/e5_<cohort>_<grid>.json
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matched_runner as mr
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter
warnings.filterwarnings("ignore")
com = mr.com
cohort = sys.argv[1]; grid = sys.argv[2] if len(sys.argv) > 2 else "ext13"
nrep = 20 if cohort == "wpbc" else 10
B7 = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]; G7 = [0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
B13 = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02] + B7; G13 = [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002] + G7
L5 = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
B, G = (B13, G13) if grid == "ext13" else (B7, G7)
mr.KERNELS["ZZfull1"] = ("zz", 1, "full")
kern = ["ZZfull2", "ZZlin1", "Z2", "RBF"] if grid == "ext13" else ["ZZfull2", "ZZfull1", "ZZlin1", "Z2", "RBF"]
t0 = time.time()
out = None
for grp in ([k] for k in kern):
    r = mr.run_protocol(cohort, grp, B, G, protocol="nested", n_rep=nrep, verbose=False, featureset="composite", lambdas=L5)
    if out is None: out = r
    else: out["kernels"].update(r["kernels"])
    print(cohort, grid, grp, round(r["kernels"][grp[0]]["C_mean"], 4), r["kernels"][grp[0]]["hyper_counts"], f"{time.time()-t0:.0f}s", flush=True)
# Cox on the same three composite coordinates (unscaled composite as in e01), same outer splits
X_raw, time_, event, comp = com.get_dataset(cohort)
n = len(time_); cox = []
for rep in range(nrep):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), event):
        df = pd.DataFrame(comp[tr]).copy(); df["t"] = time_[tr]; df["e"] = event[tr].astype(int)
        cph = CoxPHFitter(penalizer=0.1); cph.fit(df, "t", "e")
        risk = cph.predict_partial_hazard(pd.DataFrame(comp[te])).values.ravel()
        cox.append(float(com.evaluate_cindex(event[te], time_[te], risk)))
out["kernels"]["Cox3"] = {"C_mean": float(np.mean(cox)), "C_sd": float(np.std(cox)), "C_folds": cox}
out["config"] = grid
json.dump(out, open(f"results/rev7dec/e5_{cohort}_{grid}.json", "w"))
print(cohort, grid, "Cox3", round(np.mean(cox), 4), f"total {time.time()-t0:.0f}s", flush=True)
