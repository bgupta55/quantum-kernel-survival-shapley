"""P2-B supplement: KernelSHAP at d = 11 with l1_reg=0 (no Lasso feature pre-selection). shap 0.51 default l1_reg='num_features(10)' applies LassoLars selection when d > 10,
which zeroes a feature even when all 2046 coalitions are enumerated (see P2B_sampling_d11.json, note). Same setting/patients/seeds as P2B_sampling_d11.py.
Output: P2B_sampling_d11_kshap_l1reg0.json"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
src = open(os.path.join(HERE, "P2B_sampling_d11.py")).read().split("t0 = time.perf_counter(); calls")[0]
exec(compile(src, "P2B_sampling_d11_head", "exec"))
import shap, numpy as np
EX = np.array([exact(x) for x in Xte[:5]]); mabs = np.abs(EX).mean()
expl = shap.KernelExplainer(lambda X: f(X), bg); out = {"shap_version": shap.__version__, "l1_reg": 0, "patients": 5, "seeds": 3, "kshap": {}}
for ns in [256, 1024, 4096]:
    errs, mae, tt = [], [], []
    for seed in range(3):
        np.random.seed(seed)
        for pi in range(5):
            t1 = time.perf_counter(); ph = expl.shap_values(Xte[pi:pi + 1], nsamples=ns, silent=True, l1_reg=0).ravel(); tt.append(time.perf_counter() - t1)
            errs.append(np.linalg.norm(ph - EX[pi]) / np.linalg.norm(EX[pi])); mae.append(np.abs(ph - EX[pi]).mean() / mabs)
    out["kshap"][str(ns)] = dict(rel_l2_err_mean=float(np.mean(errs)), rel_l2_err_p95=float(np.percentile(errs, 95)), rel_mae=float(np.mean(mae)), seconds_per_patient=float(np.mean(tt)), n_runs=len(errs))
    print(ns, out["kshap"][str(ns)], flush=True)
json.dump(out, open(os.path.join(HERE, "P2B_sampling_d11_kshap_l1reg0.json"), "w"), indent=1)
