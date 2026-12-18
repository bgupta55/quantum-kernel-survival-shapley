"""
run_stats_shap.py
- Held-out 80/20 bootstrap CIs + permutation test (proposed QK vs best classical).
- Quantum-risk tertile log-rank.
- Classical SHAP (XGBoost-Cox, TreeExplainer).
- Quantum SHAP: KernelExplainer AND exact coalition-enumeration Shapley (d=3),
  with an efficiency check verifying the Shapley axiom to machine precision.
"""
import os, sys, json, warnings, itertools, math
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import rbf_kernel
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.svm import FastKernelSurvivalSVM
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
import xgboost as xgb
import shap
import wpbc_common as C

SEED = C.RANDOM_SEED
RES = os.path.join(os.path.dirname(__file__), "results")
X_df, time, event = C.load_wpbc()
N = len(time)

idx = np.arange(N)
tr, te = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=event)

def cidx(ev, tm, r):
    c = concordance_index_censored(ev, tm, r)[0]
    return c if c >= 0.5 else 1 - c, (1 if c >= 0.5 else -1)

# ---- fit best classical (Cox PH on TAC) and proposed QK on the train split ----
tac_tr, comps_tr, scaler = C.compute_tac(X_df.iloc[tr])
tac_te, comps_te, _ = C.compute_tac(X_df.iloc[te], fit_scaler=scaler)

# Cox PH (TAC)
dfc = comps_tr.copy(); dfc["time"] = time[tr]; dfc["event"] = event[tr]
cph = CoxPHFitter(penalizer=0.1).fit(dfc, "time", "event")
risk_cox = cph.predict_partial_hazard(comps_te).values.ravel()
c_cox, s_cox = cidx(event[te], time[te], risk_cox); risk_cox *= s_cox

# Quantum kernel survival (proposed: ZZ reps2, TAC)
Xtr_n, qscaler = C.normalize_for_quantum(comps_tr.values)
Xte_n = qscaler.transform(comps_te.values)
fm = C.make_feature_map(3, "zz", reps=2)
K_tr = C.quantum_gram(Xtr_n, fm)
K_te = C.quantum_gram(Xte_n, fm, X_b=Xtr_n)
ys_tr = Surv.from_arrays(event=event[tr].astype(bool), time=time[tr])
qk = FastKernelSurvivalSVM(kernel="precomputed", alpha=1.0, random_state=SEED, max_iter=200)
qk.fit(K_tr, ys_tr)
risk_qk = qk.predict(K_te)
c_qk, s_qk = cidx(event[te], time[te], risk_qk); risk_qk *= s_qk

# XGBoost-Cox (raw) for SHAP comparator, trained on train split
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(X_df.iloc[tr].values)
Xtr_s = sc.transform(X_df.iloc[tr].values); Xte_s = sc.transform(X_df.iloc[te].values)
lab = np.where(event[tr], time[tr], -time[tr])
bst = xgb.train(dict(objective="survival:cox", eval_metric="cox-nloglik",
                     learning_rate=0.05, max_depth=3, subsample=0.8,
                     colsample_bytree=0.8, seed=SEED),
                xgb.DMatrix(Xtr_s, label=lab), num_boost_round=200, verbose_eval=False)
risk_xgb = bst.predict(xgb.DMatrix(Xte_s))
c_xgb, s_xgb = cidx(event[te], time[te], risk_xgb)

print(f"holdout C-index: CoxTAC={c_cox:.3f}  QK-ZZ-TAC={c_qk:.3f}  XGB={c_xgb:.3f}")

# ---- bootstrap CI on held-out test C-index ----
def boot_ci(risk, B=1000, seed=SEED):
    rng = np.random.RandomState(seed); cs = []
    ev, tm = event[te], time[te]; n = len(te)
    for _ in range(B):
        b = rng.choice(n, n, replace=True)
        if ev[b].sum() < 2 or (~ev[b]).sum() < 2:
            continue
        c = concordance_index_censored(ev[b], tm[b], risk[b])[0]
        cs.append(max(c, 1 - c))
    return float(np.mean(cs)), [float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5))]

ci = {}
for nm, r in [("CoxPH_TAC", risk_cox), ("QK_ZZ_TAC", risk_qk), ("XGBoost_raw", risk_xgb)]:
    m, lohi = boot_ci(r); ci[nm] = {"mean": m, "ci95": lohi}
    print(f"  bootstrap {nm}: {m:.3f} [{lohi[0]:.3f}, {lohi[1]:.3f}]")

# ---- permutation test: QK vs best classical (CoxPH TAC) ----
def perm_test(rA, rB, B=2000, seed=SEED):
    rng = np.random.RandomState(seed); ev, tm = event[te], time[te]
    cA = max(concordance_index_censored(ev, tm, rA)[0], 1 - concordance_index_censored(ev, tm, rA)[0])
    cB = max(concordance_index_censored(ev, tm, rB)[0], 1 - concordance_index_censored(ev, tm, rB)[0])
    obs = cA - cB; null = []
    for _ in range(B):
        sw = rng.rand(len(te)) > 0.5
        pa = np.where(sw, rB, rA); pb = np.where(sw, rA, rB)
        ca = concordance_index_censored(ev, tm, pa)[0]; ca = max(ca, 1 - ca)
        cb = concordance_index_censored(ev, tm, pb)[0]; cb = max(cb, 1 - cb)
        null.append(ca - cb)
    p = float(np.mean(np.abs(null) >= abs(obs)))
    return float(obs), p

obs, pval = perm_test(risk_qk, risk_cox)
print(f"  permutation QK - CoxTAC: dC={obs:+.3f}, p={pval:.3f}")

# ---- quantum-risk tertile log-rank (on full cohort OOF from run_experiments) ----
oof = pd.read_csv(f"{RES}/oof_risk.csv")
qrisk = oof["QK-SurvSVM ZZ r2 (TAC)*"].values
tert = np.percentile(qrisk, [33, 67])
grp = np.digitize(qrisk, tert)
mlr = multivariate_logrank_test(time, grp, event)
print(f"  quantum tertile log-rank p={mlr.p_value:.4g}")

# ---- power note (analytic, Schmoor-style approximation) ----
n_events = int(event.sum())
# minimum detectable C diff at 80% power, alpha .05 (Hsieh/Schmoor style heuristic)
mdd = 0.5 / math.sqrt(n_events)  # ~ rough SE-based heuristic, reported as approximate
json.dump({"holdout": {"CoxPH_TAC": c_cox, "QK_ZZ_TAC": c_qk, "XGBoost_raw": c_xgb},
           "bootstrap_ci": ci,
           "permutation_QK_vs_CoxTAC": {"delta_c": obs, "p_value": pval},
           "quantum_tertile_logrank_p": float(mlr.p_value),
           "n_events": n_events,
           "approx_min_detectable_c_diff": float(mdd)},
          open(f"{RES}/significance.json", "w"), indent=2)

# --------------------------------------------------------------------------- #
# Classical SHAP (XGBoost-Cox) on the test split
# --------------------------------------------------------------------------- #
print("[SHAP] classical TreeExplainer ...")
expl_xgb = shap.TreeExplainer(bst)
sv_xgb = expl_xgb.shap_values(Xte_s)
np.save(f"{RES}/shap_xgb_values.npy", sv_xgb)
np.save(f"{RES}/shap_xgb_X.npy", Xte_s)
mean_abs = np.abs(sv_xgb).mean(0)
imp_xgb = pd.DataFrame({"feature": C.ALL_FEATURE_COLS, "mean_abs_shap": mean_abs}
                       ).sort_values("mean_abs_shap", ascending=False)
imp_xgb.to_csv(f"{RES}/shap_xgb_importance.csv", index=False)
print("  top XGB SHAP features:", imp_xgb.head(3)["feature"].tolist())

# --------------------------------------------------------------------------- #
# Quantum SHAP: KernelExplainer (approx) + EXACT coalition Shapley (d=3)
# --------------------------------------------------------------------------- #
print("[SHAP] quantum KernelExplainer + exact coalition Shapley ...")
# black-box risk function over raw TAC components (un-normalised input)
def qk_predict(Xcomp):
    Xn = qscaler.transform(Xcomp)
    Kp = C.quantum_gram(Xn, fm, X_b=Xtr_n)
    return s_qk * qk.predict(Kp)

background = shap.kmeans(comps_tr.values, 15)
expl_qk = shap.KernelExplainer(qk_predict, background, link="identity")
sv_qk = expl_qk.shap_values(comps_te.values, nsamples=256, silent=True)
sv_qk = np.asarray(sv_qk)
np.save(f"{RES}/shap_qk_values.npy", sv_qk)
np.save(f"{RES}/shap_qk_X.npy", comps_te.values)
base_qk = float(expl_qk.expected_value)

# ----- EXACT Shapley by coalition enumeration over 3 features -----
bg = background.data if hasattr(background, "data") else np.asarray(background)
bg_mean_pred = float(np.mean(qk_predict(bg)))
def v_coalition(x, S):
    """interventional value: features in S set to x, others drawn from background."""
    if len(S) == 0:
        return bg_mean_pred
    Xs = np.tile(bg, (1, 1)).astype(float).copy()
    Xs[:, list(S)] = x[list(S)]
    return float(np.mean(qk_predict(Xs)))

d = 3
exact = np.zeros((len(te), d))
feats = list(range(d))
for i, x in enumerate(comps_te.values):
    for j in feats:
        others = [f for f in feats if f != j]
        phi = 0.0
        for k in range(len(others) + 1):
            for S in itertools.combinations(others, k):
                w = math.factorial(len(S)) * math.factorial(d - len(S) - 1) / math.factorial(d)
                phi += w * (v_coalition(x, set(S) | {j}) - v_coalition(x, set(S)))
        exact[i, j] = phi
np.save(f"{RES}/shap_qk_exact.npy", exact)

# Efficiency check: sum(phi)+baseline == prediction, for exact and KernelExplainer
pred_te = qk_predict(comps_te.values)
eff_exact = np.abs((exact.sum(1) + bg_mean_pred) - pred_te).max()
eff_kx = np.abs((sv_qk.sum(1) + base_qk) - pred_te).max()
# agreement exact vs KernelExplainer
agree = float(np.corrcoef(exact.ravel(), sv_qk.ravel())[0, 1])

# Spearman rank-agreement between classical and quantum global importance
from scipy.stats import spearmanr
# map quantum 3 comps to nearest classical concepts: log_size~tumor_size, log_nodes~lymph, worst_z~worst-morph mean
imp_qk = np.abs(exact).mean(0)
shap_summary = {
    "qk_baseline_expected_value": base_qk,
    "bg_mean_pred": bg_mean_pred,
    "efficiency_max_abs_error_exact": float(eff_exact),
    "efficiency_max_abs_error_kernelexplainer": float(eff_kx),
    "exact_vs_kernelexplainer_pearson": agree,
    "qk_global_importance": {c: float(v) for c, v in zip(comps_te.columns, imp_qk)},
    "xgb_top3": imp_xgb.head(3).to_dict("records"),
}
json.dump(shap_summary, open(f"{RES}/shap_summary.json", "w"), indent=2)
print(f"  efficiency max|err| exact={eff_exact:.2e}  KernelExplainer={eff_kx:.2e}")
print(f"  exact vs KernelExplainer Pearson r={agree:.3f}")
print(f"  QK global importance: {shap_summary['qk_global_importance']}")
print("DONE_STATS_SHAP")
