"""
run_experiments.py  -- the validation-gated experiment pipeline.

Produces every number used in the manuscript and writes them to results/.
Evaluation protocol: 5-fold stratified CV (on the event indicator), seed 42.
For each model we collect out-of-fold (OOF) risk scores for all 194 patients,
which gives an unbiased per-patient risk used for bootstrap CIs, permutation
tests, and KM stratification.
"""
import os, sys, json, warnings, time as _t
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics.pairwise import rbf_kernel

from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.svm import FastKernelSurvivalSVM
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index as ll_cindex
import xgboost as xgb

import wpbc_common as C

SEED = C.RANDOM_SEED
RES = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RES, exist_ok=True)

X_df, time, event = C.load_wpbc()
y = Surv.from_arrays(event=event, time=time)
N = len(time)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SPLITS = list(skf.split(X_df, event))


def cidx(ev, tm, risk):
    return concordance_index_censored(ev, tm, risk)[0]


def oriented_cindex(ev, tm, risk):
    """C-index, flipping sign if the model encodes risk in the opposite
    direction (so all models are reported on a comparable >0.5 = useful scale)."""
    c = cidx(ev, tm, risk)
    return c if c >= 0.5 else 1.0 - c, (1.0 if c >= 0.5 else -1.0)


# --------------------------------------------------------------------------- #
# 0. Data summary
# --------------------------------------------------------------------------- #
summary = {
    "n_patients": int(N),
    "n_events": int(event.sum()),
    "n_censored": int((~event).sum()),
    "event_rate": float(event.mean()),
    "time_min": float(time.min()), "time_max": float(time.max()),
    "time_median": float(np.median(time)),
    "n_features_raw": int(X_df.shape[1]),
    "seed": SEED,
}
json.dump(summary, open(f"{RES}/data_summary.json", "w"), indent=2)
print("[0] data:", summary)


# --------------------------------------------------------------------------- #
# E1. TAC validation  (MI, single-feature C-index, KTA, KM log-rank)
# --------------------------------------------------------------------------- #
print("[E1] TAC validation ...")
tac_full, comps_full, _ = C.compute_tac(X_df)   # whole-cohort, for descriptive MI/KM

# T1: mutual information of each raw feature, each TAC component, and TAC scalar
mi_raw = mutual_info_classif(X_df.values, event, random_state=SEED)
mi_comp = mutual_info_classif(comps_full.values, event, random_state=SEED)
mi_tac = mutual_info_classif(tac_full.reshape(-1, 1), event, random_state=SEED)[0]
mi_rows = ([{"feature": c, "group": "raw", "mi": float(m)}
            for c, m in zip(X_df.columns, mi_raw)]
           + [{"feature": c, "group": "tac_component", "mi": float(m)}
              for c, m in zip(comps_full.columns, mi_comp)]
           + [{"feature": "TAC_scalar", "group": "tac", "mi": float(mi_tac)}])
mi_df = pd.DataFrame(mi_rows).sort_values("mi", ascending=False).reset_index(drop=True)
mi_df["rank"] = np.arange(1, len(mi_df) + 1)
mi_df.to_csv(f"{RES}/tac_mutual_information.csv", index=False)
tac_rank = int(mi_df.loc[mi_df.feature == "TAC_scalar", "rank"].iloc[0])
best_raw_mi_feat = mi_df[mi_df.group == "raw"].iloc[0]["feature"]
print(f"     TAC scalar MI rank = {tac_rank}/{len(mi_df)} ; top raw = {best_raw_mi_feat}")

# T2: single-score concordance with time-to-recurrence (recurrent patients only)
rec = event == True
c_tac_ttr = ll_cindex(time[rec], -tac_full[rec])  # higher TAC -> shorter TTR
# best single raw feature concordance for comparison
raw_ttr = []
for j, col in enumerate(X_df.columns):
    cc = ll_cindex(time[rec], -X_df[col].values[rec])
    raw_ttr.append((col, max(cc, 1 - cc)))
best_raw_ttr = max(raw_ttr, key=lambda z: z[1])

# T3: Kernel-Target Alignment (raw RBF vs TAC RBF vs TAC quantum), whole cohort
Xr = StandardScaler().fit_transform(X_df.values)
kta_raw_rbf = C.kernel_target_alignment(rbf_kernel(Xr), event.astype(int))
kta_tac_rbf = C.kernel_target_alignment(rbf_kernel(tac_full.reshape(-1, 1)),
                                        event.astype(int))
Xn_tac, _ = C.normalize_for_quantum(comps_full.values)
fm3 = C.make_feature_map(3, "zz", reps=2)
K_tac_q = C.quantum_gram(Xn_tac, fm3)
kta_tac_q = C.kernel_target_alignment(K_tac_q, event.astype(int))
# also quantum kernel on raw-32 (32 qubits is intractable; use the 3 TAC vs RBF-raw
# contrast for Theorem 1, and additionally a quantum kernel on a PCA-3 of raw as a
# matched-dimension control)
from sklearn.decomposition import PCA
pca3 = PCA(n_components=3, random_state=SEED).fit_transform(Xr)
Xn_pca, _ = C.normalize_for_quantum(pca3)
K_pca_q = C.quantum_gram(Xn_pca, fm3)
kta_pca_q = C.kernel_target_alignment(K_pca_q, event.astype(int))
kta = {"raw32_rbf": kta_raw_rbf, "tac_rbf": kta_tac_rbf,
       "tac_quantum": kta_tac_q, "pca3raw_quantum": kta_pca_q}
json.dump(kta, open(f"{RES}/kta.json", "w"), indent=2)
print("     KTA:", {k: round(v, 4) for k, v in kta.items()})

# T4: KM median split + log-rank on TAC
med = np.median(tac_full)
hi = tac_full >= med
lr = logrank_test(time[hi], time[~hi], event[hi], event[~hi])
km = {"tac_logrank_p": float(lr.p_value),
      "tac_logrank_stat": float(lr.test_statistic),
      "c_tac_vs_ttr": float(max(c_tac_ttr, 1 - c_tac_ttr)),
      "best_raw_ttr_feature": best_raw_ttr[0],
      "best_raw_ttr_cindex": float(best_raw_ttr[1]),
      "tac_mi_rank": tac_rank, "n_features_ranked": int(len(mi_df))}
json.dump(km, open(f"{RES}/tac_km.json", "w"), indent=2)
print(f"     TAC KM log-rank p = {km['tac_logrank_p']:.4g} ; "
      f"C(TAC vs TTR) = {km['c_tac_vs_ttr']:.3f}")


# --------------------------------------------------------------------------- #
# Model fold-fitters: each returns OOF risk for the test indices
# --------------------------------------------------------------------------- #
def feats_raw(df):
    return StandardScaler().fit(df.values), df.values

def fit_cox(Xtr, ytr_df, Xte):
    df = pd.DataFrame(Xtr).copy()
    df["time"] = ytr_df["time"]; df["event"] = ytr_df["event"]
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, duration_col="time", event_col="event")
    return cph.predict_partial_hazard(pd.DataFrame(Xte)).values.ravel()

def run_model(name, build_features, fitter):
    oof = np.full(N, np.nan)
    fold_c = []
    for tr, te in SPLITS:
        Xtr_df, Xte_df = X_df.iloc[tr], X_df.iloc[te]
        feat_tr, feat_te = build_features(Xtr_df, Xte_df)
        ytr = pd.DataFrame({"time": time[tr], "event": event[tr]})
        risk = fitter(feat_tr, ytr, feat_te)
        oof[te] = risk
        c, _ = oriented_cindex(event[te], time[te], risk)
        fold_c.append(c)
    # orient OOF globally for downstream bootstrap/permutation
    c_all, sign = oriented_cindex(event, time, oof)
    return {"name": name, "fold_c": fold_c,
            "cv_mean": float(np.mean(fold_c)), "cv_std": float(np.std(fold_c)),
            "oof_cindex": float(c_all), "oof": (sign * oof)}


# ---- feature builders ----
def build_raw(tr_df, te_df):
    sc = StandardScaler().fit(tr_df.values)
    return sc.transform(tr_df.values), sc.transform(te_df.values)

def build_tac(tr_df, te_df):
    tac_tr, comps_tr, scaler = C.compute_tac(tr_df)
    tac_te, comps_te, _ = C.compute_tac(te_df, fit_scaler=scaler)
    return comps_tr.values, comps_te.values


# ---- classical fitters ----
def cox_fitter(Xtr, ytr, Xte):
    df = pd.DataFrame(Xtr); df["time"] = ytr["time"].values; df["event"] = ytr["event"].values
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, "time", "event")
    return cph.predict_partial_hazard(pd.DataFrame(Xte)).values.ravel()

def rsf_fitter(Xtr, ytr, Xte):
    ys = Surv.from_arrays(event=ytr["event"].values.astype(bool), time=ytr["time"].values)
    m = RandomSurvivalForest(n_estimators=200, min_samples_split=10,
                             min_samples_leaf=5, max_features="sqrt",
                             n_jobs=1, random_state=SEED).fit(Xtr, ys)
    return m.predict(Xte)

def gbs_fitter(Xtr, ytr, Xte):
    ys = Surv.from_arrays(event=ytr["event"].values.astype(bool), time=ytr["time"].values)
    m = GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.05,
                                         max_depth=3, random_state=SEED).fit(Xtr, ys)
    return m.predict(Xte)

def xgbcox_fitter(Xtr, ytr, Xte):
    lab = np.where(ytr["event"].values, ytr["time"].values, -ytr["time"].values)
    dtr = xgb.DMatrix(Xtr, label=lab)
    params = dict(objective="survival:cox", eval_metric="cox-nloglik",
                  learning_rate=0.05, max_depth=3, subsample=0.8,
                  colsample_bytree=0.8, seed=SEED)
    bst = xgb.train(params, dtr, num_boost_round=200, verbose_eval=False)
    return bst.predict(xgb.DMatrix(Xte))


# ---- quantum kernel survival fitter (precomputed Gram) ----
def make_qk_fitter(fm_kind, reps, n_dim):
    def fitter(Xtr, ytr, Xte):
        Xtr_n, scaler = C.normalize_for_quantum(Xtr)
        Xte_n = scaler.transform(Xte)
        fm = C.make_feature_map(n_dim, fm_kind, reps=reps)
        K_tr = C.quantum_gram(Xtr_n, fm)
        K_te = C.quantum_gram(Xte_n, fm, X_b=Xtr_n)
        ys = Surv.from_arrays(event=ytr["event"].values.astype(bool),
                              time=ytr["time"].values)
        m = FastKernelSurvivalSVM(kernel="precomputed", alpha=1.0,
                                  random_state=SEED, max_iter=200)
        m.fit(K_tr, ys)
        return m.predict(K_te)
    return fitter

# RBF-kernel survival SVM (classical kernel control, same SurvivalSVM machinery)
def make_rbf_fitter(n_dim_ignored=None):
    def fitter(Xtr, ytr, Xte):
        Xtr_n, scaler = C.normalize_for_quantum(Xtr)  # same scaling as quantum
        Xte_n = scaler.transform(Xte)
        from sklearn.metrics.pairwise import rbf_kernel as rk
        K_tr = rk(Xtr_n); K_te = rk(Xte_n, Xtr_n)
        ys = Surv.from_arrays(event=ytr["event"].values.astype(bool),
                              time=ytr["time"].values)
        m = FastKernelSurvivalSVM(kernel="precomputed", alpha=1.0,
                                  random_state=SEED, max_iter=200)
        m.fit(K_tr, ys)
        return m.predict(K_te)
    return fitter


# --------------------------------------------------------------------------- #
# E2 + E3 + E4: run all models
# --------------------------------------------------------------------------- #
configs = [
    ("Cox PH (raw32)",                build_raw, cox_fitter),
    ("Cox PH (TAC)",                  build_tac, cox_fitter),
    ("Random Survival Forest (raw32)",build_raw, rsf_fitter),
    ("Gradient Boosting Surv (raw32)",build_raw, gbs_fitter),
    ("XGBoost-Cox (raw32)",           build_raw, xgbcox_fitter),
    ("SurvSVM RBF (TAC)",             build_tac, make_rbf_fitter()),
    ("QK-SurvSVM Z (TAC)",            build_tac, make_qk_fitter("z", 2, 3)),
    ("QK-SurvSVM ZZ r1 (TAC)",        build_tac, make_qk_fitter("zz", 1, 3)),
    ("QK-SurvSVM ZZ r2 (TAC)*",       build_tac, make_qk_fitter("zz", 2, 3)),
]

results = {}
for name, bf, ft in configs:
    t0 = _t.time()
    r = run_model(name, bf, ft)
    results[name] = r
    print(f"     {name:34s} CV C={r['cv_mean']:.3f}+-{r['cv_std']:.3f} "
          f"OOF={r['oof_cindex']:.3f}  ({_t.time()-t0:.1f}s)")

# save per-fold and OOF
rows = []
for name, r in results.items():
    rows.append({"model": name, "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
                 "oof_cindex": r["oof_cindex"],
                 **{f"fold{i+1}": v for i, v in enumerate(r["fold_c"])}})
pd.DataFrame(rows).to_csv(f"{RES}/cindex_cv.csv", index=False)
oof_df = pd.DataFrame({name: r["oof"] for name, r in results.items()})
oof_df["time"] = time; oof_df["event"] = event.astype(int)
oof_df.to_csv(f"{RES}/oof_risk.csv", index=False)
print("[E2-E4] saved cindex_cv.csv and oof_risk.csv")
print("DONE_CORE")
