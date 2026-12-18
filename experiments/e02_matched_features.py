"""experiments/e02_matched_features.py
E2: Matched-feature quantum kernels (qubits = features) &
E2b: Encoding robustness (Composite, PCA-3, Top-3 MI, Top-3 Univariate Cox).
"""
import os
import sys
import json
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics.pairwise import rbf_kernel
from lifelines import CoxPHFitter
import scipy.linalg

import experiments.common as com

warnings.filterwarnings("ignore")

BETAS = [0.05, 0.1, 0.25, 0.5, 1.0]
GAMMAS = [0.01, 0.05, 0.1, 0.5, 1.0]
LAMBDAS = [1e-2, 1e-1, 1.0]

def tune_and_fit_ridge(grams_dict, y_target, tr_idx, te_idx, event_tr, seed=42):
    best_cfg = None
    best_val = -np.inf
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    inner_splits = list(inner_cv.split(np.zeros(len(tr_idx)), event_tr))
    
    # Subsample if tr_idx is large
    if len(tr_idx) > 800:
        rng = np.random.RandomState(seed)
        sub = rng.choice(len(tr_idx), size=800, replace=False)
        target_tr = tr_idx[sub]
        inner_splits = list(inner_cv.split(np.zeros(len(target_tr)), event_tr[sub]))
    else:
        target_tr = tr_idx
        
    for h in grams_dict.keys():
        K_full = grams_dict[h]
        for lam in LAMBDAS:
            mses = []
            for itr, ite in inner_splits:
                idx_itr = target_tr[itr]
                idx_ite = target_tr[ite]
                K_inner = K_full[np.ix_(idx_itr, idx_itr)] + lam * np.eye(len(idx_itr))
                y_itr = y_target[idx_itr]
                try:
                    c, low = scipy.linalg.cho_factor(K_inner, overwrite_a=False)
                    a = scipy.linalg.cho_solve((c, low), y_itr)
                except Exception:
                    a = np.linalg.solve(K_inner, y_itr)
                pred = K_full[np.ix_(idx_ite, idx_itr)] @ a
                mses.append(-np.mean((y_target[idx_ite] - pred)**2))
            mean_m = np.mean(mses)
            if mean_m > best_val:
                best_val = mean_m
                best_cfg = (h, lam)
                
    h_opt, lam_opt = best_cfg
    K_opt = grams_dict[h_opt]
    K_tr = K_opt[np.ix_(tr_idx, tr_idx)] + lam_opt * np.eye(len(tr_idx))
    K_te = K_opt[np.ix_(te_idx, tr_idx)]
    y_tr = y_target[tr_idx]
    try:
        c, low = scipy.linalg.cho_factor(K_tr, overwrite_a=False)
        a_opt = scipy.linalg.cho_solve((c, low), y_tr)
    except Exception:
        a_opt = np.linalg.solve(K_tr, y_tr)
    return K_te @ a_opt

def run_e2_matched_features():
    print("\n--- Running E2: Matched-Feature Quantum Kernels (qubits = features) ---")
    results_e2 = {}
    
    # Cohorts: METABRIC (9 features -> 9 qubits), GBSG2 (8 features -> 8 qubits), WPBC (6 features -> 6 qubits)
    cohort_configs = [
        ("gbsg2", 8),
        ("metabric", 9),
        ("wpbc", 6)
    ]
    
    for cohort, d_feats in cohort_configs:
        print(f"\nProcessing {cohort.upper()} with d={d_feats} features/qubits...", flush=True)
        X_raw, time, event, _ = com.get_dataset(cohort)
        
        # Select features
        if cohort == "wpbc":
            # Select top-6 features by MI on full for matched representation
            mi = mutual_info_regression(X_raw.values, time)
            top_idx = np.argsort(mi)[-d_feats:]
            X_matched = X_raw.iloc[:, top_idx].values
        else:
            X_matched = X_raw.iloc[:, :d_feats].values
            
        scaler = MinMaxScaler((-np.pi, np.pi))
        X_norm = scaler.fit_transform(X_matched)
        
        # Precompute Grams
        fm_zz = com.make_zz_feature_map(d_feats, reps=1, entanglement="linear")
        fm_z = com.make_z_feature_map(d_feats, reps=1)
        
        grams_zz = {b: com.compute_quantum_gram(X_norm, fm_zz, bandwidth=b) for b in BETAS}
        grams_z = {b: com.compute_quantum_gram(X_norm, fm_z, bandwidth=b) for b in BETAS}
        grams_rbf = {g: com.compute_rbf_gram(X_norm, gamma=g) for g in GAMMAS}
        
        y_target = -np.log(np.clip(time, 1e-5, None))
        y_target = (y_target - np.mean(y_target)) / (np.std(y_target) + 1e-8)
        
        scores = {"QK_ZZ": [], "QK_Z": [], "RBF": [], "Cox": []}
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr, te in skf.split(X_norm, event):
            pred_zz = tune_and_fit_ridge(grams_zz, y_target, tr, te, event[tr])
            scores["QK_ZZ"].append(com.evaluate_cindex(event[te], time[te], pred_zz))
            
            pred_z = tune_and_fit_ridge(grams_z, y_target, tr, te, event[tr])
            scores["QK_Z"].append(com.evaluate_cindex(event[te], time[te], pred_z))
            
            pred_rbf = tune_and_fit_ridge(grams_rbf, y_target, tr, te, event[tr])
            scores["RBF"].append(com.evaluate_cindex(event[te], time[te], pred_rbf))
            
            df_tr = pd.DataFrame(X_norm[tr]).copy()
            df_tr["t"] = time[tr]
            df_tr["e"] = event[tr].astype(int)
            cph = CoxPHFitter(penalizer=0.5).fit(df_tr, "t", "e")
            pred_cox = cph.predict_partial_hazard(pd.DataFrame(X_norm[te])).values.ravel()
            scores["Cox"].append(com.evaluate_cindex(event[te], time[te], pred_cox))
            
        res_summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in scores.items()}
        diff = np.array(scores["QK_ZZ"]) - np.array(scores["RBF"])
        res_summary["QK_minus_RBF"] = {
            "mean_diff": float(np.mean(diff)),
            "ci95": [float(np.mean(diff) - 1.96 * np.std(diff)/np.sqrt(len(diff))),
                     float(np.mean(diff) + 1.96 * np.std(diff)/np.sqrt(len(diff)))]
        }
        results_e2[cohort] = res_summary
        print(f"  {cohort} Matched-d={d_feats}: QK_ZZ={res_summary['QK_ZZ']['mean']:.3f}, RBF={res_summary['RBF']['mean']:.3f}, Cox={res_summary['Cox']['mean']:.3f}")
        
    return results_e2

def run_e2b_encoding_robustness():
    print("\n--- Running E2b: Encoding Robustness across 4 3-D Encodings ---")
    results_e2b = {}
    cohorts = ["wpbc", "gbsg2", "metabric", "rotterdam"]
    
    for cohort in cohorts:
        X_raw, time, event, comp_clinical = com.get_dataset(cohort)
        encodings = {}
        
        # 1. Clinical Composite
        encodings["Clinical Composite"] = comp_clinical
        
        # 2. PCA-3
        pca = PCA(n_components=3, random_state=42)
        X_scaled = StandardScaler().fit_transform(X_raw.values)
        encodings["PCA-3"] = pca.fit_transform(X_scaled)
        
        # 3. Top-3 Mutual Information
        mi = mutual_info_regression(X_scaled, time)
        top3_mi = np.argsort(mi)[-3:]
        encodings["Top-3 MI"] = X_scaled[:, top3_mi]
        
        # 4. Top-3 Univariate Cox
        cox_pvals = []
        for j in range(X_scaled.shape[1]):
            df_j = pd.DataFrame({"x": X_scaled[:, j], "t": time, "e": event.astype(int)})
            try:
                cph = CoxPHFitter(penalizer=0.1).fit(df_j, "t", "e")
                p = cph.summary.loc["x", "p"]
            except Exception:
                p = 1.0
            cox_pvals.append(p)
        top3_cox = np.argsort(cox_pvals)[:3]
        encodings["Top-3 Univariate Cox"] = X_scaled[:, top3_cox]
        
        cohort_enc_res = {}
        y_target = -np.log(np.clip(time, 1e-5, None))
        y_target = (y_target - np.mean(y_target)) / (np.std(y_target) + 1e-8)
        
        for enc_name, X_enc in encodings.items():
            scaler = MinMaxScaler((-np.pi, np.pi))
            X_norm = scaler.fit_transform(X_enc)
            fm = com.make_zz_feature_map(3, reps=2)
            grams_qk = {b: com.compute_quantum_gram(X_norm, fm, bandwidth=b) for b in BETAS}
            grams_rbf = {g: com.compute_rbf_gram(X_norm, gamma=g) for g in GAMMAS}
            
            qk_cs, rbf_cs = [], []
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for tr, te in skf.split(X_norm, event):
                pred_q = tune_and_fit_ridge(grams_qk, y_target, tr, te, event[tr])
                qk_cs.append(com.evaluate_cindex(event[te], time[te], pred_q))
                pred_r = tune_and_fit_ridge(grams_rbf, y_target, tr, te, event[tr])
                rbf_cs.append(com.evaluate_cindex(event[te], time[te], pred_r))
                
            diff = np.array(qk_cs) - np.array(rbf_cs)
            cohort_enc_res[enc_name] = {
                "QK_C": float(np.mean(qk_cs)),
                "RBF_C": float(np.mean(rbf_cs)),
                "Delta_C": float(np.mean(diff)),
                "ci95": [float(np.mean(diff) - 1.96 * np.std(diff)/np.sqrt(len(diff))),
                         float(np.mean(diff) + 1.96 * np.std(diff)/np.sqrt(len(diff)))]
            }
            print(f"  {cohort} [{enc_name}]: QK={np.mean(qk_cs):.3f}, RBF={np.mean(rbf_cs):.3f}, Delta={np.mean(diff):+.3f}")
            
        results_e2b[cohort] = cohort_enc_res
        
    return results_e2b

def main():
    os.makedirs(os.path.join(com.RESULTS_DIR, "e02"), exist_ok=True)
    res_e2 = run_e2_matched_features()
    res_e2b = run_e2b_encoding_robustness()
    
    combined = {
        "e02_matched_features": res_e2,
        "e02b_encoding_robustness": res_e2b
    }
    
    out_file = os.path.join(com.RESULTS_DIR, "e02", "matched_and_robustness.json")
    with open(out_file, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\nSaved E2 and E2b results to {out_file}")

if __name__ == "__main__":
    main()
