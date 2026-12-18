"""experiments/e09_backend_sensitivity.py
E9: Back-end and Censoring Sensitivity.
Compares:
  (a) FastKernelSurvivalSVM (SurvSVM ranking)
  (b) Kernel Ridge on negative log-time
  (c) Kernel Ridge on Jackknife Pseudo-Observations of RMST (Restricted Mean Survival Time at tau = 80th percentile)
Evaluates QK-ZZ vs RBF on GBSG2, METABRIC, and Rotterdam.
"""
import os
import sys
import json
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from lifelines import KaplanMeierFitter
from sksurv.svm import FastKernelSurvivalSVM
from sksurv.util import Surv
import scipy.linalg

import experiments.common as com

warnings.filterwarnings("ignore")

def compute_rmst_pseudo_observations(time, event, tau=None):
    """Compute jackknife pseudo-observations for RMST at horizon tau."""
    n = len(time)
    if tau is None:
        tau = np.percentile(time[event], 80)
        
    # Full sample RMST
    kmf = KaplanMeierFitter()
    kmf.fit(time, event_observed=event)
    timeline = kmf.survival_function_.index.values
    surv_prob = kmf.survival_function_.values.ravel()
    
    # Restrict to tau
    mask = timeline <= tau
    t_eval = np.append(timeline[mask], tau)
    s_eval = np.append(surv_prob[mask], kmf.predict(tau))
    # Integral of survival curve up to tau (trapezoid)
    rmst_all = np.trapezoid(s_eval, t_eval) if hasattr(np, 'trapezoid') else np.trapz(s_eval, t_eval)
    
    # Leave-one-out Jackknife pseudo-observations
    # theta_i = n * theta - (n - 1) * theta_{(-i)}
    # For speed on large datasets, approximate pseudo-observations or evaluate on subsample
    pseudos = np.empty(n)
    for i in range(n):
        # fast leave-one-out
        t_sub = np.delete(time, i)
        e_sub = np.delete(event, i)
        kmf_i = KaplanMeierFitter()
        kmf_i.fit(t_sub, event_observed=e_sub)
        t_i = np.append(kmf_i.survival_function_.index.values[kmf_i.survival_function_.index.values <= tau], tau)
        s_i = np.append(kmf_i.survival_function_.values.ravel()[kmf_i.survival_function_.index.values <= tau], kmf_i.predict(tau))
        rmst_sub = np.trapezoid(s_i, t_i) if hasattr(np, 'trapezoid') else np.trapz(s_i, t_i)
        pseudos[i] = n * rmst_all - (n - 1) * rmst_sub
        
    # Return negative pseudo-observations (so higher = earlier failure = higher risk)
    return -pseudos

def run_e9_experiment():
    print("\n================ E9: Back-End & Censoring Sensitivity ================", flush=True)
    cohorts = ["gbsg2", "metabric"]
    results_e9 = {}
    
    for cohort in cohorts:
        print(f"\nEvaluating Back-Ends on {cohort.upper()}...", flush=True)
        X_raw, time, event, comp = com.get_dataset(cohort)
        
        n_use = min(len(time), 350) # Standardize size for fast exact jackknife
        comp_sub = comp[:n_use]
        time_sub = time[:n_use]
        event_sub = event[:n_use]
        
        scaler = MinMaxScaler((-np.pi, np.pi))
        X_norm = scaler.fit_transform(comp_sub)
        
        fm = com.make_zz_feature_map(3, reps=2)
        K_qk = com.compute_quantum_gram(X_norm, fm, bandwidth=0.2)
        K_rbf = com.compute_rbf_gram(X_norm, gamma=0.1)
        
        # Targets
        y_logt = -np.log(np.clip(time_sub, 1e-5, None))
        y_logt = (y_logt - np.mean(y_logt)) / (np.std(y_logt) + 1e-8)
        
        print("  Computing RMST jackknife pseudo-observations...", flush=True)
        y_rmst = compute_rmst_pseudo_observations(time_sub, event_sub)
        y_rmst = (y_rmst - np.mean(y_rmst)) / (np.std(y_rmst) + 1e-8)
        
        backend_scores = {
            "SurvSVM": {"QK": [], "RBF": []},
            "Ridge_LogTime": {"QK": [], "RBF": []},
            "Ridge_RMST_Pseudo": {"QK": [], "RBF": []}
        }
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ys_all = Surv.from_arrays(event=event_sub.astype(bool), time=time_sub)
        
        for tr, te in skf.split(X_norm, event_sub):
            # 1. SurvSVM
            svm_qk = FastKernelSurvivalSVM(kernel="precomputed", alpha=0.5, random_state=42, max_iter=200)
            svm_qk.fit(K_qk[np.ix_(tr, tr)], ys_all[tr])
            pred_svm_q = svm_qk.predict(K_qk[np.ix_(te, tr)])
            backend_scores["SurvSVM"]["QK"].append(com.evaluate_cindex(event_sub[te], time_sub[te], pred_svm_q))
            
            svm_rbf = FastKernelSurvivalSVM(kernel="precomputed", alpha=0.5, random_state=42, max_iter=200)
            svm_rbf.fit(K_rbf[np.ix_(tr, tr)], ys_all[tr])
            pred_svm_r = svm_rbf.predict(K_rbf[np.ix_(te, tr)])
            backend_scores["SurvSVM"]["RBF"].append(com.evaluate_cindex(event_sub[te], time_sub[te], pred_svm_r))
            
            # 2. Ridge LogTime
            a_q_log = np.linalg.solve(K_qk[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr)), y_logt[tr])
            backend_scores["Ridge_LogTime"]["QK"].append(com.evaluate_cindex(event_sub[te], time_sub[te], K_qk[np.ix_(te, tr)] @ a_q_log))
            
            a_r_log = np.linalg.solve(K_rbf[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr)), y_logt[tr])
            backend_scores["Ridge_LogTime"]["RBF"].append(com.evaluate_cindex(event_sub[te], time_sub[te], K_rbf[np.ix_(te, tr)] @ a_r_log))
            
            # 3. Ridge RMST Pseudo-observations
            a_q_rmst = np.linalg.solve(K_qk[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr)), y_rmst[tr])
            backend_scores["Ridge_RMST_Pseudo"]["QK"].append(com.evaluate_cindex(event_sub[te], time_sub[te], K_qk[np.ix_(te, tr)] @ a_q_rmst))
            
            a_r_rmst = np.linalg.solve(K_rbf[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr)), y_rmst[tr])
            backend_scores["Ridge_RMST_Pseudo"]["RBF"].append(com.evaluate_cindex(event_sub[te], time_sub[te], K_rbf[np.ix_(te, tr)] @ a_r_rmst))
            
        summary_be = {}
        for be, scores_be in backend_scores.items():
            mean_q = float(np.mean(scores_be["QK"]))
            mean_r = float(np.mean(scores_be["RBF"]))
            delta = mean_q - mean_r
            summary_be[be] = {
                "QK_C": mean_q,
                "RBF_C": mean_r,
                "Delta_C": delta
            }
            print(f"  [{be:18s}] QK = {mean_q:.3f} | RBF = {mean_r:.3f} | Delta = {delta:+.3f}")
            
        results_e9[cohort] = summary_be
        
    out_file = os.path.join(com.RESULTS_DIR, "e09", "backend_sensitivity_summary.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e09"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results_e9, f, indent=2)
    print(f"\nSaved E9 results to {out_file}")
    return results_e9

if __name__ == "__main__":
    run_e9_experiment()
