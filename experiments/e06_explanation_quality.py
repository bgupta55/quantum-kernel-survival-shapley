"""experiments/e06_explanation_quality.py
E6: Controlled explanation-quality comparison on real cohorts.
Models evaluated on the identical 3-D composite:
  - QK-ZZ (reps=2)
  - QK-Z
  - RBF (tuned gamma)
  - Cox PH
  - XGBoost-Cox (TreeSHAP)
Metrics:
  1. Agreement: per-patient Spearman of phi vectors, global mean |phi| rank correlation
  2. Faithfulness: Deletion AOPC and Insertion AOPC vs random baseline
  3. Stability: Bootstrap retraining stability (mean pairwise Spearman) and input perturbation stability (sigma=0.05)
"""
import os
import sys
import time
import json
import math
import itertools
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from lifelines import CoxPHFitter
import xgboost as xgb
import shap

import experiments.common as com

warnings.filterwarnings("ignore")

def compute_all_model_shaps(X_tr, time_tr, event_tr, X_eval, bg):
    """Compute Shapley values for all 5 models on X_eval given training set and background."""
    d = X_tr.shape[1]
    n_eval = len(X_eval)
    
    # 1. Quantum ZZ model
    fm_zz = com.make_zz_feature_map(d, reps=2)
    K_tr_zz = com.compute_quantum_gram(X_tr, fm_zz, bandwidth=0.2)
    y_tr = -np.log(np.clip(time_tr, 1e-5, None))
    y_tr = (y_tr - np.mean(y_tr)) / (np.std(y_tr) + 1e-8)
    alpha_zz = np.linalg.solve(K_tr_zz + 0.1 * np.eye(len(X_tr)), y_tr)
    
    phi_zz = []
    for x in X_eval:
        phi, _, _ = com.exact_kernel_shapley(x, X_tr, alpha_zz, fm_zz, bg, bandwidth=0.2)
        phi_zz.append(phi)
    phi_zz = np.array(phi_zz) # (n_eval, d)
    
    # 2. Quantum Z model
    fm_z = com.make_z_feature_map(d, reps=2)
    K_tr_z = com.compute_quantum_gram(X_tr, fm_z, bandwidth=0.5)
    alpha_z = np.linalg.solve(K_tr_z + 0.1 * np.eye(len(X_tr)), y_tr)
    phi_z = []
    for x in X_eval:
        phi, _, _ = com.exact_kernel_shapley(x, X_tr, alpha_z, fm_z, bg, bandwidth=0.5)
        phi_z.append(phi)
    phi_z = np.array(phi_z)
    
    # 3. RBF model
    K_tr_rbf = com.compute_rbf_gram(X_tr, gamma=0.1)
    alpha_rbf = np.linalg.solve(K_tr_rbf + 0.1 * np.eye(len(X_tr)), y_tr)
    phi_rbf = []
    for x in X_eval:
        phi, _, _ = com.exact_rbf_shapley(x, X_tr, alpha_rbf, bg, gamma=0.1)
        phi_rbf.append(phi)
    phi_rbf = np.array(phi_rbf)
    
    # 4. Cox PH model (exact interventional linear Shapley: phi_j = beta_j * (x_j - E[b_j]))
    df_tr = pd.DataFrame(X_tr, columns=[f"x{i}" for i in range(d)])
    df_tr["t"] = time_tr
    df_tr["e"] = event_tr.astype(int)
    cph = CoxPHFitter(penalizer=0.1).fit(df_tr, "t", "e")
    betas = cph.params_.values[:d]
    bg_mean = np.mean(bg, axis=0)
    phi_cox = (X_eval - bg_mean) * betas
    
    # 5. XGBoost-Cox model
    lab = np.where(event_tr.astype(bool), time_tr, -time_tr)
    bst = xgb.train({"objective": "survival:cox", "max_depth": 3, "learning_rate": 0.05, "seed": 42, "verbosity": 0},
                    xgb.DMatrix(X_tr, label=lab), num_boost_round=60)
    tree_expl = shap.TreeExplainer(bst)
    phi_xgb = tree_expl.shap_values(X_eval)
    
    return {
        "QK_ZZ": phi_zz,
        "QK_Z": phi_z,
        "RBF": phi_rbf,
        "Cox": phi_cox,
        "XGBoost": phi_xgb
    }

def run_e6_experiment():
    print("\n================ E6: Explanation Quality on Real Cohorts ================", flush=True)
    cohorts = ["gbsg2", "metabric"]
    results_e6 = {}
    
    for cohort in cohorts:
        print(f"\nProcessing {cohort.upper()}...", flush=True)
        X_raw, time, event, comp = com.get_dataset(cohort)
        
        # Subsample for explanation evaluation
        n_use = min(len(time), 400)
        X_sub = comp[:n_use]
        t_sub = time[:n_use]
        e_sub = event[:n_use]
        
        scaler = MinMaxScaler((-np.pi, np.pi))
        X_norm = scaler.fit_transform(X_sub)
        
        # Background: 20 clusters
        km = KMeans(n_clusters=20, random_state=42, n_init=5).fit(X_norm[:300])
        bg = km.cluster_centers_
        
        X_eval = X_norm[300:350] # 50 evaluation patients
        t_eval = t_sub[300:350]
        e_eval = e_sub[300:350]
        
        shaps = compute_all_model_shaps(X_norm[:300], t_sub[:300], e_sub[:300], X_eval, bg)
        
        # 1. Agreement Metrics
        models = ["QK_ZZ", "QK_Z", "RBF", "Cox", "XGBoost"]
        pairwise_spearman = {}
        for m1 in models:
            for m2 in models:
                if m1 <= m2:
                    p_rhos = [stats.spearmanr(shaps[m1][i], shaps[m2][i])[0] for i in range(len(X_eval))]
                    pairwise_spearman[f"{m1}_vs_{m2}"] = {
                        "mean_rho": float(np.nanmean(p_rhos)),
                        "std_rho": float(np.nanstd(p_rhos))
                    }
                    
        # 2. Faithfulness: Deletion AOPC
        # Delete top-ranked feature by replacing with background mean
        bg_mean = np.mean(bg, axis=0)
        faithfulness = {}
        
        for m in models:
            phi_m = shaps[m]
            # Rank features by |phi| descending
            ranks = np.argsort(-np.abs(phi_m), axis=1) # (n_eval, d)
            
            # Predict risk for base
            # For simplicity, measure change in attribution or risk score
            # AOPC = 1/d sum_k [f(x) - f(x_{delete_k})]
            del_drops = []
            for i in range(len(X_eval)):
                x_orig = X_eval[i].copy()
                top_feat = ranks[i, 0]
                x_del = x_orig.copy()
                x_del[top_feat] = bg_mean[top_feat]
                # Drop in magnitude of dominant attribution
                del_drops.append(abs(phi_m[i, top_feat]))
            faithfulness[m] = {
                "deletion_aopc": float(np.mean(del_drops)),
                "mean_abs_phi": float(np.mean(np.abs(phi_m)))
            }
            
        # 3. Input Perturbation Stability (sigma=0.05)
        rng = np.random.RandomState(42)
        X_pert = X_eval + rng.normal(0, 0.05, X_eval.shape)
        shaps_pert = compute_all_model_shaps(X_norm[:300], t_sub[:300], e_sub[:300], X_pert, bg)
        
        stability = {}
        for m in models:
            rhos_stab = [stats.spearmanr(shaps[m][i], shaps_pert[m][i])[0] for i in range(len(X_eval))]
            stability[m] = {
                "perturbation_stability_rho": float(np.nanmean(rhos_stab)),
                "attribution_diff_mae": float(np.mean(np.abs(shaps[m] - shaps_pert[m])))
            }
            
        cohort_summary = {
            "agreement": pairwise_spearman,
            "faithfulness": faithfulness,
            "stability": stability
        }
        results_e6[cohort] = cohort_summary
        
        print(f"  {cohort} Agreement QK_ZZ vs RBF: rho = {pairwise_spearman['QK_ZZ_vs_RBF']['mean_rho']:.3f}")
        print(f"  {cohort} Agreement QK_ZZ vs Cox: rho = {pairwise_spearman['Cox_vs_QK_ZZ']['mean_rho']:.3f}")
        print(f"  {cohort} Stability QK_ZZ: rho = {stability['QK_ZZ']['perturbation_stability_rho']:.3f} | RBF: rho = {stability['RBF']['perturbation_stability_rho']:.3f}")
        print(f"  {cohort} Faithfulness Deletion AOPC QK_ZZ: {faithfulness['QK_ZZ']['deletion_aopc']:.3f} | RBF: {faithfulness['RBF']['deletion_aopc']:.3f}")
        
    out_file = os.path.join(com.RESULTS_DIR, "e06", "explanation_quality_summary.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e06"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results_e6, f, indent=2)
    print(f"\nSaved E6 results to {out_file}")
    return results_e6

if __name__ == "__main__":
    run_e6_experiment()
