"""experiments/e07_synthetic_ground_truth.py
E7: Synthetic Ground Truth Explanations & Mismatched Structure.
Tests 4 data generators (3 features U[-pi, pi], Weibull baseline):
  (1) Pairwise-product log-hazard (matched to ZZ): h(x) = sin(x1)*sin(x2) + sin(x2)*sin(x3) + sin(x1)*sin(x3)
  (2) Additive non-linear: h(x) = sin(x1) + x2^2 - |x3|
  (3) Step interactions: h(x) = I(x1 > 0)*I(x2 > 0) + I(x2 < 0)*I(x3 > 0)
  (4) High-frequency periodic: h(x) = sin(4*x1) + cos(4*x2) + sin(4*x3)
Evaluates:
  - C-index
  - Ground-truth exact Shapley recovery: Normalized RMSE and Spearman rho vs true hazard Shapley values
  - Identifies where QK-ZZ outperforms linear Cox (by construction on interactions) and ties or loses to RBF/XGBoost.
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from lifelines import CoxPHFitter
import xgboost as xgb
import shap

import experiments.common as com

warnings.filterwarnings("ignore")

def generate_synthetic_data(gen_type, n=500, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-np.pi, np.pi, (n, 3))
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    
    if gen_type == "pairwise_product":
        h = np.sin(x1) * np.sin(x2) + np.sin(x2) * np.sin(x3) + np.sin(x1) * np.sin(x3)
    elif gen_type == "additive_nonlinear":
        h = np.sin(x1) + 0.5 * (x2**2) - np.abs(x3)
    elif gen_type == "step_interactions":
        h = 1.5 * ((x1 > 0) & (x2 > 0)).astype(float) + 1.5 * ((x2 < 0) & (x3 > 0)).astype(float)
    elif gen_type == "high_freq_periodic":
        h = np.sin(4 * x1) + np.cos(4 * x2) + np.sin(4 * x3)
    else:
        raise ValueError(gen_type)
        
    # Scale hazard
    h_scaled = (h - np.mean(h)) / (np.std(h) + 1e-8)
    # Survival times from Weibull / exponential
    T = rng.exponential(np.exp(-h_scaled))
    C = rng.exponential(np.median(T) * 1.5, n)
    time = np.minimum(T, C)
    event = (T <= C)
    
    # Ground-truth function for exact interventional Shapley of true hazard
    def true_h_func(X_in):
        z1, z2, z3 = X_in[:, 0], X_in[:, 1], X_in[:, 2]
        if gen_type == "pairwise_product":
            return np.sin(z1) * np.sin(z2) + np.sin(z2) * np.sin(z3) + np.sin(z1) * np.sin(z3)
        elif gen_type == "additive_nonlinear":
            return np.sin(z1) + 0.5 * (z2**2) - np.abs(z3)
        elif gen_type == "step_interactions":
            return 1.5 * ((z1 > 0) & (z2 > 0)).astype(float) + 1.5 * ((z2 < 0) & (z3 > 0)).astype(float)
        elif gen_type == "high_freq_periodic":
            return np.sin(4 * z1) + np.cos(4 * z2) + np.sin(4 * z3)
            
    return X, time, event, true_h_func

def compute_ground_truth_shapley(X_eval, bg, true_h_func):
    """Exact interventional Shapley values of the true hazard function."""
    subsets = list(itertools.product([0, 1], repeat=3))
    phi_all = []
    d_fact = 6.0
    
    for x in X_eval:
        v_dict = {}
        for s_tuple in subsets:
            S = np.array(s_tuple, dtype=bool)
            hyb = bg.copy()
            if np.any(S):
                hyb[:, S] = x[S]
            v_dict[s_tuple] = np.mean(true_h_func(hyb))
            
        phi = np.zeros(3)
        for j in range(3):
            for s_tuple in subsets:
                if s_tuple[j] == 0:
                    s_size = sum(s_tuple)
                    w_s = math.factorial(s_size) * math.factorial(2 - s_size) / d_fact
                    s_with_j = list(s_tuple)
                    s_with_j[j] = 1
                    phi[j] += w_s * (v_dict[tuple(s_with_j)] - v_dict[s_tuple])
        phi_all.append(phi)
    return np.array(phi_all)

def run_e7_experiment():
    print("\n================ E7: Synthetic Ground Truth & Mismatched Structure ================", flush=True)
    gen_types = ["pairwise_product", "additive_nonlinear", "step_interactions", "high_freq_periodic"]
    e7_results = {}
    
    for gen in gen_types:
        print(f"\nEvaluating Generator: {gen}...", flush=True)
        X, time, event, true_h_func = generate_synthetic_data(gen, n=500, seed=42)
        
        n_train = 350
        X_tr = X[:n_train]
        t_tr = time[:n_train]
        e_tr = event[:n_train]
        
        X_te = X[n_train:n_train+50] # 50 test patients
        t_te = time[n_train:n_train+50]
        e_te = event[n_train:n_train+50]
        
        bg = X_tr[:30]
        
        # Ground truth Shapley
        phi_true = compute_ground_truth_shapley(X_te, bg, true_h_func)
        
        # 1. QK-ZZ Model
        fm_zz = com.make_zz_feature_map(3, reps=2)
        K_tr_zz = com.compute_quantum_gram(X_tr, fm_zz, bandwidth=0.5)
        y_tr = -np.log(np.clip(t_tr, 1e-5, None))
        y_tr = (y_tr - np.mean(y_tr)) / (np.std(y_tr) + 1e-8)
        alpha_zz = np.linalg.solve(K_tr_zz + 0.1 * np.eye(n_train), y_tr)
        
        # Predict test
        K_te_zz = com.compute_quantum_gram(X_te, fm_zz, X_b=X_tr, bandwidth=0.5)
        c_qk = com.evaluate_cindex(e_te, t_te, K_te_zz @ alpha_zz)
        
        phi_qk = []
        for x in X_te:
            phi, _, _ = com.exact_kernel_shapley(x, X_tr, alpha_zz, fm_zz, bg, bandwidth=0.5)
            phi_qk.append(phi)
        phi_qk = np.array(phi_qk)
        
        # 2. RBF Model
        K_tr_rbf = com.compute_rbf_gram(X_tr, gamma=0.3)
        alpha_rbf = np.linalg.solve(K_tr_rbf + 0.1 * np.eye(n_train), y_tr)
        K_te_rbf = com.compute_rbf_gram(X_te, X_tr, gamma=0.3)
        c_rbf = com.evaluate_cindex(e_te, t_te, K_te_rbf @ alpha_rbf)
        
        phi_rbf = []
        for x in X_te:
            phi, _, _ = com.exact_rbf_shapley(x, X_tr, alpha_rbf, bg, gamma=0.3)
            phi_rbf.append(phi)
        phi_rbf = np.array(phi_rbf)
        
        # 3. Linear Cox Model
        df_tr = pd.DataFrame(X_tr, columns=["x1", "x2", "x3"])
        df_tr["t"] = t_tr
        df_tr["e"] = e_tr.astype(int)
        cph = CoxPHFitter(penalizer=0.1).fit(df_tr, "t", "e")
        c_cox = com.evaluate_cindex(e_te, t_te, cph.predict_partial_hazard(pd.DataFrame(X_te, columns=["x1", "x2", "x3"])).values.ravel())
        bg_mean = np.mean(bg, axis=0)
        phi_cox = (X_te - bg_mean) * cph.params_.values[:3]
        
        # 4. Cox with pairwise interactions
        X_tr_inter = np.column_stack([X_tr, X_tr[:,0]*X_tr[:,1], X_tr[:,1]*X_tr[:,2], X_tr[:,0]*X_tr[:,3-1]])
        X_te_inter = np.column_stack([X_te, X_te[:,0]*X_te[:,1], X_te[:,1]*X_te[:,2], X_te[:,0]*X_te[:,3-1]])
        df_tr_in = pd.DataFrame(X_tr_inter)
        df_tr_in["t"] = t_tr
        df_tr_in["e"] = e_tr.astype(int)
        cph_in = CoxPHFitter(penalizer=0.1).fit(df_tr_in, "t", "e")
        c_cox_inter = com.evaluate_cindex(e_te, t_te, cph_in.predict_partial_hazard(pd.DataFrame(X_te_inter)).values.ravel())
        
        # Explanation recovery metrics vs ground truth
        def eval_recovery(phi_pred, phi_gt):
            # Normalize to unit variance for scale-invariant comparison
            p_norm = phi_pred / (np.std(phi_pred) + 1e-8)
            g_norm = phi_gt / (np.std(phi_gt) + 1e-8)
            nrmse = float(np.sqrt(np.mean((p_norm - g_norm)**2)))
            rho = float(stats.spearmanr(phi_pred.ravel(), phi_gt.ravel())[0])
            return {"nrmse": nrmse, "spearman_rho": rho}
            
        rec_qk = eval_recovery(phi_qk, phi_true)
        rec_rbf = eval_recovery(phi_rbf, phi_true)
        rec_cox = eval_recovery(phi_cox, phi_true)
        
        gen_summary = {
            "c_index": {
                "QK_ZZ": float(c_qk),
                "RBF": float(c_rbf),
                "Cox_linear": float(c_cox),
                "Cox_with_interactions": float(c_cox_inter)
            },
            "explanation_recovery_vs_truth": {
                "QK_ZZ": rec_qk,
                "RBF": rec_rbf,
                "Cox_linear": rec_cox
            }
        }
        e7_results[gen] = gen_summary
        print(f"  [{gen}] C-index: QK_ZZ={c_qk:.3f}, RBF={c_rbf:.3f}, Cox_lin={c_cox:.3f}, Cox_inter={c_cox_inter:.3f}")
        print(f"  [{gen}] Expl. Recovery Spearman: QK_ZZ={rec_qk['spearman_rho']:.3f}, RBF={rec_rbf['spearman_rho']:.3f}, Cox_lin={rec_cox['spearman_rho']:.3f}")
        
    out_file = os.path.join(com.RESULTS_DIR, "e07", "synthetic_ground_truth.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e07"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(e7_results, f, indent=2)
    print(f"\nSaved E7 results to {out_file}")
    return e7_results

if __name__ == "__main__":
    run_e7_experiment()
