"""experiments/e08_kernel_geometry.py
E8: Kernel Geometry and Theoretical Advantage Diagnostics.
Computes:
  - Geometric difference g(C||Q) and g(Q||C) (Huang et al. 2021)
  - Centered Kernel Alignment (CKA) between Quantum and RBF kernels
  - Kernel-Target Alignment (KTA) with binary event / survival labels
  - Gram eigenvalue spectrum decay
"""
import os
import sys
import json
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import scipy.linalg

import experiments.common as com

warnings.filterwarnings("ignore")

def compute_cka(K1, K2):
    """Centered Kernel Alignment (CKA) between two Gram matrices."""
    n = K1.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    K1_c = H @ K1 @ H
    K2_c = H @ K2 @ H
    num = np.sum(K1_c * K2_c)
    den = np.sqrt(np.sum(K1_c * K1_c) * np.sum(K2_c * K2_c))
    return float(num / (den + 1e-12))

def compute_geometric_difference(K_c, K_q, lam=1e-3):
    """Geometric difference g(C||Q) = sqrt(|| sqrt(K_c) K_q^-1 sqrt(K_c) ||_inf / n).
    Huang et al. (2021) show that a quantum advantage is provably impossible unless g >= sqrt(n).
    """
    n = K_c.shape[0]
    # Sqrt of K_c
    w_c, V_c = np.linalg.eigh(K_c)
    w_c = np.clip(w_c, 0, None)
    sqrt_Kc = V_c @ np.diag(np.sqrt(w_c)) @ V_c.T
    
    # Regularized inverse of K_q
    K_q_reg = K_q + lam * np.eye(n)
    inv_Kq = np.linalg.inv(K_q_reg)
    
    # Middle operator M = sqrt_Kc @ inv_Kq @ sqrt_Kc
    M = sqrt_Kc @ inv_Kq @ sqrt_Kc
    # Spectral norm (largest eigenvalue)
    w_m = np.linalg.eigvalsh(M)
    max_eig = float(np.max(w_m))
    
    g_cq = float(np.sqrt(max_eig / n))
    ratio = float(g_cq / np.sqrt(n))
    return g_cq, ratio

def run_e8_experiment():
    print("\n================ E8: Kernel Geometry & Advantage Diagnostics ================", flush=True)
    cohorts = ["wpbc", "gbsg2", "metabric", "rotterdam"]
    results_e8 = {}
    
    for cohort in cohorts:
        X_raw, time, event, comp = com.get_dataset(cohort)
        n = min(len(time), 400) # Compute on first 400 for standard scale
        X_sub = comp[:n]
        e_sub = event[:n]
        t_sub = time[:n]
        
        scaler = MinMaxScaler((-np.pi, np.pi))
        X_norm = scaler.fit_transform(X_sub)
        
        fm = com.make_zz_feature_map(3, reps=2)
        K_qk = com.compute_quantum_gram(X_norm, fm, bandwidth=0.2)
        K_rbf = com.compute_rbf_gram(X_norm, gamma=0.1)
        
        # 1. CKA between Quantum and RBF
        cka = compute_cka(K_qk, K_rbf)
        
        # 2. Geometric differences
        g_c_q, ratio_cq = compute_geometric_difference(K_rbf, K_qk)
        g_q_c, ratio_qc = compute_geometric_difference(K_qk, K_rbf)
        
        # 3. KTA with event indicator
        y_bin = np.where(e_sub, 1.0, -1.0)
        Y = np.outer(y_bin, y_bin)
        kta_qk = float(np.sum(K_qk * Y) / (np.linalg.norm(K_qk, "fro") * np.linalg.norm(Y, "fro") + 1e-12))
        kta_rbf = float(np.sum(K_rbf * Y) / (np.linalg.norm(K_rbf, "fro") * np.linalg.norm(Y, "fro") + 1e-12))
        
        # 4. Gram spectrum decay
        eig_qk = np.sort(np.linalg.eigvalsh(K_qk))[::-1]
        eig_rbf = np.sort(np.linalg.eigvalsh(K_rbf))[::-1]
        top5_pct_qk = float(np.sum(eig_qk[:5]) / np.sum(eig_qk) * 100)
        top5_pct_rbf = float(np.sum(eig_rbf[:5]) / np.sum(eig_rbf) * 100)
        
        cohort_geom = {
            "n_samples": n,
            "cka_quantum_vs_rbf": cka,
            "geometric_difference_g_C_parallel_Q": g_c_q,
            "g_C_parallel_Q_over_sqrt_n": ratio_cq,
            "geometric_difference_g_Q_parallel_C": g_q_c,
            "kta_quantum": kta_qk,
            "kta_rbf": kta_rbf,
            "top5_eigenvalues_energy_pct_quantum": top5_pct_qk,
            "top5_eigenvalues_energy_pct_rbf": top5_pct_rbf
        }
        results_e8[cohort] = cohort_geom
        print(f"  {cohort:10s} | CKA(QK, RBF) = {cka:.4f} | g(C||Q)/sqrt(n) = {ratio_cq:.4f} | KTA: QK={kta_qk:.4f}, RBF={kta_rbf:.4f}")
        
    out_file = os.path.join(com.RESULTS_DIR, "e08", "kernel_geometry_summary.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e08"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results_e8, f, indent=2)
    print(f"\nSaved E8 results to {out_file}")
    return results_e8

if __name__ == "__main__":
    run_e8_experiment()
