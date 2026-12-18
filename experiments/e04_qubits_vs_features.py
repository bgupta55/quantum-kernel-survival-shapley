"""experiments/e04_qubits_vs_features.py
E4: Qubits vs features at fixed d = 3.
Sweeps qubits m in {3, 6, 9, 12} with d=3 features across 3 circuit families:
(A) Lifted ZZ (polynomial and non-linear lifts)
(B) Fixed random re-uploading (L = 1, 2, 3)
(C) 3-local IQP map
Reports: C-index, concentration (off-diagonal Gram variance), coalition count (=8),
attribution cost, efficiency residual, attribution Spearman vs m=3, ||alpha||_1.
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
from qiskit.circuit.library import ZZFeatureMap
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.quantum_info import Statevector
import scipy.linalg

import experiments.common as com

warnings.filterwarnings("ignore")

BETAS = [0.05, 0.1, 0.25, 0.5, 1.0]
LAMBDAS = [1e-2, 1e-1, 1.0]

def build_lifted_features(X3, m):
    """Lift 3 features X3 into m features via non-linear transforms."""
    if m == 3:
        return X3.copy()
    x1, x2, x3 = X3[:, 0], X3[:, 1], X3[:, 2]
    lifts = [x1, x2, x3]
    # Pairwise products and squares
    lifts += [x1 * x2, x2 * x3, x1 * x3] # m=6
    if m >= 9:
        lifts += [x1**2, x2**2, x3**2] # m=9
    if m >= 12:
        lifts += [np.sin(x1 * x2), np.cos(x2 * x3), np.sin(x1 * x3)] # m=12
    return np.column_stack(lifts[:m])

def make_reuploading_circuit(m, layers=2, seed=42):
    """Fixed random re-uploading circuit."""
    qc = QuantumCircuit(m)
    params = ParameterVector("x", 3)
    rng = np.random.RandomState(seed)
    
    for l in range(layers):
        for i in range(m):
            feat_idx = i % 3
            qc.rx(params[feat_idx], i)
            qc.rz(rng.uniform(0, 2*np.pi), i)
        for i in range(m - 1):
            qc.cx(i, i + 1)
        if m > 2:
            qc.cx(m - 1, 0)
    return qc, params

def make_iqp_3local_circuit(m):
    """3-local IQP circuit on m qubits encoding 3 features."""
    qc = QuantumCircuit(m)
    params = ParameterVector("x", 3)
    qc.h(range(m))
    for i in range(m):
        qc.rz(params[i % 3], i)
    # 2-local ZZ
    for i in range(m - 1):
        qc.rzz(params[(i) % 3] * params[(i+1) % 3], i, i + 1)
    # 3-local ZZZ (via ancilla-free RZ phase on 3 qubits)
    if m >= 3:
        for i in range(m - 2):
            p3 = params[0] * params[1] * params[2]
            qc.cx(i, i+1)
            qc.cx(i+1, i+2)
            qc.rz(p3, i+2)
            qc.cx(i+1, i+2)
            qc.cx(i, i+1)
    qc.h(range(m))
    return qc, params

def run_e4_experiment():
    print("\n================ E4: Qubits vs Features (m in {3, 6, 9, 12} at d=3) ================", flush=True)
    X_raw, time_g, event_g, comp = com.get_dataset("gbsg2")
    n = len(time_g)
    scaler = MinMaxScaler((-np.pi, np.pi))
    comp_norm = scaler.fit_transform(comp) # (n, 3)
    
    y_target = -np.log(np.clip(time_g, 1e-5, None))
    y_target = (y_target - np.mean(y_target)) / (np.std(y_target) + 1e-8)
    
    m_qubits_list = [3, 6, 9, 12]
    families = ["Lifted ZZ", "Fixed Re-uploading", "3-Local IQP"]
    
    e4_results = {}
    
    for family in families:
        print(f"\nEvaluating Family: {family}...", flush=True)
        fam_res = []
        phi_m3_all = None
        
        for m in m_qubits_list:
            t0 = time.time()
            if family == "Lifted ZZ":
                X_lifted = build_lifted_features(comp_norm, m)
                scaler_m = MinMaxScaler((-np.pi, np.pi))
                X_m_norm = scaler_m.fit_transform(X_lifted)
                fm = ZZFeatureMap(m, reps=1, entanglement="linear")
                # Fast compute Gram
                S = com.compute_statevectors(0.2 * X_m_norm, fm)
                K = np.abs(S @ S.conj().T) ** 2
            elif family == "Fixed Re-uploading":
                qc, pvec = make_reuploading_circuit(m, layers=2)
                # Compute statevectors
                def get_sv(row):
                    bound = qc.assign_parameters({pvec[0]: 0.2*row[0], pvec[1]: 0.2*row[1], pvec[2]: 0.2*row[2]})
                    return Statevector.from_instruction(bound).data
                from joblib import Parallel, delayed
                svs = Parallel(n_jobs=-1, batch_size=200)(delayed(get_sv)(r) for r in comp_norm)
                S = np.asarray(svs)
                K = np.abs(S @ S.conj().T) ** 2
            elif family == "3-Local IQP":
                qc, pvec = make_iqp_3local_circuit(m)
                def get_sv_iqp(row):
                    bound = qc.assign_parameters({pvec[0]: 0.2*row[0], pvec[1]: 0.2*row[1], pvec[2]: 0.2*row[2]})
                    return Statevector.from_instruction(bound).data
                from joblib import Parallel, delayed
                svs = Parallel(n_jobs=-1, batch_size=200)(delayed(get_sv_iqp)(r) for r in comp_norm)
                S = np.asarray(svs)
                K = np.abs(S @ S.conj().T) ** 2
                
            elapsed_gram = time.time() - t0
            
            # Concentration metric: off-diagonal variance of Gram matrix
            mask_offdiag = ~np.eye(n, dtype=bool)
            offdiag_vals = K[mask_offdiag]
            offdiag_var = float(np.var(offdiag_vals))
            offdiag_mean = float(np.mean(offdiag_vals))
            
            # Evaluate 5-fold CV C-index
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = []
            for tr, te in skf.split(comp_norm, event_g):
                K_tr = K[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr))
                y_tr = y_target[tr]
                try:
                    c, low = scipy.linalg.cho_factor(K_tr, overwrite_a=False)
                    a = scipy.linalg.cho_solve((c, low), y_tr)
                except Exception:
                    a = np.linalg.solve(K_tr, y_tr)
                pred_te = K[np.ix_(te, tr)] @ a
                cv_scores.append(com.evaluate_cindex(event_g[te], time_g[te], pred_te))
            c_mean = float(np.mean(cv_scores))
            
            # ||alpha||_1 norm on full fit
            a_full = np.linalg.solve(K + 0.1 * np.eye(n), y_target)
            norm_alpha1 = float(np.sum(np.abs(a_full)))
            
            # Exact Shapley on 3 clinical features
            # Number of feature coalitions is ALWAYS 2^d = 2^3 = 8!
            # Exact attribution on 20 patients
            alphas_tr = np.linalg.solve(K[:400, :400] + 0.1 * np.eye(400), y_target[:400])
            bg = comp_norm[:20]
            
            # Precompute S_tr
            S_tr = S[:400]
            # Exact Shapley evaluation
            phi_pat_list = []
            subsets = list(itertools.product([0, 1], repeat=3))
            
            t_shap_0 = time.time()
            for pat in comp_norm[400:420]: # 20 test patients
                # evaluate 8 coalitions
                v_dict = {}
                for s_tuple in subsets:
                    S_mask = np.array(s_tuple, dtype=bool)
                    hyb = bg.copy()
                    if np.any(S_mask):
                        hyb[:, S_mask] = pat[S_mask]
                    if family == "Lifted ZZ":
                        hyb_lift = build_lifted_features(hyb, m)
                        hyb_n = scaler_m.transform(hyb_lift)
                        S_hyb = com.compute_statevectors(0.2 * hyb_n, fm)
                    else:
                        if family == "Fixed Re-uploading":
                            svs_h = [get_sv(r) for r in hyb]
                        else:
                            svs_h = [get_sv_iqp(r) for r in hyb]
                        S_hyb = np.asarray(svs_h)
                    K_hyb = np.abs(S_hyb @ S_tr.conj().T) ** 2
                    f_hyb = K_hyb @ alphas_tr
                    v_dict[s_tuple] = np.mean(f_hyb)
                    
                v_empty = v_dict[(0, 0, 0)]
                v_full = v_dict[(1, 1, 1)]
                phi = np.zeros(3)
                for j in range(3):
                    for s_tuple in subsets:
                        if s_tuple[j] == 0:
                            s_size = sum(s_tuple)
                            w_s = math.factorial(s_size) * math.factorial(2 - s_size) / 6.0
                            s_with_j = list(s_tuple)
                            s_with_j[j] = 1
                            phi[j] += w_s * (v_dict[tuple(s_with_j)] - v_dict[s_tuple])
                phi_pat_list.append(phi)
                
            elapsed_shap = time.time() - t_shap_0
            phi_pats = np.array(phi_pat_list)
            
            if m == 3:
                phi_m3_all = phi_pats
                corr_m3 = 1.0
            else:
                corr_m3 = float(stats.spearmanr(phi_m3_all.ravel(), phi_pats.ravel())[0])
                
            fam_res.append({
                "m_qubits": m,
                "d_features": 3,
                "coalitions": 8,
                "c_index": c_mean,
                "offdiag_var": offdiag_var,
                "offdiag_mean": offdiag_mean,
                "norm_alpha1": norm_alpha1,
                "time_gram_sec": elapsed_gram,
                "time_shap_20pat_sec": elapsed_shap,
                "shap_spearman_vs_m3": corr_m3
            })
            print(f"  m={m:2d} qubits (d=3) | C-index={c_mean:.3f} | Offdiag Var={offdiag_var:.5f} | ||alpha||_1={norm_alpha1:.2f} | Shap vs m=3 rho={corr_m3:.3f}")
            
        e4_results[family] = fam_res
        
    out_file = os.path.join(com.RESULTS_DIR, "e04", "qubits_vs_features.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e04"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(e4_results, f, indent=2)
    print(f"\nSaved E4 results to {out_file}")
    return e4_results

if __name__ == "__main__":
    run_e4_experiment()
