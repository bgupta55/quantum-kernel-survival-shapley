"""experiments/common.py
Core shared utilities, data loaders, kernel builders, survival models, 
exact Shapley attribution, and statistical testing routines.
"""
import os
import math
import itertools
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel

import sksurv.datasets
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.svm import FastKernelSurvivalSVM
from lifelines import CoxPHFitter
import xgboost as xgb

from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.quantum_info import Statevector

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# -----------------------------------------------------------------------------
# 1. DATA LOADERS & COMPOSITES
# -----------------------------------------------------------------------------

def load_wpbc():
    """Load WPBC (n=194, 46 events). 
    Returns: (X_raw, time, event, comp_3d)
    comp_3d: [log1p(tumor_size), log1p(lymph_node_count), mean_worst_morphology_z]
    """
    path = os.path.join(DATA_DIR, "wpbc_clean.csv")
    df = pd.read_csv(path)
    time = df["time"].values.astype(float) # months
    event = df["event"].values.astype(bool)
    
    _base = ["radius", "texture", "perimeter", "area", "smoothness",
             "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"]
    worst_cols = [f"{b}_worst" for b in _base]
    all_feature_cols = [c for c in df.columns if c not in ["time", "event"]]
    X_raw = df[all_feature_cols].copy()
    
    # Standardize worst morphology features
    worst_mat = df[worst_cols].values
    scaler = StandardScaler().fit(worst_mat)
    worst_z = scaler.transform(worst_mat).mean(axis=1)
    
    log_size = np.log1p(df["tumor_size"].values)
    log_nodes = np.log1p(df["lymph_node_count"].values)
    comp = np.column_stack([log_size, log_nodes, worst_z])
    
    return X_raw, time, event, comp


def load_gbsg2():
    """Load GBSG2 (n=686, 299 events).
    Returns: (X_raw, time, event, comp_3d)
    time in months (converted from days: days / 30.4375)
    comp_3d: [log1p(tsize), log1p(pnodes), standardized tgrade]
    """
    X_df, y = sksurv.datasets.load_gbsg2()
    # time is in days in sksurv GBSG2; convert to months for consistency
    time = y["time"].astype(float) / 30.4375
    event = y["cens"].astype(bool)
    
    tgrade_num = X_df["tgrade"].map({"I": 0, "II": 1, "III": 2}).astype(float).values
    grade_z = StandardScaler().fit_transform(tgrade_num.reshape(-1, 1)).ravel()
    
    log_size = np.log1p(X_df["tsize"].astype(float).values)
    log_nodes = np.log1p(X_df["pnodes"].astype(float).values)
    comp = np.column_stack([log_size, log_nodes, grade_z])
    
    X_raw = pd.get_dummies(X_df, columns=["horTh", "menostat", "tgrade"], drop_first=True).astype(float)
    return X_raw, time, event, comp


def load_metabric():
    """Load METABRIC (n=1903 analyzed, 1103 events).
    Dropped 1 patient with time <= 0 from raw n=1904.
    Returns: (X_raw, time, event, comp_3d)
    comp_3d: [MKI67 (proliferation), Age, Treatment burden (hormone+radio+chemo)]
    """
    path = os.path.join(DATA_DIR, "metabric_clean.npz")
    d = np.load(path)
    X = d["X"].astype(float)
    T = d["T"].astype(float) # months
    E = d["E"].astype(bool)
    
    # Filter valid times (T > 0)
    valid = T > 0
    X = X[valid]
    T = T[valid]
    E = E[valid]
    
    # Composite: col0 (MKI67), col8 (Age), treatment burden (col4+col5+col6)
    treat = X[:, 4] + X[:, 5] + X[:, 6]
    comp = np.column_stack([X[:, 0], X[:, 8], treat])
    
    raw_cols = ["MKI67", "EGFR", "PGR", "ERBB2", "hormone", "radiotherapy", "chemotherapy", "ER_status", "age"]
    X_raw = pd.DataFrame(X, columns=raw_cols)
    return X_raw, T, E, comp


def load_rotterdam():
    """Load Rotterdam cohort (n=2982, 1272 recurrence events).
    Returns: (X_raw, time, event, comp_3d)
    Endpoint: recurrence-free survival (rtime in months = rtime / 30.4375, recur)
    Features: age, meno, size, grade, nodes, pgr, er, hormon, chemo
    comp_3d: [size_ord_z, log1p(nodes), standardized grade]
    """
    path = os.path.join(DATA_DIR, "rotterdam.csv")
    df = pd.read_csv(path)
    time = df["rtime"].values.astype(float) / 30.4375 # convert days to months
    event = df["recur"].values.astype(bool)
    
    # Map categorical size: '<=20' -> 1, '20-50' -> 2, '>50' -> 3
    size_map = {"<=20": 1.0, "20-50": 2.0, ">50": 3.0}
    size_num = df["size"].map(size_map).fillna(1.0).values.astype(float)
    size_z = StandardScaler().fit_transform(size_num.reshape(-1, 1)).ravel()
    
    log_nodes = np.log1p(df["nodes"].values.astype(float))
    grade_z = StandardScaler().fit_transform(df["grade"].values.astype(float).reshape(-1, 1)).ravel()
    comp = np.column_stack([size_z, log_nodes, grade_z])
    
    # Prepare X_raw with one-hot for size and other numeric columns
    raw_df = df[["age", "meno", "grade", "nodes", "pgr", "er", "hormon", "chemo"]].copy().astype(float)
    raw_df["size_ord"] = size_num
    raw_df["size_20_50"] = (df["size"] == "20-50").astype(float)
    raw_df["size_gt50"] = (df["size"] == ">50").astype(float)
    
    return raw_df, time, event, comp


def get_dataset(name):
    if name.lower() == "wpbc":
        return load_wpbc()
    elif name.lower() == "gbsg2":
        return load_gbsg2()
    elif name.lower() == "metabric":
        return load_metabric()
    elif name.lower() == "rotterdam":
        return load_rotterdam()
    else:
        raise ValueError(f"Unknown dataset {name}")

# -----------------------------------------------------------------------------
# 2. QUANTUM & CLASSICAL KERNELS
# -----------------------------------------------------------------------------

def make_zz_feature_map(n_qubits, reps=2, entanglement="full"):
    return ZZFeatureMap(feature_dimension=n_qubits, reps=reps, entanglement=entanglement)

def make_z_feature_map(n_qubits, reps=2):
    return ZFeatureMap(feature_dimension=n_qubits, reps=reps)

from joblib import Parallel, delayed

def _eval_one_sv(fm, row):
    qc = fm.assign_parameters(row)
    return Statevector.from_instruction(qc).data

def compute_statevectors(X, feature_map):
    """Compute statevectors for scaled data X in [-pi, pi] in parallel."""
    if len(X) <= 100:
        svs = [_eval_one_sv(feature_map, row) for row in X]
    else:
        svs = Parallel(n_jobs=-1, batch_size=250)(
            delayed(_eval_one_sv)(feature_map, row) for row in X
        )
    return np.asarray(svs)

def fidelity_gram(sv_a, sv_b=None):
    """Compute fidelity Gram matrix |<psi_i|psi_j>|^2."""
    if sv_b is None:
        M = sv_a @ sv_a.conj().T
        return np.abs(M) ** 2
    else:
        M = sv_a @ sv_b.conj().T
        return np.abs(M) ** 2

def compute_quantum_gram(X_a, feature_map, X_b=None, bandwidth=1.0):
    """Normalized & bandwidth-scaled quantum Gram."""
    # Scale each dataset by bandwidth
    SA = compute_statevectors(bandwidth * X_a, feature_map)
    if X_b is None:
        return fidelity_gram(SA)
    SB = compute_statevectors(bandwidth * X_b, feature_map)
    return fidelity_gram(SA, SB)

def compute_rbf_gram(X_a, X_b=None, gamma=1.0):
    if X_b is None:
        return rbf_kernel(X_a, gamma=gamma)
    return rbf_kernel(X_a, X_b, gamma=gamma)

# -----------------------------------------------------------------------------
# 3. SURVIVAL MODELS & EVALUATION
# -----------------------------------------------------------------------------

def evaluate_cindex(event, time, risk_scores):
    """Harrell C-index."""
    return concordance_index_censored(np.asarray(event, bool), time, risk_scores)[0]

def fit_surv_svm_precomputed(K_train, time_train, event_train, alpha=1.0, max_iter=200, seed=42):
    ys_train = Surv.from_arrays(event=event_train.astype(bool), time=time_train)
    model = FastKernelSurvivalSVM(kernel="precomputed", alpha=alpha, random_state=seed, max_iter=max_iter)
    model.fit(K_train, ys_train)
    return model

def fit_kernel_ridge_surrogate(K_train, time_train, event_train, lam=0.1):
    """Ridge surrogate on negative log-time (higher score = earlier event = higher risk)."""
    y = -np.log(np.clip(time_train, 1e-5, None))
    y = (y - np.mean(y)) / (np.std(y) + 1e-8)
    n = len(y)
    alpha = np.linalg.solve(K_train + lam * np.eye(n), y)
    return alpha

# -----------------------------------------------------------------------------
# 4. EXACT SHAPLEY ATTRIBUTION FOR KERNEL MODELS
# -----------------------------------------------------------------------------

def exact_kernel_shapley(x_target, X_train, alphas, feature_map, background, bandwidth=1.0):
    """Compute exact interventional Shapley values for kernel model f(x) = sum_i alpha_i K(x, x_i).
    Value function: v(S) = E_{b ~ B} [ f(x_S, b_{S_bar}) ].
    Returns: phi (d,), expected_val, efficiency_residual
    """
    d = len(x_target)
    n_train = len(X_train)
    n_bg = len(background)
    subsets = list(itertools.product([0, 1], repeat=d))
    n_subsets = len(subsets)
    
    # 1. Batch create all 2^d * |B| hybrid evaluation points in ONE array
    X_all_eval = np.empty((n_subsets * n_bg, d), dtype=float)
    for idx, s_tuple in enumerate(subsets):
        S = np.array(s_tuple, dtype=bool)
        start = idx * n_bg
        end = (idx + 1) * n_bg
        if not np.any(S):
            X_all_eval[start:end] = background
        elif np.all(S):
            X_all_eval[start:end] = np.tile(x_target, (n_bg, 1))
        else:
            hyb = background.copy()
            hyb[:, S] = x_target[S]
            X_all_eval[start:end] = hyb
            
    # 2. Batch compute statevectors for all evaluation points and training points
    S_train = compute_statevectors(bandwidth * X_train, feature_map)
    S_eval = compute_statevectors(bandwidth * X_all_eval, feature_map)
    
    # 3. Fast matrix multiplication for all Gram entries
    # K_eval is (n_subsets * n_bg, n_train)
    M = S_eval @ S_train.conj().T
    K_eval = np.abs(M) ** 2
    f_eval = K_eval @ alphas # (n_subsets * n_bg,)
    
    # 4. Average over background to get v(S)
    v_arr = np.mean(f_eval.reshape(n_subsets, n_bg), axis=1) # (2^d,)
    v_dict = {subsets[i]: v_arr[i] for i in range(n_subsets)}
    
    v_empty = v_dict[tuple([0]*d)]
    v_full = v_dict[tuple([1]*d)]
    
    # 5. Fast Shapley formula
    phi = np.zeros(d)
    d_fact = math.factorial(d)
    
    for j in range(d):
        val_j = 0.0
        for s_tuple in subsets:
            if s_tuple[j] == 0:
                s_size = sum(s_tuple)
                weight = math.factorial(s_size) * math.factorial(d - s_size - 1) / d_fact
                s_with_j = list(s_tuple)
                s_with_j[j] = 1
                diff = v_dict[tuple(s_with_j)] - v_dict[s_tuple]
                val_j += weight * diff
        phi[j] = val_j
        
    eff_res = np.abs(np.sum(phi) - (v_full - v_empty))
    return phi, v_empty, eff_res


def exact_rbf_shapley(x_target, X_train, alphas, background, gamma=1.0):
    """Exact interventional Shapley values for classical RBF kernel model."""
    d = len(x_target)
    n_bg = len(background)
    subsets = list(itertools.product([0, 1], repeat=d))
    v_dict = {}
    
    for s_tuple in subsets:
        S = np.array(s_tuple, dtype=bool)
        if not np.any(S):
            X_eval = background.copy()
        elif np.all(S):
            X_eval = np.tile(x_target, (n_bg, 1))
        else:
            X_eval = background.copy()
            X_eval[:, S] = x_target[S]
            
        K_eval = compute_rbf_gram(X_eval, X_train, gamma=gamma)
        f_eval = K_eval @ alphas
        v_dict[s_tuple] = np.mean(f_eval)
        
    v_empty = v_dict[tuple([0]*d)]
    v_full = v_dict[tuple([1]*d)]
    
    phi = np.zeros(d)
    d_fact = math.factorial(d)
    for j in range(d):
        val_j = 0.0
        for s_tuple in subsets:
            if s_tuple[j] == 0:
                s_size = sum(s_tuple)
                weight = math.factorial(s_size) * math.factorial(d - s_size - 1) / d_fact
                s_with_j = list(s_tuple)
                s_with_j[j] = 1
                diff = v_dict[tuple(s_with_j)] - v_dict[s_tuple]
                val_j += weight * diff
        phi[j] = val_j
    eff_res = np.abs(np.sum(phi) - (v_full - v_empty))
    return phi, v_empty, eff_res

# -----------------------------------------------------------------------------
# 5. STATISTICAL INFERENCE (Nadeau-Bengio, TOST, Bayesian ROPE, Meta-Analysis)
# -----------------------------------------------------------------------------

def nadeau_bengio_ci(diffs, n_train_test_ratio=4.0, alpha=0.05):
    """Nadeau-Bengio corrected variance for repeated CV differences.
    sigma_corr^2 = (1/K + n_test/n_train) * s^2 where K is total fold evaluations.
    """
    diffs = np.asarray(diffs)
    K = len(diffs)
    mean_d = np.mean(diffs)
    var_d = np.var(diffs, ddof=1)
    
    # Correction factor: (1/K + 1/n_ratio)
    corr_var = (1.0 / K + 1.0 / n_train_test_ratio) * var_d
    corr_se = np.sqrt(max(corr_var, 1e-12))
    
    # Degrees of freedom K - 1
    t_crit = stats.t.ppf(1 - alpha / 2, df=K - 1)
    ci = (mean_d - t_crit * corr_se, mean_d + t_crit * corr_se)
    
    # 90% CI for TOST
    t_crit_90 = stats.t.ppf(1 - alpha, df=K - 1)
    ci_90 = (mean_d - t_crit_90 * corr_se, mean_d + t_crit_90 * corr_se)
    
    return mean_d, corr_se, ci, ci_90


def tost_equivalence_test(diffs, delta=0.02, n_train_test_ratio=4.0):
    """Two One-Sided Tests (TOST) for equivalence within [-delta, delta]."""
    mean_d, corr_se, ci_95, ci_90 = nadeau_bengio_ci(diffs, n_train_test_ratio=n_train_test_ratio)
    K = len(diffs)
    df = K - 1
    
    # t1: test if mean_d > -delta -> (mean_d - (-delta)) / se
    t1 = (mean_d + delta) / corr_se
    p1 = 1 - stats.t.cdf(t1, df=df)
    
    # t2: test if mean_d < delta -> (delta - mean_d) / se
    t2 = (delta - mean_d) / corr_se
    p2 = 1 - stats.t.cdf(t2, df=df)
    
    tost_p = max(p1, p2)
    is_equivalent = (ci_90[0] > -delta) and (ci_90[1] < delta)
    
    # Decision rule:
    # 1. Equivalent: 90% CI in (-delta, delta)
    # 2. Superior: 95% CI lower > 0
    # 3. Inferior: 95% CI upper < 0
    # 4. Inconclusive: otherwise
    if is_equivalent:
        verdict = "Equivalent"
    elif ci_95[0] > 0:
        verdict = "Quantum Superior"
    elif ci_95[1] < 0:
        verdict = "Quantum Inferior"
    else:
        verdict = "Inconclusive"
        
    # Smallest margin supported by data delta*
    delta_star = max(abs(ci_90[0]), abs(ci_90[1]))
    
    # Upper confidence limit for quantum advantage (95% upper limit)
    upper_advantage_limit = ci_95[1]
    
    return {
        "mean_diff": float(mean_d),
        "se_corr": float(corr_se),
        "ci95": [float(ci_95[0]), float(ci_95[1])],
        "ci90": [float(ci_90[0]), float(ci_90[1])],
        "tost_p": float(tost_p),
        "verdict": verdict,
        "delta_star": float(delta_star),
        "upper_advantage_limit": float(upper_advantage_limit)
    }


def bayesian_rope(diffs, rope=(-0.01, 0.01), n_train_test_ratio=4.0):
    """Bayesian correlated t-test posterior probabilities over ROPE."""
    mean_d, corr_se, _, _ = nadeau_bengio_ci(diffs, n_train_test_ratio=n_train_test_ratio)
    K = len(diffs)
    df = K - 1
    # Posterior of mu is t_df(mean_d, corr_se)
    p_worse = float(stats.t.cdf(rope[0], df=df, loc=mean_d, scale=corr_se))
    p_rope = float(stats.t.cdf(rope[1], df=df, loc=mean_d, scale=corr_se) - p_worse)
    p_better = float(1.0 - stats.t.cdf(rope[1], df=df, loc=mean_d, scale=corr_se))
    return {"p_worse": p_worse, "p_rope": p_rope, "p_better": p_better}


def dersimonian_laird_pooling(effects, ses):
    """DerSimonian-Laird random-effects meta-analysis pooling."""
    k = len(effects)
    weights_fe = 1.0 / (np.asarray(ses)**2)
    pooled_fe = np.sum(weights_fe * np.asarray(effects)) / np.sum(weights_fe)
    
    # Cochrane Q statistic
    Q = np.sum(weights_fe * (np.asarray(effects) - pooled_fe)**2)
    df = k - 1
    
    # Tau^2
    c = np.sum(weights_fe) - np.sum(weights_fe**2) / np.sum(weights_fe)
    tau2 = max(0.0, (Q - df) / c) if c > 0 else 0.0
    
    # Random-effects weights
    weights_re = 1.0 / (np.asarray(ses)**2 + tau2)
    pooled_re = float(np.sum(weights_re * np.asarray(effects)) / np.sum(weights_re))
    se_re = float(np.sqrt(1.0 / np.sum(weights_re)))
    ci95 = [float(pooled_re - 1.96 * se_re), float(pooled_re + 1.96 * se_re)]
    
    return {
        "pooled_mean": pooled_re,
        "pooled_se": se_re,
        "ci95": ci95,
        "tau2": float(tau2),
        "Q": float(Q),
        "df": df
    }
