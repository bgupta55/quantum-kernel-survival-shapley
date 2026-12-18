"""
wpbc_common.py
Shared utilities for the WPBC explainable quantum-kernel survival study.

Every number in the paper traces back to functions here or to the experiment
runners that call them. No fabricated values.

Data provenance: Wisconsin Prognostic Breast Cancer (WPBC), originally UCI ML
Repository ID 16 (Street, Mangasarian & Wolberg, 1995), fetched from the public
GitHub mirror `mikeizbicki/datasets` (csv/uci/wpbc.data) because the UCI host was
unreachable from the execution sandbox. The mirror is byte-identical to the UCI
file except that the leading ID column has been removed.
"""
import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_RAW = os.path.join(ROOT, "00_data", "wpbc_raw_download.txt")
DATA_CLEAN = os.path.join(ROOT, "00_data", "wpbc_clean.csv")

# 10 nuclear-morphology features, each measured as mean / SE / worst
_BASE = ["radius", "texture", "perimeter", "area", "smoothness",
         "compactness", "concavity", "concave_points", "symmetry",
         "fractal_dimension"]
FEATURE_NAMES = ([f"{b}_mean" for b in _BASE]
                 + [f"{b}_se" for b in _BASE]
                 + [f"{b}_worst" for b in _BASE])
WORST_COLS = [f"{b}_worst" for b in _BASE]
ALL_FEATURE_COLS = FEATURE_NAMES + ["tumor_size", "lymph_node_count"]


def load_wpbc():
    """Return (X_df, time, event) for the cleaned WPBC cohort (N=194).

    X_df : DataFrame (194 x 32)  - 30 morphology + tumor_size + lymph_node_count
    time : float array (months)  - recurrence time (R) or disease-free time (N)
    event: bool array            - True = recurrence observed
    """
    raw = pd.read_csv(DATA_RAW, header=None)
    cols = ["outcome", "time"] + FEATURE_NAMES + ["tumor_size", "lymph_node_count"]
    raw.columns = cols
    # 4 patients have '?' for lymph-node count -> drop (true missing in source)
    raw = raw[raw["lymph_node_count"].astype(str) != "?"].copy()
    raw["lymph_node_count"] = raw["lymph_node_count"].astype(float)
    raw = raw.reset_index(drop=True)

    event = (raw["outcome"].values == "R")
    time = raw["time"].values.astype(float)
    X_df = raw[ALL_FEATURE_COLS].astype(float).copy()
    return X_df, time, event


def write_clean_csv():
    X_df, time, event = load_wpbc()
    out = X_df.copy()
    out.insert(0, "time", time)
    out.insert(0, "event", event.astype(int))
    out.to_csv(DATA_CLEAN, index=False)
    return out


# --------------------------------------------------------------------------- #
#  Tumor Aggressiveness Composite (TAC)                                        #
# --------------------------------------------------------------------------- #
from sklearn.preprocessing import StandardScaler


def compute_tac(df, fit_scaler=None):
    """Clinically grounded 3-D composite.

    TAC components = [log1p(tumor_size), log1p(lymph_node_count),
                      mean z-score of the 10 'worst' morphology features].
    The scalar TAC score is their unweighted sum.

    Scaler is fit on TRAIN ONLY and passed to test folds (no leakage).
    Returns (tac_scalar, tac_components_df, fitted_scaler).
    """
    log_size = np.log1p(df["tumor_size"].values)
    log_nodes = np.log1p(df["lymph_node_count"].values)

    worst_matrix = df[WORST_COLS].values
    if fit_scaler is None:
        scaler = StandardScaler().fit(worst_matrix)
    else:
        scaler = fit_scaler
    worst_z = scaler.transform(worst_matrix)
    mean_worst_z = worst_z.mean(axis=1)

    tac = log_size + log_nodes + mean_worst_z
    comps = pd.DataFrame({"log_size": log_size,
                          "log_nodes": log_nodes,
                          "mean_worst_z": mean_worst_z},
                         index=df.index)
    return tac, comps, scaler


# --------------------------------------------------------------------------- #
#  Quantum fidelity kernel via exact statevector overlaps                     #
#  K(x,x') = |<psi(x)|psi(x')>|^2   with the ZZFeatureMap encoding.           #
#  Computing overlaps from statevectors is mathematically identical to the    #
#  Qiskit FidelityQuantumKernel (ComputeUncompute) on a noiseless simulator   #
#  and is robust across Qiskit versions.                                      #
# --------------------------------------------------------------------------- #
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap
from qiskit.quantum_info import Statevector
from sklearn.preprocessing import MinMaxScaler


def make_feature_map(n_qubits, kind="zz", reps=2):
    if kind == "zz":
        return ZZFeatureMap(feature_dimension=n_qubits, reps=reps,
                            entanglement="full")
    if kind == "z":
        return ZFeatureMap(feature_dimension=n_qubits, reps=reps)
    raise ValueError(kind)


def normalize_for_quantum(X_train, X_test=None, lo=-np.pi, hi=np.pi):
    """Scale features to [-pi, pi] (feature maps are 2-pi periodic)."""
    scaler = MinMaxScaler(feature_range=(lo, hi)).fit(X_train)
    Xtr = scaler.transform(X_train)
    if X_test is not None:
        return Xtr, scaler.transform(X_test), scaler
    return Xtr, scaler


def _statevectors(X, feature_map):
    """Return an (n, 2^q) complex array of encoded statevectors."""
    svs = []
    for row in X:
        bound = feature_map.assign_parameters(row)
        svs.append(Statevector.from_instruction(bound).data)
    return np.asarray(svs)


def quantum_gram(X_a, feature_map, X_b=None):
    """Fidelity Gram matrix |<psi_a|psi_b>|^2.

    If X_b is None -> symmetric training Gram (n_a x n_a).
    Else            -> cross Gram (n_a x n_b).
    """
    SA = _statevectors(X_a, feature_map)
    if X_b is None:
        M = SA @ SA.conj().T
        return np.abs(M) ** 2
    SB = _statevectors(X_b, feature_map)
    M = SA @ SB.conj().T
    return np.abs(M) ** 2


def kernel_target_alignment(K, y_binary):
    """A(K,y) = <K, yy^T>_F / (||K||_F ||yy^T||_F), centred labels."""
    y = np.asarray(y_binary, dtype=float)
    Y = np.outer(y, y)
    num = np.sum(K * Y)
    den = np.linalg.norm(K, "fro") * np.linalg.norm(Y, "fro")
    return float(num / den)
