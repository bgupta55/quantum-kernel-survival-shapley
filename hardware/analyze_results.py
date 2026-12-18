"""hardware/analyze_results.py
Retrieves completed jobs from IBM Quantum (ibm_fez), performs full analysis,
and saves raw data and summary JSON.
"""

import os
import sys
import time
import json
import math
import itertools
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sksurv.metrics import concordance_index_censored

import qiskit
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import experiments.common as com

warnings.filterwarnings("ignore")

# IBM Cloud Credentials (read from environment variables for security)
API_KEY = os.environ.get("IBM_QUANTUM_TOKEN", "")
CRN = os.environ.get("IBM_QUANTUM_INSTANCE", "")
BACKEND_NAME = os.environ.get("IBM_QUANTUM_BACKEND", "ibm_fez")

JOB_IDS = {
    "batch_4096": "dbcl89s24mrc73cjsi2g",
    "batch_2048": "dbcl8agc77vs7386gvrg",
    "batch_1024_subjobs": [
        "dbcl8b8c77vs7386gvsg",
        "dbcl8c8c77vs7386gvu0",
        "dbcl8d0c77vs7386gvvg",
        "dbcl8ds24mrc73cjsi90",
        "dbcl8ek24mrc73cjsiag",
        "dbcl8f9gv2cc73eajb7g",
        "dbcl8g7i0auc73dv6ok0"
    ]
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "raw_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

LAYOUTS = {
    3: [110, 109, 118],
    4: [111, 110, 109, 118],
    5: [98, 111, 110, 109, 118],
    6: [91, 98, 111, 110, 109, 118]
}

def build_compute_uncompute_circuit(x1, x2, fm, n_qubits=3):
    qc = QuantumCircuit(n_qubits)
    qc.compose(fm.assign_parameters(x1), inplace=True)
    qc.barrier()
    qc.compose(fm.assign_parameters(x2).inverse(), inplace=True)
    qc.measure_all()
    return qc

def build_confusion_matrix(cal_counts, n_qubits=3):
    dim = 2 ** n_qubits
    M = np.zeros((dim, dim))
    for prep_idx in range(dim):
        counts = cal_counts[prep_idx]
        total = sum(counts.values())
        for bitstr, cnt in counts.items():
            meas_idx = int(bitstr, 2)
            M[meas_idx, prep_idx] = cnt / total
    return M

def mitigate_counts_nnls(raw_counts, M, n_qubits=3):
    dim = 2 ** n_qubits
    p_raw = np.zeros(dim)
    total = sum(raw_counts.values())
    for bitstr, cnt in raw_counts.items():
        p_raw[int(bitstr, 2)] = cnt / total
        
    p_mit, _ = nnls(M, p_raw)
    s = np.sum(p_mit)
    if s > 0:
        p_mit /= s
    else:
        p_mit = p_raw
    return p_mit

def cluster_bootstrap_kernel_rmse_bias(K_hat, K_true, cluster_ids, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_clusters = np.unique(cluster_ids)
    n_c = len(unique_clusters)
    
    rmses, biases, slopes, intercepts = [], [], [], []
    for _ in range(n_boot):
        sample_c = rng.choice(unique_clusters, size=n_c, replace=True)
        idx_list = []
        for c in sample_c:
            idx_list.extend(np.where(cluster_ids == c)[0])
        idx_arr = np.array(idx_list)
        
        kh = K_hat[idx_arr]
        kt = K_true[idx_arr]
        
        rmse = np.sqrt(np.mean((kh - kt) ** 2))
        bias = np.mean(kh - kt)
        
        if np.std(kt) > 1e-12:
            s, ic = np.polyfit(kt, kh, 1)
        else:
            s, ic = 1.0, 0.0
            
        rmses.append(rmse)
        biases.append(bias)
        slopes.append(s)
        intercepts.append(ic)
        
    return {
        "rmse_mean": float(np.mean(rmses)),
        "rmse_ci": [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))],
        "bias_mean": float(np.mean(biases)),
        "bias_ci": [float(np.percentile(biases, 2.5)), float(np.percentile(biases, 97.5))],
        "slope_mean": float(np.mean(slopes)),
        "slope_ci": [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))],
        "intercept_mean": float(np.mean(intercepts)),
        "intercept_ci": [float(np.percentile(intercepts, 2.5)), float(np.percentile(intercepts, 97.5))],
    }

def bootstrap_risk_ranking(r_hat, r_sim, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(r_hat)
    spearmans, kendalls, slopes, intercepts = [], [], [], []
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        rh = r_hat[idx]
        rs = r_sim[idx]
        if np.std(rh) > 1e-12 and np.std(rs) > 1e-12:
            sp = stats.spearmanr(rh, rs).statistic
            kd = stats.kendalltau(rh, rs).statistic
            s, ic = np.polyfit(rs, rh, 1)
        else:
            sp, kd, s, ic = 1.0, 1.0, 1.0, 0.0
        spearmans.append(sp)
        kendalls.append(kd)
        slopes.append(s)
        intercepts.append(ic)
        
    sp_point = stats.spearmanr(r_hat, r_sim).statistic
    kd_point = stats.kendalltau(r_hat, r_sim).statistic
    s_point, ic_point = np.polyfit(r_sim, r_hat, 1)
    
    return {
        "spearman_point": float(sp_point),
        "spearman_ci": [float(np.percentile(spearmans, 2.5)), float(np.percentile(spearmans, 97.5))],
        "kendall_point": float(kd_point),
        "kendall_ci": [float(np.percentile(kendalls, 2.5)), float(np.percentile(kendalls, 97.5))],
        "affine_slope": float(s_point),
        "affine_slope_ci": [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))],
        "affine_intercept": float(ic_point),
        "affine_intercept_ci": [float(np.percentile(intercepts, 2.5)), float(np.percentile(intercepts, 97.5))],
    }

def main():
    print("=================================================================", flush=True)
    print(" ANALYZING IBM QUANTUM HARDWARE EXPERIMENT RESULTS (ibm_fez)     ", flush=True)
    print("=================================================================", flush=True)
    
    t_start = time.time()
    
    # 1. Connect and retrieve jobs
    print("\n[1/7] Retrieving completed jobs from IBM Quantum...", flush=True)
    service = QiskitRuntimeService(channel="ibm_cloud", token=API_KEY, instance=CRN)
    backend = service.backend(BACKEND_NAME)
    
    job_4096 = service.job(JOB_IDS["batch_4096"])
    res_4096 = job_4096.result()
    print(f"  Batch 4096 ({JOB_IDS['batch_4096']}): {len(res_4096)} circuits loaded.")
    
    job_2048 = service.job(JOB_IDS["batch_2048"])
    res_2048 = job_2048.result()
    print(f"  Batch 2048 ({JOB_IDS['batch_2048']}): {len(res_2048)} circuits loaded.")
    
    res_1024_all = []
    for jid in JOB_IDS["batch_1024_subjobs"]:
        j = service.job(jid)
        r = j.result()
        for pub_res in r:
            res_1024_all.append(pub_res)
    print(f"  Batch 1024 ({len(JOB_IDS['batch_1024_subjobs'])} subjobs): {len(res_1024_all)} circuits loaded.")
    
    # Extract counts and bitstrings
    counts_readout = [pub.data.meas.get_counts() for pub in res_4096[:8]]
    counts_id_init = [pub.data.meas.get_counts() for pub in res_4096[8:23]]
    counts_id_final = [pub.data.meas.get_counts() for pub in res_4096[23:38]]
    
    counts_h4 = [pub.data.meas.get_counts() for pub in res_2048]
    
    counts_h1 = [pub.data.meas.get_counts() for pub in res_1024_all[:480]]
    bitstrings_h1 = [pub.data.meas.get_bitstrings() for pub in res_1024_all[:480]]
    
    counts_h3 = [pub.data.meas.get_counts() for pub in res_1024_all[480:]]
    bitstrings_h3 = [pub.data.meas.get_bitstrings() for pub in res_1024_all[480:]]

    # Save raw hardware counts and bitstrings for archival deposit
    raw_archive_path = os.path.join(OUTPUT_DIR, "hardware_raw_counts.json")
    with open(raw_archive_path, "w") as f:
        json.dump({
            "counts_readout": counts_readout,
            "counts_id_init": counts_id_init,
            "counts_id_final": counts_id_final,
            "counts_h4": counts_h4,
            "counts_h1": counts_h1,
            "counts_h3": counts_h3
        }, f)
    print(f"  Saved raw counts archive to {raw_archive_path}")

    # 2. Reconstruct Data & Compact Model
    print("\n[2/7] Reconstructing GBSG2 compact models and test patients...", flush=True)
    X_raw, time_g, event_g, comp = com.get_dataset("gbsg2")
    n_train = 200
    X_tr = comp[:n_train]
    time_tr = time_g[:n_train]
    event_tr = event_g[:n_train]
    
    X_heldout = comp[n_train:]
    time_heldout = time_g[n_train:]
    event_heldout = event_g[n_train:]
    
    scaler = MinMaxScaler((-np.pi, np.pi))
    X_tr_norm = scaler.fit_transform(X_tr)
    X_heldout_norm = scaler.transform(X_heldout)
    
    y_tr = -np.log(np.clip(time_tr, 1e-5, None))
    y_tr = (y_tr - np.mean(y_tr)) / (np.std(y_tr) + 1e-8)
    
    km10 = KMeans(n_clusters=10, random_state=42, n_init=10).fit(X_tr_norm)
    centers10 = km10.cluster_centers_
    anchor_indices = []
    for c in centers10:
        dists = np.sum((X_tr_norm - c)**2, axis=1)
        for idx in np.argsort(dists):
            if idx not in anchor_indices:
                anchor_indices.append(int(idx))
                break
    anchors = X_tr_norm[anchor_indices]
    
    km2 = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_tr_norm)
    background = km2.cluster_centers_
    
    beta = 0.25
    lam = 0.1
    
    feature_maps = {
        "Z": ZFeatureMap(3, reps=2),
        "ZZ-lin": ZZFeatureMap(3, reps=1, entanglement="linear"),
        "ZZ-full": ZZFeatureMap(3, reps=2, entanglement="full")
    }
    
    models = {}
    for map_name, fm in feature_maps.items():
        S_tr = com.compute_statevectors(beta * X_tr_norm, fm)
        S_anc = com.compute_statevectors(beta * anchors, fm)
        S_heldout = com.compute_statevectors(beta * X_heldout_norm, fm)
        
        K_TA = np.abs(S_tr @ S_anc.conj().T) ** 2
        K_AA = np.abs(S_anc @ S_anc.conj().T) ** 2
        K_heldout_A = np.abs(S_heldout @ S_anc.conj().T) ** 2
        
        alpha_prime = np.linalg.solve(K_TA.T @ K_TA + lam * K_AA, K_TA.T @ y_tr)
        r_heldout = K_heldout_A @ alpha_prime
        c_index = concordance_index_censored(event_heldout.astype(bool), time_heldout, r_heldout)[0]
        norm1 = float(np.sum(np.abs(alpha_prime)))
        norm2 = float(np.sqrt(np.sum(alpha_prime**2)))
        
        models[map_name] = {
            "alpha": alpha_prime,
            "c_index": float(c_index),
            "norm1": norm1,
            "norm2": norm2,
            "r_heldout": r_heldout
        }
        
    r_ref = models["Z"]["r_heldout"]
    q = pd.qcut(r_ref, q=4, labels=[0, 1, 2, 3])
    rng = np.random.RandomState(42)
    selected_test_idx = []
    for quartile in range(4):
        cand = np.where(q == quartile)[0]
        chosen = rng.choice(cand, size=4, replace=False)
        selected_test_idx.extend(chosen)
    selected_test_idx = np.array(selected_test_idx)
    test_patients = X_heldout_norm[selected_test_idx]
    
    idx_min_risk = int(np.argmin(r_ref[selected_test_idx]))
    idx_max_risk = int(np.argmax(r_ref[selected_test_idx]))
    x_low = test_patients[idx_min_risk]
    x_high = test_patients[idx_max_risk]

    # Reconstruct Metadata
    h1_metadata = []
    for p_idx in range(16):
        xt = test_patients[p_idx]
        for a_idx in range(10):
            xa = anchors[a_idx]
            for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
                h1_metadata.append({
                    "map": map_name,
                    "patient_idx": p_idx,
                    "anchor_idx": a_idx,
                    "xt": xt.tolist(),
                    "xa": xa.tolist()
                })
                
    non_empty_proper_subsets = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, 0, 1), (0, 1, 1)
    ]
    h3_metadata = []
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        for b_idx, b in enumerate(background):
            for a_idx, xa in enumerate(anchors):
                h3_metadata.append({
                    "type": "empty",
                    "map": map_name,
                    "bg_idx": b_idx,
                    "anchor_idx": a_idx
                })
    h3_targets = [("low", x_low, idx_min_risk), ("high", x_high, idx_max_risk)]
    for target_label, xt, p_idx in h3_targets:
        for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
            for s_tuple in non_empty_proper_subsets:
                for b_idx, b in enumerate(background):
                    for a_idx, xa in enumerate(anchors):
                        h3_metadata.append({
                            "type": "hybrid",
                            "target_label": target_label,
                            "patient_idx": p_idx,
                            "map": map_name,
                            "subset": s_tuple,
                            "bg_idx": b_idx,
                            "anchor_idx": a_idx
                        })

    h4_metadata = []
    for m in [3, 4, 5, 6]:
        for pt_idx in range(5):
            h4_metadata.append({"m": m, "map": "Z", "pt_idx": pt_idx})
            h4_metadata.append({"m": m, "map": "ZZ-full", "pt_idx": pt_idx})

    # Transpilation stats
    pm3 = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=LAYOUTS[3], seed_transpiler=1234)
    pm4 = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=LAYOUTS[4], seed_transpiler=1234)
    pm5 = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=LAYOUTS[5], seed_transpiler=1234)
    pm6 = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=LAYOUTS[6], seed_transpiler=1234)
    pms = {3: pm3, 4: pm4, 5: pm5, 6: pm6}
    
    transpile_stats = {}
    for map_name, fm in feature_maps.items():
        qc = build_compute_uncompute_circuit(beta * test_patients[0], beta * anchors[0], fm, 3)
        isa_c = pm3.run(qc)
        ops = isa_c.count_ops()
        cz_count = ops.get("cz", 0) + ops.get("cx", 0) + ops.get("ecr", 0)
        transpile_stats[map_name] = {
            "two_qubit_gates": int(cz_count),
            "depth": int(isa_c.depth()),
            "operations": dict(ops)
        }

    # 3. Noisy Simulator Baseline (AerSimulator)
    print("\n[3/7] Running AerSimulator.from_backend baseline on H1 circuits...", flush=True)
    nm = NoiseModel.from_backend(backend)
    aer_sim = AerSimulator(noise_model=nm)
    
    isa_h1 = []
    for meta in h1_metadata:
        qc = build_compute_uncompute_circuit(beta * np.array(meta["xt"]), beta * np.array(meta["xa"]), feature_maps[meta["map"]], 3)
        isa_h1.append(pm3.run(qc))
        
    print(f"  Simulating {len(isa_h1)} circuits on AerSimulator...")
    aer_h1_results = aer_sim.run(isa_h1, shots=1024).result()
    aer_h1_counts = [aer_h1_results.get_counts(i) for i in range(len(isa_h1))]
    print("  Aer simulation finished.")

    # 4. H0: Readout Calibration, Identity Fidelities, Depolarising Factor a
    print("\n[4/7] Processing H0 Calibration & Noise Floor...", flush=True)
    M_confusion = build_confusion_matrix(counts_readout, n_qubits=3)
    
    id_map_order = ["Z"]*5 + ["ZZ-lin"]*5 + ["ZZ-full"]*5
    h0_results = {}
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        map_indices = [i for i, m in enumerate(id_map_order) if m == map_name]
        
        raw_p0_init = [counts_id_init[i].get("000", 0) / 4096.0 for i in map_indices]
        mit_p0_init = [mitigate_counts_nnls(counts_id_init[i], M_confusion, 3)[0] for i in map_indices]
        
        raw_p0_final = [counts_id_final[i].get("000", 0) / 4096.0 for i in map_indices]
        mit_p0_final = [mitigate_counts_nnls(counts_id_final[i], M_confusion, 3)[0] for i in map_indices]
        
        p0_raw_mean = float(np.mean(raw_p0_init))
        p0_mit_mean = float(np.mean(mit_p0_init))
        p0_drift_raw = float(np.mean(raw_p0_final))
        p0_drift_mit = float(np.mean(mit_p0_final))
        
        a_depol = float(np.clip((8.0 * p0_mit_mean - 1.0) / 7.0, 0.0, 1.0))
        
        h0_results[map_name] = {
            "p0_raw": p0_raw_mean,
            "p0_mit": p0_mit_mean,
            "drift_p0_raw": p0_drift_raw,
            "drift_p0_mit": p0_drift_mit,
            "drift_delta": float(p0_drift_mit - p0_mit_mean),
            "a_depol": a_depol,
            "two_qubit_gates": transpile_stats[map_name]["two_qubit_gates"],
            "depth": transpile_stats[map_name]["depth"]
        }
        print(f"  H0 {map_name:7s}: P0_raw = {p0_raw_mean:.4f}, P0_mit = {p0_mit_mean:.4f}, a = {a_depol:.4f}, drift delta = {p0_drift_mit - p0_mit_mean:+.4f}")

    # 5. H1: Kernel Fidelity & Rescaling
    print("\n[5/7] Processing H1 Kernel-Entry Fidelity & Rescaling...", flush=True)
    h1_results = {}
    K_grids_exact = {m: np.zeros((16, 10)) for m in ["Z", "ZZ-lin", "ZZ-full"]}
    K_grids_raw = {m: np.zeros((16, 10)) for m in ["Z", "ZZ-lin", "ZZ-full"]}
    K_grids_mit = {m: np.zeros((16, 10)) for m in ["Z", "ZZ-lin", "ZZ-full"]}
    K_grids_depol = {m: np.zeros((16, 10)) for m in ["Z", "ZZ-lin", "ZZ-full"]}
    K_grids_aer = {m: np.zeros((16, 10)) for m in ["Z", "ZZ-lin", "ZZ-full"]}
    
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        a_map = h0_results[map_name]["a_depol"]
        map_indices = [i for i, m in enumerate(h1_metadata) if m["map"] == map_name]
        
        K_exact_list, K_raw_list, K_mit_list, K_depol_list, K_aer_list = [], [], [], [], []
        patient_id_list = []
        batch_sds = []
        
        fm = feature_maps[map_name]
        for idx in map_indices:
            meta = h1_metadata[idx]
            p_idx = meta["patient_idx"]
            a_idx = meta["anchor_idx"]
            xt = np.array(meta["xt"])
            xa = np.array(meta["xa"])
            
            sv1 = Statevector.from_instruction(fm.assign_parameters(beta * xt))
            sv2 = Statevector.from_instruction(fm.assign_parameters(beta * xa))
            k_ex = float(np.abs(sv1.data.conj() @ sv2.data) ** 2)
            
            cnt = counts_h1[idx]
            k_raw = cnt.get("000", 0) / 1024.0
            
            p_mit = mitigate_counts_nnls(cnt, M_confusion, 3)
            k_mit = float(p_mit[0])
            
            k_depol = float(np.clip((k_mit - (1.0 - a_map) / 8.0) / (a_map + 1e-12), 0.0, 1.0))
            
            cnt_aer = aer_h1_counts[idx]
            k_aer = cnt_aer.get("000", 0) / 1024.0
            
            bstrings = bitstrings_h1[idx]
            batch_k = []
            for b_i in range(8):
                b_chunk = bstrings[b_i*128:(b_i+1)*128]
                c000 = sum(1 for bs in b_chunk if bs == "000")
                batch_k.append(c000 / 128.0)
            batch_sds.append(np.std(batch_k))
            
            K_grids_exact[map_name][p_idx, a_idx] = k_ex
            K_grids_raw[map_name][p_idx, a_idx] = k_raw
            K_grids_mit[map_name][p_idx, a_idx] = k_mit
            K_grids_depol[map_name][p_idx, a_idx] = k_depol
            K_grids_aer[map_name][p_idx, a_idx] = k_aer
            
            K_exact_list.append(k_ex)
            K_raw_list.append(k_raw)
            K_mit_list.append(k_mit)
            K_depol_list.append(k_depol)
            K_aer_list.append(k_aer)
            patient_id_list.append(p_idx)
            
        K_ex_arr = np.array(K_exact_list)
        K_raw_arr = np.array(K_raw_list)
        K_mit_arr = np.array(K_mit_list)
        K_depol_arr = np.array(K_depol_list)
        K_aer_arr = np.array(K_aer_list)
        p_ids = np.array(patient_id_list)
        
        stats_raw = cluster_bootstrap_kernel_rmse_bias(K_raw_arr, K_ex_arr, p_ids)
        stats_mit = cluster_bootstrap_kernel_rmse_bias(K_mit_arr, K_ex_arr, p_ids)
        stats_depol = cluster_bootstrap_kernel_rmse_bias(K_depol_arr, K_ex_arr, p_ids)
        stats_aer = cluster_bootstrap_kernel_rmse_bias(K_aer_arr, K_ex_arr, p_ids)
        
        shot_sd_emp = float(np.mean(batch_sds))
        shot_sd_theo = float(np.mean(np.sqrt(K_ex_arr * (1.0 - K_ex_arr) / 128.0)))
        
        h1_results[map_name] = {
            "raw": stats_raw,
            "mitigated": stats_mit,
            "depol_corrected": stats_depol,
            "noisy_sim": stats_aer,
            "shot_noise_sd_emp": shot_sd_emp,
            "shot_noise_sd_theo": shot_sd_theo,
            "K_exact": K_ex_arr.tolist(),
            "K_raw": K_raw_arr.tolist(),
            "K_mit": K_mit_arr.tolist(),
            "K_depol": K_depol_arr.tolist()
        }
        print(f"  H1 {map_name:7s}:")
        print(f"    Raw RMSE = {stats_raw['rmse_mean']:.4f} [CI: {stats_raw['rmse_ci'][0]:.4f}, {stats_raw['rmse_ci'][1]:.4f}], Slope = {stats_raw['slope_mean']:.4f}")
        print(f"    Mit RMSE = {stats_mit['rmse_mean']:.4f} [CI: {stats_mit['rmse_ci'][0]:.4f}, {stats_mit['rmse_ci'][1]:.4f}], Slope = {stats_mit['slope_mean']:.4f}")
        print(f"    Dep RMSE = {stats_depol['rmse_mean']:.4f} [CI: {stats_depol['rmse_ci'][0]:.4f}, {stats_depol['rmse_ci'][1]:.4f}], Slope = {stats_depol['slope_mean']:.4f}")
        print(f"    Aer RMSE = {stats_aer['rmse_mean']:.4f}, Shot SD emp = {shot_sd_emp:.4f} vs theo = {shot_sd_theo:.4f}")

    # 6. H2: Risk-Ranking Agreement
    print("\n[6/7] Processing H2 Risk-Ranking Agreement...", flush=True)
    h2_results = {}
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        alpha = models[map_name]["alpha"]
        r_sim = K_grids_exact[map_name] @ alpha
        r_raw = K_grids_raw[map_name] @ alpha
        r_mit = K_grids_mit[map_name] @ alpha
        r_depol = K_grids_depol[map_name] @ alpha
        
        stats_raw_rank = bootstrap_risk_ranking(r_raw, r_sim)
        stats_mit_rank = bootstrap_risk_ranking(r_mit, r_sim)
        stats_depol_rank = bootstrap_risk_ranking(r_depol, r_sim)
        
        q_sim = pd.qcut(r_sim, q=4, labels=[0, 1, 2, 3])
        q_mit = pd.qcut(r_mit, q=4, labels=[0, 1, 2, 3])
        quartile_agreement = float(np.mean(q_sim == q_mit))
        
        h2_results[map_name] = {
            "raw_rank": stats_raw_rank,
            "mit_rank": stats_mit_rank,
            "depol_rank": stats_depol_rank,
            "quartile_agreement": quartile_agreement,
            "r_sim": r_sim.tolist(),
            "r_raw": r_raw.tolist(),
            "r_mit": r_mit.tolist(),
            "r_depol": r_depol.tolist()
        }
        print(f"  H2 {map_name:7s}: Spearman = {stats_mit_rank['spearman_point']:.4f} [CI: {stats_mit_rank['spearman_ci'][0]:.4f}, {stats_mit_rank['spearman_ci'][1]:.4f}], Kendall = {stats_mit_rank['kendall_point']:.4f}, Affine slope = {stats_mit_rank['affine_slope']:.4f} (predicted a = {h0_results[map_name]['a_depol']:.4f})")

    # 7. H3: Shapley Attributions
    print("\n[7/7] Processing H3 Shapley Attributions & H4 Qubit Scaling...", flush=True)
    sim_shapleys = {}
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        fm = feature_maps[map_name]
        alpha = models[map_name]["alpha"]
        phi_low, v_empty_low, _ = com.exact_kernel_shapley(x_low, anchors, alpha, fm, background, bandwidth=beta)
        phi_high, v_empty_high, _ = com.exact_kernel_shapley(x_high, anchors, alpha, fm, background, bandwidth=beta)
        sim_shapleys[map_name] = {
            "low": {"phi": phi_low, "v_empty": v_empty_low},
            "high": {"phi": phi_high, "v_empty": v_empty_high}
        }
        
    h3_results = {}
    for map_name in ["Z", "ZZ-lin", "ZZ-full"]:
        alpha = models[map_name]["alpha"]
        a_map = h0_results[map_name]["a_depol"]
        
        empty_indices = [i for i, m in enumerate(h3_metadata) if m["type"] == "empty" and m["map"] == map_name]
        K_empty_raw = np.zeros((2, 10))
        K_empty_mit = np.zeros((2, 10))
        for idx in empty_indices:
            meta = h3_metadata[idx]
            b_idx = meta["bg_idx"]
            a_idx = meta["anchor_idx"]
            cnt = counts_h3[idx]
            k_raw = cnt.get("000", 0) / 1024.0
            p_mit = mitigate_counts_nnls(cnt, M_confusion, 3)
            k_mit = float(p_mit[0])
            K_empty_raw[b_idx, a_idx] = k_raw
            K_empty_mit[b_idx, a_idx] = k_mit
            
        v_empty_raw = float(np.mean(K_empty_raw @ alpha))
        v_empty_mit = float(np.mean(K_empty_mit @ alpha))
        
        patient_results = {}
        for target_label, xt, p_idx in [("low", x_low, idx_min_risk), ("high", x_high, idx_max_risk)]:
            k_full_raw = K_grids_raw[map_name][p_idx]
            k_full_mit = K_grids_mit[map_name][p_idx]
            v_full_raw = float(k_full_raw @ alpha)
            v_full_mit = float(k_full_mit @ alpha)
            
            v_dict_raw = {(0, 0, 0): v_empty_raw, (1, 1, 1): v_full_raw}
            v_dict_mit = {(0, 0, 0): v_empty_mit, (1, 1, 1): v_full_mit}
            v_dict_batches = [{(0, 0, 0): v_empty_mit, (1, 1, 1): v_full_mit} for _ in range(8)]
            
            for s_tuple in non_empty_proper_subsets:
                subset_indices = [i for i, m in enumerate(h3_metadata) 
                                  if m["type"] == "hybrid" and m["target_label"] == target_label 
                                  and m["map"] == map_name and m["subset"] == s_tuple]
                
                K_sub_raw = np.zeros((2, 10))
                K_sub_mit = np.zeros((2, 10))
                K_sub_batches = [np.zeros((2, 10)) for _ in range(8)]
                
                for idx in subset_indices:
                    meta = h3_metadata[idx]
                    b_idx = meta["bg_idx"]
                    a_idx = meta["anchor_idx"]
                    cnt = counts_h3[idx]
                    k_raw = cnt.get("000", 0) / 1024.0
                    p_mit = mitigate_counts_nnls(cnt, M_confusion, 3)
                    k_mit = float(p_mit[0])
                    K_sub_raw[b_idx, a_idx] = k_raw
                    K_sub_mit[b_idx, a_idx] = k_mit
                    
                    bstrings = bitstrings_h3[idx]
                    for b_i in range(8):
                        b_chunk = bstrings[b_i*128:(b_i+1)*128]
                        c000 = sum(1 for bs in b_chunk if bs == "000")
                        K_sub_batches[b_i][b_idx, a_idx] = c000 / 128.0
                        
                v_dict_raw[s_tuple] = float(np.mean(K_sub_raw @ alpha))
                v_dict_mit[s_tuple] = float(np.mean(K_sub_mit @ alpha))
                for b_i in range(8):
                    v_dict_batches[b_i][s_tuple] = float(np.mean(K_sub_batches[b_i] @ alpha))
                    
            def calc_phi(v_d):
                phi = np.zeros(3)
                all_subsets = list(itertools.product([0, 1], repeat=3))
                for j in range(3):
                    for st in all_subsets:
                        if st[j] == 0:
                            s_sz = sum(st)
                            w = math.factorial(s_sz) * math.factorial(2 - s_sz) / 6.0
                            st_with_j = list(st)
                            st_with_j[j] = 1
                            phi[j] += w * (v_d[tuple(st_with_j)] - v_d[st])
                return phi
                
            phi_raw = calc_phi(v_dict_raw)
            phi_mit = calc_phi(v_dict_mit)
            phi_rescaled = phi_mit / (a_map + 1e-12)
            
            phi_batches = [calc_phi(vb) for vb in v_dict_batches]
            phi_sd_emp = np.std(phi_batches, axis=0)
            
            eff_res_mit = float(abs(np.sum(phi_mit) - (v_full_mit - v_empty_mit)))
            phi_sim = sim_shapleys[map_name][target_label]["phi"]
            
            tau_point = float(stats.kendalltau(phi_mit, phi_sim).statistic)
            top1_match = bool(np.argmax(np.abs(phi_mit)) == np.argmax(np.abs(phi_sim)))
            prop3c_bound = float((1.0 / 3.0) * models[map_name]["norm2"] / np.sqrt(128.0))
            
            patient_results[target_label] = {
                "phi_sim": phi_sim.tolist(),
                "phi_raw": phi_raw.tolist(),
                "phi_mit": phi_mit.tolist(),
                "phi_rescaled": phi_rescaled.tolist(),
                "eff_res_mit": eff_res_mit,
                "kendall_tau": tau_point,
                "top1_match": top1_match,
                "phi_sd_emp": phi_sd_emp.tolist(),
                "prop3c_bound": prop3c_bound,
                "bound_satisfied": bool(np.all(phi_sd_emp <= prop3c_bound + 1e-6))
            }
            
        all_phi_sim = np.concatenate([patient_results["low"]["phi_sim"], patient_results["high"]["phi_sim"]])
        all_phi_mit = np.concatenate([patient_results["low"]["phi_mit"], patient_results["high"]["phi_mit"]])
        all_phi_raw = np.concatenate([patient_results["low"]["phi_raw"], patient_results["high"]["phi_raw"]])
        
        slope_through_origin = float(np.sum(all_phi_sim * all_phi_mit) / (np.sum(all_phi_sim**2) + 1e-12))
        slope_raw = float(np.sum(all_phi_sim * all_phi_raw) / (np.sum(all_phi_sim**2) + 1e-12))
        top1_total = sum(1 for tl in ["low", "high"] if patient_results[tl]["top1_match"])
        
        h3_results[map_name] = {
            "patients": patient_results,
            "slope_through_origin": slope_through_origin,
            "slope_raw": slope_raw,
            "predicted_a": a_map,
            "top1_agreement": f"{top1_total}/2"
        }
        print(f"  H3 {map_name:7s}: Slope on sim = {slope_through_origin:.4f} (predicted a = {a_map:.4f}), Top-1 match = {top1_total}/2, Eff residual = {patient_results['high']['eff_res_mit']:.2e}")

    # H4: Noise Floor vs Qubit Count
    h4_results = {}
    for m in [3, 4, 5, 6]:
        h4_results[f"m_{m}"] = {}
        for map_name in ["Z", "ZZ-full"]:
            sub_indices = [i for i, meta in enumerate(h4_metadata) if meta["m"] == m and meta["map"] == map_name]
            p0_vals = [counts_h4[idx].get("0" * m, 0) / 2048.0 for idx in sub_indices]
            p0_mean = float(np.mean(p0_vals))
            
            layout_m = LAYOUTS[m]
            ro_fidelity = 1.0
            for q in layout_m:
                prop = backend.target["measure"].get((q,))
                err = prop.error if (prop and prop.error is not None) else 0.01
                ro_fidelity *= (1.0 - err)
            p0_mit = float(np.clip(p0_mean / ro_fidelity, 0.0, 1.0))
            
            # Count 2Q gates
            pts_m = np.zeros((1, m))
            fm_m = ZFeatureMap(m, reps=2) if map_name == "Z" else ZZFeatureMap(m, reps=2, entanglement="full")
            qc_m = build_compute_uncompute_circuit(beta * pts_m[0], beta * pts_m[0], fm_m, m)
            isa_m = pms[m].run(qc_m)
            ops = isa_m.count_ops()
            cz_cnt = ops.get("cz", 0) + ops.get("cx", 0) + ops.get("ecr", 0)
            
            h4_results[f"m_{m}"][map_name] = {
                "p0_raw": p0_mean,
                "p0_mit": p0_mit,
                "noise_floor_2_minus_m": 2.0 ** (-m),
                "two_qubit_gates": int(cz_cnt),
                "depth": int(isa_m.depth())
            }
            print(f"  H4 m={m} {map_name:7s}: P0_mit = {p0_mit:.4f} (floor 2^-{m} = {2.0**(-m):.4f}), 2Q gates = {cz_cnt}, depth = {isa_m.depth()}")

    # Save summary
    summary_data = {
        "backend": {
            "name": backend.name,
            "processor_family": "Heron",
            "processor_revision": "2",
            "num_qubits": backend.num_qubits,
            "layouts": LAYOUTS,
            "qiskit_version": qiskit.__version__,
            "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "job_ids": JOB_IDS
        },
        "compact_models": {
            map_name: {
                "c_index": models[map_name]["c_index"],
                "norm1": models[map_name]["norm1"],
                "norm2": models[map_name]["norm2"],
                "alpha": models[map_name]["alpha"].tolist()
            } for map_name in ["Z", "ZZ-lin", "ZZ-full"]
        },
        "anchors": anchors.tolist(),
        "background": background.tolist(),
        "selected_test_idx": selected_test_idx.tolist(),
        "h0_calibration": h0_results,
        "h1_kernel_fidelity": h1_results,
        "h2_risk_ranking": h2_results,
        "h3_shapley_attributions": h3_results,
        "h4_qubit_scaling": h4_results,
        "total_analysis_time_seconds": time.time() - t_start
    }
    
    summary_json_path = os.path.join(OUTPUT_DIR, "hardware_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSaved raw summary to {summary_json_path}")
    
    res_summary_path = os.path.join(RESULTS_DIR, "hardware_summary.json")
    with open(res_summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Saved results summary to {res_summary_path}")
    print(f"Total analysis time: {time.time() - t_start:.2f}s")

if __name__ == "__main__":
    main()
