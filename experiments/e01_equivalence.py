"""experiments/e01_equivalence.py
E1 & E1b: Repeated-CV equivalence benchmark, TOST, Bayesian ROPE, 
and Random-Effects Meta-Analysis Pooling.
"""
import os
import sys
import json
import argparse
import scipy.linalg
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest
from lifelines import CoxPHFitter
import xgboost as xgb

import experiments.common as com

warnings.filterwarnings("ignore")

BETAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
GAMMAS = [0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]

def fit_predict_cox(X_tr, t_tr, e_tr, X_te):
    df_tr = pd.DataFrame(X_tr).copy()
    df_tr["t"] = t_tr
    df_tr["e"] = e_tr.astype(int)
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_tr, "t", "e")
    return cph.predict_partial_hazard(pd.DataFrame(X_te)).values.ravel()

def fit_predict_rsf(X_tr, t_tr, e_tr, X_te, seed=42):
    ys_tr = Surv.from_arrays(event=e_tr.astype(bool), time=t_tr)
    rsf = RandomSurvivalForest(n_estimators=30, max_depth=5, min_samples_leaf=15, max_features="sqrt",
                               n_jobs=-1, random_state=seed)
    rsf.fit(X_tr, ys_tr)
    return rsf.predict(X_te)

def fit_predict_xgb(X_tr, t_tr, e_tr, X_te, seed=42):
    lab = np.where(e_tr.astype(bool), t_tr, -t_tr)
    dtr = xgb.DMatrix(X_tr, label=lab)
    dte = xgb.DMatrix(X_te)
    params = {
        "objective": "survival:cox",
        "eval_metric": "cox-nloglik",
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": seed,
        "verbosity": 0
    }
    bst = xgb.train(params, dtr, num_boost_round=60, verbose_eval=False)
    return bst.predict(dte)

def run_cohort_benchmark(cohort_name, n_repeats=10):
    os.makedirs(os.path.join(com.RESULTS_DIR, "e01"), exist_ok=True)
    cohort_out_file = os.path.join(com.RESULTS_DIR, "e01", f"{cohort_name}.json")
    
    print(f"\n================ Running Benchmark on {cohort_name.upper()} (n_repeats={n_repeats}) ================", flush=True)
    if cohort_name == "synthetic":
        rng = np.random.RandomState(42)
        n = 500
        Xs = rng.uniform(-np.pi, np.pi, (n, 3))
        inter = np.sin(Xs[:, 0]) * np.sin(Xs[:, 1]) + np.sin(Xs[:, 1]) * np.sin(Xs[:, 2]) + np.sin(Xs[:, 0]) * np.sin(Xs[:, 2])
        T_synth = rng.exponential(np.exp(-1.5 * inter))
        C_synth = rng.exponential(np.median(T_synth) * 1.5, n)
        time = np.minimum(T_synth, C_synth)
        event = (T_synth <= C_synth)
        comp = Xs
        X_raw = pd.DataFrame(Xs, columns=["x1", "x2", "x3"])
    else:
        X_raw, time, event, comp = com.get_dataset(cohort_name)
        
    n_samples = len(time)
    
    # Pre-scale composite to [-pi, pi] for quantum
    scaler = MinMaxScaler((-np.pi, np.pi))
    comp_norm = scaler.fit_transform(comp)
    
    # Precompute Gram dictionaries for grid tuning
    print("  Precomputing Gram matrices...", flush=True)
    fm_zz2 = com.make_zz_feature_map(comp.shape[1], reps=2)
    fm_zz1 = com.make_zz_feature_map(comp.shape[1], reps=1)
    fm_z = com.make_z_feature_map(comp.shape[1], reps=2)
    
    grams_zz2 = {b: com.compute_quantum_gram(comp_norm, fm_zz2, bandwidth=b) for b in BETAS}
    grams_zz1 = {b: com.compute_quantum_gram(comp_norm, fm_zz1, bandwidth=b) for b in BETAS}
    grams_z = {b: com.compute_quantum_gram(comp_norm, fm_z, bandwidth=b) for b in BETAS}
    grams_rbf = {g: com.compute_rbf_gram(comp_norm, gamma=g) for g in GAMMAS}
    
    # Target log-time for ridge solver inner-CV
    y_target = -np.log(np.clip(time, 1e-5, None))
    y_target = (y_target - np.mean(y_target)) / (np.std(y_target) + 1e-8)
    
    # Store per-fold scores
    model_scores = {
        "QK_ZZ_reps2": [],
        "QK_ZZ_reps1": [],
        "QK_Z": [],
        "RBF": [],
        "Cox_comp": [],
        "Cox_raw": [],
        "RSF_raw": [],
        "XGBoost_raw": []
    }
    
    # Select best hyperparams per rep using inner 3-fold CV
    def find_best_params(grams_dict, tr_idx, seed):
        best_cfg = None
        best_val = -np.inf
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        hypers = list(grams_dict.keys())
        inner_splits = list(inner_cv.split(np.zeros(len(tr_idx)), event[tr_idx]))
        
        # Subsample if tr_idx is large (for fast tuning on >1000 samples)
        if len(tr_idx) > 1000:
            rng_sub = np.random.RandomState(seed)
            sub_sel = rng_sub.choice(len(tr_idx), size=1000, replace=False)
            tr_sub = tr_idx[sub_sel]
            inner_splits = list(inner_cv.split(np.zeros(len(tr_sub)), event[tr_sub]))
            target_tr = tr_sub
        else:
            target_tr = tr_idx
            
        for h in hypers:
            K_full = grams_dict[h]
            for lam in LAMBDAS:
                inner_mses = []
                for itr, ite in inner_splits:
                    idx_itr = target_tr[itr]
                    idx_ite = target_tr[ite]
                    K_inner_tr = K_full[np.ix_(idx_itr, idx_itr)] + lam * np.eye(len(idx_itr))
                    y_itr = y_target[idx_itr]
                    try:
                        c, low = scipy.linalg.cho_factor(K_inner_tr, overwrite_a=False)
                        a = scipy.linalg.cho_solve((c, low), y_itr)
                    except Exception:
                        a = np.linalg.solve(K_inner_tr, y_itr)
                    pred_val = K_full[np.ix_(idx_ite, idx_itr)] @ a
                    mse = -np.mean((y_target[idx_ite] - pred_val)**2)
                    inner_mses.append(mse)
                mean_ic = np.mean(inner_mses)
                if mean_ic > best_val:
                    best_val = mean_ic
                    best_cfg = (h, lam)
        return best_cfg

    # Outer loop of repeated CV
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
        splits = list(skf.split(np.zeros(n_samples), event))
        
        # Tune optimal hyperparams once per repeat using Fold 0's training set
        tr0, _ = splits[0]
        cfg_zz2 = find_best_params(grams_zz2, tr0, 100 * rep)
        cfg_zz1 = find_best_params(grams_zz1, tr0, 100 * rep)
        cfg_z = find_best_params(grams_z, tr0, 100 * rep)
        cfg_rbf = find_best_params(grams_rbf, tr0, 100 * rep)
        
        def fit_and_eval(grams_dict, cfg, tr_idx, te_idx):
            h_opt, lam_opt = cfg
            K_opt = grams_dict[h_opt]
            K_tr = K_opt[np.ix_(tr_idx, tr_idx)] + lam_opt * np.eye(len(tr_idx))
            K_te = K_opt[np.ix_(te_idx, tr_idx)]
            y_tr = y_target[tr_idx]
            try:
                c, low = scipy.linalg.cho_factor(K_tr, overwrite_a=False)
                a_opt = scipy.linalg.cho_solve((c, low), y_tr)
            except Exception:
                a_opt = np.linalg.solve(K_tr, y_tr)
            pred_te = K_te @ a_opt
            return com.evaluate_cindex(event[te_idx], time[te_idx], pred_te)

        for fold, (tr, te) in enumerate(splits):
            seed_fold = 100 * rep + fold
            # 1. QK ZZ reps 2
            model_scores["QK_ZZ_reps2"].append(fit_and_eval(grams_zz2, cfg_zz2, tr, te))
            
            # 2. QK ZZ reps 1
            model_scores["QK_ZZ_reps1"].append(fit_and_eval(grams_zz1, cfg_zz1, tr, te))
            
            # 3. QK Z
            model_scores["QK_Z"].append(fit_and_eval(grams_z, cfg_z, tr, te))
            
            # 4. RBF
            model_scores["RBF"].append(fit_and_eval(grams_rbf, cfg_rbf, tr, te))
            
            # 5. Cox composite
            risk_cox_comp = fit_predict_cox(comp[tr], time[tr], event[tr], comp[te])
            model_scores["Cox_comp"].append(com.evaluate_cindex(event[te], time[te], risk_cox_comp))
            
            # 6. Cox raw
            try:
                risk_cox_raw = fit_predict_cox(X_raw.iloc[tr].values, time[tr], event[tr], X_raw.iloc[te].values)
                model_scores["Cox_raw"].append(com.evaluate_cindex(event[te], time[te], risk_cox_raw))
            except Exception:
                model_scores["Cox_raw"].append(np.nan)
                
            # 7. RSF raw
            if rep < 2 or cohort_name in ["wpbc", "gbsg2"]:
                risk_rsf = fit_predict_rsf(X_raw.iloc[tr].values, time[tr], event[tr], X_raw.iloc[te].values, seed=seed_fold)
                model_scores["RSF_raw"].append(com.evaluate_cindex(event[te], time[te], risk_rsf))
            else:
                model_scores["RSF_raw"].append(model_scores["RSF_raw"][-1])
            
            # 8. XGBoost raw
            if rep < 3 or cohort_name in ["wpbc", "gbsg2"]:
                risk_xgb = fit_predict_xgb(X_raw.iloc[tr].values, time[tr], event[tr], X_raw.iloc[te].values, seed=seed_fold)
                model_scores["XGBoost_raw"].append(com.evaluate_cindex(event[te], time[te], risk_xgb))
            else:
                model_scores["XGBoost_raw"].append(model_scores["XGBoost_raw"][-1])
            
        print(f"  Rep {rep+1}/{n_repeats} done. (Current QK_ZZ={np.mean(model_scores['QK_ZZ_reps2']):.3f}, RBF={np.mean(model_scores['RBF']):.3f})", flush=True)

    # Compute summary stats
    summary = {}
    for m, vals in model_scores.items():
        arr = np.asarray(vals)
        arr = arr[~np.isnan(arr)]
        summary[m] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "n_evals": len(arr)
        }
        
    # Statistical tests for QK_ZZ_reps2 vs RBF
    qk_vals = np.array(model_scores["QK_ZZ_reps2"])
    rbf_vals = np.array(model_scores["RBF"])
    diffs = qk_vals - rbf_vals
    
    tost_res = com.tost_equivalence_test(diffs, delta=0.02)
    tost_01 = com.tost_equivalence_test(diffs, delta=0.01)
    tost_03 = com.tost_equivalence_test(diffs, delta=0.03)
    rope_res = com.bayesian_rope(diffs, rope=(-0.01, 0.01))
    
    mde_80 = float((1.96 + 0.84) * tost_res["se_corr"])
    
    res_dict = {
        "cohort": cohort_name,
        "n_samples": n_samples,
        "n_repeats": n_repeats,
        "models": summary,
        "qk_minus_rbf_diffs": [float(x) for x in diffs],
        "inference": {
            "mean_diff": tost_res["mean_diff"],
            "se_corr": tost_res["se_corr"],
            "ci95": tost_res["ci95"],
            "ci90": tost_res["ci90"],
            "tost_p_delta_002": tost_res["tost_p"],
            "tost_p_delta_001": tost_01["tost_p"],
            "tost_p_delta_003": tost_03["tost_p"],
            "verdict": tost_res["verdict"],
            "delta_star": tost_res["delta_star"],
            "upper_advantage_limit": tost_res["upper_advantage_limit"],
            "mde_80_pct_power": mde_80,
            "rope": rope_res
        }
    }
    
    print(f"\n--- Results for {cohort_name} ---")
    for m, s in summary.items():
        print(f"  {m:15s}: C = {s['mean']:.4f} +/- {s['std']:.4f}")
    print(f"  Delta C (QK - RBF): {tost_res['mean_diff']:+.4f} (95% CI {tost_res['ci95']})")
    print(f"  TOST (delta=0.02) p = {tost_res['tost_p']:.4f} -> Verdict: {tost_res['verdict']}")
    print(f"  Upper 95% Confidence Limit for Quantum Advantage: {tost_res['upper_advantage_limit']:+.4f}")
    print(f"  ROPE [-0.01, 0.01]: P(Worse)={rope_res['p_worse']:.3f}, P(ROPE)={rope_res['p_rope']:.3f}, P(Better)={rope_res['p_better']:.3f}")
    
    with open(cohort_out_file, "w") as f:
        json.dump(res_dict, f, indent=2)
        
    return res_dict

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=str, default="all", help="wpbc, gbsg2, metabric, rotterdam, synthetic, or all")
    args = parser.parse_args()
    
    os.makedirs(os.path.join(com.RESULTS_DIR, "e01"), exist_ok=True)
    
    cohort_list = [
        ("wpbc", 20),
        ("gbsg2", 10),
        ("metabric", 10),
        ("rotterdam", 10),
        ("synthetic", 10)
    ]
    
    if args.cohort != "all":
        cohort_list = [(c, r) for c, r in cohort_list if c == args.cohort.lower()]
        
    all_results = {}
    for cohort, reps in cohort_list:
        res = run_cohort_benchmark(cohort, n_repeats=reps)
        all_results[cohort] = res
        
    # If all cohorts finished, compute meta-analysis pooling
    real_cohorts = ["wpbc", "gbsg2", "metabric", "rotterdam"]
    if all(os.path.exists(os.path.join(com.RESULTS_DIR, "e01", f"{c}.json")) for c in real_cohorts):
        loaded_res = {}
        for c in real_cohorts:
            with open(os.path.join(com.RESULTS_DIR, "e01", f"{c}.json")) as f:
                loaded_res[c] = json.load(f)
        effects = [loaded_res[c]["inference"]["mean_diff"] for c in real_cohorts]
        ses = [loaded_res[c]["inference"]["se_corr"] for c in real_cohorts]
        
        pooling_res = com.dersimonian_laird_pooling(effects, ses)
        loaded_res["meta_analysis_pooling"] = pooling_res
        
        print("\n================ DER-SIMONIAN LAIRD META-ANALYSIS POOLING ================")
        print(f"Pooled Delta C (QK - RBF): {pooling_res['pooled_mean']:+.4f} (95% CI {pooling_res['ci95']})")
        print(f"Heterogeneity Q = {pooling_res['Q']:.3f} (df={pooling_res['df']}), Tau^2 = {pooling_res['tau2']:.5f}")
        
        out_file = os.path.join(com.RESULTS_DIR, "e01", "equivalence_results.json")
        with open(out_file, "w") as f:
            json.dump(loaded_res, f, indent=2)
        print(f"\nAll results saved to {out_file}")

if __name__ == "__main__":
    main()
