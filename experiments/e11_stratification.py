"""experiments/e11_stratification.py
E11: Corrected Kaplan-Meier Stratification for WPBC (R2.3 Fix & Fig. 9 Numbers).
Computes:
  - Exact Recurrence-Free Probability S(t) and Cumulative Recurrence 1 - S(t)
    at 60 months, 120 months, and last follow-up with 95% CIs.
  - Log-rank test p-value and Cox proportional hazard ratio (HR) with 95% CI.
  - Number-at-risk table.
  - Cross-validated out-of-fold stratification.
"""
import os
import sys
import json
import warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from sklearn.model_selection import StratifiedKFold

import experiments.common as com

warnings.filterwarnings("ignore")

def run_e11_experiment():
    print("\n================ E11: WPBC Stratification & Corrected KM (R2.3 Fix) ================", flush=True)
    X_raw, time, event, comp = com.load_wpbc()
    
    # 1. TAC scalar score = sum of the 3 components
    tac_scalar = comp.sum(axis=1)
    median_tac = float(np.median(tac_scalar))
    high_tac_mask = (tac_scalar > median_tac)
    
    # Kaplan-Meier Fitters
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    
    kmf_high.fit(time[high_tac_mask], event_observed=event[high_tac_mask], label="High TAC (> median)")
    kmf_low.fit(time[~high_tac_mask], event_observed=event[~high_tac_mask], label="Low TAC (<= median)")
    
    # Log-rank test
    lr_res = logrank_test(time[high_tac_mask], time[~high_tac_mask],
                          event_observed_A=event[high_tac_mask],
                          event_observed_B=event[~high_tac_mask])
    
    # Cox Hazard Ratio
    df_cox = pd.DataFrame({"high_tac": high_tac_mask.astype(int), "time": time, "event": event.astype(int)})
    cph = CoxPHFitter().fit(df_cox, "time", "event")
    hr = float(cph.hazard_ratios_["high_tac"])
    hr_ci95 = [float(np.exp(cph.confidence_intervals_.loc["high_tac", "95% lower-bound"])),
               float(np.exp(cph.confidence_intervals_.loc["high_tac", "95% upper-bound"]))]
    hr_p = float(cph.summary.loc["high_tac", "p"])
    
    # Horizons: 60m, 120m, last follow-up (max time)
    t_last = float(np.max(time))
    horizons = [60.0, 120.0, t_last]
    
    horizon_results = {}
    for h in horizons:
        # High TAC
        surv_h_high = float(kmf_high.predict(h))
        ci_high = kmf_high.confidence_interval_survival_function_
        idx_h = ci_high.index.asof(h)
        ci_h_high = [float(ci_high.loc[idx_h, "High TAC (> median)_lower_0.95"]),
                     float(ci_high.loc[idx_h, "High TAC (> median)_upper_0.95"])]
        
        # Low TAC
        surv_h_low = float(kmf_low.predict(h))
        ci_low = kmf_low.confidence_interval_survival_function_
        idx_l = ci_low.index.asof(h)
        ci_h_low = [float(ci_low.loc[idx_l, "Low TAC (<= median)_lower_0.95"]),
                    float(ci_low.loc[idx_l, "Low TAC (<= median)_upper_0.95"])]
        
        h_key = f"t_{int(h)}m" if h < 125 else "t_last"
        horizon_results[h_key] = {
            "time_months": h,
            "high_tac": {
                "recurrence_free_prob": round(surv_h_high, 4),
                "recurrence_free_ci95": [round(ci_h_high[0], 4), round(ci_h_high[1], 4)],
                "cumulative_recurrence_prob": round(1.0 - surv_h_high, 4)
            },
            "low_tac": {
                "recurrence_free_prob": round(surv_h_low, 4),
                "recurrence_free_ci95": [round(ci_h_low[0], 4), round(ci_h_low[1], 4)],
                "cumulative_recurrence_prob": round(1.0 - surv_h_low, 4)
            }
        }
        
    # At-risk counts
    timeline_risk = [0, 24, 48, 72, 96, 120]
    at_risk_high = [int(np.sum((time[high_tac_mask] >= t))) for t in timeline_risk]
    at_risk_low = [int(np.sum((time[~high_tac_mask] >= t))) for t in timeline_risk]
    
    # 2. Cross-validated split (fit median on train, evaluate on test)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_high_tac = np.empty(len(time), dtype=bool)
    for tr, te in skf.split(comp, event):
        med_tr = np.median(comp[tr].sum(axis=1))
        oof_high_tac[te] = (comp[te].sum(axis=1) > med_tr)
        
    lr_cv = logrank_test(time[oof_high_tac], time[~oof_high_tac],
                         event_observed_A=event[oof_high_tac],
                         event_observed_B=event[~oof_high_tac])
    
    summary = {
        "dataset": "WPBC",
        "n_samples": len(time),
        "n_events": int(event.sum()),
        "median_tac_threshold": median_tac,
        "logrank_test": {
            "test_statistic": float(lr_res.test_statistic),
            "p_value": float(lr_res.p_value),
            "p_value_formatted": f"{lr_res.p_value:.2e}"
        },
        "cox_hazard_ratio": {
            "hr": round(hr, 3),
            "hr_ci95": [round(hr_ci95[0], 3), round(hr_ci95[1], 3)],
            "p_value": round(hr_p, 4)
        },
        "horizons": horizon_results,
        "number_at_risk": {
            "time_months": timeline_risk,
            "high_tac": at_risk_high,
            "low_tac": at_risk_low
        },
        "cross_validated_stratification": {
            "logrank_p_value": float(lr_cv.p_value),
            "logrank_stat": float(lr_cv.test_statistic)
        }
    }
    
    print("\n--- Summary of Stratification Results ---")
    print(f"Log-rank p-value: {lr_res.p_value:.2e}")
    print(f"Cox HR: {hr:.2f} (95% CI [{hr_ci95[0]:.2f}, {hr_ci95[1]:.2f}], p={hr_p:.4f})")
    print(f"At Last Follow-up:")
    print(f"  High TAC: Recurrence-Free = {horizon_results['t_last']['high_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_last']['high_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"  Low TAC : Recurrence-Free = {horizon_results['t_last']['low_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_last']['low_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"At 60 Months:")
    print(f"  High TAC: Recurrence-Free = {horizon_results['t_60m']['high_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_60m']['high_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"  Low TAC : Recurrence-Free = {horizon_results['t_60m']['low_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_60m']['low_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"At 120 Months:")
    print(f"  High TAC: Recurrence-Free = {horizon_results['t_120m']['high_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_120m']['high_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"  Low TAC : Recurrence-Free = {horizon_results['t_120m']['low_tac']['recurrence_free_prob']:.2f} (Cum. Recurrence = {horizon_results['t_120m']['low_tac']['cumulative_recurrence_prob']:.2f})")
    print(f"CV Stratification Log-rank p-value: {lr_cv.p_value:.2e}")
    
    out_file = os.path.join(com.RESULTS_DIR, "e11", "stratification_summary.json")
    os.makedirs(os.path.join(com.RESULTS_DIR, "e11"), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved E11 results to {out_file}")
    return summary

if __name__ == "__main__":
    run_e11_experiment()
