"""experiments/e00_audit.py
E0: Audit and consistency verification across all cohorts, figures, and tables.
"""
import os
import sys
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
import experiments.common as com

def run_audit():
    os.makedirs(os.path.join(com.RESULTS_DIR, "e00"), exist_ok=True)
    out_file = os.path.join(com.RESULTS_DIR, "e00", "audit_summary.json")
    
    # 1. METABRIC Cohort Audit
    raw_metabric = np.load(os.path.join(com.DATA_DIR, "metabric_clean.npz"))
    raw_n = len(raw_metabric["T"])
    non_positive = np.sum(raw_metabric["T"] <= 0)
    analyzed_X, analyzed_T, analyzed_E, _ = com.load_metabric()
    analyzed_n = len(analyzed_T)
    metabric_events = int(analyzed_E.sum())
    metabric_event_rate = float(analyzed_E.mean() * 100)
    
    # Reverse Kaplan-Meier for median follow-up (censor indicator inverted)
    kmf_fup = KaplanMeierFitter()
    kmf_fup.fit(analyzed_T, event_observed=~analyzed_E)
    metabric_med_fup = float(kmf_fup.median_survival_time_)
    
    # 2. WPBC Audit
    wpbc_X, wpbc_T, wpbc_E, _ = com.load_wpbc()
    wpbc_n = len(wpbc_T)
    wpbc_events = int(wpbc_E.sum())
    wpbc_event_rate = float(wpbc_E.mean() * 100)
    kmf_fup.fit(wpbc_T, event_observed=~wpbc_E)
    wpbc_med_fup = float(kmf_fup.median_survival_time_)
    
    # 3. GBSG2 Audit
    gbsg_X, gbsg_T, gbsg_E, _ = com.load_gbsg2()
    gbsg_n = len(gbsg_T)
    gbsg_events = int(gbsg_E.sum())
    gbsg_event_rate = float(gbsg_E.mean() * 100)
    kmf_fup.fit(gbsg_T, event_observed=~gbsg_E)
    gbsg_med_fup = float(kmf_fup.median_survival_time_)
    
    # 4. Rotterdam Audit
    rot_X, rot_T, rot_E, _ = com.load_rotterdam()
    rot_n = len(rot_T)
    rot_events = int(rot_E.sum())
    rot_event_rate = float(rot_E.mean() * 100)
    kmf_fup.fit(rot_T, event_observed=~rot_E)
    rot_med_fup = float(kmf_fup.median_survival_time_)
    
    audit_dict = {
        "metabric": {
            "raw_n": int(raw_n),
            "dropped_count": int(non_positive),
            "dropped_reason": "Zero or negative follow-up time (T <= 0)",
            "analyzed_n": int(analyzed_n),
            "events": metabric_events,
            "event_rate_pct": round(metabric_event_rate, 2),
            "median_followup_months": round(metabric_med_fup, 2)
        },
        "wpbc": {
            "raw_n": 198,
            "dropped_count": 4,
            "dropped_reason": "Missing lymph node count ('?') in original UCI repository",
            "analyzed_n": int(wpbc_n),
            "events": wpbc_events,
            "event_rate_pct": round(wpbc_event_rate, 2),
            "median_followup_months": round(wpbc_med_fup, 2)
        },
        "gbsg2": {
            "analyzed_n": int(gbsg_n),
            "events": gbsg_events,
            "event_rate_pct": round(gbsg_event_rate, 2),
            "median_followup_months": round(gbsg_med_fup, 2)
        },
        "rotterdam": {
            "analyzed_n": int(rot_n),
            "events": rot_events,
            "event_rate_pct": round(rot_event_rate, 2),
            "median_followup_months": round(rot_med_fup, 2)
        }
    }
    
    with open(out_file, "w") as f:
        json.dump(audit_dict, f, indent=2)
        
    print("E0 Audit completed successfully:")
    print(json.dumps(audit_dict, indent=2))
    return audit_dict

if __name__ == "__main__":
    run_audit()
