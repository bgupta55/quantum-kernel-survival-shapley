"""P3.4: supplement-table exports computed from the new result files. S1 (selected beta/gamma/lambda, extended grid) and S8 (mean, SD of C per model per cohort) from P1A_extended_beta.csv
(+ P1B_poly.csv for the polynomial kernels); S16 (pruning and sampling errors) from results/rev7dec/r5.json, r5b.json and the P2B files. Output dir: dev_items/P3_exports/"""
import pandas as pd, numpy as np, json, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..", "results", "rev7dec"); O = os.path.join(H, "P3_exports")
d = pd.read_csv(os.path.join(H, "P1A_extended_beta.csv"))
s8 = d.groupby(["featureset", "cohort", "kernel"]).C.agg(n_folds="count", C_mean="mean", C_sd="std").reset_index()
p = pd.read_csv(os.path.join(H, "P1B_poly.csv")); p8 = p.groupby(["cohort", "kernel"]).C.agg(n_folds="count", C_mean="mean", C_sd="std").reset_index(); p8.insert(0, "featureset", "matched")
pd.concat([s8, p8]).round(5).to_csv(os.path.join(O, "S8_C_mean_sd.csv"), index=False)
g = d.groupby(["featureset", "cohort", "kernel"])
s1 = g.agg(n_folds=("C", "count"), param_median=("beta_or_gamma", "median"), param_p10=("beta_or_gamma", lambda x: x.quantile(.1)), param_p90=("beta_or_gamma", lambda x: x.quantile(.9)),
           param_min=("beta_or_gamma", "min"), param_max=("beta_or_gamma", "max"), lambda_median=("lambda", "median"), lambda_min=("lambda", "min"), lambda_max=("lambda", "max"),
           frac_param_lower_edge=("edge_flag", lambda x: (x == "lo").mean()), frac_param_upper_edge=("edge_flag", lambda x: (x == "hi").mean()),
           frac_lambda_lower_edge=("lambda_edge_flag", lambda x: (x == "lo").mean()), frac_lambda_upper_edge=("lambda_edge_flag", lambda x: (x == "hi").mean())).reset_index()
s1.round(6).to_csv(os.path.join(O, "S1_selected_hyperparameters.csv"), index=False)
rows = []
r5 = json.load(open(os.path.join(R, "r5.json")))["R5a"]
for coh, v in r5.items():
    for k, x in v["variants"].items(): rows.append(dict(experiment="pruning", setting=coh, variant=k, anchors_kept=x["anchors_kept"], median_err_in_SD=x["median_rel_to_sd"], top1_agree=x["top1_agree"], mean_spearman=x["mean_spearman"], pred_corr=x["pred_corr_with_full"]))
p2 = json.load(open(os.path.join(H, "P2B_pruning_metabric_d9.json")))
for fr, v in p2.items():
    for k, x in v["variants"].items(): rows.append(dict(experiment="pruning", setting="METABRIC-9D (P2-B)", variant=k, anchors_kept=x["anchors_kept"], median_err_in_SD=x["median_rel_to_sd"], top1_agree=x["top1_agree"], mean_spearman=x["mean_spearman"], pred_corr=x["pred_corr_with_full"]))
pd.DataFrame(rows).round(4).to_csv(os.path.join(O, "S16a_pruning.csv"), index=False)
rows = []
for dd, v in json.load(open(os.path.join(R, "r5b.json"))).items():
    for meth in ["perm", "kshap"]:
        for b, x in v[meth].items(): rows.append(dict(d=dd, method="permutation" if meth == "perm" else "KernelSHAP", budget=int(b), rel_MAE=x["rel_mae"], seconds_per_patient=x["time_per_patient"], exact_seconds_per_patient=v["exact_time_per_patient"], source="r5b.json"))
q = json.load(open(os.path.join(H, "P2B_sampling_d11.json"))); ct = json.load(open(os.path.join(H, "P2B_sampling_d11_clean_timing.json"))); kl = json.load(open(os.path.join(H, "P2B_sampling_d11_kshap_l1reg0.json")))
for meth in ["perm", "kshap"]:
    for b, x in q[meth].items(): rows.append(dict(d="d11", method="permutation" if meth == "perm" else "KernelSHAP (shap default l1_reg)", budget=int(b), rel_MAE=x["rel_mae"], seconds_per_patient=x["seconds_per_patient"], exact_seconds_per_patient=q["exact"]["seconds_per_patient"], source="P2B_sampling_d11.json"))
for b, x in kl["kshap"].items(): rows.append(dict(d="d11", method="KernelSHAP (l1_reg=0)", budget=int(b), rel_MAE=x["rel_mae"], seconds_per_patient=x["seconds_per_patient"], exact_seconds_per_patient=q["exact"]["seconds_per_patient"], source="P2B_sampling_d11_kshap_l1reg0.json"))
pd.DataFrame(rows).round(6).to_csv(os.path.join(O, "S16b_sampling.csv"), index=False)
print(open(os.path.join(O, "S16b_sampling.csv")).read()[:1500])
