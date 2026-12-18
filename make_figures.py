"""make_figures.py -- all manuscript figures (vector PDF + PNG), colorblind-safe."""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                 "figure.dpi": 120, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.metrics.pairwise import rbf_kernel
import wpbc_common as C

RES = os.path.join(os.path.dirname(__file__), "results")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)
# Okabe-Ito colorblind-safe palette
CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "grey": "#999999", "black": "#000000"}

X_df, time, event = C.load_wpbc()
tac, comps, _ = C.compute_tac(X_df)

def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png", dpi=150)
    plt.close(fig); print("  saved", name)

# ---- F1: KM curves, TAC median split ----
med = np.median(tac); hi = tac >= med
lr = logrank_test(time[hi], time[~hi], event[hi], event[~hi])
fig, ax = plt.subplots(figsize=(5.2, 4))
for mask, lab, col in [(hi, "High TAC (\u2265 median)", CB["red"]),
                       (~hi, "Low TAC (< median)", CB["blue"])]:
    km = KaplanMeierFitter().fit(time[mask], event[mask], label=lab)
    km.plot_survival_function(ax=ax, color=col, ci_alpha=0.15)
ax.set_xlabel("Time (months)"); ax.set_ylabel("Recurrence-free probability")
ax.set_title("Kaplan\u2013Meier by TAC median split")
ax.text(0.04, 0.08, f"log-rank p = {lr.p_value:.1e}", transform=ax.transAxes,
        bbox=dict(boxstyle="round", fc="white", ec=CB["grey"]))
ax.set_ylim(0, 1.02); ax.legend(loc="upper right", frameon=False)
save(fig, "F1_km_tac_split")

# ---- F2: TAC distribution by event ----
fig, ax = plt.subplots(figsize=(5.2, 3.6))
bins = np.linspace(tac.min(), tac.max(), 22)
ax.hist(tac[event], bins=bins, alpha=0.7, color=CB["red"], label="Recurred (n=%d)" % event.sum(), density=True)
ax.hist(tac[~event], bins=bins, alpha=0.6, color=CB["blue"], label="Censored (n=%d)" % (~event).sum(), density=True)
ax.axvline(med, color=CB["black"], ls="--", lw=1, label="median")
ax.set_xlabel("TAC score"); ax.set_ylabel("density"); ax.set_title("TAC distribution by outcome")
ax.legend(frameon=False, fontsize=9)
save(fig, "F2_tac_distribution")

# ---- F3: Mutual information bar (top features + TAC + components) ----
mi = pd.read_csv(f"{RES}/tac_mutual_information.csv")
top = mi.head(12).iloc[::-1]
colors = [CB["green"] if g == "tac" else CB["orange"] if g == "tac_component" else CB["sky"]
          for g in top["group"]]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.barh(top["feature"], top["mi"], color=colors)
ax.set_xlabel("Mutual information with recurrence")
ax.set_title("Top-12 features by MI (green=TAC, orange=TAC component)")
import matplotlib.patches as mp
ax.legend(handles=[mp.Patch(color=CB["green"], label="TAC scalar"),
                   mp.Patch(color=CB["orange"], label="TAC component"),
                   mp.Patch(color=CB["sky"], label="raw feature")],
          frameon=False, fontsize=9, loc="lower right")
save(fig, "F3_mi_comparison")

# ---- F4: Quantum circuit diagram ----
try:
    fm = C.make_feature_map(3, "zz", reps=2)
    fig = fm.decompose().draw("mpl", style={"name": "bw"}, fold=-1)
    fig.suptitle("ZZFeatureMap (3 qubits, reps=2, full entanglement)", y=1.02)
    save(fig, "F4_circuit_diagram")
except Exception as e:
    print("  circuit draw fallback:", e)
    fm = C.make_feature_map(3, "zz", reps=2)
    fig = fm.draw("mpl")
    save(fig, "F4_circuit_diagram")

# ---- F5: Gram matrix heatmaps (quantum vs RBF on TAC), ordered by event ----
order = np.argsort(event)
Xn, _ = C.normalize_for_quantum(comps.values)
Kq = C.quantum_gram(Xn, C.make_feature_map(3, "zz", reps=2))[order][:, order]
Kr = rbf_kernel(Xn)[order][:, order]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
for ax, K, t in [(axes[0], Kq, "Quantum fidelity kernel (TAC)"),
                 (axes[1], Kr, "Classical RBF kernel (TAC)")]:
    im = ax.imshow(K, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(t, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)
save(fig, "F5_gram_heatmap")

# ---- F6: C-index comparison with CV std whiskers ----
cv = pd.read_csv(f"{RES}/cindex_cv.csv").sort_values("cv_mean")
fig, ax = plt.subplots(figsize=(7, 4.4))
cols = [CB["green"] if "*" in m else (CB["purple"] if "QK" in m or "RBF" in m else CB["sky"])
        for m in cv["model"]]
ax.barh(cv["model"], cv["cv_mean"], xerr=cv["cv_std"], color=cols,
        error_kw=dict(ecolor=CB["black"], capsize=3, lw=1))
ax.axvline(0.5, color=CB["red"], ls="--", lw=1, label="random (0.5)")
ax.set_xlabel("5-fold CV concordance index (mean \u00b1 SD)")
ax.set_title("Survival model comparison on WPBC")
ax.set_xlim(0.45, 0.78); ax.legend(frameon=False, loc="lower right")
save(fig, "F6_cindex_comparison")

# ---- F7: KTA comparison ----
kta = json.load(open(f"{RES}/kta.json"))
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ks = ["raw32_rbf", "tac_rbf", "tac_quantum", "pca3raw_quantum"]
labels = ["RBF / raw-32", "RBF / TAC", "Quantum / TAC", "Quantum / PCA-3"]
bar_c = [CB["sky"], CB["orange"], CB["green"], CB["purple"]]
ax.bar(labels, [kta[k] for k in ks], color=bar_c)
ax.set_ylabel("Kernel-target alignment"); ax.set_title("Kernel\u2013target alignment")
plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
save(fig, "F7_kta")

# ---- F8: Shapley validation -- exact vs KernelExplainer ----
exact = np.load(f"{RES}/shap_qk_exact.npy"); kx = np.load(f"{RES}/shap_qk_values.npy")
ss = json.load(open(f"{RES}/shap_summary.json"))
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.scatter(exact.ravel(), kx.ravel(), s=18, color=CB["blue"], alpha=0.7)
lims = [min(exact.min(), kx.min()), max(exact.max(), kx.max())]
ax.plot(lims, lims, color=CB["red"], ls="--", lw=1)
ax.set_xlabel("Exact coalition Shapley"); ax.set_ylabel("KernelExplainer Shapley")
ax.set_title(f"Quantum SHAP validation (r={ss['exact_vs_kernelexplainer_pearson']:.3f})")
save(fig, "F8_shap_validation")

# ---- F9: XGBoost SHAP beeswarm ----
import shap
sv = np.load(f"{RES}/shap_xgb_values.npy"); Xs = np.load(f"{RES}/shap_xgb_X.npy")
plt.figure(figsize=(6.4, 4.6))
shap.summary_plot(sv, Xs, feature_names=C.ALL_FEATURE_COLS, show=False, max_display=10)
plt.title("XGBoost-Cox SHAP (held-out patients)")
plt.savefig(f"{FIG}/F9_shap_xgb_summary.pdf", bbox_inches="tight")
plt.savefig(f"{FIG}/F9_shap_xgb_summary.png", dpi=150, bbox_inches="tight"); plt.close()
print("  saved F9_shap_xgb_summary")

# ---- F10: patient-level quantum SHAP (3 representative patients) ----
Xqc = np.load(f"{RES}/shap_qk_X.npy")
pred = exact.sum(1) + ss["bg_mean_pred"]
idx_hi = int(np.argmax(pred)); idx_lo = int(np.argmin(pred))
idx_md = int(np.argsort(pred)[len(pred)//2])
names = ["log_size", "log_nodes", "mean_worst_z"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, pidx, lab in [(axes[0], idx_hi, "highest-risk"),
                      (axes[1], idx_md, "median-risk"),
                      (axes[2], idx_lo, "lowest-risk")]:
    vals = exact[pidx]
    cols = [CB["red"] if v > 0 else CB["blue"] for v in vals]
    ax.barh(names, vals, color=cols)
    ax.axvline(0, color=CB["black"], lw=0.8)
    ax.set_title(f"{lab}\nrisk={pred[pidx]:.2f}", fontsize=10)
axes[0].set_xlabel("Shapley contribution"); 
fig.suptitle("Per-patient quantum-kernel SHAP (exact, TAC components)", y=1.04)
save(fig, "F10_quantum_shap_patients")

# ---- Graphical abstract ----
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
axes[0].text(0.5, 0.5, "WPBC\n194 patients\n(time, event)\n+ TNM-grounded\nTAC (3-D)",
             ha="center", va="center", fontsize=11,
             bbox=dict(boxstyle="round", fc=CB["yellow"], ec=CB["black"])); axes[0].axis("off")
im = axes[1].imshow(Kq, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title("ZZ quantum kernel", fontsize=10); axes[1].set_xticks([]); axes[1].set_yticks([])
vals = exact[idx_hi]; axes[2].barh(names, vals, color=[CB["red"] if v>0 else CB["blue"] for v in vals])
axes[2].axvline(0, color="k", lw=0.8); axes[2].set_title("Per-patient explanation", fontsize=10)
fig.suptitle("Explainable quantum-kernel survival analysis on WPBC", y=1.05, fontsize=12)
save(fig, "graphical_abstract")
print("DONE_FIGURES")
