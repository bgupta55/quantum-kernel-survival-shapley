"""Fig. S3: inner-CV MSE (best lambda, mean over outer folds) versus bandwidth, ZZ-full2 and RBF, matched features, ext13 grid. Data: results/rev7dec/figS3_cvmse_vs_bandwidth.json"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = json.load(open("results/rev7dec/figS3_cvmse_vs_bandwidth.json"))
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2), constrained_layout=True)
for a, c in zip(ax, ["wpbc", "gbsg2", "metabric", "rotterdam"]):
    for k, col, lab in [("ZZfull2", "#3b82d4", "ZZ-full (2 rep), beta"), ("RBF", "#7c5cd8", "RBF, gamma")]:
        v = o[f"{c}|{k}"]; x = [float(h) for h in v]; y = list(v.values()); a.plot(x, y, "-o", ms=3, color=col, label=lab)
        a.axvline(0.05 if k == "ZZfull2" else 0.005, color=col, ls=":", lw=1)
    a.set_xscale("log"); a.set_title(c.upper()); a.set_xlabel("bandwidth"); a.grid(alpha=.3)
ax[0].set_ylabel("inner-CV MSE (best lambda)"); ax[0].legend(fontsize=7)
fig.suptitle("Dotted lines: lower edge of the original seven-value grid (beta 0.05, gamma 0.005)", fontsize=8)
fig.savefig("REVISION_7DEC/work/figS3_cvmse_vs_bandwidth.png", dpi=150)
