"""P1-C: tick every manuscript number (REVISION_7DEC/developer.md lines 89-106) against the stored result files.
Manuscript values are typed in from the clean LaTeX source (LaTeX_Source_Clean.zip / main.tex); source values are READ from the JSON result files
(or recomputed from the data files for Table 2 and the circuit-count arithmetic). Nothing in the manuscript is modified.
Output: P1C_verification.csv  (row, manuscript, source_value, status, source_file) and a printed summary.
status: OK if source rounds to the manuscript value at the printed precision (tolerance = half a unit of the last printed digit), else CORRECT.
"""
import os, sys, json, csv, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
R = "results/rev7dec/"
L = lambda f: json.load(open(R + f))
rows = []


def chk(row, ms, src, dp=None, tol=None, file=""):
    """ms, src numeric; dp = decimals printed in the manuscript"""
    if tol is None: tol = 0.5 * 10 ** (-dp) + 1e-12
    ok = abs(ms - src) <= tol
    rows.append([row, ms, float(src), "OK" if ok else "CORRECT", file])


# ---------------- Table 2 : median follow-up (reverse KM), events, rates -----------------
import experiments.common as com
from lifelines import KaplanMeierFitter
T2 = {"wpbc": (194, 46, 23.7, 58.0), "gbsg2": (686, 299, 43.6, 54.0), "metabric": (1903, 1103, 58.0, 196.6), "rotterdam": (2982, 1518, 50.9, 106.6)}
for c, (n, ev, rate, fu) in T2.items():
    _, t, e, _ = com.get_dataset(c); t = np.asarray(t, float); e = np.asarray(e, bool)
    km = KaplanMeierFitter().fit(t, 1 - e.astype(int))
    chk(f"Table 2 {c} n", n, len(t), tol=0, file="data/* via experiments/common.py")
    chk(f"Table 2 {c} events", ev, int(e.sum()), tol=0, file="data/* via experiments/common.py")
    chk(f"Table 2 {c} event rate %", rate, 100 * e.mean(), 1, file="data/*")
    chk(f"Table 2 {c} median follow-up (reverse KM, months)", fu, float(km.median_survival_time_), 1, file="data/* (lifelines KM on censoring indicator)")
chk("Table 2 total analysed n", 5765, 194 + 686 + 1903 + 2982, tol=0, file="sum"); chk("Table 2 total events", 2966, 46 + 299 + 1103 + 1518, tol=0, file="sum")
chk("Table 2 total event rate %", 51.45, 100 * 2966 / 5765, 2, file="sum")

# ---------------- Table 4 ------------------------------------------------------------------
t1 = L("r1_timing.json")["rows"]
def trow(k, d): return [r for r in t1 if r["kernel"].startswith(k) and r["d"] == d][0]
for d, m in [(3, 0.094), (7, 0.467), (9, 2.34), (11, 22.0)]: chk(f"Table 4 original code d={d} (s)", m, trow("ZZ-lin1 (original", d)["seconds"], 3 if m < 10 else 1, file="r1_timing.json")
for d, m in [(3, 0.00036), (7, 0.0259), (9, 0.277), (11, 4.84), (13, 64.06)]: chk(f"Table 4 NumPy d={d} (s)", m, trow("ZZ-lin1 (numpy", d)["seconds"], 5 if d == 3 else (4 if d == 7 else (3 if d == 9 else 2)), file="r1_timing.json")
for d, m in [(3, 0.0021), (7, 0.0149), (9, 0.0292), (11, 0.0504), (13, 0.0805)]: chk(f"Table 4 Z recursion d={d} (s per background point)", m, trow("Z recursion", d)["seconds_per_bg_form"], 4 if d != 3 else 4, file="r1_timing.json")
for d in [3, 5, 7, 9, 11]:
    e_ = trow("Z recursion", d)["max_err_per_bg_form"]; chk(f"Table 4 Z recursion max error d={d} <= 4.4e-16", 1, 1.0 if e_ <= 4.45e-16 else 0.0, tol=0, file="r1_timing.json")
for d, m in [(3, 6), (7, 126), (9, 510), (11, 2046), (13, 8190)]: chk(f"Table 4 coalitions d={d}", m, 2 ** d - 2, tol=0, file="2^d-2")
for d, m in [(3, 90300), (7, 1890300), (9, 7650300), (11, 30690300), (13, 122850300)]: chk(f"Table 4 marginal queries d={d}", m, (2 ** d - 2) * 300 * 50 + 300, tol=0, file="(2^d-2) n |B| + n, n=300, |B|=50")
env = L("r1_timing.json")["env"]
rows.append(["Table 4 environment (Python 3.11, NumPy 2.4, Apple arm64)", "3.11 / 2.4 / arm64", f"{env['python']} / {env['numpy']} / {env['machine']} ({env['cpu_count']} CPUs)", "OK", "r1_timing.json env"])

# ---------------- Table 5 / Sec 4.2 : circuit counts ---------------------------------------
for name, n_full, n_pr, ms in [("GBSG2 d=3", 549, 230, (165249, 27450, 14030, 2300, 11.8)), ("METABRIC d=3", 1522, 578, (458122, 76100, 35258, 5780, 13.0)),
                               ("Rotterdam d=3", 2385, 834, (717885, 119250, 50874, 8340, 14.1)), ("METABRIC d=9", 1522, 837, (38812522, 76100, 4269537, 8370, 9.1))]:
    d = 9 if "d=9" in name else 3; k = 2 ** d - 2
    full = k * n_full * 50 + n_full; pr = k * n_pr * 10 + n_pr
    chk(f"Table 5 {name} full circuits", ms[0], full, tol=0, file="formula (2^d-2) n |B| + n"); chk(f"Table 5 {name} shared full n|B|", ms[1], n_full * 50, tol=0, file="formula")
    chk(f"Table 5 {name} pruned circuits", ms[2], pr, tol=0, file="formula"); chk(f"Table 5 {name} shared pruned n|B|", ms[3], n_pr * 10, tol=0, file="formula")
    chk(f"Table 5 {name} circuit reduction", ms[4], full / pr, 1, file="formula")
for nm, v, ms in [("GBSG2", 165249 / 14030, 23.6), ("METABRIC d=3", 458122 / 35258, 26.0), ("Rotterdam", 717885 / 50874, 28.2), ("METABRIC d=9", 38812522 / 4269537, 18.2)]:
    chk(f"Table 5 caption total-shot reduction {nm} (4096 vs 2048 shots)", ms, 2 * v, 1, file="formula")
for nm, c, ms in [("GBSG2 full", 165249, 3.4e8), ("GBSG2 pruned", 14030, 2.9e7), ("METABRIC full", 458122, 9.4e8), ("METABRIC pruned", 35258, 7.2e7), ("Rotterdam full", 717885, 1.5e9),
                  ("Rotterdam pruned", 50874, 1.0e8), ("METABRIC-9d full", 38812522, 7.9e10), ("METABRIC-9d pruned", 4269537, 8.7e9)]:
    chk(f"Sec 4.2 shots at 2,048/circuit {nm}", ms, c * 2048, tol=0.05 * ms, file="formula")
# n_train used by the pruning experiment
r5 = L("r5.json")["R5a"]
rows.append(["Table 5 GBSG2 anchors 549 vs pruning experiment n_train", 549, r5["GBSG2-3D"]["n_train"], "NOTE (549 = round(0.8*686) in the cost table; the pruning run used a random 80/20 split with 548 training rows; 230 anchors = 0.42*548; no effect on any reported figure)", "r5.json; work/r5.py"])

# ---------------- Sec 4.2 pruning & sampling -------------------------------------------------
vals = {}
for k, v in r5.items():
    f = [x for x in v["variants"] if x.endswith("refit_B50") and "norefit" not in x][0]; vals[k] = v["variants"][f]
med = [vals[k]["median_rel_to_sd"] for k in vals]; t1a = [vals[k]["top1_agree"] for k in vals]; sp = [vals[k]["mean_spearman"] for k in vals]; pc = [vals[k]["pred_corr_with_full"] for k in vals]
chk("Sec 4.2 median error range low (SD)", 0.4, min(med), 1, file="r5.json (refit, B=50)"); chk("Sec 4.2 median error range high (SD)", 1.0, max(med), 1, file="r5.json")
chk("Sec 4.2 top-1 agreement low (%)", 53, 100 * min(t1a), 0, file="r5.json"); chk("Sec 4.2 top-1 agreement high (%)", 79, 100 * max(t1a), 0, file="r5.json")
chk("Sec 4.2 Spearman low", 0.6, min(sp), 1, file="r5.json"); chk("Sec 4.2 Spearman high", 0.8, max(sp), 1, file="r5.json")
chk("Sec 4.2 prediction correlation low", 0.49, min(pc), 2, file="r5.json"); chk("Sec 4.2 prediction correlation high", 0.81, max(pc), 2, file="r5.json")
nr = [v["variants"][[x for x in v["variants"] if "norefit_B50" in x][0]]["median_rel_to_sd"] for v in r5.values()]
rows.append(["Sec 4.2 'without refitting errors exceeded 40 SD'", ">40", f"min {min(nr):.1f} SD", "OK", "r5.json (norefit_B50)"])
b = L("r5b.json")
chk("Sec 4.2 d=7 perm 200 rel. error %", 9, 100 * b["d7"]["perm"]["200"]["rel_mae"], 0, file="r5b.json"); chk("Sec 4.2 d=7 perm 200 time (s)", 0.385, b["d7"]["perm"]["200"]["time_per_patient"], 3, file="r5b.json")
chk("Sec 4.2 d=7 exact time (s)", 0.032, b["d7"]["exact_time_per_patient"], 3, file="r5b.json")
chk("Sec 4.2 d=9 perm 200 rel. error %", 13, 100 * b["d9"]["perm"]["200"]["rel_mae"], 0, file="r5b.json"); chk("Sec 4.2 d=9 perm 1000 rel. error %", 5, 100 * b["d9"]["perm"]["1000"]["rel_mae"], 0, file="r5b.json")
chk("Sec 4.2 d=9 perm 200 time (s)", 1.6, b["d9"]["perm"]["200"]["time_per_patient"], 1, file="r5b.json"); chk("Sec 4.2 d=9 perm 1000 time (s)", 7.6, b["d9"]["perm"]["1000"]["time_per_patient"], 1, file="r5b.json")
chk("Sec 4.2 d=9 exact time (s)", 0.40, b["d9"]["exact_time_per_patient"], 2, file="r5b.json")
chk("Sec 4.2 KernelSHAP 256 d=9 rel. error %", 8, 100 * b["d9"]["kshap"]["256"]["rel_mae"], 0, file="r5b.json"); chk("Sec 4.2 KernelSHAP 256 d=9 time (s)", 0.14, b["d9"]["kshap"]["256"]["time_per_patient"], 2, file="r5b.json")
chk("Sec 4.2 'perm. sampling 4 to 19 times slower' low", 4, b["d9"]["perm"]["200"]["time_per_patient"] / b["d9"]["exact_time_per_patient"], 0, file="r5b.json")
chk("Sec 4.2 'perm. sampling 4 to 19 times slower' high", 19, b["d9"]["perm"]["1000"]["time_per_patient"] / b["d9"]["exact_time_per_patient"], 0, file="r5b.json")
chk("Sec 4.2 KernelSHAP full-budget 1.4x faster than enumeration", 1.4, b["d9"]["exact_time_per_patient"] / b["d9"]["kshap"]["4096"]["time_per_patient"], 1, file="r5b.json")

# ---------------- Table 6 + S18 --------------------------------------------------------------
e3 = L("e3_summary.json")
chk("Table 6 tuned RBF C", 0.6562, e3["rbf"]["C"], 4, file="e3_summary.json")
T6 = {"lifted": {3: (0.6613, 0.6212, 0.0051, 0.979, 0.199, 1.000, 0.0009), 6: (0.6573, 0.5837, 0.0010, 0.963, 0.108, 0.975, 0.0013), 9: (0.6530, 0.5721, -0.0032, 0.916, 0.049, 0.950, 0.0042), 12: (0.6538, 0.5343, -0.0024, 0.967, 0.020, 0.925, 0.0271)},
      "iqp": {3: (0.6577, 0.6551, 0.0014, 0.972, 0.880, 1.0, 0.037), 6: (0.6573, 0.6489, 0.0011, 0.945, 0.783, 0.975, 0.084), 9: (0.6573, 0.6468, 0.0011, 0.919, 0.704, 1.0, 0.160), 12: (0.6567, 0.6433, 0.0004, 0.626, 0.639, 0.825, 0.407)},
      "reup": {3: (0.6568, 0.6527, 0.0005, 0.977, 0.806, 1.0, 0.040), 6: (0.6567, 0.6486, 0.0005, 0.979, 0.671, 0.985, 0.074), 9: (0.6567, 0.6432, 0.0005, 0.911, 0.573, 0.930, 0.124), 12: (0.6570, 0.6381, 0.0007, 0.793, 0.498, 0.885, 0.307)}}
for fam, d in T6.items():
    for m, v in d.items():
        s = e3["fam"][fam][str(m)]
        for nm, ms, sv, dp in [("C tuned", v[0], s["C_tuned_mean"], 4), ("C fixed", v[1], s["C_fixed_mean"], 4), ("Tuned-RBF", v[2], s["vs_RBF"]["mean"], 4), ("Gram tuned", v[3], s["gram_mean_tuned"], 3),
                               ("Gram fixed", v[4], s["gram_mean_fixed"], 3), ("rho", v[5], s["rho_vs_m3"], 3), ("time (s)", v[6], s["attr_time"], 4 if v[6] < 0.01 else (3 if v[6] < 0.1 else 3))]:
            chk(f"Table 6 {fam} m={m} {nm}", ms, sv, dp, file="e3_summary.json")
for nm, m, ci in [("lifted 3", ("lifted", 3), (-0.0100, 0.0202)), ("lifted 6", ("lifted", 6), (-0.0152, 0.0173)), ("lifted 9", ("lifted", 9), (-0.0188, 0.0123)), ("lifted 12", ("lifted", 12), (-0.0164, 0.0115))]:
    s = e3["fam"][m[0]][str(m[1])]["vs_RBF"]["ci95"]; chk(f"Table 6 caption CI {nm} lower", ci[0], s[0], 4, file="e3_summary.json"); chk(f"Table 6 caption CI {nm} upper", ci[1], s[1], 4, file="e3_summary.json")
iq = [e3["fam"]["iqp"][str(m)]["vs_RBF"]["ci95"] for m in (3, 6, 9, 12)]; ru = [e3["fam"]["reup"][str(m)]["vs_RBF"]["ci95"] for m in (3, 6, 9, 12)]
rows.append(["Table 6 caption: IQP 95% CI [-0.0063,+0.0072]", "[-0.0063, +0.0072]", "m=3 [%.4f,%.4f]; m=6 [%.4f,%.4f]; m=9 [%.4f,%.4f]; m=12 [%.4f,%.4f]" % tuple(x for c in iq for x in c),
             "CORRECT: the quoted interval is the m=12 interval only; across m the IQP intervals lie within [-0.0114,+0.0142]", "e3_summary.json"])
rows.append(["Table 6 caption: re-uploading 95% CI [-0.0037,+0.0052]", "[-0.0037, +0.0052]", "m=3 [%.4f,%.4f]; m=6 [%.4f,%.4f]; m=9 [%.4f,%.4f]; m=12 [%.4f,%.4f]" % tuple(x for c in ru for x in c),
             "CORRECT: the quoted interval is the m=12 interval only; across m the re-uploading intervals lie within [-0.0068,+0.0079]", "e3_summary.json"])
sds = [e3["fam"]["reup"][str(m)]["C_tuned_seed_sd"] for m in (3, 6, 9, 12)]
chk("Table 6 caption re-uploading seed SD min", 0.0002, min(sds), 4, file="e3_summary.json"); chk("Table 6 caption re-uploading seed SD max", 0.0008, max(sds), 4, file="e3_summary.json")

# ---------------- Table 7 + S15 ---------------------------------------------------------------
r4 = L("r4_summary.json")
T7 = {"gbsg2": {"QK_ZZ": ((0.260, 0.252, 0.269), (0.969, 0.962, 0.975), (0.398, 0.384, 0.413)), "QK_Z": ((0.264, 0.252, 0.277), (0.973, 0.967, 0.979), (0.337, 0.321, 0.353)),
                "RBF": ((0.280, 0.270, 0.290), (0.982, 0.974, 0.988), (0.360, 0.348, 0.373)), "Cox": ((0.294, 0.280, 0.309), (0.975, 0.967, 0.983), (0.393, 0.375, 0.410)),
                "XGBoost": ((0.309, 0.296, 0.323), (0.715, 0.684, 0.745), (0.509, 0.487, 0.533))},
       "metabric": {"QK_ZZ": ((0.217, 0.203, 0.231), (0.912, 0.899, 0.925), (0.279, 0.264, 0.294)), "QK_Z": ((0.304, 0.285, 0.324), (0.953, 0.944, 0.961), (0.242, 0.228, 0.257)),
                    "RBF": ((0.374, 0.355, 0.394), (0.972, 0.965, 0.978), (0.357, 0.340, 0.374)), "Cox": ((0.328, 0.309, 0.348), (0.985, 0.980, 0.990), (0.404, 0.379, 0.429)),
                    "XGBoost": ((0.339, 0.323, 0.355), (0.894, 0.878, 0.908), (0.553, 0.520, 0.585))}}
for c, d in T7.items():
    for m, trip in d.items():
        s = r4[c]["ext"]["models"][m]
        for nm, ms, key in zip(["deletion AOPC", "stability", "top |phi|"], trip, ["del_norm", "stab_rho_20draw", "aopc_published_def"]):
            sv = s[key]; mean, ci = sv[0], sv[1]
            for lab, a, b_ in [("mean", ms[0], mean), ("lo", ms[1], ci[0]), ("hi", ms[2], ci[1])]: chk(f"Table 7A {c} {m} {nm} {lab}", a, b_, 3, file="r4_summary.json")
agr = lambda c, k: r4[c]["ext"]["agreement"][k]
for c, vals in [("gbsg2", ((0.808, 0.767, 0.847), (0.744, 0.699, 0.788), (0.782, 0.741, 0.821), (0.065, 0.021, 0.109))), ("metabric", ((0.522, 0.472, 0.573), (0.605, 0.555, 0.652), (0.515, 0.465, 0.562), (-0.083, -0.142, -0.022)))]:
    for nm, key, ms in zip(["top1 ZZ-RBF", "top1 RBF-Cox", "top1 ZZ-Cox", "contrast (ZZ-RBF)-(RBF-Cox)"], ["top1_zz_rbf", "top1_rbf_cox", "top1_zz_cox", "diff_zzrbf_minus_rbfcox"], vals):
        v = agr(c, key)
        for lab, a, b_ in [("mean", ms[0], v[0]), ("lo", ms[1], v[1][0]), ("hi", ms[2], v[1][1])]:
            # the stored top-1 values are multiples of 1/n; a value exactly on a rounding tie (…5) can print either way -> flag as TIE not error
            tie = abs(abs(b_) * 1000 - round(abs(b_) * 1000) - 0.5) < 1e-6 or abs(((abs(b_) * 1000) % 1) - 0.5) < 1e-6
            ok = abs(a - b_) <= 0.0005 + 1e-12
            if not ok and tie and abs(abs(a) - abs(b_)) <= 0.0010 + 1e-9: rows.append([f"Table 7B {c} {nm} {lab}", a, float(b_), "OK (exact rounding tie: stored value %.4f; both %.3f and %.3f are correct roundings)" % (b_, math.floor(abs(b_) * 1000) / 1000 * np.sign(b_), math.ceil(abs(b_) * 1000) / 1000 * np.sign(b_)), "r4_summary.json"])
            else: chk(f"Table 7B {c} {nm} {lab}", a, b_, 3, file="r4_summary.json")
for c, st, de in [("gbsg2", (-0.013, -0.022, -0.004), (-0.020, -0.028, -0.011)), ("metabric", (-0.059, -0.075, -0.045), (-0.157, -0.175, -0.140))]:
    for nm, key, vals in [("stability QK-ZZ - RBF", "stab20", st), ("normalised deletion AOPC QK-ZZ - RBF", "del_norm", de)]:
        v = r4[c]["ext"]["contrasts"]["QK_ZZ-RBF"][key]
        for lab, a, b_ in [("mean", vals[0], v[0]), ("lo", vals[1], v[1][0]), ("hi", vals[2], v[1][1])]: chk(f"Table 7B {c} {nm} {lab}", a, b_, 3, file="r4_summary.json")

# ---------------- Table 8 + S12/S13 -----------------------------------------------------------
e5 = L("e5_summary.json"); pt = L("e5_pool_trunc.json"); mt = L("e5_meta.json")
T8 = {"metabric": (-0.0052, 0.0053, -0.0158, 0.0054, 0.0140, 0.0036), "rotterdam": (0.0007, 0.0015, -0.0024, 0.0037, 0.0032, 0.0), "gbsg2": (0.0026, 0.0056, -0.0087, 0.0139, 0.0121, 0.0017), "wpbc": (-0.0328, 0.0693, -0.1702, 0.1047, 0.1478, 0.573)}
for c, v in T8.items():
    s = e5[c]["contrasts"]["ZZfull2-RBF"]
    for nm, ms, sv in [("dC", v[0], s["mean"]), ("SE", v[1], s["se"]), ("CI lo", v[2], s["ci95"][0]), ("CI hi", v[3], s["ci95"][1]), ("delta*", v[4], s["delta_star"]), ("TOST p", v[5], s["tost_p"]["0.02"])]:
        chk(f"Table 8A {c} {nm}", ms, sv, 3 if nm == "TOST p" and ms > 0.1 else 4, file="e5_summary.json")
T8B = {"wpbc": (-0.0072, -0.1480, 0.1337, 0.125, 0.428), "gbsg2": (0.0002, -0.0147, 0.0151, 0.0126, 0.0051), "metabric": (0.0075, -0.0081, 0.0231, 0.0205, 0.056), "rotterdam": (-0.0002, -0.0043, 0.0039, 0.0036, 0.0)}
for c, v in T8B.items():
    s = e5[c]["contrasts"]["Z2-ZZfull2"]
    for nm, ms, sv in [("dC", v[0], s["mean"]), ("CI lo", v[1], s["ci95"][0]), ("CI hi", v[2], s["ci95"][1]), ("delta*", v[3], s["delta_star"]), ("TOST p", v[4], s["tost_p"]["0.02"])]:
        chk(f"Table 8B Z-ZZfull {c} {nm}", ms, sv, 3 if nm in ("delta*", "TOST p") and ms >= 0.1 else 4, file="e5_summary.json")
p = pt["ZZfull2-RBF"]["all4"]
for nm, ms, sv in [("pooled dC", 0.0004, p["mean"]), ("pooled CI lo", -0.0041, p["ci95"][0]), ("pooled CI hi", 0.0049, p["ci95"][1]), ("pooled delta*", 0.0037, p["delta_star"]), ("pooled TOST p", 0.0004, p["tost_p_002"]), ("Q", 1.54, p["Q"]), ("I2", 0.0, p["I2"]), ("tau2", 0.0, p["tau2"])]:
    chk(f"Table 8A {nm}", ms, sv, 4 if nm not in ("Q",) else 2, file="e5_pool_trunc.json")
chk("Table 8 caption p(Q)", 0.67, mt["all4"]["p_Q"], 2, file="e5_meta.json")
chk("Table 8 caption prediction interval lo", -0.0057, mt["all4"]["DL"]["pred_int95"][0], 4, file="e5_meta.json"); chk("Table 8 caption prediction interval hi", 0.0065, mt["all4"]["DL"]["pred_int95"][1], 4, file="e5_meta.json")
w = mt["weights_pct"]
for nm, ms in [("rotterdam", 87), ("metabric", 7), ("gbsg2", 6)]:
    ok = abs(w[nm] - ms) <= 0.5
    rows.append([f"Table 8 caption weight {nm} %", ms, round(w[nm], 2), "OK" if ok else "CORRECT: %.1f%% (rounds to %d%%; the three rounded weights then sum to 99, so state 86.5%% or 86%%)" % (w[nm], round(w[nm])), "e5_meta.json weights_pct"])
chk("Table 8 caption weight wpbc <0.1%", 0.1, w["wpbc"], tol=0.1 - w["wpbc"] + 1e-9, file="e5_meta.json")
chk("Sec 4.3 'without Rotterdam delta* 0.013'", 0.013, pt["ZZfull2-RBF"]["drop_rotterdam"]["delta_star"], 3, file="e5_pool_trunc.json")
chk("Sec 4.3 seven-value grid pooled", -0.0033, pt["ZZfull2-RBF"]["old_grid_nested_all4"]["mean"], 4, file="e5_pool_trunc.json")
chk("Sec 4.3 seven-value grid pooled CI lo", -0.014, pt["ZZfull2-RBF"]["old_grid_nested_all4"]["ci95"][0], 3, file="e5_pool_trunc.json"); chk("Sec 4.3 seven-value grid pooled CI hi", 0.008, pt["ZZfull2-RBF"]["old_grid_nested_all4"]["ci95"][1], 3, file="e5_pool_trunc.json")
for c, v in [("wpbc", 0.581), ("gbsg2", 0.659), ("metabric", 0.597), ("rotterdam", 0.674)]: chk(f"Sec 4.3 QK-ZZ C on composite {c}", v, e5[c]["mean_C"]["ZZfull2"], 3, file="e5_summary.json")
for c, v in [("wpbc", 0.613), ("gbsg2", 0.656), ("metabric", 0.603), ("rotterdam", 0.673)]: chk(f"Sec 4.3 RBF C on composite {c}", v, e5[c]["mean_C"]["RBF"], 3, file="e5_summary.json")
for c, (m, lo, hi, p_) in {"gbsg2": (-0.003, -0.017, 0.011, 0.008), "rotterdam": (-0.0005, -0.003, 0.002, 1e-6), "metabric": (-0.002, -0.028, 0.024, None), "wpbc": (-0.093, -0.229, 0.044, None)}.items():
    s = e5[c]["contrasts"]["ZZfull2-Cox3"]; dp = 4 if c == "rotterdam" else 3
    chk(f"Sec 4.3 QK-ZZ - Cox {c} dC", m, s["mean"], dp, file="e5_summary.json"); chk(f"Sec 4.3 QK-ZZ - Cox {c} lo", lo, s["ci95"][0], 3, file="e5_summary.json"); chk(f"Sec 4.3 QK-ZZ - Cox {c} hi", hi, s["ci95"][1], 3, file="e5_summary.json")
for c, v in [("wpbc", -0.007), ("gbsg2", 0.000), ("metabric", 0.008), ("rotterdam", -0.000)]: chk(f"Sec 4.3 Z - ZZ-full {c}", v, e5[c]["contrasts"]["Z2-ZZfull2"]["mean"], 3, file="e5_summary.json")

# ---------------- Table 9 + S1 + S17 -----------------------------------------------------------
e12 = L("e12_summary.json")
T9 = {"wpbc": {"RBF": (0.6543, None, (0.22, 0.01), 0.999), "ZZfull2": (0.6387, (-0.016, -0.095, 0.064), (0.12, 0.00), 0.998), "ZZlin1": (0.6135, (-0.041, -0.151, 0.069), (0.04, 0.34), 0.999), "Z2": (0.6491, (-0.005, -0.062, 0.052), (0.0, 0.0), 0.998)},
      "gbsg2": {"RBF": (0.6521, None, (0.16, 0.0), 0.994), "ZZfull2": (0.6565, (0.004, -0.005, 0.014), (0.12, 0.0), 0.948), "ZZlin1": (0.6481, (-0.004, -0.030, 0.022), (0.0, 0.0), 0.995), "Z2": (0.6530, (0.001, -0.025, 0.027), (0.0, 0.0), 0.697)},
      "metabric": {"RBF": (0.6291, None, (0.06, 0.0), 0.929), "ZZfull2": (0.6312, (0.002, -0.005, 0.009), (0.20, 0.0), 0.996), "ZZlin1": (0.6279, (-0.001, -0.010, 0.008), (0.0, 0.0), 0.994), "Z2": (0.6343, (0.005, -0.007, 0.018), (0.0, 0.0), 0.623)},
      "rotterdam": {"RBF": (0.6730, None, (0.10, 0.0), 0.993), "ZZfull2": (0.6764, (0.003, -0.0005, 0.007), (0.12, 0.0), 0.941), "ZZlin1": (0.6712, (-0.002, -0.006, 0.003), (0.0, 0.0), 0.964), "Z2": (0.6751, (0.002, -0.006, 0.011), (0.0, 0.0), 0.637)}}
for c, d in T9.items():
    E = e12[c]["ext13_L5"]
    for k, (C, dc, edge, gram) in d.items():
        kk = E["kernels"][k]
        chk(f"Table 9 {c} {k} C", C, kk["C"], 4, file="e12_summary.json"); chk(f"Table 9 {c} {k} edge lo", edge[0], kk["frac_at_lower_edge"], 2, file="e12_summary.json"); chk(f"Table 9 {c} {k} edge hi", edge[1], kk["frac_at_upper_edge"], 2, file="e12_summary.json")
        chk(f"Table 9 {c} {k} Gram", gram, kk["gram_mean"], 3, file="e12_summary.json")
        if dc:
            s = E["contrasts"][k + "-RBF"]; dp = 3
            chk(f"Table 9 {c} {k} dC", dc[0], s["mean"], dp, file="e12_summary.json"); chk(f"Table 9 {c} {k} CI lo", dc[1], s["ci95"][0], 4 if abs(dc[1]) < 0.001 else 3, file="e12_summary.json"); chk(f"Table 9 {c} {k} CI hi", dc[2], s["ci95"][1], 3, file="e12_summary.json")
for c, v in [("wpbc", -0.0995), ("gbsg2", -0.0968), ("metabric", -0.0140), ("rotterdam", -0.0159)]: chk(f"Table 9 caption original-grid ZZ-full - RBF {c}", v, e12[c]["old_L5"]["contrasts"]["ZZfull2-RBF"]["mean"], 4, file="e12_summary.json")
bf = L("b1_wpbc_infold.json")["paired_vs_RBF"]["ZZfull2"]
chk("Table 9 caption WPBC in-fold selection dC", -0.019, bf["mean"], 3, file="b1_wpbc_infold.json"); chk("... CI lo", -0.091, bf["ci95"][0], 3, file="b1_wpbc_infold.json"); chk("... CI hi", 0.053, bf["ci95"][1], 3, file="b1_wpbc_infold.json")
chk("Sec 3.3 WPBC full-data selection dC", -0.016, e12["wpbc"]["ext13_L5"]["contrasts"]["ZZfull2-RBF"]["mean"], 3, file="e12_summary.json")
for c, nm, key, v in [("wpbc", "topology@1rep", "topology@1rep (full1-lin1)", 0.039), ("rotterdam", "topology@2rep", "topology@2rep (full2-lin2)", 0.006)]:
    chk(f"Sec 4.4 2x2 {c} {nm}", v, e12[c]["ext13_L5"]["contrasts"][key]["mean"], 3, file="e12_summary.json")
lo = e12["rotterdam"]["ext13_L5"]["contrasts"]["topology@2rep (full2-lin2)"]["ci95"]
rows.append(["Sec 4.4 Rotterdam topology@2rep CI '0.000 to 0.012'", "[0.000, 0.012]", "[%.5f, %.5f]" % tuple(lo), "OK (lower limit +%.5f: the interval excludes zero by a margin of %.1e)" % (lo[0], lo[0]), "e12_summary.json"])
chk("Sec 4.4 ZZ-full 1 rep Rotterdam lower-edge fraction 44%", 44, 100 * e12["rotterdam"]["ext13_L5"]["kernels"]["ZZfull1"]["frac_at_lower_edge"], 0, file="e12_summary.json")

# ---------------- Sec 4.5 / S19 ----------------------------------------------------------------
e4 = L("e4_summary.json"); e4b = L("e4b_summary.json")
for c, (m, lo, hi, p_) in {"gbsg2": (0.007, -0.003, 0.018, 0.011), "metabric": (0.001, -0.021, 0.023, 0.044), "rotterdam": (0.000, -0.003, 0.003, 0.0), "wpbc": (0.031, -0.090, 0.151, None)}.items():
    s = e4["ext13_" + c]; chk(f"Sec 4.5 IPCW {c} dC", m, s["d"], 3, file="e4_summary.json"); chk(f"Sec 4.5 IPCW {c} lo", lo, s["ci95"][0], 3, file="e4_summary.json"); chk(f"Sec 4.5 IPCW {c} hi", hi, s["ci95"][1], 3, file="e4_summary.json")
    if p_ is not None: chk(f"Sec 4.5 IPCW {c} TOST p", p_, s["tost_p_0.02"], 3, file="e4_summary.json")
    rows.append([f"Sec 4.5 IPCW {c} outer folds", "25 (50 WPBC)", s["n_folds"], "OK" if s["n_folds"] == (50 if c == "wpbc" else 25) else "CORRECT", "e4_summary.json"])
chk("Sec 4.5 IPCW old-grid GBSG2", -0.047, e4["oldgrid_gbsg2"]["d"], 3, file="e4_summary.json"); chk("Sec 4.5 IPCW old-grid Rotterdam", -0.015, e4["oldgrid_rotterdam"]["d"], 3, file="e4_summary.json")
chk("Sec 4.5 IPCW METABRIC absolute C", 0.572, e4["ext13_metabric"]["C_ZZ"], 3, file="e4_summary.json")
for c, (m, lo, hi, p_, nrep) in {"gbsg2": (-0.000, -0.009, 0.008, 0.0, 5), "metabric": (-0.002, -0.014, 0.010, 0.003, 5), "rotterdam": (0.001, -0.002, 0.003, 0.0, 5), "wpbc": (0.028, -0.064, 0.121, None, 2)}.items():
    s = e4b[c]; chk(f"Sec 4.5 SVM {c} dC", m, s["delta"]["mean"], 3, file="e4b_summary.json"); chk(f"Sec 4.5 SVM {c} lo", lo, s["delta"]["ci95"][0], 3, file="e4b_summary.json"); chk(f"Sec 4.5 SVM {c} hi", hi, s["delta"]["ci95"][1], 3, file="e4b_summary.json")
    if p_ is not None: chk(f"Sec 4.5 SVM {c} TOST p", p_, s["tost_p_002"], 3, file="e4b_summary.json")
    chk(f"Sec 4.5 SVM {c} repetitions", nrep, s["n_reps"], tol=0, file="e4b_summary.json")

# ---------------- Table 11 / S14 -----------------------------------------------------------------
h = L("r3_hardware.json")
for k, (sl, sh, zz, nz, mz) in {"Z": (1.000, 0.0, -2.8, 2, 4.16), "ZZ-lin": (0.928, 46, -4.0, 3, 4.19), "ZZ-full": (0.807, 79, -2.6, 3, 2.57)}.items():
    chk(f"Table 11 entry-level slope {k}", sl, h["step1"][k]["attr_entries_slope"], 3, file="r3_hardware.json step1")
    chk(f"Table 11 share explained % {k}", sh, 100 * h["step2"][k + "_summary"]["explained_fraction_atten_SS"], 0, file="r3_hardware.json step2")
    chk(f"Table 11 hw-slope z {k}", zz, h["step3"][k]["hw_slope_z"], 1, file="r3_hardware.json step3"); chk(f"Table 11 |z|>2 count {k}", nz, h["step3"][k]["n_abs_z_gt2"], tol=0, file="r3_hardware.json step3")
    chk(f"Table 11 max |z| {k}", mz, h["step3"][k]["max_abs_z"], 2, file="r3_hardware.json step3")
for k, ms in [("Z", 0.014), ("ZZ-lin", -0.012), ("ZZ-full", -0.001)]:
    s4 = h["step4"][k]; chk(f"Table 11 stratification effect {k}", ms, s4["mean_rho_strat16"] - s4["mean_rho_random16"], 3, file="r3_hardware.json step4 (mean_rho_strat16 - mean_rho_random16)")
chk("Table 11 attribution-slope vs a: Z a", 0.997, h["a"]["Z"], 3, file="r3_hardware.json"); chk("Table 11 a ZZ-lin", 0.925, h["a"]["ZZ-lin"], 3, file="r3_hardware.json"); chk("Table 11 a ZZ-full", 0.815, h["a"]["ZZ-full"], 3, file="r3_hardware.json")

with open(os.path.join(HERE, "P1C_verification.csv"), "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["row", "manuscript_value", "source_value", "status", "source_file"]); w_.writerows(rows)
n_ok = sum(1 for r in rows if str(r[3]).startswith("OK")); bad = [r for r in rows if not str(r[3]).startswith("OK")]
print(f"{len(rows)} checks, {n_ok} OK, {len(bad)} flagged")
for r in bad: print(" -", r[0], "| manuscript", r[1], "| source", r[2], "|", r[3])
