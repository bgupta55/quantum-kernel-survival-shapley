"""P1-A: lower bandwidth edge. Nested tuning on a bandwidth grid extended four decades downward (17 log-spaced values 5e-6..4),
lambda grid {1e-5..100} (8 values), same outer splits/seeds/inner protocol as Tables 8/9 (matched_runner.tune, protocol 'nested').

usage: P1A_run.py cohort featureset      featureset in {composite, matched}
Kernels: ZZfull2 (ZZ, 2 rep, full), ZZlin1 (ZZ, 1 rep, linear), Z2 (Z, 2 rep), RBF13 (gamma 13 values 5e-5..3, as in the main grid),
         RBFext (gamma 17 log-spaced 5e-9..3 = equal tuning budget in the downward direction; sensitivity).
Writes REVISION_7DEC/dev_items/out/P1A_<cohort>_<featureset>.json  (per-fold records + saturation records)
"""
import sys, os, json, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT)
os.chdir(ROOT)
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold
import matched_runner as mr
import fastqk as fq
warnings.filterwarnings("ignore")

cohort, featureset = sys.argv[1], sys.argv[2]
nrep = 20 if cohort == "wpbc" else 10
BETA_NEW = list(np.logspace(np.log10(5e-6), np.log10(4.0), 17))
GAMMA_13 = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 3.0]
GAMMA_17 = list(np.logspace(np.log10(5e-9), np.log10(3.0), 17))
LAM_NEW = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
mr.KERNELS["ZZfull2"] = ("zz", 2, "full"); mr.KERNELS["ZZlin1"] = ("zz", 1, "linear"); mr.KERNELS["Z2"] = ("z", 2, "none")

Xn, T, E, y, m, names = mr.load_matched(cohort, featureset, mi_seed=0)
n = len(y)
typ = {"ZZfull2": "q", "ZZlin1": "q", "Z2": "q", "RBF13": "c", "RBFext": "c"}
G = {}
t0 = time.time()
for k in ["ZZfull2", "ZZlin1", "Z2"]:
    G[k] = mr.build_grams(Xn, k, BETA_NEW, m)
G["RBF13"] = mr.build_rbf(Xn, GAMMA_13)
G["RBFext"] = mr.build_rbf(Xn, GAMMA_17)
print(cohort, featureset, "grams built", f"{time.time()-t0:.0f}s", flush=True)
grids = {"ZZfull2": BETA_NEW, "ZZlin1": BETA_NEW, "Z2": BETA_NEW, "RBF13": GAMMA_13, "RBFext": GAMMA_17}


def edge(k, h):
    g = grids[k]
    if abs(h - min(g)) < 1e-15 * max(1.0, abs(min(g))): return "lo"
    if abs(h - max(g)) < 1e-15 * max(1.0, abs(max(g))): return "hi"
    return "none"


rows, sat = [], []
rng_sub = np.random.RandomState(0)
sv_cache = {}
for rep in range(nrep):
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(np.zeros(n), E))
    for fold, (tr, te) in enumerate(splits):
        for k in G:
            (h, lam), _ = mr.tune(G[k], y, E, tr, LAM_NEW, 100 * rep + fold, 1000)
            c, pred = mr.fit_eval(G[k][h], lam, y, T, E, tr, te)
            rows.append(dict(cohort=cohort, featureset=featureset, kernel=k, rep=rep, fold=fold, beta_or_gamma=float(h), lam=float(lam),
                             edge_flag=edge(k, h), lam_edge=("lo" if lam == min(LAM_NEW) else "hi" if lam == max(LAM_NEW) else "none"), C=float(c)))
            if k == "ZZfull2":
                # saturation: mean off-diagonal Gram entry at beta*, and prediction change when beta* -> beta*/10 (same lambda)
                sub = tr if len(tr) <= 800 else tr[rng_sub.choice(len(tr), 800, replace=False)]
                gm, _ = mr.gram_diag(G[k][h], sub)
                hs = h / 10.0
                if hs not in sv_cache:
                    sv_cache[hs] = fq.gram(fq.statevectors(Xn, m, 2, "full", hs))
                c2, pred2 = mr.fit_eval(sv_cache[hs], lam, y, T, E, tr, te)
                sat.append(dict(cohort=cohort, featureset=featureset, rep=rep, fold=fold, beta=float(h), lam=float(lam), edge_flag=edge(k, h),
                                gram_offdiag_mean=gm, rms_pred_diff=float(np.sqrt(np.mean((pred - pred2) ** 2))), sd_pred=float(np.std(pred)),
                                spearman_pred=float(stats.spearmanr(pred, pred2).statistic), C_at_beta=float(c), C_at_beta_over_10=float(c2)))
        if len(sv_cache) > 40: sv_cache.clear()
    if (rep + 1) % 2 == 0 or rep == nrep - 1:
        print(cohort, featureset, f"rep {rep+1}/{nrep}", f"{time.time()-t0:.0f}s",
              {k: round(float(np.mean([r['C'] for r in rows if r['kernel'] == k])), 4) for k in G}, flush=True)
out = dict(cohort=cohort, featureset=featureset, d=m, n=n, features=names, nrep=nrep, betas=BETA_NEW, gammas_13=GAMMA_13, gammas_17=GAMMA_17, lambdas=LAM_NEW,
           rows=rows, saturation=sat, runtime_s=time.time() - t0)
json.dump(out, open(os.path.join(HERE, "out", f"P1A_{cohort}_{featureset}.json"), "w"))
print(cohort, featureset, "DONE", f"{time.time()-t0:.0f}s", flush=True)
