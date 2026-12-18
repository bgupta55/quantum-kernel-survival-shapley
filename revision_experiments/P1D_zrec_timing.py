"""P1-D: Z-recursion timing, per (patient, background point) and per patient with |B|=50. Same synthetic setting as work/r1_timing.py
(Gaussian features -> MinMax(-pi,pi); n=300 training anchors; |B|=50 k-means centres; alpha~N(0,1); Z map, bandwidth 1) and the same per-background
recursion function (z_recursion_perbg, copied verbatim, but parameterised by an arbitrary background array).
Also measures the exact-enumeration reference time for the same two units and verifies the recursion against enumeration (d<=11)."""
import sys, os, json, time, math, platform
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler


def setup(d, n=300, nb=50, seed=42):
    rng = np.random.RandomState(seed)
    X = MinMaxScaler((-np.pi, np.pi)).fit_transform(rng.randn(n + 10, d)); Xtr = X[:n]; x = X[n]
    bg = KMeans(nb, random_state=42, n_init=5).fit(Xtr).cluster_centers_
    return Xtr, x, bg, rng.randn(n)


def z_recursion(x, Xtr, bg, al):
    d = len(x); phi = np.zeros(d); n = len(Xtr); u = np.cos(x[:, None] - Xtr.T) ** 2
    wts = [math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d) for s in range(d)]
    for b in bg:
        v = np.cos(b[:, None] - Xtr.T) ** 2
        for j in range(d):
            idx = [k for k in range(d) if k != j]; dp = np.zeros((d, n)); dp[0] = 1
            for kk, k in enumerate(idx):
                new = np.zeros_like(dp); new[0] = dp[0] * v[k]
                for s in range(1, kk + 2): new[s] = dp[s] * v[k] + dp[s - 1] * u[k]
                dp = new
            phi[j] += ((u[j] - v[j]) * sum(wts[s] * dp[s] for s in range(d))) @ al
    return phi / len(bg)


def z_kernel(P, Xtr): return np.prod(np.cos(P[:, None, :] - Xtr[None, :, :]) ** 2, axis=2)


def enum_shap(x, Xtr, bg, al):
    d = len(x); v = np.zeros(2 ** d)
    for S in range(2 ** d):
        m = np.array([(S >> j) & 1 for j in range(d)], bool); h = bg.copy(); h[:, m] = x[m]; v[S] = (z_kernel(h, Xtr) @ al).mean()
    phi = np.zeros(d)
    for j in range(d):
        for S in range(2 ** d):
            if S >> j & 1: continue
            s = bin(S).count("1"); phi[j] += math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d) * (v[S | (1 << j)] - v[S])
    return phi


def med(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), r


out = {"env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "platform": platform.platform(), "cpu": "Apple M4 Pro (12 cores)",
               "threads_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}},
       "protocol": "median of 15 repeats (d<=9) / 5 repeats (d>=11); n=300 anchors; |B|=50 k-means; one patient; time.perf_counter; single process",
       "rows": []}
for d in [3, 5, 7, 9, 11, 13]:
    Xtr, x, bg, al = setup(d)
    reps = 15 if d <= 9 else 5
    z_recursion(x, Xtr, bg[:1], al)  # warm-up
    t_pt, _ = med(lambda: z_recursion(x, Xtr, bg[:1], al), reps)          # (i) one patient, one background point
    t_pat, ph50 = med(lambda: z_recursion(x, Xtr, bg, al), reps)          # (ii) one patient, |B| = 50
    row = dict(d=d, coalitions=2 ** d - 2, seconds_one_patient_one_background_point=t_pt, seconds_one_patient_B50=t_pat, ratio_B50_over_point=t_pat / t_pt)
    if d <= 11:
        t_e1, e1 = med(lambda: enum_shap(x, Xtr, bg[:1], al), 3 if d < 11 else 1)
        t_e50, e50 = med(lambda: enum_shap(x, Xtr, bg, al), 3 if d < 11 else 1)
        row.update(enum_seconds_one_patient_one_background_point=t_e1, enum_seconds_one_patient_B50=t_e50,
                   max_abs_err_vs_enum_B50=float(np.abs(ph50 - e50).max()), max_abs_err_vs_enum_point=float(np.abs(z_recursion(x, Xtr, bg[:1], al) - e1).max()))
    out["rows"].append(row); print(row, flush=True)
json.dump(out, open(os.path.join(HERE, "P1D_zrec_timing.json"), "w"), indent=1)
