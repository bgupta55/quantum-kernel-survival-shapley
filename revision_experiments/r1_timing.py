"""R1 re-timing + R5b sampled-vs-exact. -> results/rev7dec/r1_timing.json, r5b.json
Same synthetic setting as e03 (Gaussian features -> MinMax(-pi,pi); n=300; |B|=50 k-means; alpha~N(0,1); ZZ-linear 1 rep, bandwidth 0.5).
"""
import sys, os, json, time, math, itertools, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ".")
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
import fastqk as fq
import experiments.common as com
from experiments.e03_attribution_scaling import product_z_kernel_shapley_exact as p4_pub

def setup(d, n=300, nb=50, seed=42):
    rng = np.random.RandomState(seed)
    X = MinMaxScaler((-np.pi, np.pi)).fit_transform(rng.randn(n + 10, d)); Xtr = X[:n]; x = X[n]
    bg = KMeans(nb, random_state=42, n_init=5).fit(Xtr).cluster_centers_
    return Xtr, x, bg, rng.randn(n)

def coalition_points(x, bg):
    d = len(x); nb = len(bg); pts = []
    for S in range(1, 2 ** d - 1):
        m = np.array([(S >> j) & 1 for j in range(d)], bool); h = bg.copy(); h[:, m] = x[m]; pts.append(h)
    return np.concatenate(pts)  # ((2^d-2)*nb, d)

def fast_zz_enum(x, Xtr, bg, al, reps, ent, beta, chunk=3000):
    d = len(x); svt = fq.statevectors(Xtr, d, reps, ent, beta)
    P = coalition_points(x, bg); f = np.empty(len(P))
    for s in range(0, len(P), chunk): f[s:s + chunk] = fq.gram(fq.statevectors(P[s:s + chunk], d, reps, ent, beta), svt) @ al
    return f

out = {"env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "cpu_count": os.cpu_count(),
               "blas_threads_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}}, "rows": []}
def add(**kw): out["rows"].append(kw); print(kw, flush=True)

# (1) original code path, single patient, as in e03 (Qiskit statevectors + com.exact_kernel_shapley), ZZ-linear 1 rep, beta 0.5
for d in [3, 7, 9, 11]:
    Xtr, x, bg, al = setup(d)
    fm = com.make_zz_feature_map(d, reps=1, entanglement="linear")
    reps_ = 3 if d <= 7 else 1
    ts = []
    for _ in range(reps_):
        t0 = time.perf_counter(); com.exact_kernel_shapley(x, Xtr, al, fm, bg, bandwidth=0.5); ts.append(time.perf_counter() - t0)
    add(kernel="ZZ-lin1 (original e03 code, Qiskit SV)", d=d, patients=1, seconds=float(np.median(ts)), per_patient=float(np.median(ts)), all=[float(t) for t in ts])
# (2) fast numpy statevector, per patient, several kernels
for name, (reps, ent, beta) in {"ZZ-lin1": (1, "linear", 0.5), "ZZ-full2": (2, "full", 0.2), "Z2": (2, "none", 0.5)}.items():
    for d in [3, 7, 9, 11, 13]:
        if d == 13 and name != "ZZ-lin1": continue
        Xtr, x, bg, al = setup(d)
        ts = []
        for _ in range(3 if d <= 9 else 1):
            t0 = time.perf_counter(); fast_zz_enum(x, Xtr, bg, al, reps, ent, beta); ts.append(time.perf_counter() - t0)
        qpp = (2 ** d - 2) * 300 * 50 + 300 + 300 * 50
        add(kernel=f"{name} (numpy SV)", d=d, patients=1, seconds=float(np.median(ts)), per_patient=float(np.median(ts)), queries=qpp, queries_per_s=float(qpp / np.median(ts)))
# (3) Z: enumeration (cos^2 product kernel, vectorised) and published recursion vs corrected per-background recursion
def z_kernel(P, Xtr):
    return np.prod(np.cos(P[:, None, :] - Xtr[None, :, :]) ** 2, axis=2)  # product of cos^2 of (x_k - x'_k)  -- Z map, bandwidth 1 (no scaling)
def z_enum(x, Xtr, bg, al, chunk=2000):
    P = coalition_points(x, bg); f = np.empty(len(P))
    for s in range(0, len(P), chunk): f[s:s + chunk] = z_kernel(P[s:s + chunk], Xtr) @ al
    return f
def z_recursion_perbg(x, Xtr, bg, al):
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
def shapley_from_f(f, d, nb):
    v = np.zeros(2 ** d); 
    # f ordered by S=1..2^d-2 blocks of nb; v[0]=mean f(bg), v[full]=f(x) not included -> compute by caller
    raise NotImplementedError
for d in [3, 5, 7, 9, 11, 13]:
    Xtr, x, bg, al = setup(d)
    t0 = time.perf_counter(); ph_pub = p4_pub(x, Xtr, al, bg); t_pub = time.perf_counter() - t0
    t0 = time.perf_counter(); ph_new = z_recursion_perbg(x, Xtr, bg, al); t_new = time.perf_counter() - t0
    row = dict(kernel="Z recursion", d=d, patients=1, seconds_published_form=t_pub, seconds_per_bg_form=t_new)
    if d <= 11:
        # exact Shapley by enumeration for Z kernel (product cos^2, bandwidth 1)
        nbg = len(bg); subsets = list(range(2 ** d)); v = np.zeros(2 ** d)
        t0 = time.perf_counter()
        for S in range(2 ** d):
            m = np.array([(S >> j) & 1 for j in range(d)], bool); h = bg.copy(); h[:, m] = x[m]
            v[S] = (z_kernel(h, Xtr) @ al).mean()
        phi = np.zeros(d)
        for j in range(d):
            for S in range(2 ** d):
                if S >> j & 1: continue
                s = bin(S).count("1"); w = math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d); phi[j] += w * (v[S | (1 << j)] - v[S])
        row["seconds_enum"] = time.perf_counter() - t0
        row["max_err_published_form"] = float(np.abs(ph_pub - phi).max()); row["max_err_per_bg_form"] = float(np.abs(ph_new - phi).max())
        row["rel_err_per_bg_form"] = float(np.abs(ph_new - phi).max() / np.abs(phi).max()); row["eff_residual_per_bg_form"] = float(abs(ph_new.sum() - (v[-1] - v[0])))
    add(**row)
json.dump(out, open("results/rev7dec/r1_timing.json", "w"), indent=1)
