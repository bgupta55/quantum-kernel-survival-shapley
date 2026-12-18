"""P2-B supplement: uncontended wall-clock timing at d=11 (the main P2B run shared the CPU with the METABRIC pruning job for its first ~12 minutes).
Exact enumeration (3 patients) and permutation sampling (budgets 200,500,1000; 2 patients each), machine otherwise idle. Output P2B_sampling_d11_clean_timing.json"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
src = open(os.path.join(HERE, "P2B_sampling_d11.py")).read().split("t0 = time.perf_counter(); calls")[0]
exec(compile(src, "head", "exec"))
import numpy as np
t = []
for x in Xte[:3]: t0 = time.perf_counter(); exact(x); t.append(time.perf_counter() - t0)
out = {"exact_s_per_patient": float(np.mean(t)), "exact_all": t, "perm": {}}
for npm in [200, 500, 1000]:
    tt = []
    for pi in range(2): rng = np.random.RandomState(0); t0 = time.perf_counter(); perm_sampling(Xte[pi], npm, rng); tt.append(time.perf_counter() - t0)
    out["perm"][str(npm)] = {"s_per_patient": float(np.mean(tt)), "speedup_vs_exact": out["exact_s_per_patient"] / float(np.mean(tt))}
    print(npm, out["perm"][str(npm)], flush=True)
print(out["exact_s_per_patient"])
json.dump(out, open(os.path.join(HERE, "P2B_sampling_d11_clean_timing.json"), "w"), indent=1)
