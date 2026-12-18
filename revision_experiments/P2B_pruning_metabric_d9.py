"""P2-B(2): pruning (anchor reduction to ~35-42 %, |B| = 10, with and without refit) on METABRIC with all d = 9 raw features (one qubit per feature).
Uses the same function r5a() as work/r5.py (the 3-feature results in results/rev7dec/r5.json): ZZ-full, 2 repetitions, beta = 0.2, lambda = 0.1,
random 80/20 split (seed 0), 100 evaluation patients, exact reference = full model with |B| = 50 and exact 2^9 enumeration.
Fractions tested: 0.35 and 0.42 (the published range 35-42 %). Output: P2B_pruning_metabric_d9.json"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "REVISION_7DEC", "work")); sys.path.insert(0, ROOT); os.chdir(ROOT)
import r5
out = {}
for frac in [0.35, 0.42]:
    out[f"frac{frac}"] = r5.r5a("metabric", "raw", 0.2, 2, "full", [frac], n_eval=100, label=f"METABRIC-9D frac {frac}")
    json.dump(out, open(os.path.join(HERE, "P2B_pruning_metabric_d9.json"), "w"), indent=1)
for k, v in out.items():
    for kk, vv in v["variants"].items(): print(k, kk, {a: round(b, 4) if isinstance(b, float) else b for a, b in vv.items()})
