"""P1-B analysis: reads out/P1B_<cohort>.json (linear, quadratic) and out/P1A_<cohort>_matched.json (ZZ-full 2 rep, RBF13: same splits) ->
P1B_poly.csv, P1B_summary.json. Contrasts paired per fold, Nadeau-Bengio, TOST delta 0.02."""
import os, json, csv, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from P1A_analysis_lib import nb
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
COH = ["wpbc", "gbsg2", "metabric", "rotterdam"]
S = {}; rows_out = []
for c in COH:
    B = json.load(open(os.path.join(OUT, f"P1B_{c}.json"))); A = json.load(open(os.path.join(OUT, f"P1A_{c}_matched.json")))
    C = {}
    for r in B["rows"]: C.setdefault(r["kernel"], {})[(r["rep"], r["fold"])] = r
    for r in A["rows"]:
        if r["kernel"] in ("ZZfull2", "RBF13"): C.setdefault({"ZZfull2": "ZZfull2", "RBF13": "RBF"}[r["kernel"]], {})[(r["rep"], r["fold"])] = r
    keys = sorted(C["QUAD"].keys())
    o = {"d": B["d"], "n": B["n"], "features": B["features"], "mean_C": {k: float(np.mean([C[k][q]["C"] for q in keys])) for k in C}, "contrasts": {}}
    quad_c = [C["QUAD"][q]["param"] for q in keys]; o["quad_offset_counts"] = {str(v): quad_c.count(v) for v in sorted(set(quad_c))}
    for a, b in [("QUAD", "RBF"), ("LIN", "RBF"), ("ZZfull2", "RBF"), ("ZZfull2", "QUAD"), ("ZZfull2", "LIN"), ("QUAD", "LIN")]:
        o["contrasts"][f"{a}-{b}"] = nb(np.array([C[a][q]["C"] - C[b][q]["C"] for q in keys]))
    S[c] = o
    for k in ["LIN", "QUAD"]:
        for q in keys:
            r = C[k][q]; rows_out.append([c, k, r["rep"], r["fold"], r["param"], r["lam"], "none", f"{r['C']:.6f}"])
json.dump(S, open(os.path.join(HERE, "P1B_summary.json"), "w"), indent=1)
with open(os.path.join(HERE, "P1B_poly.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cohort", "kernel", "rep", "fold", "beta_or_gamma(offset c for QUAD)", "lambda", "edge_flag", "C"]); w.writerows(rows_out)
for c in COH:
    o = S[c]; print("--", c, {k: round(v, 4) for k, v in o["mean_C"].items()}, o["quad_offset_counts"])
    for k, r in o["contrasts"].items(): print(f"   {k:14s} {r['mean']:+.4f} 95%[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] d*={r['delta_star']:.4f} p={r['tost_p_002']:.3g} {r['verdict']}")
