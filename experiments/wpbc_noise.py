"""wpbc_noise.py
Priority 3: noisy quantum-kernel experiments on WPBC TAC (3 qubits).
Noisy kernel = Tr(rho(x) rho(x')) with rho from an Aer density-matrix simulation under
a depolarizing + readout noise model (only N simulations needed, then vectorised Tr).
Configs: ideal (statevector) / depolarizing / depol+readout / noisy+mitigated
(diagonal-renormalised + PSD-projected, per Hubregtsen et al. 2021).

Priority 5: expanded pairwise significance -- QK-ZZ(TAC) vs Cox(TAC), RBF(TAC),
XGBoost(raw), RSF(raw): Delta C-index + paired-bootstrap p, from out-of-fold risks.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sksurv.metrics import concordance_index_censored
import wpbc_common as C
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
SEED=42; np.random.seed(SEED)
RES=os.path.join(os.path.dirname(__file__),"results"); FIG=os.path.join(os.path.dirname(__file__),"figures")
def cidx(ev,tm,r): return concordance_index_censored(np.asarray(ev,bool),tm,r)[0]

X_df,time,event=C.load_wpbc()
tac,comps,_=C.compute_tac(X_df)
Xn=MinMaxScaler((-np.pi,np.pi)).fit_transform(comps.values)
fm=C.make_feature_map(3,"zz",reps=2)

def noise_model(p1=0.005,p2=0.02,pro=0.03):
    nm=NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1,1),['u','u1','u2','u3','rx','ry','rz','h','p','sx','x'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2,2),['cx','cz'])
    ro=ReadoutError([[1-pro,pro],[pro,1-pro]])
    nm.add_all_qubit_readout_error(ro)
    return nm

def density_matrices(noise=None):
    """Return list of 3-qubit density matrices rho_i for each patient under `noise`."""
    sim=AerSimulator(method='density_matrix', noise_model=noise)
    rhos=[]
    for row in Xn:
        qc=fm.assign_parameters(row).decompose()
        qc.save_density_matrix()
        res=sim.run(qc).result()
        rhos.append(np.asarray(res.data()['density_matrix']))
    return np.array(rhos)   # (N, 8, 8) complex

def gram_from_rhos(rhos):
    V=rhos.reshape(len(rhos),-1)             # vec each rho
    K=np.real(V @ V.conj().T)                # Tr(rho_i rho_j)
    return K

def mitigate(K):
    """Diagonal renormalisation to unit self-similarity + PSD projection."""
    d=np.sqrt(np.clip(np.diag(K),1e-12,None))
    Kn=K/np.outer(d,d)
    w,Vv=np.linalg.eigh((Kn+Kn.T)/2); w=np.clip(w,0,None)
    return (Vv*w)@Vv.T

def cv_kernel_C(K,lams=(1e-2,1e-1,1.0),n=5):
    skf=StratifiedKFold(n,shuffle=True,random_state=SEED); cs=[]
    y=-np.log(np.clip(time,1e-6,None)); y=(y-y.mean())/(y.std()+1e-9)
    for tr,te in skf.split(np.zeros(len(time)),event):
        best,bc=lams[0],-1; inner=StratifiedKFold(3,shuffle=True,random_state=SEED)
        for lam in lams:
            ic=[]
            for itr,ite in inner.split(np.zeros(len(tr)),event[tr]):
                a=np.linalg.solve(K[np.ix_(tr[itr],tr[itr])]+lam*np.eye(len(itr)),y[tr[itr]])
                ic.append(cidx(event[tr][ite],time[tr][ite],K[np.ix_(tr[ite],tr[itr])]@a))
            if np.mean(ic)>bc: best,bc=lam,np.mean(ic)
        a=np.linalg.solve(K[np.ix_(tr,tr)]+best*np.eye(len(tr)),y[tr])
        cs.append(cidx(event[te],time[te],K[np.ix_(te,tr)]@a))
    return float(np.mean(cs)),float(np.std(cs))

print("[NOISE] ideal kernel ...",flush=True)
SV=np.array([Statevector.from_instruction(fm.assign_parameters(r)).data for r in Xn])
K_ideal=np.abs(SV@SV.conj().T)**2
print("[NOISE] depolarizing density matrices ...",flush=True)
rho_dep=density_matrices(noise_model(pro=0.0)); K_dep=gram_from_rhos(rho_dep)
print("[NOISE] depol+readout density matrices ...",flush=True)
rho_full=density_matrices(noise_model()); K_full=gram_from_rhos(rho_full)
K_mit=mitigate(K_full)

res={}
for tag,K in [("ideal",K_ideal),("depolarizing",K_dep),("depol+readout",K_full),("noisy+mitigated",K_mit)]:
    m,s=cv_kernel_C(K); res[tag]={"cindex_mean":m,"cindex_std":s,
        "mean_offdiag":float(K[~np.eye(len(K),dtype=bool)].mean())}
    print("   %-16s C=%.3f+-%.3f  mean offdiag=%.3f"%(tag,m,s,res[tag]["mean_offdiag"]),flush=True)
json.dump(res,open(f"{RES}/noise_results.json","w"),indent=2)

# ---------- Priority 5: expanded pairwise significance from OOF risks ----------
print("[STATS] pairwise QK vs baselines ...",flush=True)
oof=pd.read_csv(f"{RES}/oof_risk.csv")
ev=oof["event"].values.astype(bool); tm=oof["time"].values
def C_(r): c=cidx(ev,tm,r); return max(c,1-c)
qk=oof["QK-SurvSVM ZZ r2 (TAC)*"].values
pairs={"Cox PH (TAC)":"Cox PH (TAC)","RBF SurvSVM (TAC)":"SurvSVM RBF (TAC)",
       "XGBoost-Cox (raw)":"XGBoost-Cox (raw32)","RSF (raw)":"Random Survival Forest (raw32)"}
rows=[]; rng=np.random.RandomState(SEED)
for label,col in pairs.items():
    base=oof[col].values; dC=C_(qk)-C_(base)
    bs=[]
    for _ in range(2000):
        idx=rng.choice(len(ev),len(ev),replace=True)
        c1=concordance_index_censored(ev[idx],tm[idx],qk[idx])[0]; c1=max(c1,1-c1)
        c2=concordance_index_censored(ev[idx],tm[idx],base[idx])[0]; c2=max(c2,1-c2)
        bs.append(c1-c2)
    bs=np.array(bs); p=2*min((bs>0).mean(),(bs<0).mean())
    rows.append({"comparison":f"QK-ZZ vs {label}","delta_C":round(float(dC),3),
                 "ci_low":round(float(np.percentile(bs,2.5)),3),
                 "ci_high":round(float(np.percentile(bs,97.5)),3),"p_value":round(float(p),3)})
    print("   QK vs %-20s dC=%+.3f p=%.3f"%(label,dC,p),flush=True)
pd.DataFrame(rows).to_csv(f"{RES}/pairwise_significance.csv",index=False)

# ---------- figure: noise degradation ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
order=["ideal","depolarizing","depol+readout","noisy+mitigated"]
mu=[res[t]["cindex_mean"] for t in order]; sd=[res[t]["cindex_std"] for t in order]
fig,ax=plt.subplots(figsize=(6,3.8))
cols=["#0072B2","#E69F00","#D55E00","#009E73"]
ax.bar(order,mu,yerr=sd,color=cols,capsize=4); ax.axhline(0.5,color="grey",ls="--",lw=1)
ax.set_ylim(0.45,0.72); ax.set_ylabel("5-fold CV C-index")
ax.set_title("Quantum-kernel survival under noise (WPBC, TAC)")
plt.setp(ax.get_xticklabels(),rotation=15,ha="right")
fig.tight_layout(); fig.savefig(f"{FIG}/F14_noise.pdf",bbox_inches="tight"); fig.savefig(f"{FIG}/F14_noise.png",dpi=150,bbox_inches="tight")
print("saved F14"); print("DONE_NOISE")
