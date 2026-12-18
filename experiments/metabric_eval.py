"""metabric_eval.py -- Priority 1 external validation on REAL METABRIC (n=1904).
Same honest pipeline: classical baselines on full 9 features; quantum/RBF kernels on a
clinically-motivated 3-D composite (proliferation MKI67, age, treatment burden),
bandwidth-tuned; paired bootstrap for QK vs best classical. Reports whatever happens.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics.pairwise import rbf_kernel
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
from lifelines import CoxPHFitter
import xgboost as xgb
import wpbc_common as C
SEED=42; np.random.seed(SEED)
RES=os.path.join(os.path.dirname(__file__),"results"); FIG=os.path.join(os.path.dirname(__file__),"figures")
def cidx(ev,tm,r): return concordance_index_censored(np.asarray(ev,bool),tm,r)[0]

d=np.load("00_data/metabric_clean.npz"); X=d["X"]; T=d["T"].astype(float); E=d["E"].astype(bool)
# drop zero/negative times
m=T>0; X,T,E=X[m],T[m],E[m]
# clinically-motivated 3-D composite: proliferation (MKI67=col0), age (col8), treatment burden
treat=X[:,4]+X[:,5]+X[:,6]   # hormone+radio+chemo
comp=np.column_stack([X[:,0], X[:,8], treat]).astype(float)

def cox(Xtr,ytr,Xte):
    df=pd.DataFrame(Xtr).copy(); df["t"]=ytr[0]; df["e"]=ytr[1].astype(int)
    return CoxPHFitter(penalizer=0.5).fit(df,"t","e").predict_partial_hazard(pd.DataFrame(Xte)).values.ravel()
def rsf(Xtr,ytr,Xte):
    ys=Surv.from_arrays(event=ytr[1].astype(bool),time=ytr[0])
    return RandomSurvivalForest(n_estimators=100,min_samples_leaf=30,max_features="sqrt",n_jobs=1,random_state=SEED).fit(Xtr,ys).predict(Xte)
def xgbcox(Xtr,ytr,Xte):
    lab=np.where(ytr[1].astype(bool),ytr[0],-ytr[0])
    bst=xgb.train(dict(objective="survival:cox",learning_rate=0.05,max_depth=3,subsample=0.8,colsample_bytree=0.8,seed=SEED),
                  xgb.DMatrix(Xtr,label=lab),num_boost_round=120,verbose_eval=False)
    return bst.predict(xgb.DMatrix(Xte))
def cv_classical(Xf,fitter,n=5):
    skf=StratifiedKFold(n,shuffle=True,random_state=SEED); cs=[]
    for tr,te in skf.split(Xf,E): cs.append(cidx(E[te],T[te],fitter(Xf[tr],(T[tr],E[tr]),Xf[te])))
    return cs
def quantum_grams(X3,bws):
    Xn=MinMaxScaler((-np.pi,np.pi)).fit_transform(X3); fm=C.make_feature_map(3,"zz",reps=2)
    return {b:C.quantum_gram(b*Xn,fm) for b in bws}
def rbf_grams(X3,gs):
    Xn=MinMaxScaler((-np.pi,np.pi)).fit_transform(X3); return {g:rbf_kernel(Xn,gamma=g) for g in gs}
def cv_kernel(grams,n=5,lams=(1e-2,1e-1,1.0)):
    skf=StratifiedKFold(n,shuffle=True,random_state=SEED); cs=[]
    y=-np.log(np.clip(T,1e-6,None)); y=(y-y.mean())/(y.std()+1e-9); H=list(grams)
    for tr,te in skf.split(np.zeros(len(T)),E):
        best,bc=(H[0],lams[0]),-1; inner=StratifiedKFold(3,shuffle=True,random_state=SEED)
        for h in H:
            K=grams[h]
            for lam in lams:
                ic=[]
                for itr,ite in inner.split(np.zeros(len(tr)),E[tr]):
                    a=np.linalg.solve(K[np.ix_(tr[itr],tr[itr])]+lam*np.eye(len(itr)),y[tr[itr]])
                    ic.append(cidx(E[tr][ite],T[tr][ite],K[np.ix_(tr[ite],tr[itr])]@a))
                if np.mean(ic)>bc: best,bc=(h,lam),np.mean(ic)
        h,lam=best; K=grams[h]
        a=np.linalg.solve(K[np.ix_(tr,tr)]+lam*np.eye(len(tr)),y[tr])
        cs.append(cidx(E[te],T[te],K[np.ix_(te,tr)]@a))
    return cs
def paired_boot(fa,fb,B=2000):
    d=np.array(fa)-np.array(fb); rng=np.random.RandomState(SEED)
    bs=[np.mean(rng.choice(d,len(d),replace=True)) for _ in range(B)]
    p=2*min((np.array(bs)>0).mean(),(np.array(bs)<0).mean())
    return float(np.mean(d)),[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],float(p)

print("[METABRIC] n=%d events=%d"%(len(T),int(E.sum())),flush=True)
f={}
f["Cox PH (9 feat)"]=cv_classical(X,cox); print("  cox done",flush=True)
f["RSF (9 feat)"]=cv_classical(X,rsf); print("  rsf done",flush=True)
f["XGBoost-Cox (9 feat)"]=cv_classical(X,xgbcox); print("  xgb done",flush=True)
f["RBF (tuned, 3-D)"]=cv_kernel(rbf_grams(comp,[0.05,0.1,0.3,1.0,3.0])); print("  rbf done",flush=True)
f["QK-ZZ (tuned, 3-D)*"]=cv_kernel(quantum_grams(comp,[0.05,0.1,0.2,0.4,0.8])); print("  qk done",flush=True)
rows=[{"dataset":"METABRIC (real)","model":k,"cv_mean":float(np.mean(v)),"cv_std":float(np.std(v))} for k,v in f.items()]
for r in rows: print("   %-22s %.3f+-%.3f"%(r["model"],r["cv_mean"],r["cv_std"]),flush=True)
best=max((k for k in f if "QK" not in k),key=lambda k:np.mean(f[k]))
dR,ciR,pR=paired_boot(f["QK-ZZ (tuned, 3-D)*"],f["RBF (tuned, 3-D)"])
dB,ciB,pB=paired_boot(f["QK-ZZ (tuned, 3-D)*"],f[best])
summ={"n":int(len(T)),"events":int(E.sum()),
      "means":{k:float(np.mean(v)) for k,v in f.items()},
      "QK_minus_RBF":dR,"QK_minus_RBF_ci":ciR,"QK_minus_RBF_p":pR,
      "best_classical":best,"QK_minus_bestclassical":dB,"ci":ciB,"p":pB}
pd.DataFrame(rows).to_csv(f"{RES}/metabric_results.csv",index=False)
json.dump(summ,open(f"{RES}/metabric_summary.json","w"),indent=2)
print("[SUMMARY]",json.dumps(summ,indent=1),flush=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CB={"q":"#009E73","rbf":"#CC79A7","cls":"#56B4E9"}
fig,ax=plt.subplots(figsize=(6.2,3.6)); it=sorted(f.items(),key=lambda kv:np.mean(kv[1]))
nm=[k for k,_ in it]; mu=[np.mean(v) for _,v in it]; sd=[np.std(v) for _,v in it]
col=[CB["q"] if "QK" in k else CB["rbf"] if "RBF" in k else CB["cls"] for k in nm]
ax.barh(nm,mu,xerr=sd,color=col,error_kw=dict(ecolor="k",capsize=3)); ax.axvline(0.5,color="#D55E00",ls="--",lw=1)
ax.set_xlim(0.45,0.78); ax.set_xlabel("5-fold CV C-index"); ax.set_title("METABRIC external validation (n=1904)")
fig.tight_layout(); fig.savefig(f"{FIG}/F13_metabric.pdf",bbox_inches="tight"); fig.savefig(f"{FIG}/F13_metabric.png",dpi=150,bbox_inches="tight")
print("saved F13"); print("DONE_METABRIC")
