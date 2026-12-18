import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'.')
out={}
d=np.load('data/metabric_clean.npz',allow_pickle=True)
out['metabric_keys']=list(d.keys()); X,T,E=d['X'],d['T'],d['E']
out['metabric_shape']=list(X.shape); out['metabric_events']=int(E.sum()); out['metabric_nT']=len(T)
out['metabric_median_T']=float(np.median(T))
# ordering check: blocks of 300
bl=[]
for s in range(0,len(T),300):
    sl=slice(s,s+300); bl.append(dict(rows=f"{s}-{min(s+300,len(T))-1}",event_rate=round(float(E[sl].mean()),3),median_T=round(float(np.median(T[sl])),1),age=round(float(X[sl,8].mean()),2)))
out['metabric_blocks']=bl
from scipy.stats import spearmanr
out['metabric_rowidx_vs_T_spearman']=float(spearmanr(np.arange(len(T)),T)[0]); out['metabric_rowidx_vs_E_spearman']=float(spearmanr(np.arange(len(T)),E)[0])
out['metabric_rowidx_vs_age_spearman']=float(spearmanr(np.arange(len(T)),X[:,8])[0])
# angle out of range, scaler on first 400 rows, MinMax to [-pi,pi]
n=400; lo=X[:n].min(0); hi=X[:n].max(0)
for name,rows in [('metabric_all',slice(None))]:
    pass
cols=[0,1,2]  # explanation features? check below
r=pd.read_csv('data/rotterdam.csv')
out['rot_cols']=list(r.columns); out['rot_n']=len(r)
rec0=r[r.recur==0]
out['rot_recur0']=len(rec0); out['rot_recur0_death1']=int(((r.recur==0)&(r.death==1)).sum())
x=rec0[rec0.death==1]; out['rot_recur0_death1_rtime_eq_dtime']=float((x.rtime==x.dtime).mean())
out['rot_recur0_all_rtime_eq_dtime']=float((rec0.rtime==rec0.dtime).mean())
out['rot_recur1_rtime_lt_dtime_frac']=float((r[r.recur==1].rtime<=r[r.recur==1].dtime).mean())
out['rot_events_recur']=int(r.recur.sum())
json.dump(out,open('REVISION_7DEC/dev_items/out/P1E_facts.json','w'),indent=1)
print(json.dumps(out,indent=1))
