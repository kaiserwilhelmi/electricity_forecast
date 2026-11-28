"""phi landed on the edge of the pre-set grid (0.85). Extend the grid on TUNING origins only, then re-tune w if phi moves.
Held-out origins are not touched."""
import sys, json, numpy as np, pandas as pd
import score as S, elec as E, os
W=sys.argv[1]; BT=f"{W}/bt"; cfg=json.load(open(f"{BT}/tuned.json"))
regions=[r for r in E.REGIONS if os.path.exists(f"{BT}/paths_{r}.pkl")]
is_tune=lambda o:(o>=S.TUNE[0])&(o<=S.TUNE[1]); acts={r:S.actual_daily(r)[0] for r in regions}
res=dict((float(k),v) for k,v in cfg["phi_grid"].items())
for phi in (0.9,0.95,1.0):
    t=S.build_table(phi,{k:1.0 for k in S.BUCKETS},regions,is_tune); t=t[(t.lead<=7)&(t.measure=="total")]
    y=np.array([acts[r]["total"].get(d,np.nan) for r,d in zip(t.region,t.day)]); med=np.array([q[9] for q in t.q_model])
    res[phi]=float(np.nanmean(np.abs(med/y-1))); print(phi,res[phi],flush=True)
phi=min(res,key=res.get); print("phi",phi)
rw={}
for w in (0.0,0.25,0.5,0.75,1.0):
    t=S.build_table(phi,{k:w for k in S.BUCKETS},regions,is_tune)
    t["y"]=[acts[r][m].get(d,np.nan) for r,m,d in zip(t.region,t.measure,t.day)]; t=t.dropna(subset=["y"]); t["bucket"]=t.lead.map(S.bucket_of)
    t["pin"]=[S.pinball(q,y)/y for q,y in zip(t.q_model,t.y)]; rw[w]=t[t.measure=="total"].groupby("bucket").pin.mean()
rw=pd.DataFrame(rw); wmap={b:float(rw.loc[b].idxmin()) for b in S.BUCKETS}; print(rw.round(5)); print(wmap)
json.dump({"phi":phi,"w":wmap,"phi_grid":res,"w_grid":rw.round(6).to_dict(),"note":"phi grid extended to 0.9-1.0 on tuning origins after 0.85 landed on the edge"},open(f"{BT}/tuned.json","w"),indent=1,default=str)
