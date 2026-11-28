"""Archived NOAA GEFS ensemble forecasts at the region weather points, for tuning and the held-out backtest.
Source: NOAA Global Ensemble Forecast System v12, bucket noaa-gefs-pds (NOAA Open Data Dissemination).
Origins: every Wednesday from 2020-09-30. Issue time 16:23 UTC on origin day D.
Fields used, mirroring the live run (judge rule J13): steps up to 384 h from D's 00Z run;
valid times beyond D+384 h from the D-1 00Z run (its long tail posts 25-28 h after start).
Backtest uses 11 of 31 members (control + p01..p10) to keep the archive pull near 200 GB; the live run uses all 31.
Variables: 2 m temperature at every step; 2 m relative humidity to 240 h."""
import sys, os, time, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import gefs_lib as g
pts=pd.read_csv(sys.argv[1]); outdir=sys.argv[2]; workers=int(sys.argv[3]); start=sys.argv[4] if len(sys.argv)>4 else "2020-09-30"; end=sys.argv[5] if len(sys.argv)>5 else None
rows=np.rint((90-pts.lat)/0.5).astype(int).values; cols=np.rint((pts.lon%360)/0.5).astype(int).values
MEM=["gec00"]+["gep%02d"%i for i in range(1,11)]
D_STEPS=list(range(24,241,3))+list(range(246,385,6)); P_STEPS=list(range(408,805,6))
def tasks(D):
    d=D.strftime("%Y%m%d"); p=(D-pd.Timedelta(days=1)).strftime("%Y%m%d")
    t=[]
    for m in MEM:
        for fh in D_STEPS: t.append((d,"D",m,fh))
        for fh in P_STEPS: t.append((p,"D-1",m,fh))
    return t
def fetch(task):
    d,run,m,fh=task
    u=g.url(d,m,fh); out=[]
    for attempt in range(5):
        try:
            ix=g.index(u)
            vs=[("TMP","2 m above ground")]+([("RH","2 m above ground")] if fh<=240 else [])
            for var,lev in vs:
                v,_,_=g.field(u,ix,var,lev); out.append((run,m,fh,var,v[rows,cols].astype("float32")))
            return out
        except Exception as e:
            err=str(e)
            if "404" in err: return [("missing",m,fh,d,None)]
            time.sleep(3*(attempt+1))
    return [("failed",m,fh,d,None)]
origins=pd.date_range(start,end or pd.Timestamp.now().normalize(),freq="W-WED")
ex=ThreadPoolExecutor(workers); t0=time.time()
for D in origins:
    f=f"{outdir}/gefs_{D:%Y%m%d}.parquet"
    if os.path.exists(f): continue
    res=[r for rs in ex.map(fetch,tasks(D)) for r in rs]
    bad=[r for r in res if r[0] in ("missing","failed")]
    good=[r for r in res if r[0] not in ("missing","failed")]
    recs=[]
    for run,m,fh,var,vals in good:
        base=D if run=="D" else D-pd.Timedelta(days=1)
        recs.append(dict(origin=D,run=run,member=m,fh=fh,valid=base+pd.Timedelta(hours=fh),var=var,**{str(i):float(x) for i,x in enumerate(vals)}))
    df=pd.DataFrame(recs)
    if len(df): df.to_parquet(f,index=False)
    print(f"{D:%Y-%m-%d} fields={len(good)} missing={sum(1 for b in bad if b[0]=='missing')} failed={sum(1 for b in bad if b[0]=='failed')} elapsed={round(time.time()-t0)}s",flush=True)
