"""Hourly ERA5 2 m temperature and dew point at the region weather points, July 2015 onward.
Source: Copernicus Climate Change Service ERA5 reanalysis (Hersbach et al. 2020), NSF NCAR copy on AWS (bucket nsf-ncar-era5).
Reads only the HDF5 chunks covering the Lower 48 by byte range (shuffle + deflate decoded here), nearest 0.25-degree cell per point."""
import sys, os, time, zlib, fsspec, h5py, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
pts=pd.read_csv(sys.argv[1]); outdir=sys.argv[2]; W=int(sys.argv[3]) if len(sys.argv)>3 else 16
pts["row"]=np.rint((90-pts.lat)/0.25).astype(int); pts["col"]=np.rint(((pts.lon%360))/0.25).astype(int)
VARS={"t2m":("128_167_2t","VAR_2T"),"d2m":("128_168_2d","VAR_2D")}
S=requests.Session(); S.mount("https://",requests.adapters.HTTPAdapter(pool_maxsize=W))
def rng(u,off,size):
    for a in range(5):
        try:
            r=S.get(u,headers={"Range":f"bytes={off}-{off+size-1}"},timeout=120); r.raise_for_status(); return r.content
        except Exception: time.sleep(3*(a+1))
    raise RuntimeError("range failed")
def decode(raw,CH):
    b=np.frombuffer(zlib.decompress(raw),np.uint8); n=b.size//4
    return b.reshape(4,n).T.copy().view("<f4").reshape(CH)
ex=ThreadPoolExecutor(W)
def one(m,var):
    out=f"{outdir}/{var}_{m:%Y%m}.parquet"
    if os.path.exists(out): return "skip"
    code,name=VARS[var]; ym=f"{m:%Y%m}"; last=(m+pd.offsets.MonthEnd()).strftime("%Y%m%d")
    u=f"https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.an.sfc/{ym}/e5.oper.an.sfc.{code}.ll025sc.{ym}0100_{last}23.nc"
    if S.head(u,timeout=30).status_code!=200: return "absent"
    with fsspec.open(u,block_size=2**18,client_kwargs={"trust_env":True}).open() as f, h5py.File(f,"r") as h:
        v=h[name]; nt=v.shape[0]; tt=h["time"][:]
        CH=v.chunks; RC=sorted({r//CH[1] for r in pts.row}); CC=sorted({c//CH[2] for c in pts.col})
        meta=[((t0,rc,cc),v.id.get_chunk_info_by_coord((t0,rc*CH[1],cc*CH[2]))) for t0 in range(0,nt,CH[0]) for rc in RC for cc in CC]
    blocks=list(ex.map(lambda x: decode(rng(u,x[1].byte_offset,x[1].size),CH), meta))
    vals=np.full((nt,len(pts)),np.nan,np.float32)
    for (key,_),blk in zip(meta,blocks):
        t0,rc,cc=key; sel=(pts.row//CH[1]==rc)&(pts.col//CH[2]==cc)
        idx=np.where(sel)[0]; n=min(CH[0],nt-t0)
        vals[t0:t0+n,idx]=blk[:n,pts.row.values[idx]-rc*CH[1],pts.col.values[idx]-cc*CH[2]]
    times=pd.Timestamp("1900-01-01")+pd.to_timedelta(tt,unit="h")
    df=pd.DataFrame(vals-273.15,index=times,columns=pts.index.astype(str)); df.index.name="utc"
    df.to_parquet(out); return "ok"
t=time.time(); m=pd.Timestamp("2015-06-01"); jobs=[]
while m<=pd.Timestamp.now(): jobs+= [(m,v) for v in VARS]; m+=pd.offsets.MonthBegin()
for i,(m,v) in enumerate(jobs):
    try: s=one(m,v)
    except Exception as e: s=f"fail {e}"
    print(i+1,len(jobs),v,f"{m:%Y%m}",s,round(time.time()-t),flush=True)
