"""Recent hourly ERA5/ERA5T (about 6 days behind real time) at the region weather points, for months the NCAR copy lacks.
Source: Copernicus Climate Change Service ERA5, Google ARCO-ERA5 public store (gcp-public-data-arco-era5, full_37-1h-0p25deg-chunk-1.zarr-v3).
Writes the same per-month files as pull_era5.py; the file is rewritten each run while the month is incomplete."""
import sys, os, json, time, numpy as np, pandas as pd, requests, numcodecs
from concurrent.futures import ThreadPoolExecutor
pts=pd.read_csv(sys.argv[1]); outdir=sys.argv[2]; start=pd.Timestamp(sys.argv[3]); W=int(sys.argv[4]) if len(sys.argv)>4 else 8
B="https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
S=requests.Session(); S.mount("https://",requests.adapters.HTTPAdapter(pool_maxsize=W))
meta=S.get(B+"/.zmetadata",timeout=60).json()["metadata"]; stop=pd.Timestamp(meta[".zattrs"]["valid_time_stop_era5t"])+pd.Timedelta(hours=23)
codec=numcodecs.get_codec(meta["2m_temperature/.zarray"]["compressor"])
rows=np.rint((90-pts.lat)/0.25).astype(int).values; cols=np.rint((pts.lon%360)/0.25).astype(int).values
T0=pd.Timestamp("1900-01-01")   # ARCO time index = hours since 1900-01-01 (checked against its time array)
def get(var,t):
    i=int((t-T0)/pd.Timedelta(hours=1))
    for a in range(5):
        try:
            r=S.get(f"{B}/{var}/{i}.0.0",timeout=120); r.raise_for_status()
            return np.frombuffer(codec.decode(r.content),"<f4").reshape(721,1440)[rows,cols]-273.15
        except Exception: time.sleep(3*(a+1))
    return np.full(len(rows),np.nan,np.float32)
ex=ThreadPoolExecutor(W)
m=start.normalize().replace(day=1)
while m<=stop:
    hrs=pd.date_range(m,min(m+pd.offsets.MonthEnd()+pd.Timedelta(hours=23),stop),freq="h")
    for short,var in (("t2m","2m_temperature"),("d2m","2m_dewpoint_temperature")):
        vals=np.vstack(list(ex.map(lambda t: get(var,t),hrs)))
        df=pd.DataFrame(vals.astype("float32"),index=hrs,columns=pts.index.astype(str)); df.index.name="utc"
        df.to_parquet(f"{outdir}/{short}_{m:%Y%m}.parquet"); print(short,f"{m:%Y%m}",len(hrs),"hours, through",hrs[-1],flush=True)
    m+=pd.offsets.MonthBegin()
