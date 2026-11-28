"""Download EIA-930 six-month BALANCE files and build one BA-level hourly parquet.
Source: U.S. Energy Information Administration, Form EIA-930 (Hourly Electric Grid Monitor)."""
import sys, os, io, hashlib, subprocess, pandas as pd
dl, out = sys.argv[1], sys.argv[2]
files=[f"EIA930_BALANCE_{y}_{h}.csv" for y in range(2015,2027) for h in ("Jan_Jun","Jul_Dec") if not (y==2015 and h=="Jan_Jun")]
keep={"Balancing Authority":"ba","UTC Time at End of Hour":"utc_end","Local Time at End of Hour":"local_end","Demand Forecast (MW)":"df","Demand (MW)":"d_raw","Demand (MW) (Imputed)":"d_imputed","Demand (MW) (Adjusted)":"d_adj","Region":"region"}
parts=[];log=[]
for f in files:
    p=os.path.join(dl,f)
    if not os.path.exists(p) or os.path.getsize(p)<1000:
        r=subprocess.run(["curl","-sS","-L","--max-time","600","-o",p,f"https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/{f}"])
    sha=hashlib.sha256(open(p,"rb").read()).hexdigest()
    df=pd.read_csv(p,usecols=list(keep),thousands=",",low_memory=False).rename(columns=keep)
    df["utc_end"]=pd.to_datetime(df["utc_end"],format="%m/%d/%Y %I:%M:%S %p")
    for c in ("df","d_raw","d_imputed","d_adj"): df[c]=pd.to_numeric(df[c],errors="coerce").astype("float32")
    parts.append(df); log.append((f,os.path.getsize(p),sha,len(df))); print(f,len(df),flush=True)
a=pd.concat(parts,ignore_index=True)
a.to_parquet(out,index=False)
pd.DataFrame(log,columns=["file","bytes","sha256","rows"]).to_csv(out.replace(".parquet","_sources.csv"),index=False)
print("rows",len(a),"BAs",a.ba.nunique(),a.utc_end.min(),a.utc_end.max())
