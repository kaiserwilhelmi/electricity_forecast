"""Build hourly regional demand and operator day-ahead forecast from BA-level EIA-930 data.
Membership = EIA region codes from EIA930_Reference_Tables.xlsx; each BA counts only between its first and last reported hour.
 Checked Nov 28 2026: WACM (~3.7 GW) and WAUW retired Apr 1 2026; SWPW (~2.7 GW) and BHBA (~0.9 GW) start then, all in NW, so NW stays continuous.
Screening rule v1 (written before any model training):
 an hour of a BA's raw demand is flagged if it is missing, <= 0, or outside
 [median/ K, median * K] of that BA's own rolling 31-day same-hour median (K=3), or EIA itself replaced it (imputed column filled).
 A region-hour is usable only if flagged BAs account for < 2% of the region's typical demand; small flagged BAs are filled
 with EIA's adjusted value for the total but the hour stays marked 'partly filled'."""
import sys, pandas as pd, numpy as np, openpyxl
a=pd.read_parquet(sys.argv[1]); ref=sys.argv[2]; out=sys.argv[3]
wb=openpyxl.load_workbook(ref,read_only=True); rows=list(wb["BAs"].iter_rows(values_only=True))
bas=pd.DataFrame(rows[1:],columns=rows[0]); bas=bas[(bas["U.S. BA"]=="Yes")&(bas["Generation Only BA"]=="No")]
regmap=dict(zip(bas["BA Code"],bas["Region/Country Code"]))
a=a[a.ba.isin(regmap)].copy(); a["region"]=a.ba.map(regmap)
a["utc"]=a.utc_end-pd.Timedelta(hours=1)   # hour beginning, UTC
a=a.drop_duplicates(["ba","utc"]).sort_values(["ba","utc"])
a["hod"]=a.utc.dt.hour
span=a[a.d_raw>0].groupby("ba").utc.agg(["min","max"])
a=a.merge(span,left_on="ba",right_index=True,how="inner")
a=a[(a.utc>=a["min"])&(a.utc<=a["max"])].drop(columns=["min","max"])  # BA counted only inside its own reporting span
x=a.d_raw.where(a.d_raw>0)
med=x.groupby([a.ba,a.hod]).transform(lambda s: s.rolling(31,min_periods=10,center=True).median())
bad=x.isna()|(x>3*med)|(x<med/3)|a.d_imputed.notna()
a["flag"]=bad
a["d_use"]=np.where(bad,a.d_adj,a.d_raw)          # value used in the regional total
a["typ"]=med.fillna(a.groupby("ba").d_raw.transform("median"))
a["df_ok"]=a["df"].where((a["df"]>0)&(a["df"]<3*a.typ)&(a["df"]>a.typ/3))
g=a.groupby(["region","utc"])
r=pd.DataFrame({"demand":g.d_use.sum(min_count=1),"n_ba":g.ba.count(),
  "flag_share":g.apply(lambda d:(d.typ*d.flag).sum()/max(d.typ.sum(),1e-9),include_groups=False),
  "missing_any":g.d_use.apply(lambda s:s.isna().any()),
  "op_fcst":g.df_ok.sum(min_count=1),"op_fcst_share":g.apply(lambda d:(d.typ*d.df_ok.notna()).sum()/max(d.typ.sum(),1e-9),include_groups=False)}).reset_index()
r["usable"]=(r.flag_share<0.02)&(~r.missing_any)
r["op_usable"]=r.op_fcst_share>0.98
r.to_parquet(out,index=False)
s=r.groupby("region").agg(first=("utc","min"),last=("utc","max"),hours=("utc","count"),usable=("usable","mean"),op_usable=("op_usable","mean"),mean_mw=("demand","mean"))
print(s.round(3).to_string())
ba_flag=a.groupby("ba").flag.mean().sort_values(ascending=False).head(12); print(ba_flag.round(3).to_string())
