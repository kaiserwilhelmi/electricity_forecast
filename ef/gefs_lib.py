"""Read single fields from NOAA GEFS (public bucket noaa-gefs-pds) by byte range.
Source: NOAA Global Ensemble Forecast System, NOAA Open Data Dissemination on AWS."""
import requests, eccodes, numpy as np
BASE="https://noaa-gefs-pds.s3.amazonaws.com"
S=requests.Session()
def url(date, member, fh, cyc="00"):
    return f"{BASE}/gefs.{date}/{cyc}/atmos/pgrb2ap5/{member}.t{cyc}z.pgrb2a.0p50.f{fh:03d}"
def index(u):
    r=S.get(u+".idx",timeout=60); r.raise_for_status()
    rows=[l.split(":") for l in r.text.strip().split("\n")]
    out={}
    for i,x in enumerate(rows):
        end=int(rows[i+1][1])-1 if i+1<len(rows) else None
        out[(x[3],x[4])]=(int(x[1]),end)
    return out
def field(u, idx, var, level):
    a,b=idx[(var,level)]
    r=S.get(u,headers={"Range":f"bytes={a}-{'' if b is None else b}"},timeout=120); r.raise_for_status()
    h=eccodes.codes_new_from_message(r.content)
    try:
        v=eccodes.codes_get_values(h); ni=eccodes.codes_get(h,"Ni"); nj=eccodes.codes_get(h,"Nj")
        la1=eccodes.codes_get(h,"latitudeOfFirstGridPointInDegrees"); lo1=eccodes.codes_get(h,"longitudeOfFirstGridPointInDegrees")
        di=eccodes.codes_get(h,"iDirectionIncrementInDegrees"); dj=eccodes.codes_get(h,"jDirectionIncrementInDegrees")
    finally: eccodes.codes_release(h)
    return v.reshape(nj,ni), dict(ni=ni,nj=nj,la1=la1,lo1=lo1,di=di,dj=dj), len(r.content)
