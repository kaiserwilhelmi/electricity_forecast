"""Core of the 31-day electricity demand forecast: data assembly, features, four demand models, weather paths,
benchmarks and daily aggregation. Every rule here follows the reviewed plan (judge verdict Nov 27 2026).

Sources: U.S. EIA Form EIA-930 (demand, operator day-ahead forecast); Copernicus ERA5 (actual weather);
NOAA GEFS v12 (forecast weather); U.S. Census Bureau Vintage 2024 metro population (weights)."""
import glob, os, numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
import lightgbm as lgb

REGIONS = ["CAL", "CAR", "CENT", "FLA", "MIDA", "MIDW", "NE", "NW", "NY", "SE", "SW", "TEN", "TEX"]
NAMES = {"CAL": "California", "CAR": "Carolinas", "CENT": "Central", "FLA": "Florida", "MIDA": "Mid-Atlantic",
         "MIDW": "Midwest", "NE": "New England", "NW": "Northwest", "NY": "New York", "SE": "Southeast",
         "SW": "Southwest", "TEN": "Tennessee", "TEX": "Texas"}
# Region time zone from EIA930_Reference_Tables.xlsx (Regions sheet). Day boundary = local STANDARD time.
TZNAME = {"CAL": "Pacific", "CAR": "Eastern", "CENT": "Central", "FLA": "Eastern", "MIDA": "Eastern", "MIDW": "Eastern",
          "NE": "Eastern", "NW": "Mountain", "NY": "Eastern", "SE": "Central", "SW": "Arizona", "TEN": "Central", "TEX": "Central"}
STD_OFFSET = {"Eastern": -5, "Central": -6, "Mountain": -7, "Arizona": -7, "Pacific": -8}
CLOCK_TZ = {"Eastern": "America/New_York", "Central": "America/Chicago", "Mountain": "America/Denver",
            "Arizona": "America/Phoenix", "Pacific": "America/Los_Angeles"}
QUANTILES = np.round(np.arange(0.05, 0.951, 0.05), 2)   # 19 quantiles
TRAIN_YEARS = 3                                         # rolling training window (fixed before tuning)

# ---------------------------------------------------------------- data
def std_day(utc, region):
    """Local standard-time calendar day for UTC timestamps (every day has 24 hours)."""
    return (utc + pd.Timedelta(hours=STD_OFFSET[TZNAME[region]])).dt.floor("D") if hasattr(utc, "dt") else \
        (utc + pd.Timedelta(hours=STD_OFFSET[TZNAME[region]])).floor("D")

def load_era5(dirs, points):
    """Region hourly weather (population-weighted mean of point values): T and Td in deg C, indexed by UTC hour."""
    frames = {}
    for var in ("t2m", "d2m"):
        fs = []
        for d in dirs:
            fs += sorted(glob.glob(f"{d}/{var}_*.parquet"))
        parts = [pd.read_parquet(f) for f in fs]
        x = pd.concat(parts).sort_index()
        x = x[~x.index.duplicated(keep="last")]
        frames[var] = x
    common = frames["t2m"].index.intersection(frames["d2m"].index)
    frames = {k: v.loc[common] for k, v in frames.items()}
    # Fill short source gaps (ARCO-ERA5 lacks 2026-11-18) with the mean of the same hour the day before and after;
    # longer gaps stay NaN and are dropped from fitting.
    for k, v in frames.items():
        fill = (v.shift(24, freq="h").reindex(v.index) + v.shift(-24, freq="h").reindex(v.index)) / 2
        frames[k] = v.fillna(fill)
    out = {}
    for reg in REGIONS:
        p = points[points.region == reg]
        w = p.weight.values / p.weight.sum()
        cols = p.index.astype(str)
        out[reg] = pd.DataFrame({"T": frames["t2m"][cols].values @ w, "Td": frames["d2m"][cols].values @ w},
                                index=frames["t2m"].index)
    return out

def dewpoint_from_rh(T, RH):
    """Magnus formula (b=17.62, c=243.12 deg C)."""
    RH = np.clip(RH, 1, 100)
    g = np.log(RH / 100.0) + 17.62 * T / (243.12 + T)
    return 243.12 * g / (17.62 - g)

# ---------------------------------------------------------------- calendar
_HOL = USFederalHolidayCalendar().holidays("2014-01-01", "2028-12-31")
HOLIDAYS = set(pd.DatetimeIndex(_HOL).normalize())

def add_features(df, region, wx_hist=None):
    """df: index = UTC hour, columns T, Td (weather for these hours). wx_hist: earlier hours of T to build lags.
    Returns feature frame with local clock hour, weekday, holidays, lags and moving averages."""
    T = df["T"]
    if wx_hist is not None and len(wx_hist):
        T_all = pd.concat([wx_hist["T"], T]); T_all = T_all[~T_all.index.duplicated(keep="last")].sort_index()
    else:
        T_all = T
    f = pd.DataFrame(index=df.index)
    f["T"] = T.values; f["Td"] = df["Td"].values
    for k in (1, 2, 3):
        f[f"T_l{k}"] = T_all.shift(k).reindex(df.index).values
    f["T_ma24"] = T_all.rolling(24, min_periods=12).mean().reindex(df.index).values
    f["T_ma48"] = T_all.rolling(48, min_periods=24).mean().reindex(df.index).values
    for c in ("T_l1", "T_l2", "T_l3", "T_ma24", "T_ma48"):
        f[c] = f[c].fillna(f["T"])
    local = df.index.tz_localize("UTC").tz_convert(CLOCK_TZ[TZNAME[region]])
    f["hour"] = local.hour; f["dow"] = local.dayofweek; f["month"] = local.month; f["doy"] = local.dayofyear
    d = local.tz_localize(None).normalize()
    f["hol"] = d.isin(HOLIDAYS).astype(int)
    f["hol_prev"] = (d + pd.Timedelta(days=1)).isin(HOLIDAYS).astype(int)   # day before a holiday
    f["hol_next"] = (d - pd.Timedelta(days=1)).isin(HOLIDAYS).astype(int)   # day after a holiday
    f["xmas"] = (((local.month == 12) & (local.day >= 24)) | ((local.month == 1) & (local.day <= 2))).astype(int)
    f["trend"] = (df.index - pd.Timestamp("2015-01-01")) / pd.Timedelta(days=365.25)
    return f

# ---------------------------------------------------------------- four demand models
def _onehot(v, n, offset=0):
    m = np.zeros((len(v), n)); m[np.arange(len(v)), np.asarray(v) - offset] = 1; return m

def _vanilla_X(f, recency=False):
    """GEFCom2012 benchmark ('vanilla') design: trend + month + weekday x hour + hour x T^1..3 + month x T^1..3,
    with holiday x hour. Recency version adds hour x lagged temperatures and moving averages (Wang, Liu, Hong 2016)."""
    H = _onehot(f.hour, 24); M = _onehot(f.month, 12, 1)
    dow = np.where(f.hol == 1, 6, f.dow)            # holidays treated like Sundays, plus own effect
    WH = _onehot(dow * 24 + f.hour, 168)
    T = f["T"].values[:, None] / 10.0
    cols = [np.ones((len(f), 1)), f.trend.values[:, None], M[:, 1:], WH[:, 1:],
            H * T, H * T**2, H * T**3, M * T, M * T**2, M * T**3,
            H * f.hol.values[:, None], f[["hol_prev", "hol_next", "xmas"]].values]
    if recency:
        for c in ("T_l1", "T_l2", "T_ma24", "T_ma48"):
            x = f[c].values[:, None] / 10.0
            cols += [H * x, H * x**2]
    return np.hstack(cols)

class OLSModel:
    def __init__(self, recency=False): self.recency = recency; self.name = "recency" if recency else "vanilla"
    def fit(self, f, y):
        X = _vanilla_X(f, self.recency); lam = 1e-3
        self.b = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y); return self
    def predict(self, f): return _vanilla_X(f, self.recency) @ self.b

class AdditiveModel:
    """Additive model with smooth effects, fitted as penalised splines (ridge on B-spline bases):
    smooth temperature effect by 4-hour block, smooth T_ma24 and dew point, periodic day of year, weekday x hour."""
    name = "additive"
    def _X(self, f, fit=False):
        if fit:
            self.sT = SplineTransformer(n_knots=10, degree=3, extrapolation="linear").fit(f[["T"]].values)
            self.sM = SplineTransformer(n_knots=8, degree=3, extrapolation="linear").fit(f[["T_ma24"]].values)
            self.sD = SplineTransformer(n_knots=6, degree=3, extrapolation="linear").fit(f[["Td"]].values)
            self.sY = SplineTransformer(n_knots=12, degree=3, extrapolation="periodic").fit(np.array([[1], [366]]))
        bT = self.sT.transform(f[["T"]].values); blk = _onehot(f.hour // 4, 6)
        TB = np.hstack([bT * blk[:, [k]] for k in range(6)])
        dow = np.where(f.hol == 1, 6, f.dow)
        return np.hstack([TB, self.sM.transform(f[["T_ma24"]].values), self.sD.transform(f[["Td"]].values),
                          self.sY.transform(f[["doy"]].values), _onehot(dow * 24 + f.hour, 168),
                          f[["hol", "hol_prev", "hol_next", "xmas", "trend"]].values])
    def fit(self, f, y):
        X = self._X(f, fit=True); self.r = Ridge(alpha=1.0).fit(X, y); return self
    def predict(self, f): return self.r.predict(self._X(f))

GBM_FEATS = ["T", "Td", "T_l1", "T_l2", "T_l3", "T_ma24", "T_ma48", "hour", "dow", "doy", "hol", "hol_prev", "hol_next", "xmas"]
class GBMModel:
    """LightGBM on weather and calendar, fitted to demand after removing a linear time trend (trees cannot extrapolate a trend)."""
    name = "gbm"
    def fit(self, f, y):
        # trend slope estimated net of season, hour and temperature, so the detrending does not absorb seasonality
        A = np.c_[np.ones(len(f)), f.trend.values, _onehot(f.month, 12, 1)[:, 1:], _onehot(f.hour, 24)[:, 1:],
                  f["T"].values, f["T"].values**2, f["Td"].values]
        self.tb = np.linalg.lstsq(A, y, rcond=None)[0][:2]
        A = np.c_[np.ones(len(f)), f.trend.values]
        self.m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1, n_jobs=1)
        self.m.fit(f[GBM_FEATS], y - A @ self.tb); return self
    def predict(self, f):
        return self.m.predict(f[GBM_FEATS]) + np.c_[np.ones(len(f)), f.trend.values] @ self.tb

def make_models(): return [OLSModel(False), OLSModel(True), AdditiveModel(), GBMModel()]

def feat_ok(feat):
    return np.isfinite(feat[["T", "Td", "T_l1", "T_l2", "T_l3", "T_ma24", "T_ma48"]].values).all(1)

def fit_models(feat, y):
    ok = np.isfinite(y) & feat_ok(feat)
    return [m.fit(feat[ok], y[ok]) for m in make_models()]

def predict_combined(models, feat):
    """Equal average of the four models (the published combination)."""
    P = np.vstack([m.predict(feat) for m in models])
    return P.mean(0), P

# ---------------------------------------------------------------- daily aggregation
def daily(series_utc, region):
    """Daily total (MWh) and peak hour (MW) on local standard-time days; days with < 24 hours dropped."""
    s = pd.Series(np.asarray(series_utc), index=series_utc.index if hasattr(series_utc, "index") else None)
    d = std_day(pd.Series(s.index, index=s.index), region)
    g = s.groupby(d.values)
    out = pd.DataFrame({"total": g.sum(min_count=24), "peak": g.max(), "n": g.count()})
    return out[out.n == 24].drop(columns="n")

def wquantile(values, weights, qs):
    o = np.argsort(values); v = values[o]; w = weights[o]; c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, v)
