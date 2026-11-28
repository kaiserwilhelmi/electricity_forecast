"""Benchmarks, quantile mixing and range calibration, shared by the live run and grading (copied from the backtest's
score.py and calibrate.py v4 without changes to the rules)."""
import numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from . import core as E

Q = E.QUANTILES
BUCKETS = {"1-7": (1, 7), "8-14": (8, 14), "15-21": (15, 21), "22-31": (22, 31)}
REPORT = {"day 1": (1, 1), "days 2-7": (2, 7), "days 8-14": (8, 14), "days 15-31": (15, 31)}
K = np.round(np.arange(0.7, 3.01, 0.05), 2)
HOL = set(USFederalHolidayCalendar().holidays("2014-01-01", "2030-12-31"))

def bucket_of(L):
    for k, (a, b) in BUCKETS.items():
        if a <= L <= b: return k

def group_of(L):
    for k, (a, b) in REPORT.items():
        if a <= L <= b: return k

def holx(d):
    d = pd.Timestamp(d); return d in HOL or (d - pd.Timedelta(days=1)) in HOL

def actual_daily(dem, region):
    """Daily total (MWh) and peak (MW) on local standard-time days from usable hours, and the operator's day-ahead."""
    d = dem[dem.region == region].set_index("utc").sort_index()
    a = E.daily(d.demand.where(d.usable).dropna(), region)
    o = E.daily(d.op_fcst.where(d.op_usable).dropna(), region)
    return a, o

def benchmarks(region, D, act):
    """Normal for the date (five-year same-weekday mean scaled to the last 28 days; needs 20 matched days) and same day
    last week, for days 1-31 of the forecast issued on D."""
    day0 = E.std_day(D + pd.Timedelta(hours=16), region)
    lastwk = pd.date_range(day0 - pd.Timedelta(days=7), periods=7, freq="D"); lw = act.reindex(lastwk)
    last28 = pd.date_range(day0 - pd.Timedelta(days=28), periods=28, freq="D")
    days = pd.date_range(day0 + pd.Timedelta(days=1), periods=31, freq="D")
    def normal(dd, col):
        v = np.vstack([act[col].reindex(dd - pd.Timedelta(days=364 * k)).values for k in range(1, 6)]); n = np.isfinite(v).sum(0)
        with np.errstate(all="ignore"): return np.where(n >= 3, np.nanmean(v, 0), np.nan)
    out = {}
    for col in ("total", "peak"):
        n28 = normal(last28, col); a28 = act[col].reindex(last28).values; ok = np.isfinite(n28) & np.isfinite(a28)
        scale = a28[ok].sum() / n28[ok].sum() if ok.sum() >= 20 else np.nan
        raw = normal(days, col)
        same = [lw[col].values[[j for j in range(7) if lastwk[j].dayofweek == td.dayofweek][0]] for td in days]
        out[col] = {"normal": raw * scale, "normal_raw": raw, "flat_week": np.array(same, float)}
    return days, out

def mix_quantiles(sim_by_path, kinds, e_last, lead, phi, w):
    """Weighted mixture of path simulations: weight w on GEFS paths, 1-w on past-years paths, error correction
    e_last * phi**lead."""
    sim = np.vstack(sim_by_path).astype(float) * (1 + np.nan_to_num(e_last) * phi ** lead)
    kinds = np.asarray(kinds); wk = {"ens": w, "clim": 1 - w}
    weights = np.array([wk[k] / max((kinds == k).sum(), 1) for k in kinds])
    if weights.sum() == 0: return np.full(len(Q), np.nan)
    return E.wquantile(sim.ravel(), np.repeat(weights[:, None], sim.shape[1], 1).ravel(), Q)

def calib_k(cal, o, measure, lead, day):
    """Range scale k known at issue time o (calibrate.py v4): the smallest k whose 10-90 band covered at least 80% of
    the previous 52 weeks' known targets (pooled across regions, by measure and lead bucket); holidays and the day after
    use their own k from two years of holiday targets, pooled across leads. k = 1 when there is too little history."""
    c = cal[(cal.measure == measure) & (cal.day < o)]
    if holx(day):
        h = c[c.holx & (c.day >= o - pd.Timedelta(days=730))]
        if len(h) >= 300: return _k(h)
    b = bucket_of(lead)
    g = c[(c.bucket == b) & (c.day >= o - pd.Timedelta(days=364))]
    if len(g) < 13 * 20 * (10 if b == "22-31" else 7): return 1.0
    return _k(g)

def _k(g):
    lo = g.l10.values[:, None] * K[None, :]; hi = g.l90.values[:, None] * K[None, :]; ly = g.ly.values[:, None]
    cov = ((lo <= ly) & (ly <= hi)).mean(0); ok = np.where(cov >= 0.80)[0]
    return float(K[ok[0]] if len(ok) else K[-1])

def scale(q, k):
    q = np.asarray(q, float); return q[9] * (q / q[9]) ** k

def pinball(qv, y):
    d = y - np.asarray(qv); return float(np.mean(np.maximum(Q * d, (Q - 1) * d)))
