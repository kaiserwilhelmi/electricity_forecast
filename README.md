# Electricity demand forecast

A daily forecast of electricity use for the 13 U.S. grid regions that the Energy Information Administration reports
on Form EIA-930. Each forecast covers the next 31 days, with a daily total and a daily peak hour for every region,
and 19 quantiles for each (the page shows the 80% and 90% ranges). The page is at
https://dawsonwilhelmi.com/electricity_forecast/.

Every forecast is frozen when it is issued. The file goes into `forecasts/` and its SHA-256 goes into
`forecasts/record.csv` in the same commit. Force pushes to `main` are blocked (since Nov 28 2026 at 20:46 UTC, six minutes after the first forecast), so the git history shows when each
file first appeared and that it has not changed since. Forecasts are graded in `results/live_scores.csv` once the
target day has ended and EIA has posted all 24 hours. A scored row is never rescored, and the actual used is stored
with it.

`forecasts/runs.csv` logs every run that made or missed a forecast, with its method, trigger, GitHub run id and
commit. The first forecast (Nov 28 2026) was a manual run; the headline live record on the page counts scheduled runs
only, one method at a time. Forecasts made as `v1-no-correction` ran without the recent-error correction. Each run
re-hashes every frozen file against `record.csv` and stops if one has changed. It also stops, freezing nothing, if any
GEFS file is missing, any quantile is not finite, or weather ends before 12:00 UTC on the issue day, so a backup run
can try again. If every run fails, the day is logged as missed. GitHub sometimes starts scheduled runs hours late; one that starts
after midnight UTC belongs to the previous day and never makes a forecast. A `made` row for a date supersedes a
`missed` row for it (on Nov 30 2026 a late retry logged that day as missed at 00:31 UTC, before this rule existed).

## How it works

- **Demand.** Hourly demand by balancing authority from EIA's six-month BALANCE files, summed into the 13 regions
  on today's region membership. I rebuild the regions from the balancing authorities because EIA fills gaps in its
  regional totals with the operators' own forecasts. An hour is left out if a utility's data is missing, filled in by
  EIA, or far outside its usual level (rule in `ef/demand.py`).
- **Weather.** 2 m temperature and dew point at 128 metro-area points, weighted by metro population (Census Vintage
  2024). Actual weather is ERA5/ERA5T. Forecast weather is NOAA's GEFS v12 ensemble, all 31 members, from the 00Z run
  of the issue day (to 16 days) and of the day before (days 17 to 31). Temperatures are bias-corrected by region,
  month, lead day and hour, using 2020 to 2023 only.
- **Models.** Four demand models on weather and calendar, averaged equally: the GEFCom2012 "vanilla" regression,
  the same with recency effects, an additive spline model, and LightGBM on a detrended target. They are refit for each
  month on the three years before it. Each weather path (31 GEFS members and up to ten past years' weather for the
  same dates) runs through the models, and whole days of the models' past errors are added to give the range.
- **Settings.** The recent-error correction (0.9 per day) and the weight on GEFS against past years' weather
  (1.0 for days 1 to 7, 0.75 after) were chosen on forecasts issued from October 2020 to December 2023 and then
  frozen. The ranges are scaled each day so that the 80% range covered 80% of the last 52 weeks of known targets;
  federal holidays and the day after get their own scale.

## Backtest

`results/backtest/` holds the scripts and results of the weekly backtest from October 2020 to November 2026, made with
the same models and settings as the live forecast. The model settings were chosen on 2020 to 2023 and frozen before the
January 2024 to November 2026 period was scored. The range widths were revised afterwards (see the last point below).
`accuracy_backtest.py` there writes the page's accuracy table.

The backtest differs from the live forecast in these ways:

- The live forecast does not yet apply the recent-error correction, because EIA's six-month file has not posted the
  hours it needs by 16:23 UTC. The backtest assumed they were there.
- The backtest used 11 GEFS members because of download size; the live run uses all 31.
- The backtest used EIA's final data and ERA5 weather for the morning of the issue day, and its screen for bad
  demand hours used a centered 31-day median, which looks 15 days past each hour.
- Backtest forecasts were weekly; live forecasts are daily.
- The range calibration was revised after I had seen its coverage on the held-out period, so the held-out range
  coverage is not a clean out-of-sample result.

The live forecast does not yet use the last day's demand, so its first week will likely miss by more than these
backtest figures. Held out, the average miss on daily totals was 2.4% for day 1, 3.3% for days 2 to 7, 5.2% for days
8 to 14 and 6.1% for days 15 to 31. The forecast beat every simple benchmark through day 14. Past day 14 it is a normal-weather outlook: it had a 17% smaller
average miss than the normal for the date (6.09% against 7.35%), and came within 1% of the same models run on past
years' weather (6.09% against 6.14%; the Diebold-Mariano test on pinball loss finds no significant difference, Holm
p = 0.18). The grid operators' own day-ahead forecasts were more accurate than mine in
seven regions and on daily peaks.

## Running it

```
pip install -r requirements.txt
python -m ef.live 2026-12-01   # forecast for an issue date (downloads EIA, ERA5T and GEFS data)
python -m ef.grade             # score forecasts whose days are known
python -m ef.page              # rebuild site/ data files
```

`.github/workflows/daily.yml` runs these at 16:23 UTC every day. GitHub can delay or drop scheduled runs, so backup
runs at 16:47, 17:17, 18:23 and 19:41 UTC each make the forecast only if it has not been frozen yet. The issue time is
recorded in every file. No API keys are needed.

## Sources

- U.S. Energy Information Administration, Form EIA-930 Hourly Electric Grid Monitor, six-month BALANCE files.
- NOAA Global Ensemble Forecast System v12, NOAA Open Data Dissemination program (bucket `noaa-gefs-pds`).
- Copernicus Climate Change Service, ERA5 hourly reanalysis (Hersbach et al. 2020), via the NSF NCAR copy on AWS and
  Google's ARCO-ERA5 store. Contains modified Copernicus Climate Change Service information.
- U.S. Census Bureau, Vintage 2024 metropolitan population estimates.

## Methods drawn on

- Hong, Pinson and Fan (2014), Global Energy Forecasting Competition 2012, International Journal of Forecasting 30(2),
  357-363. doi:10.1016/j.ijforecast.2013.07.001
- Wang, Liu and Hong (2016), Electric load forecasting with recency effect: a big data approach, International
  Journal of Forecasting 32(3), 585-597. doi:10.1016/j.ijforecast.2015.09.006
- Ke et al. (2017), LightGBM: a highly efficient gradient boosting decision tree, Advances in Neural Information
  Processing Systems 30, 3146-3154. https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree
- Gneiting and Raftery (2007), Strictly proper scoring rules, prediction, and estimation, JASA 102(477), 359-378.
  doi:10.1198/016214506000001437
- Diebold and Mariano (1995), Comparing predictive accuracy, JBES 13(3), 253-263. doi:10.1080/07350015.1995.10524599
- Harvey, Leybourne and Newbold (1997), Testing the equality of prediction mean squared errors, IJF 13(2), 281-291.
  doi:10.1016/S0169-2070(96)00719-4
- Holm (1979), A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6(2),
  65-70. https://www.jstor.org/stable/4615733
- Hersbach et al. (2020), The ERA5 global reanalysis, Quarterly Journal of the Royal Meteorological Society 146(730),
  1999-2049. doi:10.1002/qj.3803
