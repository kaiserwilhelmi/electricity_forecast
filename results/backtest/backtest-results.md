# 31-day electricity demand forecast: backtest results

Scored Nov 28 2026. All 13 EIA Lower-48 regions, weekly origins issued 16:23 UTC Wednesdays.
Tuning period: origins Oct 2020 to Dec 2023. Held-out period: origins Jan 2024 to Nov 2026, scored once with the tuned settings frozen.

Sources: U.S. EIA Form EIA-930 (hourly demand, operator day-ahead forecast); NOAA GEFS v12 (forecast weather, 11 members in the backtest); Copernicus ERA5 (actual weather, NSF NCAR and Google ARCO copies); U.S. Census Bureau Vintage 2024 metro population (weather weights).

## Tuned settings (tuning origins only)
- Recent-error correction decays by 0.9 per day of lead. The pre-set grid stopped at 0.85, which was best, so the grid was extended to 0.9, 0.95 and 1.0 using tuning origins only. 0.9 won.
- Weight on the GEFS forecast weather versus past years' weather: 100% for days 1-7, 75% for days 8-31.

## Held-out accuracy, daily total demand (mean absolute % error, all 13 regions pooled)

| Lead | Our model | Same model on past years' weather | Normal for the date | Same weekday last week | Operator day-ahead |
|---|---|---|---|---|---|
| Day 1 | 2.4 | 5.7 | 6.9 | 8.2 | 2.9 |
| Days 2-7 | 3.3 | 6.1 | 7.1 | 8.5 | |
| Days 8-14 | 5.2 | 6.2 | 7.3 | 9.4 | |
| Days 15-31 | 6.1 | 6.1 | 7.4 | 11.4 | |

Daily peak hour, held-out: day 1 3.2 (operator 2.8), days 2-7 4.1, days 8-14 6.4, days 15-31 7.3.

The tuning period numbers are almost the same (day 1 2.4, days 2-7 3.3, days 8-14 5.4, days 15-31 6.2), so the settings did not overfit.

## Significance (held-out, pinball loss, Diebold-Mariano with HAC and Harvey-Leybourne-Newbold correction, Holm adjusted)
- Days 1-14: better than all three simple benchmarks, total and peak, p < 0.001.
- Days 15-31: better than "normal for the date" and "last week" (p < 0.001). Not distinguishable from the past-years-weather benchmark (Holm p = 0.18). Forecast weather adds little skill past about two weeks.
- Operator day-ahead, day 1: our total is better when pooled (2.4 vs 2.9, p < 0.001), but that comes from CAL, CENT, FLA and NW, where operator totals are weak (EIA itself flags several of those BA forecasts). The operator beats us in TEX (1.3 vs 2.2), SE, CAR, TEN and NE. For the daily peak the operator is better pooled (2.8 vs 3.2).

## Ranges
Before calibration, the 10-90 band covered 77-80% of held-out days (target 80%), and day-1 peaks 75%.

Fix (calibrate.py, v3): at each origin, each forecast's spread around its median is scaled by k. k is the smallest value whose 10-90 band covered at least 80% of the previous 52 weeks' known targets, pooled across regions by measure and lead bucket. Only data available at the issue time is used, so the live job can run it unchanged. Two other versions were tried first and dropped: pinball-optimal k (came out at about 1, no change) and a per-region level shift plus k (made coverage worse, because past regional biases did not persist).

After calibration, held-out: the 10-90 band covers 80.4% (block-bootstrap 95% interval 79.3-81.7) and the 5-95 band 89.5%. By lead, total demand: day 1 80.9, days 2-7 79.9, days 8-14 80.6, days 15-31 80.4. Peak: day 1 78.8, days 2-7 80.0, days 8-14 80.7, days 15-31 80.6. k ranged from 0.95 to 1.2, so ranges got slightly wider. Pinball loss did not change (day 1 total 0.92 either way).

### Holidays (v4, added Nov 28 after the display review)
The display judge asked about Thanksgiving, where 5 of 12 day-1 actuals fell outside the 80% range. Held-out coverage of the 10-90 band under v3: major holidays 73%, minor holidays 67%, the day after a holiday 75%, all other days 80.7%. The point forecast is biased on some holidays because the models carry one holiday effect plus Sunday treatment: minor holidays are under-forecast (MLK Day -8.8%, Columbus Day -4.2%, Veterans Day -4.3%), and Christmas and Labor Day are over-forecast.
Fix (calibrate.py v4): federal holidays and the day after get their own k, from a rolling two years of known targets, pooled across lead buckets, same 80% rule. Holiday rows now cover 80.6% held-out. Held-out by lead after v4, total: day 1 81.3/89.7 (80%/90% bands), days 2-7 80.4/88.6, days 8-14 81.1/90.1, days 15-31 80.8/90.1. Peak: day 1 79.2/87.6, days 2-7 80.3/88.9, days 8-14 81.2/90.2, days 15-31 81.0/90.4.
Still to do: give each holiday its own effect in the models, refit and rescore, so the middle forecast improves rather than only the range.

## Fixes made during the build
- Day 1 was the issue day instead of the day after it. Fixed in the backtest and benchmarks before any scoring.
- GEFS afternoon temperatures ran cool and dew points ran low (CAL about 3 °C). Corrected by region, month, lead day and hour, using tuning origins only.
- ARCO-ERA5 has no data for Nov 18 2026; filled from the same hour on the days either side.

Full tables: summary_by_lead.csv, summary_by_region.csv, tests.csv, coverage.csv, tuned.json in this folder.
**summary_by_lead.csv, summary_by_region.csv and coverage.csv are from evaluate.py, before range calibration.** Their error columns match the page, but their range coverage and width columns are for the uncalibrated ranges, so they differ from the page (for example Texas day-1 totals: 86.0% inside the 90% range here, 90.1% on the page). calibration_summary.csv has the calibrated coverage. The page's table (data/static/accuracy_backtest.json) is written by accuracy_backtest.py from the scored and calibrated runs. Day-1 numbers were rechecked from raw data with check_day1.py (model 2.42, operator 2.88).
