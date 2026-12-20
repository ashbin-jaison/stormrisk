# Daily MEPS warnings (prototype)

This folder turns each morning's MEPS ensemble forecast from MET Norway into Paper III warnings for all 356 municipalities, plus county wind for the loss forecasts. Running it costs nothing: it runs as a scheduled GitHub Actions job, and its output is plain JSON served by GitHub Pages.

**This is a research prototype, not an official warning service.** Official warnings come from MET Norway: https://www.met.no and https://www.yr.no.

## What one run does

1. **Fetch the forecast.** `meps_daily.py` opens the newest lagged MEPS ensemble on thredds.met.no over OPeNDAP (`mepslatest/meps_lagged_6_h_latest_2_5km_latest.nc`). It reads 10 m wind for lead days 1 and 2, twelve hours at a time, only over the box of grid cells that hold population. Members are read in parallel worker processes, each with its own connection: 4 by default, set with `STORMRISK_WORKERS`. Do not raise it much: with 8, thredds.met.no started answering "429 Too Many Requests". Without `--date`, lead day 1 is the first UTC day the run fully covers (18+ hourly steps). With `STORMRISK_RUN_HOUR=0`, as in the daily job, only the 00 UTC run is used, so lead day 1 is today; if thredds still serves an older run, the script stops without writing. A day already done from the same run is skipped.
2. **Daily maximum.** For each grid cell it takes the day's maximum wind, as was done for NORA3 in the papers.
3. **Area averages.** It averages that over each municipality and county using `weights.npz`, weighted by population.
4. **Calibration.** It corrects each member to NORA3 with the quantile tables in `calibration.json`.
5. **Warning levels.** It applies the DMG-WS thresholds (nested) and the RP-WS 2/10/25-year return values from `public/data/paper3.json`. A level is issued when more than half the members exceed it; the paper used more than 5 of 10.

It writes four kinds of file:

| File | Contents |
|---|---|
| `pipeline/live/<day>.json` | Corrected members per municipality and county, levels, run metadata. Same shape as a `forecast` entry in paper3.json. |
| `pipeline/live/latest.json` | A copy of the newest day. |
| `pipeline/live/index.json` | The list of days available. |
| `pipeline/archive/<day>_raw.csv.gz` | Uncorrected winds, kept for refitting the calibration (gzip, about 100 kB a day). |

Each daily JSON file is about 100 kB with 30 members.

## Files

| File | What it is |
|---|---|
| `meps_daily.py` | The daily job. It also builds the weights. |
| `build_calibration.py` | One-off, run locally. Builds `calibration.json` from the archived Paper III MEPS and NORA3 series. Reads only wind columns, never losses. |
| `calibration.json` | Quantile tables, raw MEPS → NORA3, per municipality, county and lead day, from 8 Nov 2016 to 4 Feb 2020. |
| `weights.npz` | Grid-cell weights per municipality on the MEPS grid. Built once with `--build-weights`; see below. |
| `daily-warnings.yml` | GitHub Actions workflow template. |
| `requirements.txt` | Python packages. |

## Set-up

```powershell
pip install -r pipeline/requirements.txt
```

**1. Calibration (already built).** On the four Paper III storms, the pooled tables reproduce the paper's per-member correction to a median of 0.09 m/s (95th percentile 0.65 m/s).

```powershell
python pipeline/build_calibration.py "<archive folder>"
```

**2. Weights.** This needs the MET server to be reachable. The papers weighted by the SSB 1 km population grid (`NOR1000M_POP_*.csv`, averaged over 2001–2019); give that file with `--pop-grid`. Without it, every grid cell in a municipality counts equally. That differs from the papers and is recorded in each output file.

```powershell
python pipeline/meps_daily.py --build-weights --kommuner "<...>\AdministrativeBoundariesNorway.zip" --pop-grid "<...>\NOR1000M_POP_AVG.csv"
```

**3. Test run without writing anything:**

```powershell
python pipeline/meps_daily.py --dry-run
```

**4. Daily schedule.**
- Set up in `ashbin-jaison/stormrisk`: `.github/workflows/daily-warnings.yml` (a copy of `daily-warnings.yml`) and `pipeline/` with `meps_daily.py`, `calibration.json`, `weights.npz`, `requirements.txt` and this README.
- It is scheduled at 04:17, 07:17, 10:17 and 14:17 UTC (minutes past the hour, when GitHub is less busy). GitHub often starts scheduled jobs hours late, so the script reads the 00 UTC run by name (`mepslatest/meps_lagged_6_h_latest_2_5km_<YYYYMMDD>T00Z.nc`, kept for about a day) rather than the newest file. The first attempt that finds it publishes `data/live/` and commits; the others find the day done and stop.
- Run it by hand from the repository's Actions tab ("Run workflow"), or with `gh workflow run daily-warnings.yml -R ashbin-jaison/stormrisk`.
- When all three attempts fail (thredds down), GitHub emails the repository owner, and the Forecast page keeps the previous day with a "not updated today" note.
- Redeploying the site must keep `.github/`, `pipeline/` and `data/live/` in that repository; see the main README.

## Known limits

- **Provisional calibration.** MEPS has been upgraded since 2020: its ensemble size and set-up changed. The tables are pooled over the old 10 members, while the live ensemble has more members, which don't match the old ones one to one. Refit the tables once the raw archive holds a season or more of forecasts, using NORA3 for the same days. Until then, treat the warning levels as indicative.
- **Beyond the tables.** Above the largest 2016–2020 value, a forecast keeps the table's top offset. The paper's mapping capped it instead.
- **Data volume.** The lagged 30-member ensemble is about 5 GB per run over OPeNDAP. The first real test (run 15 Dec 2026 12 UTC, 30 members) took 27 minutes from a home connection.
- **Server dependency.** If thredds.met.no is down or late, the run fails and nothing is committed. Rerun it by hand with a `--date`.
- **Not yet in the app.** The website does not show the live files yet. They use the same shape as the Paper III storm forecasts, so the Warnings page can show them as an extra "Today" event. Its ensemble rule must use "more than half" rather than "more than 5".

**Credits.** Weather data: MET Norway, MEPS, CC BY 4.0. Thresholds: Jaison et al. (2025), Meteorological Applications 32(4), e70087.

## Comparison with MET's warnings (`metalerts.py`)

After the forecast, the job runs `metalerts.py`. For each finished forecast day it reads MET's issued warnings
from MetAlerts 2.0 (`api.met.no/weatherapi/metalerts/2.0/all.json`, about 30 days back), keeps land wind warnings
(event `wind`), and counts a warning for a municipality when at least half of its population lies inside the warning
area. The population points are `kommune_points.npz`: the longitude and latitude of the weighted MEPS cells in
`weights.npz` (rebuild it with the weights if the grid changes). It writes `pipeline/met/<day>.json` and
`pipeline/met/verification.json`, which pairs MET's levels with StormRisk's (lead 1 and lead 2, both rules) for each day.
These are kept in the repository for later evaluation and are not shown on the website.
Every message counts, updates included, so a warning that was later lowered counts at its highest level.
MetAlerts data: MET Norway, CC BY 4.0.
