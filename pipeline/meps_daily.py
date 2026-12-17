"""
Daily impact-based storm warnings from the live MEPS ensemble (prototype).

For one forecast day D (default: today, UTC), from the 00 UTC MEPS run on thredds.met.no:
  1. read 10 m wind speed for every ensemble member, hour by hour, for D (lead day 1) and D+1 (lead day 2);
  2. take each grid cell's daily maximum (as for NORA3 in the papers);
  3. average over each municipality and county, weighted by population (pipeline/weights.npz);
  4. correct each member to NORA3 with the quantile tables in pipeline/calibration.json;
  5. apply the Paper III thresholds (DMG-WS and RP-WS) from public/data/paper3.json: a level is issued
     when more than half of the members exceed it (the paper: more than 5 of 10).

Writes (to pipeline/live, or to $STORMRISK_LIVE: data/live on the site)
  <D>.json                          corrected members per municipality and county, levels, run metadata
  latest.json                       copy of the newest day
  index.json                        list of available days
  pipeline/archive/<D>_raw.csv.gz   uncorrected municipality/county winds, kept to refit the calibration later

With STORMRISK_RUN_HOUR=0 (the daily job) only the 00 UTC run is used: if thredds still serves an older run, the
script stops without writing, and a later attempt picks the run up. A day already done from the same run is skipped.

Weather data: MET Norway, MEPS (CC BY 4.0). Not an official warning: see https://www.met.no / https://www.yr.no.

Usage
  python pipeline/meps_daily.py [--date YYYY-MM-DD] [--url OPENDAP_URL_OR_FILE] [--dry-run]
  python pipeline/meps_daily.py --build-weights --kommuner <Kommuner.shp> [--pop-grid <SSB 1 km csv>] [--url ...]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# the app's data folder: public/data in the source tree, data/ in the deployed site (set STORMRISK_DATA=data there)
APP_DATA = Path(os.environ.get("STORMRISK_DATA", HERE.parent / "public" / "data")).resolve()
# Output folder for the daily files. Kept outside public/ by default so nothing goes on the website until the
# live page is approved; the GitHub workflow sets STORMRISK_LIVE=data/live when it is time to publish.
LIVE = Path(os.environ.get("STORMRISK_LIVE", HERE / "live")).resolve()
ARCHIVE = HERE / "archive"
WEIGHTS = HERE / "weights.npz"
CALIB = HERE / "calibration.json"

THREDDS = "https://thredds.met.no/thredds/dodsC"
# The newest lagged ensemble (members of the last six hourly cycles). Used for today's run.
LATEST = "{base}/mepslatest/meps_lagged_6_h_latest_2_5km_latest.nc"
# The same folder keeps each hourly lagged run under its own name for about a day, so a given run can be read even
# when the job starts late (GitHub's scheduled jobs often start hours after the set time).
DATED = "{base}/mepslatest/meps_lagged_6_h_latest_2_5km_{y}{m}{d}T{h:02d}Z.nc"
# For a given past day, tried in order (file names in the archive not yet verified).
CANDIDATES = [
    "{base}/meps25epsarchive/{y}/{m}/{d}/meps_lagged_6_h_subset_2_5km_{y}{m}{d}T00Z.nc",
    "{base}/meps25epsarchive/{y}/{m}/{d}/meps_subset_2_5km_{y}{m}{d}T00Z.nc",
    "{base}/meps25epsarchive/{y}/{m}/{d}/meps_2_5km_{y}{m}{d}T00Z.nc",
]
MIN_HOURS = 18  # a lead day needs at least this many hourly steps
RUN_HOUR = os.environ.get("STORMRISK_RUN_HOUR", "").strip() or None  # "0": only the 00 UTC run
if RUN_HOUR == "any":
    RUN_HOUR = None


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------------------------- data access
def open_run(day, url=None):
    import xarray as xr
    if url:
        urls = [url]
    else:
        urls = [c.format(base=THREDDS, y=f"{day:%Y}", m=f"{day:%m}", d=f"{day:%d}") for c in CANDIDATES]
        if day == dt.datetime.now(dt.timezone.utc).date():
            urls.insert(0, LATEST.format(base=THREDDS))
        if RUN_HOUR is not None:  # the named run first, whatever time it is now
            urls.insert(0, DATED.format(base=THREDDS, y=f"{day:%Y}", m=f"{day:%m}", d=f"{day:%d}", h=int(RUN_HOUR)))
    errors = []
    for u in urls:
        for attempt in range(3):
            try:
                ds = xr.open_dataset(u, engine="netcdf4", decode_timedelta=False)
                log(f"opened {u}")
                return ds, u
            except Exception as e:  # noqa: BLE001 - network / missing file
                errors.append(f"{u}: {e}")
                if "404" in str(e) or "No such file" in str(e) or "not found" in str(e).lower():
                    break
                time.sleep(10 * (attempt + 1))
    raise SystemExit("no MEPS run found:\n  " + "\n  ".join(errors[-6:]))


def wind_variable(ds):
    """Return (DataArray of 10 m wind speed, or a pair of components) with dims (time, member, y, x)."""
    def squeeze(da):
        for dim in da.dims:
            if dim.startswith("height") or dim.startswith("surface") or dim.startswith("pressure"):
                if da.sizes[dim] == 1:
                    da = da.isel({dim: 0})
                else:  # several heights: pick 10 m
                    da = da.sel({dim: 10.0})
        return da

    if "wind_speed" in ds:
        da = ds["wind_speed"]
        h = [d for d in da.dims if d.startswith("height")]
        if not h or float(ds[h[0]].values.ravel()[0]) == 10.0:
            return squeeze(da), None
    for v in ds.data_vars:
        a = ds[v].attrs
        if a.get("standard_name") == "wind_speed" and "10" in str(a.get("long_name", "")) + v:
            return squeeze(ds[v]), None
    if "x_wind_10m" in ds and "y_wind_10m" in ds:
        return squeeze(ds["x_wind_10m"]), squeeze(ds["y_wind_10m"])
    raise SystemExit(f"no 10 m wind in {list(ds.data_vars)[:40]}")


def member_dim(da):
    for d in da.dims:
        if "ensemble" in d or "member" in d:
            return d
    return None


def read_slab(da, sel, tries=4):
    for attempt in range(tries):
        try:
            return np.asarray(da.isel(sel).values, dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            log(f"  read failed ({e}); retrying")
            time.sleep(15 * (attempt + 1))


WORKERS = int(os.environ.get("STORMRISK_WORKERS", "4"))  # parallel downloads; 8 drew "429 Too Many Requests" from thredds
CHUNK_H = 12  # hours per request


def member_daily_max(src, m, mdim, lead_idx, box):
    """Daily maximum 10 m wind of one member for each lead day, over the box (y0, y1, x0, x1).

    Runs in a worker process with its own connection: the netCDF library reads one request at a time per
    process, so threads would not overlap the downloads. Returns {lead: float32 array (y1-y0, x1-x0)}.
    """
    import xarray as xr
    y0, y1, x0, x1 = box
    for attempt in range(4):
        try:
            ds = xr.open_dataset(src, engine="netcdf4", decode_timedelta=False)
            break
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    u, v = wind_variable(ds)
    tdim = next(d for d in u.dims if d.startswith("time"))
    ydim, xdim = u.dims[-2], u.dims[-1]
    out = {}
    for lead, idx in lead_idx.items():
        dmax = np.full((y1 - y0, x1 - x0), np.nan, dtype=np.float32)
        for i0 in range(0, len(idx), CHUNK_H):
            sel = {tdim: idx[i0:i0 + CHUNK_H], ydim: slice(y0, y1), xdim: slice(x0, x1)}
            if mdim:
                sel[mdim] = m
            ws = read_slab(u, sel)
            if v is not None:
                ws = np.hypot(ws, read_slab(v, sel))
            if np.isfinite(ws).any():
                dmax = np.fmax(dmax, np.nanmax(ws, axis=0))
        out[lead] = dmax
    ds.close()
    return out


def all_members(src, n_mem, mdim, lead_idx, box, workers=WORKERS):
    """member_daily_max for every member, `workers` at a time. Yields (member, result) as they finish."""
    if workers <= 1 or n_mem == 1:
        for m in range(n_mem):
            yield m, member_daily_max(src, m, mdim, lead_idx, box)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=min(workers, n_mem)) as pool:
        futs = {pool.submit(member_daily_max, src, m, mdim, lead_idx, box): m for m in range(n_mem)}
        for f in as_completed(futs):
            yield futs[f], f.result()


# --------------------------------------------------------------------------------------------- weights
def grid_fingerprint(lat, lon):
    h = hashlib.sha1(np.round(np.stack([lat[::50, ::50], lon[::50, ::50]]), 4).tobytes()).hexdigest()[:12]
    return f"{lat.shape[0]}x{lat.shape[1]}-{h}"


def build_weights(ds, kommuner_shp, pop_grid=None):
    """Municipality weights on the MEPS grid.
    With an SSB 1 km population grid (columns SSBID1000M;pop_tot, as used in the papers), each populated 1 km cell
    gives its population to the nearest MEPS cell, within its municipality. Without it, every MEPS cell whose centre
    lies in the municipality counts equally (area weighting) - a fallback that differs from the papers."""
    import geopandas as gpd
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    lat = np.asarray(ds["latitude"].values); lon = np.asarray(ds["longitude"].values)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:25833", always_xy=True)
    gx, gy = tr.transform(lon.ravel(), lat.ravel())
    tree = cKDTree(np.column_stack([gx, gy]))

    km = gpd.read_file(kommuner_shp).to_crs("EPSG:25833")
    idcol = next(c for c in km.columns if c.lower() in ("kommunenummer", "kommunenum", "kommune_id", "komnr"))
    km["kid"] = km[idcol].astype(int)
    km = km.dissolve("kid").reset_index()[["kid", "geometry"]]

    if pop_grid:
        import pandas as pd
        p = pd.read_csv(pop_grid, sep=";", usecols=["SSBID1000M", "pop_tot"])
        p = p[p.pop_tot > 0]
        sid = p.SSBID1000M.astype("int64").astype(str)
        px = sid.str[:7].astype(int) - 2_000_000 + 500
        py = sid.str[7:].astype(int) + 500
        pts = gpd.GeoDataFrame({"pop": p.pop_tot.to_numpy()}, geometry=gpd.points_from_xy(px, py), crs="EPSG:25833")
        j = gpd.sjoin(pts, km, predicate="within")
        _, cell = tree.query(np.column_stack([j.geometry.x, j.geometry.y]))
        df = pd.DataFrame({"kid": j.kid.to_numpy(), "cell": cell, "w": j["pop"].to_numpy(float)})
        method = "population (SSB 1 km grid)"
    else:
        import pandas as pd
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx, gy), crs="EPSG:25833")
        pts["cell"] = np.arange(len(pts))
        j = gpd.sjoin(pts, km, predicate="within")
        df = pd.DataFrame({"kid": j.kid.to_numpy(), "cell": j.cell.to_numpy(), "w": 1.0})
        method = "area (no population grid)"
    # municipalities too small to contain a weighted cell: nearest cell to an interior point
    missing = sorted(set(km.kid) - set(df.kid))
    if missing:
        rp = km.set_index("kid").loc[missing].geometry.representative_point()
        _, cell = tree.query(np.column_stack([rp.x, rp.y]))
        df = pd.concat([df, pd.DataFrame({"kid": missing, "cell": cell, "w": 1.0})])
        log(f"  {len(missing)} municipalities use their nearest grid cell only: {missing[:10]}")
    df = df.groupby(["kid", "cell"], as_index=False).w.sum()
    np.savez_compressed(WEIGHTS, kid=df.kid.to_numpy(np.int32), cell=df.cell.to_numpy(np.int64),
                        w=df.w.to_numpy(np.float64), shape=np.array(lat.shape),
                        fingerprint=np.array(grid_fingerprint(lat, lon)), method=np.array(method))
    log(f"weights.npz: {df.kid.nunique()} municipalities, {df.cell.nunique()} grid cells, {method}")


def load_weights(ds):
    if not WEIGHTS.exists():
        raise SystemExit("pipeline/weights.npz missing: run with --build-weights first")
    z = np.load(WEIGHTS, allow_pickle=False)
    lat = np.asarray(ds["latitude"].values); lon = np.asarray(ds["longitude"].values)
    if str(z["fingerprint"]) != grid_fingerprint(lat, lon):
        raise SystemExit("the MEPS grid has changed since weights.npz was built: rebuild it with --build-weights")
    return z


def aggregators(z):
    """Sparse matrices: municipality and county means of a flattened field, weighted."""
    from scipy.sparse import csr_matrix
    kid, cell, w = z["kid"], z["cell"], z["w"]
    ncell = int(np.prod(z["shape"]))
    out = {}
    for name, unit in (("kommuner", kid), ("counties", kid // 100)):
        ids, row = np.unique(unit, return_inverse=True)
        m = csr_matrix((w, (row, cell)), shape=(len(ids), ncell))
        m = csr_matrix(m.multiply(1 / np.asarray(m.sum(axis=1))))
        out[name] = (ids, m)
    return out


# --------------------------------------------------------------------------------------------- calibration
def correct(table, v):
    """Quantile mapping with the pooled tables; beyond the table, keep the offset of its last point."""
    m, n = np.asarray(table["meps"]), np.asarray(table["nora3"])
    v = np.asarray(v, dtype=float)
    out = np.interp(v, m, n)
    hi, lo = v > m[-1], v < m[0]
    out[hi] = v[hi] + n[-1] - m[-1]
    out[lo] = np.maximum(0, v[lo] + n[0] - m[0])
    return out


# --------------------------------------------------------------------------------------------- warnings (Paper III)
def nested(k):
    ext = k["extreme"]["windTh"]; high = min(k["high"]["windTh"], ext); med = min(k["medium"]["windTh"], high)
    return med, high, ext


def level(v, th):
    return 3 if v > th[2] else 2 if v > th[1] else 1 if v > th[0] else 0


def ensemble_level(members, th):
    ls = [level(v, th) for v in members if v is not None]
    out = 0
    for L in (1, 2, 3):
        if sum(x >= L for x in ls) > len(ls) / 2:  # more than half (the paper: > 5 of 10)
            out = L
    return out


# --------------------------------------------------------------------------------------------- main
def run(day, url=None, dry=False, auto_day=False):
    """auto_day: no date was asked for, so lead day 1 is the first UTC day this run fully covers."""
    ds, src = open_run(day, url)
    u, v = wind_variable(ds)
    mdim = member_dim(u)
    tdim = next(d for d in u.dims if d.startswith("time"))
    ydim, xdim = u.dims[-2], u.dims[-1]
    times = np.asarray(ds[tdim].values).astype("datetime64[h]")
    ref = times[0]
    if "forecast_reference_time" in ds:
        ref = np.asarray(ds["forecast_reference_time"].values).ravel()[0].astype("datetime64[h]")
    if auto_day:
        days = times.astype("datetime64[D]")
        full = [d for d in np.unique(days) if (days == d).sum() >= MIN_HOURS]
        if len(full) < 2:
            raise SystemExit(f"run {ref} covers fewer than two days with {MIN_HOURS}+ hourly steps")
        day = full[0].astype(object)
        log(f"run {ref}: lead day 1 = {day}, lead day 2 = {day + dt.timedelta(days=1)}")
    elif day != ref.astype("datetime64[D]").astype(object):
        log(f"note: run {ref} is not from {day}; lead days still refer to {day} and {day + dt.timedelta(days=1)}")
    if RUN_HOUR is not None and int(str(ref)[11:13]) != int(RUN_HOUR):
        log(f"run {ref} is not the {int(RUN_HOUR):02d} UTC run; nothing done (a later attempt will pick it up)")
        return None
    done = LIVE / f"{day:%Y-%m-%d}.json"
    if done.exists() and not dry:
        try:
            if json.loads(done.read_text(encoding="utf-8")).get("run") == f"{ref}Z":
                log(f"{done.name} is already from run {ref}; nothing to do")
                return None
        except ValueError:
            pass
    n_mem = u.sizes[mdim] if mdim else 1
    log(f"{n_mem} members, {len(times)} steps {times[0]} .. {times[-1]}, grid {u.sizes[ydim]}x{u.sizes[xdim]}")

    z = load_weights(ds)
    agg = aggregators(z)
    ny, nx = (int(s) for s in z["shape"])
    cells = np.unique(z["cell"])
    y0, y1 = int(cells.min() // nx), int(cells.max() // nx) + 1  # rows that hold weighted cells
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    p3 = json.loads((APP_DATA / "paper3.json").read_text(encoding="utf-8"))

    x0, x1 = int((cells % nx).min()), int((cells % nx).max()) + 1  # and the columns
    box = (y0, y1, x0, x1)
    lead_idx = {}
    for lead in (1, 2):
        target = np.datetime64(day + dt.timedelta(days=lead - 1), "D")
        idx = np.where(times.astype("datetime64[D]") == target)[0]
        if len(idx) < MIN_HOURS:
            raise SystemExit(f"lead day {lead} ({target}) has only {len(idx)} hourly steps in this run")
        lead_idx[lead] = idx.tolist()
    log(f"reading box rows {y0}:{y1}, columns {x0}:{x1}, {WORKERS} workers")

    t0 = time.time()
    per_member = {}
    for k, (m, res) in enumerate(all_members(src, n_mem, mdim, lead_idx, box), 1):
        per_member[m] = res
        log(f"  member {m + 1} read ({k}/{n_mem}, {time.time() - t0:.0f} s)")
    log(f"download {time.time() - t0:.0f} s")

    raw = {"kommuner": {}, "counties": {}}
    for lead in (1, 2):
        for m in range(n_mem):  # in member order, whatever order they finished in
            dmax = np.full((ny, nx), np.nan, dtype=np.float32)
            dmax[y0:y1, x0:x1] = per_member[m][lead]
            flat = dmax.ravel().astype(np.float64)
            if not np.isfinite(flat[cells]).mean() > 0.95:
                log(f"  lead {lead} member {m}: missing data, skipped")
                for name in raw:
                    for uid in agg[name][0]:
                        raw[name].setdefault(str(uid), {}).setdefault(f"lead{lead}", []).append(None)
                continue
            flat = np.nan_to_num(flat, nan=0.0)
            for name, (ids, mat) in agg.items():
                vals = mat @ flat
                for uid, x in zip(ids, vals):
                    raw[name].setdefault(str(uid), {}).setdefault(f"lead{lead}", []).append(round(float(x), 2))

    # correct to NORA3 and issue levels
    fc = {"kommuner": {}, "counties": {}}
    for name in fc:
        for uid, leads in raw[name].items():
            if uid not in calib[name]:
                continue
            fc[name][uid] = {}
            for lk, mem in leads.items():
                ok = [x for x in mem if x is not None]
                cor = iter(correct(calib[name][uid][lk], ok).round(2).tolist()) if ok else iter(())
                fc[name][uid][lk] = [None if x is None else next(cor) for x in mem]
    levels = {"dmg": {"lead1": {}, "lead2": {}}, "rp": {"lead1": {}, "lead2": {}}}
    for kid, leads in fc["kommuner"].items():
        k = p3["kommuner"].get(kid)
        if not k:
            continue
        rp = (k["rp"]["2"], k["rp"]["10"], k["rp"]["25"])
        for lk, mem in leads.items():
            levels["dmg"][lk][kid] = ensemble_level(mem, nested(k))
            levels["rp"][lk][kid] = ensemble_level(mem, rp)

    out = {
        "name": f"MEPS {day:%Y-%m-%d}", "date": f"{day:%Y-%m-%d}", "run": f"{ref}Z",
        "source": src.split("/")[-1], "members": n_mem,
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "weighting": str(z["method"]),
        "calibration": f"provisional: pooled quantile mapping, MEPS {calib['period']}",
        "credit": "Weather data: MET Norway (MEPS), CC BY 4.0. Research prototype, not an official warning.",
        "kommuner": fc["kommuner"], "counties": fc["counties"], "levels": levels,
    }
    for lk in ("lead1", "lead2"):
        for rule in ("dmg", "rp"):
            c = np.bincount(list(levels[rule][lk].values()), minlength=4)
            log(f"{rule.upper()}-WS {lk}: yellow {c[1]}, orange {c[2]}, red {c[3]} of {sum(c)} municipalities")
    if dry:
        log("dry run: nothing written")
        return out

    LIVE.mkdir(parents=True, exist_ok=True); ARCHIVE.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (LIVE / f"{day:%Y-%m-%d}.json").write_text(text, encoding="utf-8")
    (LIVE / "latest.json").write_text(text, encoding="utf-8")
    days = sorted(p.stem for p in LIVE.glob("????-??-??.json"))
    (LIVE / "index.json").write_text(json.dumps({"days": days, "latest": days[-1]}), encoding="utf-8")
    import gzip
    with gzip.open(ARCHIVE / f"{day:%Y-%m-%d}_raw.csv.gz", "wt", encoding="utf-8") as f:
        f.write("unit,id,lead,member,raw_wind\n")
        for name in raw:
            for uid, leads in raw[name].items():
                for lk, mem in leads.items():
                    for i, x in enumerate(mem):
                        f.write(f"{name},{uid},{lk[-1]},{i},{'' if x is None else x}\n")
    log(f"wrote {LIVE / f'{day:%Y-%m-%d}.json'} ({len(text) / 1024:.0f} kB)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="forecast day (UTC), default today")
    ap.add_argument("--url", help="OPeNDAP URL or local NetCDF file instead of the thredds archive")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--build-weights", action="store_true")
    ap.add_argument("--kommuner", help="municipality polygons (e.g. Kartverket Kommuner shapefile)")
    ap.add_argument("--pop-grid", help="SSB 1 km population grid CSV (SSBID1000M;pop_tot)")
    a = ap.parse_args()
    day = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(dt.timezone.utc).date()
    if a.build_weights:
        if not a.kommuner:
            sys.exit("--build-weights needs --kommuner")
        ds, _ = open_run(day, a.url)
        build_weights(ds, a.kommuner, a.pop_grid)
    else:
        run(day, a.url, a.dry_run, auto_day=not a.date)
