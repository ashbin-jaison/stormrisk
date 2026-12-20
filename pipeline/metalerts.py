"""MET Norway's issued wind warnings per municipality, to compare with the StormRisk forecasts.

For every finished forecast day (UTC) that has no file yet, this script
  1. reads MetAlerts 2.0 (api.met.no/weatherapi/metalerts/2.0/all.json, which keeps about 30 days of alerts),
  2. keeps land wind warnings (event "wind"; marine gale warnings are left out) valid at any time that day,
  3. counts a warning for a municipality when at least half of its population (the weighted grid cells of
     pipeline/weights.npz, located by pipeline/kommune_points.npz) lies inside the warning area,
  4. writes <MET>/<day>.json: the highest level per municipality (1 yellow, 2 orange, 3 red),
and then rebuilds <MET>/verification.json, which pairs MET's levels with the StormRisk levels for each day:
the forecast issued that day (lead 1) and the one issued the day before (lead 2).

The files are kept in the repository (pipeline/met/ by default) for later evaluation; the website does not show them.
The forecasts are read from <LIVE> (data/live on the site).

Every message is counted, updates included, so a warning that was later lowered still counts at its highest
level. Cancelled messages are left out.

MetAlerts data: MET Norway, CC BY 4.0. Set STORMRISK_UA to identify the client, as api.met.no asks.
"""
import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIVE = Path(os.environ.get("STORMRISK_LIVE", HERE / "live"))
MET = Path(os.environ.get("STORMRISK_MET", HERE / "met"))
URL = "https://api.met.no/weatherapi/metalerts/2.0/all.json"
UA = os.environ.get("STORMRISK_UA", "stormrisk-research-prototype/1.0")
SHARE = 0.5  # share of a municipality's population that must be inside the warning area
KEEP_DAYS = 29  # all.json covers about 30 days


def log(*a):
    print(*a, flush=True)


def fetch():
    req = urllib.request.Request(URL, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def level_of(props):
    """'2; yellow; Moderate' -> 1 ... '4; red; Extreme' -> 3; 0 for anything else."""
    try:
        n = int(str(props.get("awareness_level", "")).split(";")[0])
    except ValueError:
        return 0
    return max(0, min(3, n - 1))


def wind_alerts(data):
    out = []
    for f in data.get("features", []):
        p = f.get("properties", {})
        if p.get("event") != "wind" or p.get("geographicDomain") != "land" or p.get("type") == "Cancel":
            continue
        lv = level_of(p)
        when = (f.get("when") or {}).get("interval") or []
        if not lv or len(when) != 2 or not f.get("geometry"):
            continue
        start, end = (dt.datetime.fromisoformat(x) for x in when)
        out.append({"level": lv, "start": start, "end": end, "geometry": f["geometry"], "title": p.get("title", "")})
    return out


def rings(geom):
    if geom["type"] == "Polygon":
        return geom["coordinates"]
    if geom["type"] == "MultiPolygon":
        return [r for poly in geom["coordinates"] for r in poly]
    return []


def inside(lon, lat, geom):
    """Even-odd rule over all rings, so holes are handled."""
    res = np.zeros(lon.shape, dtype=bool)
    for ring in rings(geom):
        r = np.asarray(ring, dtype=float)
        x1, y1 = r[:-1, 0], r[:-1, 1]
        x2, y2 = r[1:, 0], r[1:, 1]
        # bounding-box prefilter keeps this fast
        bb = (lon >= r[:, 0].min()) & (lon <= r[:, 0].max()) & (lat >= r[:, 1].min()) & (lat <= r[:, 1].max())
        if not bb.any():
            continue
        px, py = lon[bb][:, None], lat[bb][:, None]
        cross = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / np.where(y2 != y1, y2 - y1, 1e-12) + x1)
        hit = np.zeros(lon.shape, dtype=bool)
        hit[bb] = cross.sum(axis=1) % 2 == 1
        res ^= hit
    return res


def municipality_levels(alerts, day, pts):
    t0 = dt.datetime.combine(day, dt.time(0), tzinfo=dt.timezone.utc)
    t1 = t0 + dt.timedelta(days=1)
    kid, w, lon, lat = pts["kid"], pts["w"], pts["lon"].astype(float), pts["lat"].astype(float)
    ids, inv = np.unique(kid, return_inverse=True)
    wsum = np.bincount(inv, weights=w)
    best = np.zeros(len(ids), dtype=int)
    used = []
    for a in alerts:
        if not (a["start"] < t1 and a["end"] > t0):
            continue
        share = np.bincount(inv, weights=w * inside(lon, lat, a["geometry"]), minlength=len(ids)) / wsum
        cov = share >= SHARE
        best[cov] = np.maximum(best[cov], a["level"])
        used.append({"level": a["level"], "title": a["title"], "start": a["start"].isoformat(), "end": a["end"].isoformat(),
                     "municipalities": int(cov.sum())})
    return {str(i): int(b) for i, b in zip(ids, best) if b > 0}, used


def forecast_days():
    idx = LIVE / "index.json"
    return json.loads(idx.read_text(encoding="utf-8"))["days"] if idx.exists() else []


def build_verification():
    """One entry per day with MET levels: MET, and StormRisk levels from the forecasts issued that day and the day before."""
    days = []
    for f in sorted(MET.glob("????-??-??.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        d = dt.date.fromisoformat(m["date"])
        entry = {"date": m["date"], "met": m["kommuner"],
                 "alerts": [{"level": a["level"], "title": a["title"], "municipalities": a["municipalities"]} for a in m["alerts"]]}
        for lead, issued in (("lead1", d), ("lead2", d - dt.timedelta(days=1))):
            fc = LIVE / f"{issued:%Y-%m-%d}.json"
            if not fc.exists():
                continue
            lv = json.loads(fc.read_text(encoding="utf-8")).get("levels", {})
            entry[lead] = {rule: {k: v for k, v in lv.get(rule, {}).get(lead, {}).items() if v > 0} for rule in ("dmg", "rp")}
            entry[lead]["n"] = len(lv.get("dmg", {}).get(lead, {}))
        days.append(entry)
    out = {"source": "MetAlerts 2.0, MET Norway (CC BY 4.0): land wind warnings",
           "rule": f"a municipality is warned when at least {int(SHARE * 100)} % of its population is inside the warning area",
           "days": days}
    (MET / "verification.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"verification.json: {len(days)} days")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="redo days that already have a file")
    args = ap.parse_args()

    today = dt.datetime.now(dt.timezone.utc).date()
    todo = [d for d in (dt.date.fromisoformat(x) for x in forecast_days())
            if today - dt.timedelta(days=KEEP_DAYS) <= d < today and (args.force or not (MET / f"{d:%Y-%m-%d}.json").exists())]
    if todo:
        pts = np.load(HERE / "kommune_points.npz")
        alerts = wind_alerts(fetch())
        log(f"MetAlerts: {len(alerts)} land wind messages in the feed")
        MET.mkdir(parents=True, exist_ok=True)
        for d in todo:
            kom, used = municipality_levels(alerts, d, pts)
            c = np.bincount(list(kom.values()) or [0], minlength=4)
            log(f"{d}: {len(used)} warnings; yellow {c[1]}, orange {c[2]}, red {c[3]} municipalities")
            (MET / f"{d:%Y-%m-%d}.json").write_text(json.dumps({
                "date": f"{d:%Y-%m-%d}", "source": URL.split("//")[1],
                "fetched": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                "credit": "Warnings: MET Norway (MetAlerts), CC BY 4.0",
                "alerts": used, "kommuner": kom}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    else:
        log("no finished forecast day without MET warnings")
    if MET.exists():
        build_verification()


if __name__ == "__main__":
    sys.exit(main())
