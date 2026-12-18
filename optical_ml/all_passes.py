#!/usr/bin/env python3
"""
Per-pass inventory: every Sentinel-2 and Sentinel-1 pass over the three ports, with its counts.

The daily/monthly exports have one row per port-day; these have one row per satellite pass.

Sentinel-2 (exports/all_passes_sentinel2.csv), Jan 2017 - Dec 2026: every CLEAR pass (>= 85% of the count
  area clear), with the exact detections and pier-filter decisions behind the published daily counts, so
  these rows agree with the daily export (two passes on one day are listed separately there averaged).
  Cloudy passes are left out. Detections inside the static-object mask are dropped, as in export_counts.py.

Sentinel-1 (exports/all_passes_sentinel1.csv), Jul 2021 - Dec 2026:
  open-water ships (AI2 radar detector), and pier counts from the GRD and full-detail SLC methods.
  None of these feed the published `vessels` counts; see exports/README.md section 8 for accuracy.

Run in the `spatial` env after the stages above.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_counts import PORTS, load_mask  # noqa: E402
from haiti_labels import acquisition_key  # noqa: E402

OUT = HERE / "exports"
MIN_CLEAR = 0.85


def decisions_from(df):
    d = defaultdict(list)
    for r in df.itertuples():
        d[(r.site, r.item_id)].append((float(r.lon), float(r.lat), bool(r.kept)))
    return d


def kept(dec, site, item, lon, lat):
    best = min(dec.get((site, item), []), default=None,
               key=lambda t: math.hypot((t[0] - lon) * 105000, (t[1] - lat) * 111000))
    if best is None or math.hypot((best[0] - lon) * 105000, (best[1] - lat) * 111000) > 1.0:
        raise ValueError(f"no pier-filter decision for {site} {item} {lon:.6f},{lat:.6f}")
    return best[2]


def sentinel2():
    mask = load_mask()
    tf = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    masked = lambda site, lon, lat: any(s == site and math.hypot(x - mx, y - my) <= rad
                                        for s, mx, my, rad in mask for x, y in [tf.transform(lon, lat)])
    dec = decisions_from(pd.read_csv(HERE / "dock_filter" / "detections_scored.csv"))
    run = HERE / "daily5y"
    rows = []
    for p in csv.DictReader(open(run / "selected.csv")):
        site, item, acq = p["site"], p["item_id"], acquisition_key(p["item_id"])
        pd_file = run / "pass_detections" / site / f"{site}_{p['date']}_{acq}.geojson"
        row = {"port": PORTS[site], "site_id": site, "date": p["date"], "satellite": item.split("_")[0],
               "item_id": item, "clear_fraction": p["aoi_clear"]}
        if not pd_file.exists():
            rows.append({**row, "image_status": "no_imagery"}); continue
        fc = json.loads(pd_file.read_text())
        n = {"open": 0, "docked": 0, "masked": 0}
        for ft in fc["features"]:
            lon, lat = ft["geometry"]["coordinates"]; src = ft["properties"]["source"]
            if src == "water_flip" and not kept(dec, site, item, lon, lat):
                continue
            if masked(site, lon, lat):
                n["masked"] += 1; continue
            n["open" if src == "ai2" else "docked"] += 1
        usable = fc["dock_usable"]
        rows.append({**row, "image_status": "ok", "pier_zone": fc["dock_status"],
                     "vessels_open_water": n["open"], "vessels_docked": n["docked"] if usable else "",
                     "vessels": n["open"] + n["docked"] if usable else "", "vessels_masked_static": n["masked"]})
    df = pd.DataFrame(rows).sort_values(["site_id", "date", "item_id"])
    df.to_csv(OUT / "all_passes_sentinel2.csv", index=False)

    # check: clear rows averaged per day must reproduce the daily export
    d = pd.read_csv(OUT / "haiti_ports_vessel_counts_daily.csv")
    c = df[df.image_status.eq("ok")].copy()
    c["vessels"] = pd.to_numeric(c.vessels)
    g = c.groupby(["site_id", "date"])[["vessels_open_water", "vessels"]].mean().round(2).reset_index()
    m = g.merge(d[["site_id", "date", "vessels_open_water", "vessels"]], on=["site_id", "date"], suffixes=("", "_export"))
    bad = m[~np.isclose(m.vessels_open_water, m.vessels_open_water_export)
            | ~(np.isclose(m.vessels.fillna(-1), m.vessels_export.fillna(-1)))]
    print(f"Sentinel-2: {len(df)} clear passes; "
          f"{len(m)} clear port-days checked against the daily export, {len(bad)} differ")
    if len(bad):
        print(bad.head(10).to_string())
    print(df.groupby(["image_status", "pier_zone"], dropna=False).size().to_string())
    return df


def sentinel1():
    cat = pd.read_csv(HERE / "s1" / "catalog.csv", dtype=str)
    pc = pd.read_csv(HERE / "s1" / "pass_counts.csv", dtype={"absorbit": str, "relorbit": str})
    grd = pd.read_csv(HERE / "s1" / "dock_counts.csv", dtype={"absorbit": str, "relorbit": str})
    slc = pd.read_csv(HERE / "s1" / "slc" / "dock_counts_slc.csv", dtype={"path": str})
    df = cat.merge(pc[["site", "date", "sat", "absorbit", "coverage", "n_open"]], on=["site", "date", "sat", "absorbit"], how="left")
    df = df.merge(grd[["site", "date", "sat", "absorbit", "n_dock_s1"]].rename(columns={"n_dock_s1": "piers_grd"}),
                  on=["site", "date", "sat", "absorbit"], how="left")
    slc = slc.rename(columns={"path": "relorbit", "n_dock_s1": "piers_slc"})
    slc = slc[slc.site != "port_au_prince_main"]  # failed the labelled test; not exported
    df = df.merge(slc, on=["site", "date", "relorbit"], how="left")
    df["note"] = np.select([df.date < "2021-10-01", df.n_open.isna()],
                           ["comparison image only (before the counted period)", "no earlier image to compare with"], "")
    out = pd.DataFrame({
        "port": df.site.map(PORTS), "site_id": df.site, "date": df.date, "datetime_utc": df.datetime,
        "satellite": df.sat, "absolute_orbit": df.absorbit, "relative_orbit": df.relorbit, "direction": df.direction,
        "scene": df["items"], "coverage_of_count_area": df.coverage,
        "open_water_ai2": df.n_open, "piers_grd": df.piers_grd, "piers_slc": df.piers_slc, "note": df.note,
    }).sort_values(["site_id", "datetime_utc"])
    out.to_csv(OUT / "all_passes_sentinel1.csv", index=False)
    print(f"Sentinel-1: {len(out)} passes; open-water count on {out.open_water_ai2.notna().sum()}, "
          f"GRD pier count on {out.piers_grd.notna().sum()}, SLC pier count on {out.piers_slc.notna().sum()}")
    print(out.note.value_counts().to_string())


if __name__ == "__main__":
    sentinel2()
    sentinel1()
