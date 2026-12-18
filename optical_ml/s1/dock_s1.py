#!/usr/bin/env python3
"""
Sentinel-1 stage R4: ships at the piers, from change against each berth's own history.

The AI2 radar detector sees almost no moored ships, so this reuses the idea in
sar_pipeline/detect_docked_ships.py with the full archive. Per dock-zone pixel and per relative orbit
(piers look very different from different directions):
  shape    pixel is normally water (Otsu split of the smoothed image) but isn't on this pass
  anomaly  pixel is at least X dB brighter than its own median
Connected pixels of a minimum size count as one ship. Each pass is left out of its own history.

Settings are chosen per method on the automatic Sentinel-2 pier counts of same-day dates WITHOUT a
human label, then tested on the human-labelled same-day dates, which take no part in the choice.
Sentinel-1 and Sentinel-2 pass 5-8 hours apart, so ships can move in between.

Output: s1/dock_counts.csv (n_dock_s1 per pass), s1/dock_validation.csv. Run in the `spatial` env.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
from shapely.geometry import Point
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

HERE = Path(__file__).resolve().parent
OML = HERE.parent
sys.path.insert(0, str(OML))
import combined_detector as cd  # noqa: E402
from haiti_labels import load_labeled_images  # noqa: E402

SITES = ["port_au_prince_main", "cap_haitien_port", "port_lafito"]
CRS = "EPSG:32618"
MIN_GROUP = 10     # passes per orbit needed to know what an empty berth looks like
EDGE_M = 30        # a labelled ship counts as "at the pier" if its centre is within this of the dock zone
MIN_PX = [3, 5, 8, 12, 20]
CONFIGS = ([("shape", s, f, m) for s in (3, 5, 9) for f in (0.7, 0.8, 0.9) for m in MIN_PX]
           + [("anomaly", s, d, m) for s in (3, 5) for d in (4, 6, 8, 10, 12) for m in MIN_PX])


def load_site(site):
    files = sorted((HERE / "chips" / site).glob("*.tif"))
    with rasterio.open(files[0]) as r:
        poly = cd.dock_polygon(site, CRS)
        dock = ~geometry_mask([poly], r.shape, r.transform, all_touched=True)
    passes = []
    for f in files:
        date, sat, orb = f.stem.replace(site + "_", "").split("_")
        with rasterio.open(f) as r:
            vv = r.read(1); rel = r.tags()["rel_orbit"]
        ok = vv > 0
        if not ok[dock].all() or ok.mean() < 0.3:
            continue
        db = np.where(ok, 20 * np.log10(np.maximum(vv, 1)), np.nan)
        fill = np.where(ok, db, np.nanmedian(db))
        p = {"date": date, "sat": sat, "orb": orb, "rel": rel}
        for s in (3, 5, 9):
            sm = uniform_filter(fill, s)
            p[f"water{s}"] = (sm < threshold_otsu(sm[ok]))[dock]
            p[f"db{s}"] = sm[dock].astype(np.float32)
        passes.append(p)
    return dock, passes


def count(dock, flags, min_px):
    im = np.zeros(dock.shape, bool); im[dock] = flags
    return sum(r.area >= min_px for r in regionprops(label(im, connectivity=2)))


def run_site(site):
    dock, passes = load_site(site)
    groups = defaultdict(list)
    for p in passes:
        groups[p["rel"]].append(p)
    rows = []
    for rel, g in groups.items():
        if len(g) < MIN_GROUP:
            print(f"  {site} orbit {rel}: {len(g)} passes, skipped"); continue
        W = {s: np.array([p[f"water{s}"] for p in g]) for s in (3, 5, 9)}
        B = {s: np.median([p[f"db{s}"] for p in g], axis=0) for s in (3, 5)}
        n = len(g)
        for i, p in enumerate(g):
            row = {"site": site, "date": p["date"], "sat": p["sat"], "absorbit": p["orb"], "relorbit": rel}
            for c in CONFIGS:
                m, s, t, px = c
                if m == "shape":
                    freq = (W[s].sum(0) - W[s][i]) / (n - 1)
                    fl = ~W[s][i] & (freq >= t)
                else:
                    fl = p[f"db{s}"] - B[s] >= t
                row["|".join(map(str, c))] = count(dock, fl, px)
            rows.append(row)
    print(f"{site}: {len(rows)} passes, dock zone {int(dock.sum())} px")
    return rows


def human_truth():
    """(site, date) -> human-marked ships at the pier on fully labelled same-day images."""
    tf = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    zone = {s: cd.dock_polygon(s, CRS).buffer(EDGE_M) for s in SITES}
    out = {}
    for im in load_labeled_images():
        to = Transformer.from_crs(im["crs"], CRS, always_xy=True)
        out[(im["site"], im["date"])] = sum(zone[im["site"]].contains(Point(to.transform(b["x"], b["y"]))) for b in im["boxes"])
    RS = OML / "timeseries" / "review_sample"
    state = json.loads((RS / "review_data" / "review_state.json").read_text())
    adds = json.loads((RS / "review_data" / "manual_additions.geojson").read_text())["features"]
    for m in csv.DictReader(open(RS / "manifest.csv")):
        site, item, pts, scene = m["site"], m["item_id"], [], None
        for f in json.loads((RS / "detections" / site / f"{item}_docked.geojson").read_text())["features"]:
            lon, lat = f["geometry"]["coordinates"]
            rid = f"{site}|optical|{item}|{round(lon, 4)}_{round(lat, 4)}"
            if f["properties"].get("kind") == "scene":
                scene = state.get(rid + "|scene", {}).get("status"); continue
            rec = state.get(rid, {})
            if rec.get("status") == "valid" or (rec.get("status") is None and rec.get("corrected_box")):
                pts.append(tf.transform(lon, lat))
        if scene != "valid":
            continue
        for f in adds:
            if (f["properties"]["site"], f["properties"]["item_id"]) == (site, item):
                cs = f["geometry"]["coordinates"][0][:4]
                q = tf.transform(sum(c[0] for c in cs) / 4, sum(c[1] for c in cs) / 4)
                if all(np.hypot(q[0] - a, q[1] - b) > 60 for a, b in pts):
                    pts.append(q)
        out[(site, m["date"])] = sum(zone[site].contains(Point(p)) for p in pts)
    return out


def score(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    r = np.corrcoef(t, p)[0, 1] if t.std() and p.std() else float("nan")
    a, b = t > 0, p > 0
    return {"n": len(t), "ref_ships": t.sum(), "radar_ships": p.sum(), "r": r, "mae": np.abs(t - p).mean(),
            "mae_if_always_mean": np.abs(t - t.mean()).mean(), "days_with_ship": int(a.sum()),
            "recall": (a & b).sum() / max(a.sum(), 1), "precision": (a & b).sum() / max(b.sum(), 1),
            "false_alarm_rate": (~a & b).sum() / max((~a).sum(), 1)}


def main():
    df = pd.DataFrame([r for s in SITES for r in run_site(s)])
    keys = ["|".join(map(str, c)) for c in CONFIGS]
    day = df.groupby(["site", "date"])[keys].mean().reset_index()
    human = human_truth()
    day["human"] = [human.get(k, np.nan) for k in zip(day.site, day.date)]
    s2 = pd.read_csv(OML / "exports" / "haiti_ports_vessel_counts_daily.csv")
    s2 = s2[s2.vessels_docked.notna()][["site_id", "date", "vessels_docked"]].rename(columns={"site_id": "site"})
    tune = day[day.human.isna()].merge(s2, on=["site", "date"])
    test = day[day.human.notna()]
    print(f"\ntune: {len(tune)} port-days (automatic optical)   test: {len(test)} port-days (human)")
    best = {}
    for m in ("shape", "anomaly"):
        ks = [k for k in keys if k.startswith(m)]
        # lowest mean error among settings whose total is within 0.67-1.5x of the reference (stops "always 0" winning)
        sc = {k: score(tune.vessels_docked, tune[k]) for k in ks}
        fair = [k for k in ks if 0.67 <= sc[k]["radar_ships"] / sc[k]["ref_ships"] <= 1.5] or ks
        best[m] = max(fair, key=lambda k: np.nan_to_num(sc[k]["r"], nan=-1))
    rows = []
    for m, k in best.items():
        for site in ["ALL", *SITES]:
            for name, d, ref in (("tune", tune, "vessels_docked"), ("test", test, "human")):
                x = d if site == "ALL" else d[d.site == site]
                if len(x) > 2:
                    rows.append({"method": m, "setting": k, "site": site, "set": name, **score(x[ref], x[k])})
    v = pd.DataFrame(rows).round(2); v.to_csv(HERE / "dock_validation.csv", index=False)
    print(v.to_string(index=False))
    win = max(best, key=lambda m: score(tune.vessels_docked, tune[best[m]])["r"])
    print("\nchosen on the tuning dates:", best[win])
    out = df[["site", "date", "sat", "absorbit", "relorbit"]].copy(); out["n_dock_s1"] = df[best[win]]
    out.to_csv(HERE / "dock_counts.csv", index=False)
    print(out.groupby("site").n_dock_s1.agg(["size", "mean", "max"]).round(2))


if __name__ == "__main__":
    main()
