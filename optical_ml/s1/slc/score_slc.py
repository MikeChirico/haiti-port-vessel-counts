#!/usr/bin/env python3
"""
SLC pilot P2: does full-detail radar count ships at the piers better than the GRD method (dock_s1.py)?

Per orbit group: align the crops, smooth, take each pixel's median brightness over the OTHER passes,
and flag dock-zone pixels brighter than that by a margin, optionally only where it is normally water.
Connected pixels above a minimum ground area count as one ship.

Protocol, fixed before seeing results: one setting for all ports, chosen on same-day dates with only an
automatic Sentinel-2 pier count (best correlation among settings whose total is 0.67-1.5x the reference);
then tested once on the human-labelled same-day dates. The GRD method is scored on the same port-days.
PASS = on the test dates, r >= 0.5 and mean error below "always guess the average".
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.registration import phase_cross_correlation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
import dock_s1 as d  # noqa: E402

PX_M2 = {"cap_haitien_port_142": 14 * 4.5, "cap_haitien_port_106": 14 * 4.5}  # IW1; the others are IW3
SMOOTH = [(1, 5), (2, 5), (3, 9)]
CONFIGS = list(itertools.product(SMOOTH, (5, 7, 9, 12, 15), (300, 600, 1000, 1600, 2500), (True, False)))


def load(group, ref_name=None):
    """ref_name: date (file stem) every pass is aligned to and whose dock mask is used. Default: the
    middle file, which moves when passes are added; count_slc.py passes a fixed one."""
    fs = sorted(group.glob("*.npz")); Z = [np.load(f) for f in fs]
    k = [f.stem for f in fs].index(ref_name) if ref_name else len(Z) // 2
    h, w = min(z["amp"].shape[0] for z in Z), min(z["amp"].shape[1] for z in Z)
    db = [20 * np.log10(np.maximum(z["amp"][:h, :w], 1)) for z in Z]
    sm = [uniform_filter(x, (3, 9)) for x in db]
    ref = sm[k]
    out, shifts = [], []
    for x, s in zip(db, sm):
        v = phase_cross_correlation(ref, s, upsample_factor=4)[0]
        v = v if np.abs(v[0]) <= 5 and np.abs(v[1]) <= 20 else np.zeros(2)
        shifts.append(v); out.append(nd_shift(x, v, order=1, mode="nearest"))
    print(f"{group.name}: {len(fs)} passes, median |shift| {np.median(np.abs(shifts), axis=0)} px")
    return [f.stem for f in fs], np.array(out), Z[k]["dock"][:h, :w]


def main():
    rows = []
    for g in sorted((HERE / "crops").iterdir()):
        dates, A, dock = load(g)
        site = g.name.rsplit("_", 1)[0]
        for sm in SMOOTH:
            S = np.array([10 * np.log10(uniform_filter(10 ** (a / 10), sm)) for a in A])
            M = np.median(S, axis=0)
            water = M < threshold_otsu(M)
            for i, date in enumerate(dates):
                diff = S[i] - np.median(np.delete(S, i, 0), axis=0)
                for s, thr, area, only_water in CONFIGS:
                    if s != sm:
                        continue
                    fl = (diff >= thr) & dock & (water if only_water else True)
                    n = np.bincount(label(fl, connectivity=2).ravel())[1:]
                    rows.append((site, date, g.name, f"{s}|{thr}|{area}|{only_water}",
                                 int((n * PX_M2.get(g.name, 14 * 3.4) >= area).sum())))
    df = pd.DataFrame(rows, columns=["site", "date", "group", "cfg", "n"])
    day = df.pivot_table(index=["site", "date"], columns="cfg", values="n", aggfunc="mean").reset_index()
    cfgs = [c for c in day.columns if c not in ("site", "date")]
    human = d.human_truth()
    day["human"] = [human.get(k, np.nan) for k in zip(day.site, day.date)]
    grd = pd.read_csv(HERE.parent / "dock_counts.csv").groupby(["site", "date"]).n_dock_s1.mean().reset_index()
    day = day.merge(grd, on=["site", "date"], how="left")
    s2 = pd.read_csv(HERE.parent.parent / "exports" / "haiti_ports_vessel_counts_daily.csv")
    s2 = s2[s2.vessels_docked.notna()][["site_id", "date", "vessels_docked"]].rename(columns={"site_id": "site"})
    tune = day[day.human.isna()].merge(s2, on=["site", "date"])
    test = day[day.human.notna() & day.n_dock_s1.notna()]
    sc = {c: d.score(tune.vessels_docked, tune[c]) for c in cfgs}
    fair = [c for c in cfgs if 0.67 <= sc[c]["radar_ships"] / sc[c]["ref_ships"] <= 1.5] or cfgs
    best = max(fair, key=lambda c: np.nan_to_num(sc[c]["r"], nan=-1))
    print(f"\n{len(tune)} tuning port-days, {len(test)} test port-days; chosen setting {best} ({len(fair)} eligible)")
    out = []
    for site in ["ALL", *d.SITES]:
        for name, x, ref in (("tune", tune, "vessels_docked"), ("TEST", test, "human")):
            x = x if site == "ALL" else x[x.site == site]
            for m, c in (("SLC", best), ("GRD", "n_dock_s1")):
                y = x[x[c].notna()]
                if len(y) > 2:
                    out.append({"site": site, "set": name, "method": m, **d.score(y[ref], y[c])})
    v = pd.DataFrame(out).round(2); v.to_csv(HERE / "validation.csv", index=False)
    print(v.to_string(index=False))


if __name__ == "__main__":
    main()
