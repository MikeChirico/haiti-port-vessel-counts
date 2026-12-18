#!/usr/bin/env python3
"""
Sentinel-1 stage R2b: measure each pass's sideways position error by coastline matching.

Why: GRD crops are placed with the scene's ground control points, whose heights follow the
terrain. Next to mountains, sea-level targets land up to ~300 m off, by a different amount per
orbit. Ships then fall in the wrong zone and fixed objects look like they move.
How: the optical land/water edge (share of clear Sentinel-2 chips where a pixel is water) is
slid over the radar amplitude, within 300 m of the coast, and the best-matching offset is kept.
Output: s1/registration.csv (site, stem, dx_m, dy_m = true position minus mapped position, score).
Run in the `spatial` env.
"""
import csv
from multiprocessing import Pool
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

HERE = Path(__file__).resolve().parent
OML = HERE.parent
sys.path.insert(0, str(OML))
R = 56  # search radius, px (560 m)


def land_mask(site, T, w, h, crs):
    sel = pd.read_csv(OML / "daily5y" / "selected.csv")
    sel = sel[(sel.site == site) & (sel.aoi_clear >= 0.98)]
    acc = np.zeros((h, w), np.float32); n = np.zeros((h, w), np.float32)
    for d in sel.date.sample(min(40, len(sel)), random_state=1):
        f = next((OML / "daily5y" / "chips" / site).glob(f"*_{d}_*.tif"), None)
        if f is None:
            continue
        with rasterio.open(f) as src:
            g, ni = src.read(2).astype(float), src.read(7).astype(float)
            t, c = src.transform, src.crs
            off = 1000 if int(src.tags().get("processing_baseline", 400)) >= 400 else 0
        g, ni = np.clip(g - off, 1, None), np.clip(ni - off, 1, None)
        water = ((g - ni) / (g + ni) > 0).astype(np.float32)
        a, b = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        reproject(water, a, src_transform=t, src_crs=c, dst_transform=T, dst_crs=crs, resampling=Resampling.nearest)
        reproject(np.ones_like(water), b, src_transform=t, src_crs=c, dst_transform=T, dst_crs=crs, resampling=Resampling.nearest)
        acc += a * b; n += b
    frac = acc / np.maximum(n, 1)
    return np.where(n > 0, (frac < 0.5).astype(np.float32), np.nan)


def one(site, f, yy, xx, t):
    with rasterio.open(f) as r:
        a, T = r.read(1), r.transform
    img = np.log1p(np.minimum(ndimage.uniform_filter(a, 3), 600)); img[a <= 0] = np.nan

    def score(sy, sx):  # radar pixel (y+sy, x+sx) shows what truly sits at (y, x)
        v = img[yy + sy, xx + sx]; k = np.isfinite(v)
        if k.sum() < 0.6 * len(v):
            return -1
        return float(np.corrcoef(v[k], t[k])[0, 1])
    c = max((score(sy, sx), sy, sx) for sy in range(-52, 53, 4) for sx in range(-52, 53, 4))
    s, sy, sx = max((score(y, x), y, x) for y in range(max(c[1] - 3, -R), min(c[1] + 4, R + 1))
                    for x in range(max(c[2] - 3, -R), min(c[2] + 4, R + 1)))
    return {"site": site, "stem": f.stem, "dx_m": -sx * T.a, "dy_m": -sy * T.e, "score": round(s, 3)}


def main():
    rows = []
    for d in sorted((HERE / "chips").iterdir()):
        site, fs = d.name, sorted(d.glob("*.tif"))
        with rasterio.open(fs[0]) as r:
            T, w, h, crs = r.transform, r.width, r.height, r.crs
        land = land_mask(site, T, w, h, crs)
        known = np.isfinite(land); L = np.nan_to_num(land)
        coast = ndimage.binary_dilation(L > 0, iterations=30) & ndimage.binary_dilation((L == 0) & known, iterations=30) & known
        coast[:R + 1] = coast[-R - 1:] = False; coast[:, :R + 1] = coast[:, -R - 1:] = False
        yy, xx = np.nonzero(coast)
        pick = np.random.default_rng(0).choice(len(yy), min(8000, len(yy)), replace=False)
        yy, xx = yy[pick], xx[pick]; t = L[yy, xx]
        print(site, "coast px", len(yy), flush=True)
        with Pool(8) as pool:
            rows += pool.starmap(one, [(site, f, yy, xx, t) for f in fs], chunksize=8)
    with open(HERE / "registration.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(len(rows), "chips -> registration.csv")


if __name__ == "__main__":
    main()
