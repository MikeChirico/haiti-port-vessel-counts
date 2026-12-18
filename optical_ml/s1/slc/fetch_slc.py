#!/usr/bin/env python3
"""
SLC pilot P1: full-detail Sentinel-1 amplitude around each port's piers.

Why: GRD images resolve ~20 m, so a moored ship merges with its pier. SLC resolves ~5 m across
track (still ~20 m along track). ASF serves single bursts (143 MB), so each is downloaded, cropped
to the dock zone + 600 m in native radar geometry, and deleted. Earthdata login from ~/.netrc.

Passes: every date with a same-day Sentinel-2 pier count or human label, topped up with evenly
spaced other dates to TARGET per orbit group (history of the empty berth).
--full: every pass for Cap-Haitien and Port Lafito (Port-au-Prince failed the pilot, so it is left out).
Output: crops/<site>_<path>/<date>.npz  amp (float32), dock (bool mask, radar geometry). Resumable.
"""
import math
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import asf_search as asf
import numpy as np
import pandas as pd
import rasterio
from matplotlib.path import Path as MplPath
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
import combined_detector as cd  # noqa: E402
import dock_s1 as d  # noqa: E402
from fetch_s1 import SEA_ELLIPSOID_M  # noqa: E402

GROUPS = [("port_au_prince_main", 4), ("cap_haitien_port", 142), ("cap_haitien_port", 4),
          ("cap_haitien_port", 106), ("port_lafito", 4)]
TARGET, MARGIN_M = 45, 600


def mapper(xml, swath, idx):
    """lon/lat -> (row, col) in one burst, for a point at sea level.
    Uses the annotation's own times: the TIFF's control points ignore the ~10% overlap between bursts,
    which puts positions up to ~2 km off along track (found 2026-12-04 by plotting the dock zones)."""
    prod = next(m for m in ET.parse(xml).getroot().iter("product")
                if m.findtext("swath") == swath and m.findtext("polarisation") == "VV").find("content")
    t = lambda s: np.datetime64(s).astype("datetime64[us]").astype(np.int64) / 1e6
    dt = float(prod.findtext("imageAnnotation/imageInformation/azimuthTimeInterval"))
    t0 = t(prod.findall("swathTiming/burstList/burst")[idx].findtext("azimuthTime"))
    G = np.array([[(t(g.findtext("azimuthTime")) - t0) / dt] + [float(g.findtext(k)) for k in
                  ("pixel", "longitude", "latitude", "height", "incidenceAngle")] for g in prod.iter("geolocationGridPoint")])
    G = G[np.abs(G[:, 0] - 700) < 4000]
    X, Y = [], []
    for line in np.split(G, np.where(np.diff(G[:, 1]) < 0)[0] + 1):  # one grid line, near range -> far range
        kx, ky = 111320 * math.cos(math.radians(line[0, 3])), 110574
        vx, vy = (line[-1, 2] - line[0, 2]) * kx, (line[-1, 3] - line[0, 3]) * ky
        n = math.hypot(vx, vy)
        for r, c, x, y, z, inc in line:
            s = (z - SEA_ELLIPSOID_M) / math.tan(math.radians(inc))
            X.append((x - s * vx / n / kx, y - s * vy / n / ky)); Y.append((r, c))
    X, Y = np.array(X), np.array(Y); m = X.mean(0)

    def A(p):
        u, v = (p - m).T * 4
        return np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3]
    coef = np.linalg.lstsq(A(X), Y, rcond=None)[0]
    f = lambda p: A(np.atleast_2d(p)) @ coef
    f.rms = np.sqrt(((f(X) - Y) ** 2).mean(0))
    return f


def grab(job):
    site, path, date, url, swath = job
    out = HERE / "crops" / f"{site}_{path}" / f"{date}.npz"
    if out.exists():
        return "exists"
    tmp = Path(tempfile.mkdtemp(prefix="burst_", dir=HERE))
    try:
        for k in range(4):
            try:
                asf.download_url(url, str(tmp), session=asf.ASFSession())
                asf.download_url(url.replace(".tiff", ".xml"), str(tmp), session=asf.ASFSession()); break
            except Exception:
                if k == 3:
                    raise
                for f in tmp.iterdir():
                    f.unlink()
                time.sleep(20)
        poly = cd.dock_polygon(site, "EPSG:4326")
        parts = list(getattr(poly, "geoms", [poly]))
        with rasterio.open(next(tmp.glob("*.tif*"))) as src:
            f = mapper(next(tmp.glob("*.xml")), swath, int(Path(url).stem))
            rings = [f(np.array(g.exterior.coords)[:, :2]) for g in parts]
            allp = np.vstack(rings)
            r0, c0 = np.floor(allp.min(0) - (MARGIN_M / 14, MARGIN_M / 3.3)).astype(int)
            r1, c1 = np.ceil(allp.max(0) + (MARGIN_M / 14, MARGIN_M / 3.3)).astype(int)
            if allp[:, 0].min() < 0 or allp[:, 0].max() > src.height or allp[:, 1].min() < 0 or allp[:, 1].max() > src.width:
                return f"dock zone outside burst rows {allp[:, 0].min():.0f}-{allp[:, 0].max():.0f}"
            amp = np.abs(src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=0)).astype(np.float32)
        rr, cc = np.mgrid[0:amp.shape[0], 0:amp.shape[1]]
        pts = np.c_[rr.ravel() + r0 + .5, cc.ravel() + c0 + .5]
        dock = np.any([MplPath(q).contains_points(pts) for q in rings], axis=0).reshape(amp.shape)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, amp=amp, dock=dock)
        return f"ok {amp.shape} dock {int(dock.sum())} px, fit rms {f.rms.round(1)} px"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def jobs(full=False):
    human = d.human_truth()
    s2 = pd.read_csv(HERE.parent.parent / "exports" / "haiti_ports_vessel_counts_daily.csv")
    paired = set(human) | set(map(tuple, s2[s2.vessels_docked.notna()][["site_id", "date"]].values))
    out = []
    for site, path in GROUPS:
        if full and site == "port_au_prince_main":
            continue
        res = asf.search(dataset=asf.DATASET.SLC_BURST, polarization="VV", relativeOrbit=path, start="2021-10-01",
                         end="2026-12-10", intersectsWith=cd.dock_polygon(site, "EPSG:4326").envelope.wkt)
        by = {r.properties["startTime"][:10]: (r.properties["url"], r.properties["burst"]["subswath"]) for r in res}
        dates = sorted(by)
        pick = [x for x in dates if (site, x) in paired]
        rest = [x for x in dates if (site, x) not in paired]
        need = max(TARGET - len(pick), 12)
        pick += [rest[i] for i in np.unique(np.linspace(0, len(rest) - 1, need).astype(int))]
        if full:
            pick = dates
        print(site, path, f"{len(dates)} bursts, {len(pick)} picked, {sum((site, x) in human for x in pick)} human-labelled", flush=True)
        out += [(site, path, x, *by[x]) for x in sorted(pick)]
    return out


if __name__ == "__main__":
    J = jobs("--full" in sys.argv)
    if "--test" in sys.argv:  # one burst per orbit group
        J = list({(j[0], j[1]): j for j in J}.values())
    print(len(J), "bursts", flush=True)

    def run(j):
        try:
            print(j[0], j[1], j[2], grab(j), flush=True)
        except Exception as e:
            print("FAILED", j[:3], type(e).__name__, str(e)[:200], flush=True)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(run, J))
