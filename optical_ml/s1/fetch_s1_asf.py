#!/usr/bin/env python3
"""
Sentinel-1 stage R1b: fill the gaps. Crops the passes that only ASF holds (source = asf_only in
catalog.csv). ASF serves whole ~1 GB scenes, so each is downloaded to a temporary folder, cropped
to every port it covers with the same code as fetch_s1.py, and deleted. Uses Earthdata login from
~/.netrc. Resumable. Run in the `spatial` env after fetch_s1.py.
"""
import csv
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import asf_search as asf
from rasterio.warp import transform_bounds

HERE = Path(__file__).resolve().parent
END = "2026-12-10"  # keep in step with fetch_s1.py --end
sys.path.insert(0, str(HERE))
import fetch_s1 as f1  # noqa: E402


def run(scene, url, targets, exts):
    tmp = Path(tempfile.mkdtemp(prefix="s1asf_", dir=HERE))
    try:
        for attempt in range(3):
            try:
                asf.download_url(url, str(tmp), session=asf.ASFSession()); break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(20)
        z = next(tmp.glob("*.zip"))
        with ZipFile(z) as zf:
            members = {p: next(n for n in zf.namelist() if "/measurement/" in n and f"-{p}-" in n) for p in ("vv", "vh")}
            for m in members.values():
                zf.extract(m, tmp)
        z.unlink()
        hrefs = [(str(tmp / members["vv"]), str(tmp / members["vh"]))]
        return [(r["site"], f1.fetch(r["site"], exts[r["site"]], {**r, "hrefs": hrefs})) for r in targets]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    exts = f1.site_extents()
    by_scene = defaultdict(list)
    for r in csv.DictReader(open(HERE / "catalog.csv")):
        out = HERE / "chips" / r["site"] / f"{r['site']}_{r['date']}_{r['sat']}_{r['absorbit']}.tif"
        if r["source"] == "asf_only" and not out.exists():
            by_scene[r["items"]].append(r)
    urls = {}
    for site, ext in exts.items():
        T, w, h = f1.grid(ext)
        for p in f1.asf_search(list(transform_bounds(ext["crs"], "EPSG:4326", T.c, T.f + T.e * h, T.c + T.a * w, T.f)),
                               "2021-07-01", END):
            urls[p["sceneName"]] = p["url"]
    print(f"{len(by_scene)} scenes for {sum(map(len, by_scene.values()))} missing crops", flush=True)

    def job(kv):
        try:
            print("ok", kv[0], run(kv[0], urls[kv[0]], kv[1], exts), flush=True)
        except Exception as e:
            print("FAILED", kv[0], type(e).__name__, str(e)[:200], flush=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(job, by_scene.items()))


if __name__ == "__main__":
    main()
