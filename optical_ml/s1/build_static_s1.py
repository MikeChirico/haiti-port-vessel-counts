#!/usr/bin/env python3
"""
Sentinel-1 stage R3a: find fixed objects that the radar detector reports as ships.

Rule: a tight cluster of detections (score >= 0.7) present on >= 10% of a port's passes, while the
optical detector finds a ship within 50 m on less than a third as large a share of clear days.
Anchorages pass the test (both sensors see ships there equally often); moored hulks, buoys and
similar fixed objects fail it. Detections within 60 m of a listed point are ignored by count_s1.py.

The optical comparison uses the same Sentinel-2 series that count_s1.py tests against, so scores
after masking are slightly optimistic. Run count_s1.py --no-static first. Output: s1/static_s1.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "pass_counts.csv"); d = pd.read_csv(HERE / "detections.csv"); d = d[d.score >= 0.7]
out = []
for site, g in d.groupby("site"):
    n = int((s[s.site == site].coverage >= 0.8).sum())
    g = g.assign(c=DBSCAN(eps=20, min_samples=12).fit_predict(g[["x", "y"]]))
    opt = [json.loads(f.read_text())["features"] for f in (HERE.parent / "daily5y/pred_ai2" / site).glob("*.geojson")]
    for c, k in g[g.c >= 0].groupby("c"):
        x, y, occ = k.x.median(), k.y.median(), k.stem.nunique() / n
        o = np.mean([any(np.hypot(q["properties"]["map_x"] - x, q["properties"]["map_y"] - y) <= 50
                         and q["properties"]["score"] >= 0.8 for q in p) for p in opt])
        if occ >= 0.10 and o < occ / 3:
            out.append({"site": site, "x": round(x, 1), "y": round(y, 1), "s1_share": round(occ, 3), "optical_share": round(o, 3)})
pd.DataFrame(out, columns=["site", "x", "y", "s1_share", "optical_share"]).to_csv(HERE / "static_s1.csv", index=False)
print(pd.DataFrame(out).to_string())
