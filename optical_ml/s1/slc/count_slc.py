#!/usr/bin/env python3
"""
SLC P3: radar pier counts for Cap-Haitien and Port Lafito, full archive.

Same method as score_slc.py with the one setting the pilot chose on its tuning dates (not re-tuned here):
a place in the dock zone that is normally water and is >= 9 dB brighter than its own median over the other
passes of the same orbit, covering >= 1000 m2, counts as one ship.
Port-au-Prince is left out: no correlation with human labels (r 0.02).

The median ("normal" brightness) comes from a FIXED date list, baseline_dates.csv (the passes counted
up to 2 Dec 2026). Over all passes, adding 9 December passes changed 49 published counts (2026-12-10).
Crops are aligned to the list's middle date, not the folder's. A pass in the list is left out of its own median as before; later passes are compared with the list.

Output: s1/slc/dock_counts_slc.csv (site, date, path, n_dock_s1), read by export_counts.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu
from skimage.measure import label

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from score_slc import PX_M2, load  # noqa: E402

SMOOTH, THR_DB, MIN_M2 = (3, 9), 9, 1000


def main():
    base = pd.read_csv(HERE / "baseline_dates.csv", dtype=str)
    base = set(zip(base.site, base.path, base.date))
    rows = []
    for g in sorted((HERE / "crops").iterdir()):
        site, path = g.name.rsplit("_", 1)
        if site == "port_au_prince_main":
            continue
        bd = sorted(d for s_, p_, d in base if (s_, p_) == (site, path))
        dates, A, dock = load(g, ref_name=bd[len(bd) // 2])  # same alignment reference as the original run
        S = np.array([10 * np.log10(uniform_filter(10 ** (a / 10), SMOOTH)) for a in A])
        b = np.array([(site, path, d) in base for d in dates])
        if b.sum() < 3:
            raise SystemExit(f"{g.name}: only {b.sum()} baseline dates")
        M = np.median(S[b], axis=0); use = dock & (M < threshold_otsu(M))
        for i, date in enumerate(dates):
            fl = np.zeros(dock.shape, bool)
            ref = b.copy(); ref[i] = False
            fl[use] = S[i][use] - np.median(S[ref][:, use], axis=0) >= THR_DB
            n = np.bincount(label(fl, connectivity=2).ravel())[1:]
            rows.append((site, date, path, int((n * PX_M2.get(g.name, 14 * 3.4) >= MIN_M2).sum())))
    df = pd.DataFrame(rows, columns=["site", "date", "path", "n_dock_s1"])
    df.to_csv(HERE / "dock_counts_slc.csv", index=False)
    print(df.groupby(["site", "path"]).n_dock_s1.agg(["size", "mean", "max"]).round(2))


if __name__ == "__main__":
    main()
