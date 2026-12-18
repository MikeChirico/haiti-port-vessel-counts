#!/usr/bin/env python3
"""
Figures for exports/README.md (written to exports/images/). Run in the `spatial` env after
export_counts.py. Each figure is drawn from the project's own data:

  fig1_count_areas.png        the three ports: count area (white) and dock zones (orange)
  fig3_anchorage_cap.png      Cap-Haitien 2023-10-10: ships at anchor with estimated lengths
  fig4_pier_filter.png        pier (water-flip) detections the filter kept / removed, with the
                              reviewer's call
  fig5_monthly.png            monthly mean vessels per observed day, open water + docked
  fig6_validation.png         per-pass count vs human-reviewed count (held-out filter scores)
Palette: dataviz reference categorical slots 1-2 (validated for colour-vision deficiency).
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from pyproj import Transformer  # noqa: E402

HERE = Path(__file__).resolve().parent
HAITI = HERE.parent
OUT = HERE / "exports" / "images"
sys.path.insert(0, str(HERE))
from haiti_labels import load_labeled_images  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
OPEN, DOCK = "#2a78d6", "#eb6834"
PORTS = {"port_au_prince_main": "Port-au-Prince", "cap_haitien_port": "Cap-Haïtien", "port_lafito": "Port Lafito"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def extents():
    e = {}
    for im in load_labeled_images(dedupe=False):
        a, _, c, _, ee, f = im["transform"]
        e[im["site"]] = (im["crs"], c, f + ee * im["height"], c + a * im["width"], f)
    return e


def dock_polys(site, crs):
    gj = json.loads((HAITI / "sar_pipeline/sar_bounds" / f"{site}_dock_zone.geojson").read_text())
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return [[tf.transform(x, y) for x, y in f["geometry"]["coordinates"][0]] for f in gj["features"]]


def l1c_rgb(chip):
    with rasterio.open(chip) as s:
        a = s.read([1, 2, 3]).astype(float); T = s.transform; crs = s.crs
        off = 1000 if int(s.tags().get("processing_baseline", 400)) >= 400 else 0
    return np.clip((a - off) / 1800, 0, 1).transpose(1, 2, 0), T, crs


def fig1(E):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    scenes = {"port_au_prince_main": "port_au_prince_main_2025-11_S2C_18QYF_20251108_1_L2A_visual.tif",
              "cap_haitien_port": None, "port_lafito": None}
    for ax, site in zip(axes, PORTS):
        name = scenes[site] or sorted(p.name for p in (HAITI / "s2_pipeline/scenes" / site).glob(f"{site}_2026-0[1-4]_*_visual.tif"))[0]
        with rasterio.open(HAITI / "s2_pipeline/scenes" / site / name) as s:
            a = s.read([1, 2, 3]).transpose(1, 2, 0); b = s.bounds
        ax.imshow(a, extent=(b.left, b.right, b.bottom, b.top))
        crs, x0, y0, x1, y1 = E[site]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=2))
        for poly in dock_polys(site, crs):
            ax.add_patch(Polygon(poly, closed=True, fill=False, ec=DOCK, lw=2))
        pad = 600
        ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{PORTS[site]}  ({(x1 - x0) / 1000:.1f} × {(y1 - y0) / 1000:.1f} km count area)", loc="left",
                     color=INK, fontsize=10)
        ax.plot([x0 + 300, x0 + 1300], [y0 + 300, y0 + 300], color="white", lw=3)
        ax.text(x0 + 800, y0 + 380, "1 km", color="white", ha="center", fontsize=8)
    fig.suptitle("Where vessels are counted: count area (white) and dock zones (orange). Sentinel-2 true colour.",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig1_count_areas.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def detections_panel(fname, site, date, title, zoom_pad_px=60, max_size=None):
    run = HERE / "daily5y"
    pd_ = json.loads(next((run / "pass_detections" / site).glob(f"{site}_{date}_*.geojson")).read_text())
    chip = next((run / "chips" / site).glob(f"{site}_{date}_*.tif"))
    rgb, T, crs = l1c_rgb(chip)
    sz = pd.read_csv(HERE / "vessel_size/detections_size.csv")
    sz = sz[(sz.site == site) & (sz.date == date) & (sz.counted_filtered)]
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    pts = []
    for r in sz.itertuples():
        c, rr = ~T * tf.transform(r.lon, r.lat); pts.append((c, rr, r.length_m, r.source))
    cs = [p[0] for p in pts]; rs = [p[1] for p in pts]
    c0, c1 = max(min(cs) - zoom_pad_px, 0), min(max(cs) + zoom_pad_px, rgb.shape[1])
    r0, r1 = max(min(rs) - zoom_pad_px, 0), min(max(rs) + zoom_pad_px, rgb.shape[0])
    fig, ax = plt.subplots(figsize=(10, 10 * (r1 - r0) / (c1 - c0) + 0.6))
    ax.imshow(rgb[int(r0):int(r1), int(c0):int(c1)], extent=(c0, c1, r1, r0))
    for c, rr, L, src in pts:
        col = OPEN if src == "ai2" else DOCK
        ax.add_patch(Rectangle((c - 6, rr - 6), 12, 12, fill=False, ec=col, lw=1.8))
        ax.text(c + 8, rr - 7, f"{L:.0f} m", color="white", fontsize=8,
                bbox=dict(facecolor=INK, alpha=0.55, pad=1, lw=0))
    ax.set_xticks([]); ax.set_yticks([])
    ax.plot([c0 + 10, c0 + 60], [r1 - 10, r1 - 10], color="white", lw=3)
    ax.text(c0 + 35, r1 - 14, "500 m", color="white", ha="center", fontsize=8)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=110, bbox_inches="tight"); plt.close(fig)


def fig4():
    import joblib
    thr = joblib.load(HERE / "dock_filter/model.joblib")["thresholds"]["keep90"]
    # held-out (out-of-fold, grouped by date) scores, so the examples show the filter's real errors;
    # the final model's in-sample scores on its own training labels would hide them
    sc = pd.read_csv(HERE / "dock_filter/oof.csv").rename(columns={"p_oof": "p_vessel"})
    # image id per pass, joined by key (the two files have different rows once new passes are added)
    items = pd.read_csv(HERE / "dock_filter/features.csv").drop_duplicates(["site", "acq"])[["site", "acq", "item_id"]]
    sc = sc.merge(items, on=["site", "acq"], how="left")
    sc = sc[sc.item_id.notna()]
    sc["kept"] = sc["p_vessel"] >= thr
    lab = sc[sc.label.notna() & sc.label_source.isin(["review_match", "review_scene"])]
    rng = np.random.default_rng(4)
    groups = [("kept, reviewer: vessel", lab[(lab.kept) & (lab.label == 1)]),
              ("removed, reviewer: not a vessel", lab[(~lab.kept) & (lab.label == 0)]),
              ("kept, reviewer: NOT a vessel (error)", lab[(lab.kept) & (lab.label == 0)]),
              ("removed, reviewer: vessel (error)", lab[(~lab.kept) & (lab.label == 1)])]
    fig, axes = plt.subplots(4, 4, figsize=(10, 10.8))
    for row, (name, g) in zip(axes, groups):
        g = g[g.site != "port_au_prince_main"] if len(g[g.site != "port_au_prince_main"]) >= 4 else g
        pick = g.iloc[rng.choice(len(g), size=min(4, len(g)), replace=False)] if len(g) else g
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
        for ax, r in zip(row, pick.itertuples()):
            with rasterio.open(HERE / "daily5y/s2_bands" / r.site / f"{r.item_id}.tif") as s:
                a = s.read([3, 2, 1]).astype(float); T = s.transform; crs = s.crs
            c, rr = ~T * Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(r.lon, r.lat)
            R = 22; c, rr = int(c), int(rr)
            sub = np.pad(a, ((0, 0), (R, R), (R, R)))[:, rr:rr + 2 * R, c:c + 2 * R]
            v = sub[sub > 0]; lo, hi = (np.percentile(v, [2, 98]) if len(v) else (0, 1))
            ax.imshow(np.clip((sub - lo) / (hi - lo + 1e-9), 0, 1).transpose(1, 2, 0), interpolation="nearest")
            ax.add_patch(Rectangle((R - 4, R - 4), 8, 8, fill=False, ec=OPEN if r.kept else DOCK, lw=1.8))
            ax.set_title(f"{PORTS[r.site]} {r.date}\np = {r.p_vessel:.2f}", fontsize=7.5, color=INK2)
            ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        row[0].text(-0.08, 0.5, name, transform=row[0].transAxes, rotation=90, ha="right", va="center",
                    fontsize=8.5, color=INK)
    fig.suptitle(f"Pier-detector filter: examples with held-out scores (440 m views; kept if p ≥ {thr:.2f})", x=0.02, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(OUT / "fig4_pier_filter.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def fig5():
    M = pd.read_csv(HERE / "exports/haiti_ports_vessel_counts_monthly.csv")
    months = sorted(M.month.unique())
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, sharey=True)
    for ax, site in zip(axes, PORTS):
        d = M[M.site_id == site].set_index("month").reindex(months)
        x = np.arange(len(months))
        ow = d.open_water_mean.fillna(0).values; dk = d.docked_mean.fillna(0).values
        ax.bar(x, ow, color=OPEN, width=0.8, edgecolor=SURFACE, linewidth=0.8, label="Open water (AI2)")
        ax.bar(x, dk, bottom=ow, color=DOCK, width=0.8, edgecolor=SURFACE, linewidth=0.8,
               label="Docked (water-flip, filtered)")
        low = d.low_confidence.fillna("TRUE").astype(str).str.upper() == "TRUE"
        for i in np.flatnonzero(low.values):
            ax.plot(i, ow[i] + dk[i] + 0.35, marker="o", mfc="none", mec=INK2, ms=4.5)
        ax.set_title(PORTS[site], loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_ylabel("vessels / clear day")
    axes[-1].set_xticks(np.arange(0, len(months), 3))
    axes[-1].set_xticklabels([months[i] for i in range(0, len(months), 3)], rotation=45, ha="right", fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK2)); l.append("fewer than 2 clear days")
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    span = " – ".join(pd.Timestamp(m + "-01").strftime("%b %Y") for m in (months[0], months[-1]))
    fig.suptitle(f"Mean vessels present per clear Sentinel-2 day, by month ({span})", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "fig5_monthly.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def fig6():
    import joblib
    sc = json.loads((HERE / "timeseries/review_sample/score.json").read_text())["per_pass"]
    pc = {(r["site"], r["date"]): r for r in csv.DictReader(open(HERE / "daily5y/pass_counts.csv"))}
    oof = pd.read_csv(HERE / "dock_filter/oof.csv")
    thr = joblib.load(HERE / "dock_filter/model.joblib")["thresholds"]["keep90"]
    # static-location mask (static_mask/), applied exactly as export_counts.py does
    to_m = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    mpath = HERE / "static_mask" / "static_mask.geojson"
    mask = [(f["properties"]["site"], *to_m.transform(*f["geometry"]["coordinates"]), f["properties"]["radius_m"])
            for f in (json.loads(mpath.read_text())["features"] if mpath.exists() else [])]

    def masked(site, lon, lat):
        x, y = to_m.transform(lon, lat)
        return any(site == s and math.hypot(x - mx, y - my) <= rad for s, mx, my, rad in mask)

    pdet = {}
    for f in (HERE / "daily5y" / "pass_detections").glob("*/*.geojson"):
        fc = json.loads(f.read_text())
        pdet[(fc["site"], fc["date"])] = [ft["geometry"]["coordinates"] for ft in fc["features"]
                                          if ft["properties"]["source"] == "ai2"]
    pts = defaultdict(list)
    for p in sc:
        if p["scene"] != "valid" or (p["site"], p["date"]) not in pc:
            continue
        d = oof[(oof.site == p["site"]) & (oof.date == p["date"])]
        n_open = sum(not masked(p["site"], lo, la) for lo, la in pdet.get((p["site"], p["date"]), []))
        n_dock = sum(pv >= thr and not masked(p["site"], lo, la) for pv, lo, la in zip(d.p_oof, d.lon, d.lat))
        pts[p["site"]].append((n_open + n_dock, p["truth"]))
    vmax = max(max(a, b) for v in pts.values() for a, b in v) + 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, site in zip(axes, PORTS):
        v = np.array(pts[site]); j = np.random.default_rng(0).uniform(-0.15, 0.15, v.shape)
        ax.plot([0, vmax], [0, vmax], ls=(0, (4, 3)), color=INK2, lw=1)
        ax.scatter(v[:, 0] + j[:, 0], v[:, 1] + j[:, 1], s=34, color=OPEN, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        r = np.corrcoef(v[:, 0], v[:, 1])[0, 1]
        ax.set_title(f"{PORTS[site]}: {len(v)} passes, ratio {v[:, 0].sum() / v[:, 1].sum():.2f}×, r {r:.2f}",
                     loc="left", fontsize=9.5, color=INK)
        ax.set_xlim(-0.5, vmax); ax.set_ylim(-0.5, vmax); ax.set_aspect("equal")
        ax.set_xlabel("pipeline count"); ax.set_ylabel("reviewed count")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Per-pass vessel count vs human review (dashed = perfect; filter scores held out by date; static mask applied)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig6_validation.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    E = extents()
    fig1(E); print("fig1")
    detections_panel("fig3_anchorage_cap.png", "cap_haitien_port", "2023-10-10",
                     "Cap-Haïtien, 10 Oct 2023: ships waiting at anchor off the port")
    print("fig3")
    fig4(); print("fig4")
    fig5(); print("fig5")
    fig6(); print("fig6")


if __name__ == "__main__":
    main()
