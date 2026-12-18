"""
Shared loader for the human ship labels already in this repo, for optical_ml stages.

Reads both JIETStudio projects:
  SAR_validation/        "<site>_<YYYY-MM>.png"  (monthly S2 picks; item id recovered
                         from s2_pipeline/scenes/<site>/<site>_<YYYY-MM>_<item>_visual.tif)
  SAR_validation_pairs/  "<site>_<YYYY-MM-DD>_<item>_<S2|Landsat>.png"

Each labeled image becomes a dict with site, date, item_id, sensor, the crop's native
grid (crs/transform/width/height from the data/transforms sidecar) and its boxes in
native-pixel and map (EPSG:326xx) coordinates.

Duplicates: 8 site-dates (same S2 acquisition, sometimes under different _0_/_1_ item ids) were labeled in BOTH projects, and the counts
disagree on 5 of them. load_labeled_images(dedupe=True) keeps the SAR_validation_pairs
copy (the later labeling pass) and records the other copy's count as
`dup_other_count`, so the disagreement stays visible to scoring code instead of being
silently dropped.

Sidecar origin bug (found 2026-10-07): the JIETStudio crop scripts
(sar_pipeline/validation/prepare_jietstudio_labels.py and
prepare_jietstudio_pairs_project.py) read a window = SAR search-AOI bbox from the
downloaded optical scene and saved src.window_transform(window). Where the AOI bbox
extends past the scene's edge (port_au_prince_main: 50 px / 500 m past the west
edge), rasterio clips the read, but window_transform still reports the unclipped
origin, so the sidecar origin is 500 m WEST of the pixels actually in the PNG. Every
port_au_prince_main label was affected; the other two sites' AOIs sit inside their
scenes. Confirmed by image correlation against independently fetched L1C (r 0.62 at
the sidecar origin vs 0.98 at +50 px; see check_label_registration.py).
_corrected_transform() reconstructs the true origin by clamping to the source
scene's bounds. The original sidecars are left untouched.
"""
import json
import re
from pathlib import Path

HAITI_GW = Path(__file__).resolve().parent.parent
PROJECTS = {
    "SAR_validation": HAITI_GW / "SAR_validation",
    "SAR_validation_pairs": HAITI_GW / "SAR_validation_pairs",
}
S2_SCENES_DIR = HAITI_GW / "s2_pipeline" / "scenes"
LANDSAT_SCENES_DIR = HAITI_GW / "landsat_pipeline" / "scenes"

PAIRS_RE = re.compile(r"^(?P<site>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<item>.+)_(?P<sensor>S2|Landsat)$")
MONTHLY_RE = re.compile(r"^(?P<site>.+?)_(?P<ym>\d{4}-\d{2})$")
MONTHLY_SCENE_RE = re.compile(r"^(?P<site>.+?)_(?P<ym>\d{4}-\d{2})_(?P<item>S2[A-D]_\w+?_(?P<d>\d{8})_\d+_L2A)_visual\.tif$")


def acquisition_key(item_id):
    """'S2C_18QYF_20260815_1_L2A' -> 'S2C_18QYF_20260815'. Earth Search can list the same
    acquisition under several processing versions (_0_, _1_); they share one L1C product.
    Landsat ids ('LC09_L2SP_009046_20250911_02_T1') -> 'LC09_009046_20250911'."""
    parts = item_id.split("_")
    if parts[0].startswith("LC0"):
        return "_".join([parts[0], parts[2], parts[3]])
    return "_".join(parts[:3])


def _monthly_item_lookup():
    lookup = {}
    for f in S2_SCENES_DIR.glob("*/*_visual.tif"):
        m = MONTHLY_SCENE_RE.match(f.name)
        if m:
            d = m["d"]
            lookup[(m["site"], m["ym"])] = (m["item"], f"{d[:4]}-{d[4:6]}-{d[6:]}")
    return lookup


def _source_scene(site, item_id, sensor):
    if sensor == "S2":
        hits = list(S2_SCENES_DIR.glob(f"{site}/{site}_*_{item_id}_visual.tif"))
    else:
        hits = list(LANDSAT_SCENES_DIR.glob(f"{site}/{site}_*_{item_id}_landsat_visual.tif"))
    return hits[0] if hits else None


def _corrected_transform(meta, scene_path):
    """Clamp the sidecar origin to the source scene's bounds (see module docstring)."""
    import rasterio
    a, b, c, d, e, f = meta["transform"]
    if scene_path is None:
        return meta["transform"], None
    with rasterio.open(scene_path) as src:
        left, top = src.bounds.left, src.bounds.top
    c2, f2 = max(c, left), min(f, top)
    return [a, b, c2, d, e, f2], (c2 - c, f2 - f)


def _read_boxes(label_path, meta):
    """YOLO normalized boxes -> native-pixel (x0,y0,x1,y1) and map-coord centers."""
    a, b, c, d, e, f = meta["transform"]
    w, h = meta["orig_width"], meta["orig_height"]
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        _, xc, yc, bw, bh = (float(v) for v in line.split())
        # YOLO coords are normalized to the displayed (upscaled) image, so they map
        # directly onto the native grid by multiplying by the native width/height.
        px, py = xc * w, yc * h
        boxes.append({
            "px": (px - bw * w / 2, py - bh * h / 2, px + bw * w / 2, py + bh * h / 2),
            "x": a * px + b * py + c,
            "y": d * px + e * py + f,
        })
    return boxes


def load_labeled_images(dedupe=True, sensors=("S2",)):
    images = []
    monthly = _monthly_item_lookup()
    for proj, root in PROJECTS.items():
        for img in sorted((root / "data" / "images").glob("*.png")):
            stem = img.stem
            if proj == "SAR_validation_pairs":
                m = PAIRS_RE.match(stem)
                if not m:
                    continue
                site, date, item, sensor = m["site"], m["date"], m["item"], m["sensor"]
            else:
                m = MONTHLY_RE.match(stem)
                if not m or (m["site"], m["ym"]) not in monthly:
                    print(f"WARNING: can't resolve scene for {proj}/{stem}, skipping")
                    continue
                site = m["site"]
                item, date = monthly[(site, m["ym"])]
                sensor = "S2"
            if sensor not in sensors:
                continue
            meta = json.loads((root / "data" / "transforms" / f"{stem}.json").read_text())
            scene = _source_scene(site, item, sensor)
            if scene is None:
                print(f"WARNING: no source scene for {proj}/{stem}; sidecar origin can't be checked")
            meta["transform"], origin_shift = _corrected_transform(meta, scene)
            images.append({
                "project": proj, "stem": stem, "site": site, "date": date, "item_id": item,
                "sensor": sensor, "crs": meta["crs"], "transform": meta["transform"],
                "width": meta["orig_width"], "height": meta["orig_height"],
                "boxes": _read_boxes(root / "data" / "labels" / f"{stem}.txt", meta),
                "origin_shift_m": origin_shift,
            })
    if not dedupe:
        return images
    by_key = {}
    for im in images:
        key = (im["site"], acquisition_key(im["item_id"]))
        if key in by_key:
            keep, other = (im, by_key[key]) if im["project"] == "SAR_validation_pairs" else (by_key[key], im)
            keep["dup_other_count"] = len(other["boxes"])
            keep["dup_other_project"] = other["project"]
            by_key[key] = keep
        else:
            by_key[key] = im
    return list(by_key.values())


if __name__ == "__main__":
    ims = load_labeled_images()
    shifted = [i for i in ims if i["origin_shift_m"] and any(i["origin_shift_m"])]
    print(f"sidecar origin corrected for {len(shifted)} image(s): "
          f"{sorted({(i['site'], tuple(i['origin_shift_m'])) for i in shifted})}")
    print(f"{len(ims)} unique labeled S2 images, {sum(len(i['boxes']) for i in ims)} boxes")
    for i in ims:
        if "dup_other_count" in i:
            print(f"  dup {i['site']} {i['date']}: kept {len(i['boxes'])} (pairs) vs {i['dup_other_count']} (monthly)")
