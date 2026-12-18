#!/usr/bin/env python3
"""
Manual review + training-data generation tool for docked-ship detections,
Tkinter-based (same stack and interaction style as JIETStudio's labeling
tool, but purpose-built for this specific workflow rather than a generic
labeler): reviews what the optical (Sentinel-2 water-flip) docked-ship
detector found, lets you mark each one valid or invalid, and lets you flag
a ship the detector missed by drawing a new box directly on the same crop
-- all saved incrementally so it survives a crash or an early quit, the
same resume-by-rerun discipline used throughout this project.

Optical-only by design: SAR detections are excluded from the review queue.

Review queue: every detection in sar_pipeline/docked_detections_optical/,
each shown as a cropped, zoomed true-color image around its location (from
validation/s2_bands/'s cached multi-band crops, so no network access is
needed here). Already-reviewed detections are skipped by default; use
Previous to revisit and change a decision.

Outputs (both under sar_pipeline/review_data/, both incremental):
  - review_state.json -- one record per detection: site, item_id, date,
    lon/lat, area_px, status (valid/invalid/skipped), reviewed_at. This IS
    the growing validated-detections training set -- confirmed true
    positives and confirmed false positives, both useful (a false-positive
    set is exactly what a real classifier would need negative examples
    from).
  - manual_additions.geojson -- ships you draw a box for that the detector
    missed: site, item_id, date, the box as both lon/lat corners and the
    source image's own pixel coordinates (useful later for cropping a
    training chip), added_at.

Review Added Boxes (r) switches to a second queue over manual_additions.geojson
itself -- useful for catching misclicks -- showing each added box on its own
crop with a Delete This Added Box (d) button to remove it permanently.

See export_training_set.py to turn both files into YOLO-format image/label
pairs for actual model training.

Scene checks (added 2026-10-08): a feature with properties kind="scene" and
view_radius_m is queued as a whole-area view (no single detection outlined; all of
that pass's detections drawn dashed). Use it to flag missed ships on any pass,
including passes with zero detections, then mark it Valid to record that the pass was
fully checked. Used by optical_ml/prepare_timeseries_review.py together with
--detections-dir / --bands-dir / --review-data-dir / --canvas-size.

Usage:
    python review_tool.py
    python review_tool.py --detections-dir <dir> --bands-dir <dir> --review-data-dir <dir> --canvas-size 900
"""
import json
import sys
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import rasterio
from PIL import Image, ImageTk
from pyproj import Transformer

SAR_PIPELINE = Path(__file__).parent
S2_BANDS_DIR = SAR_PIPELINE / "validation" / "s2_bands"
OPTICAL_DOCKED_DIR = SAR_PIPELINE / "docked_detections_optical"
REVIEW_DATA_DIR = SAR_PIPELINE / "review_data"
REVIEW_STATE_PATH = REVIEW_DATA_DIR / "review_state.json"
MANUAL_ADDITIONS_PATH = REVIEW_DATA_DIR / "manual_additions.geojson"

SITES = ["port_au_prince_main", "port_lafito", "cap_haitien_port"]
CROP_RADIUS_M = 150
CANVAS_SIZE = 620


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- queue ---

def detection_id(site, item_id, lon, lat):
    """Location-based, not positional -- stays stable across detector reruns even
    when earlier candidates in the same scene get added or filtered out, which
    would otherwise silently shift everything after them to a new index and
    orphan prior review labels (hit once, 2026-10-02, recalibrating thresholds)."""
    return f"{site}|optical|{item_id}|{round(lon, 4)}_{round(lat, 4)}"


def load_review_queue():
    """Every optical detection, as a flat list of dicts with a stable id.
    SAR is excluded from the queue (optical-only review, per request)."""
    items = []
    for site in SITES:
        site_dir = OPTICAL_DOCKED_DIR / site
        if not site_dir.exists():
            continue
        for geojson_path in sorted(site_dir.glob("*_docked.geojson")):
            data = json.loads(geojson_path.read_text())
            for feat in data["features"]:
                p = feat["properties"]
                lon, lat = feat["geometry"]["coordinates"]
                is_scene = p.get("kind") == "scene"
                items.append({
                    "id": detection_id(site, p["item_id"], lon, lat) + ("|scene" if is_scene else ""),
                    "kind": p.get("kind", "detection"), "view_radius_m": p.get("view_radius_m"),
                    "source": p.get("source"),
                    "site": site, "item_id": p["item_id"], "date": p.get("date"),
                    "area_px": p.get("area_px"), "lon": lon, "lat": lat,
                    "bbox_w_px": p.get("bbox_w_px"), "bbox_h_px": p.get("bbox_h_px"),
                })
    return items


def load_state():
    if REVIEW_STATE_PATH.exists():
        return json.loads(REVIEW_STATE_PATH.read_text())
    return {}


def save_state(state):
    REVIEW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_STATE_PATH.write_text(json.dumps(state, indent=2))


def load_additions():
    if MANUAL_ADDITIONS_PATH.exists():
        return json.loads(MANUAL_ADDITIONS_PATH.read_text())
    return {"type": "FeatureCollection", "features": []}


def save_additions(fc):
    REVIEW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_ADDITIONS_PATH.write_text(json.dumps(fc, indent=2))


# ----------------------------------------------------------------- crop ---

def crop_optical(site, item_id, lon, lat, radius_m=CROP_RADIUS_M, offset_m=(0.0, 0.0)):
    tif_path = S2_BANDS_DIR / site / f"{item_id}.tif"
    if not tif_path.exists():
        return None, None
    with rasterio.open(tif_path) as src:
        tfm = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = tfm.transform(lon, lat)
        x, y = x + offset_m[0], y + offset_m[1]  # pan: view centre moved east/north
        window = rasterio.windows.from_bounds(x - radius_m, y - radius_m, x + radius_m, y + radius_m, src.transform)
        window = window.round_offsets().round_lengths()
        rgb = src.read([3, 2, 1], window=window, boundless=True, fill_value=0)  # red, green, blue
        crop_transform = src.window_transform(window)
        crop_crs = src.crs
    rgb = np.transpose(rgb, (1, 2, 0)).astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for b in range(3):
        band = rgb[:, :, b]
        valid = band > 0
        if valid.any():
            p2, p98 = np.percentile(band[valid], [2, 98])
        else:
            p2, p98 = 0, 1
        out[:, :, b] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255).astype(np.uint8)
    img = Image.fromarray(out).convert("RGB")
    return img, (crop_transform, crop_crs)


def load_crop(item, radius_m=CROP_RADIUS_M, offset_m=(0.0, 0.0)):
    return crop_optical(item["site"], item["item_id"], item["lon"], item["lat"], radius_m=radius_m,
                        offset_m=offset_m)


# ---------------------------------------------------------- instructions ---

INSTRUCTIONS = {
    "detection": (
        "DETECTION REVIEW: is the RED box a vessel on the water (ship, boat, barge, tug)?\n"
        "  v  Valid: it's a vessel        x  Invalid: land, pier, cloud, wave/glint, buoy, reef\n"
        "  s  Skip: genuinely can't tell  e  Edit Box: redraw it if the box is badly off the hull\n"
        "  a  Flag Missed Ship: drag a box around any unboxed vessel in this view\n"
        "Dashed boxes = this pass's other detections, shown with your edited box if edited "
        "(green valid, red invalid, blue not yet reviewed). "
        "-/+ or wheel zoom,  ←/→ previous/next.\n"
        "MOVE: drag the image (right-drag while drawing a box), Shift+arrows step, c re-centres.  "
        "JUMP: u next undecided detection, n next unfinished scene check."),
    "scene": (
        "SCENE CHECK: the whole count area for this pass. Look for every vessel WITHOUT a box.\n"
        "  a  then drag a box around each missed vessel (one box per vessel; repeat for each)\n"
        "  v  Valid when you've flagged every missed vessel: marks the pass fully checked\n"
        "  x  Invalid if cloud/haze makes the pass unreadable (it'll be excluded from scoring)\n"
        "Dashed boxes = this pass's detections (your EDITED box where you edited one; green valid, red invalid, "
        "blue unreviewed); solid green = vessels you added; orange = an old edit saved on this scene check. "
        "(e is off here.) "
        "Zoom with -/+ or the wheel, then MOVE around: drag the image (right-drag while drawing a box), "
        "Shift+arrows step, c re-centres.  JUMP: u next undecided detection, n next unfinished scene check."),
    "recheck": (
        "RECHECK: the ORANGE box is an old Edit Box saved on this scene check, so it isn't linked to any "
        "detection and won't be counted.\n"
        "  If it marks a vessel no dashed box covers: press  a  and drag a new box over it (counts as a missed vessel)\n"
        "  Then press  Reset Box  to clear the old orange box, then  v  when this pass is fully checked\n"
        "  If the orange box isn't a vessel: just  Reset Box  and carry on with the scene check\n"
        "MOVE: drag the image, Shift+arrows step, c re-centres; -/+ or wheel zoom."),
    "additions": (
        "ADDED-BOX REVIEW: each box you drew for a missed vessel, one at a time.\n"
        "  d  Delete This Added Box (misclick or not a vessel)     ←/→ previous/next     "
        "r  back to the detection queue\n"
        "MOVE: drag the image, Shift+arrows step, c re-centres; -/+ or wheel zoom."),
}


# ------------------------------------------------------------------- app ---

class ReviewApp:
    def __init__(self, root):
        self.root = root
        self.root.title(f"Docked Ship Detection Review -- {OPTICAL_DOCKED_DIR.name}")

        self.queue = load_review_queue()
        self.state = load_state()
        self.additions = load_additions()
        if not self.queue:
            messagebox.showerror("No detections found",
                                  "No files under docked_detections/ or docked_detections_optical/. "
                                  "Run detect_docked_ships.py / detect_docked_ships_optical.py first.")
            root.destroy()
            return

        # passes in queue order, for the per-scene progress counter
        self.pass_order = []
        for it in self.queue:
            key = (it["site"], it["item_id"])
            if key not in self.pass_order:
                self.pass_order.append(key)

        # Scene checks holding an Edit Box saved on the scene item itself (possible before
        # 2026-10-08d; not linked to any detection) go to the FRONT of the queue for a recheck.
        # They drop out of the front once the old box is cleared with Reset Box.
        self.recheck_ids = [it["id"] for it in self.queue
                            if it.get("kind") == "scene" and self.state.get(it["id"], {}).get("corrected_box")]
        if self.recheck_ids:
            front = [it for it in self.queue if it["id"] in self.recheck_ids]
            self.queue = front + [it for it in self.queue if it["id"] not in self.recheck_ids]

        self.index = 0
        self.geo_transform = None
        self.geo_crs = None
        self.scale = 1.0
        self.crop_radius_m = CROP_RADIUS_M
        self.pan_m = [0.0, 0.0]      # view-centre offset from the item, metres east/north
        self.view_key = None         # pan resets whenever the shown item changes
        self.pan_start = None        # canvas xy where a pan-drag started
        self.add_mode = False
        self.edit_mode = False
        self.rect_id = None
        self.rect_start = None
        self.pending_box_items = []  # canvas ids of boxes already confirmed this session, for redraw
        self.mode = "detections"  # or "additions" -- review queue for manually-added boxes
        self.addition_index = 0

        self._build_ui()
        self.jump_to_first_unreviewed()

    # -- ui --------------------------------------------------------------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        self.info_label = ttk.Label(top, text="", font=("TkDefaultFont", 11))
        self.info_label.pack(side="left")
        self.progress_label = ttk.Label(top, text="", font=("TkDefaultFont", 11))
        self.progress_label.pack(side="right")

        self.canvas = tk.Canvas(self.root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black",
                                 cursor="crosshair")
        self.canvas.pack(padx=8, pady=4)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        self.status_label = ttk.Label(self.root, text="", foreground="#666")
        self.status_label.pack()

        self.scene_label = ttk.Label(self.root, text="", font=("TkDefaultFont", 11, "bold"))
        self.scene_label.pack(pady=(2, 0))
        self.instr_label = tk.Label(self.root, text="", justify="left", anchor="w", wraplength=CANVAS_SIZE,
                                     bg="#f3f2ee", fg="#222", padx=10, pady=6, font=("TkDefaultFont", 10))
        self.instr_label.pack(fill="x", padx=8, pady=(4, 0))

        btns = ttk.Frame(self.root, padding=8)
        btns.pack(fill="x")
        ttk.Button(btns, text="◀ Previous", command=self.go_previous).pack(side="left", padx=4)
        ttk.Button(btns, text="Valid (v)", command=self.mark_valid).pack(side="left", padx=4)
        ttk.Button(btns, text="Invalid (x)", command=self.mark_invalid).pack(side="left", padx=4)
        ttk.Button(btns, text="Skip (s)", command=self.mark_skip).pack(side="left", padx=4)
        self.add_btn = ttk.Button(btns, text="Flag Missed Ship (a)", command=self.toggle_add_mode)
        self.add_btn.pack(side="left", padx=4)
        self.edit_btn = ttk.Button(btns, text="Edit Box (e)", command=self.toggle_edit_mode)
        self.edit_btn.pack(side="left", padx=4)
        ttk.Button(btns, text="Reset Box", command=self.reset_box).pack(side="left", padx=4)
        ttk.Button(btns, text="Zoom Out (-)", command=self.zoom_out).pack(side="left", padx=(16, 4))
        ttk.Button(btns, text="Zoom In (+)", command=self.zoom_in).pack(side="left", padx=4)
        self.zoom_label = ttk.Label(btns, text="")
        self.zoom_label.pack(side="left", padx=4)
        ttk.Button(btns, text="Next ▶", command=self.go_next).pack(side="right", padx=4)

        btns2 = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        btns2.pack(fill="x")
        self.review_additions_btn = ttk.Button(btns2, text="Review Added Boxes (r)",
                                                 command=self.toggle_review_mode)
        self.review_additions_btn.pack(side="left", padx=4)
        ttk.Button(btns2, text="Next undecided detection (u)",
                   command=lambda: self.jump_to_next_unfinished("detection")).pack(side="left", padx=(16, 4))
        ttk.Button(btns2, text="Next unfinished scene check (n)",
                   command=lambda: self.jump_to_next_unfinished("scene")).pack(side="left", padx=4)
        ttk.Button(btns2, text="Delete This Added Box (d)", command=self.delete_current_addition).pack(
            side="left", padx=4)

        self.root.bind("v", lambda e: self.mark_valid())
        self.root.bind("x", lambda e: self.mark_invalid())
        self.root.bind("s", lambda e: self.mark_skip())
        self.root.bind("a", lambda e: self.toggle_add_mode())
        self.root.bind("e", lambda e: self.toggle_edit_mode())
        self.root.bind("r", lambda e: self.toggle_review_mode())
        self.root.bind("d", lambda e: self.delete_current_addition())
        self.root.bind("<Left>", lambda e: self.go_previous())
        self.root.bind("<Right>", lambda e: self.go_next())
        self.root.bind("-", lambda e: self.zoom_out())
        self.root.bind("=", lambda e: self.zoom_in())
        self.root.bind("+", lambda e: self.zoom_in())
        # movement: drag the image (left-drag when not drawing a box, right-drag always),
        # Shift+arrows step a quarter view, c re-centres, mouse wheel zooms
        self.canvas.bind("<ButtonPress-3>", self._pan_press)
        self.canvas.bind("<B3-Motion>", self._pan_drag)
        self.canvas.bind("<ButtonRelease-3>", self._pan_release)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_in())     # X11 wheel up
        self.canvas.bind("<Button-5>", lambda e: self.zoom_out())    # X11 wheel down
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom_in() if e.delta > 0 else self.zoom_out())
        for key, d in (("<Shift-Left>", (-1, 0)), ("<Shift-Right>", (1, 0)),
                       ("<Shift-Up>", (0, 1)), ("<Shift-Down>", (0, -1))):
            self.root.bind(key, lambda e, d=d: self.pan_step(*d))
        self.root.bind("c", lambda e: self.recenter())
        self.root.bind("u", lambda e: self.jump_to_next_unfinished("detection"))
        self.root.bind("n", lambda e: self.jump_to_next_unfinished("scene"))

    # -- navigation --------------------------------------------------------
    def jump_to_first_unreviewed(self):
        if self.recheck_ids:
            self.index = 0  # rechecks first, whatever their status
            self.show_current()
            return
        for i, item in enumerate(self.queue):
            if self.state.get(item["id"], {}).get("status") is None:
                self.index = i
                break
        else:
            self.index = 0
        self.show_current()

    def jump_to_next_unfinished(self, kind):
        """Next item (wrapping) of this kind with no v/x/s decision: kind "scene" = unfinished scene
        check, "detection" = undecided detection (including ones with an edited box but no v/x)."""
        if self.mode != "detections":
            return
        n = len(self.queue)
        for step in range(1, n + 1):
            i = (self.index + step) % n
            it = self.queue[i]
            if (it.get("kind") == "scene") == (kind == "scene") and not self.state.get(it["id"], {}).get("status"):
                self.index = i
                self.show_current()
                return
        what = "scene checks" if kind == "scene" else "detections"
        messagebox.showinfo("All done", f"No unfinished {what} left.")

    def go_next(self):
        if self.mode == "additions":
            if self.addition_index < len(self.additions["features"]) - 1:
                self.addition_index += 1
                self.show_current()
            else:
                messagebox.showinfo("Done", "That's the last added box.")
            return
        if self.index < len(self.queue) - 1:
            self.index += 1
            self.show_current()
        else:
            messagebox.showinfo("Done", "That's the last detection in the queue.")

    def go_previous(self):
        if self.mode == "additions":
            if self.addition_index > 0:
                self.addition_index -= 1
                self.show_current()
            return
        if self.index > 0:
            self.index -= 1
            self.show_current()

    # -- added-box review mode -------------------------------------------------
    def toggle_review_mode(self):
        if self.mode == "detections":
            if not self.additions["features"]:
                messagebox.showinfo("No added boxes", "No manually-added boxes to review yet.")
                return
            self.mode = "additions"
            self.addition_index = min(self.addition_index, len(self.additions["features"]) - 1)
            self.review_additions_btn.config(text="Back to Detections (r)")
        else:
            self.mode = "detections"
            self.review_additions_btn.config(text="Review Added Boxes (r)")
        self.show_current()

    def delete_current_addition(self):
        if self.mode != "additions" or not self.additions["features"]:
            return
        self.additions["features"].pop(self.addition_index)
        save_additions(self.additions)
        if self.addition_index >= len(self.additions["features"]):
            self.addition_index = max(0, len(self.additions["features"]) - 1)
        if not self.additions["features"]:
            self.mode = "detections"
            self.review_additions_btn.config(text="Review Added Boxes (r)")
        self.show_current()

    # -- zoom ----------------------------------------------------------------
    def zoom_out(self):
        self.crop_radius_m = min(self.crop_radius_m * 1.5, 1500)
        self.show_current()

    def zoom_in(self):
        self.crop_radius_m = max(self.crop_radius_m / 1.5, 40)
        self.show_current()

    # -- movement ------------------------------------------------------------
    PAN_LIMIT_M = 6000

    def _set_pan(self, east, north):
        lim = self.PAN_LIMIT_M
        self.pan_m = [max(-lim, min(lim, east)), max(-lim, min(lim, north))]
        self.show_current()

    def _view_radius(self):
        item = self.queue[self.index] if self.mode == "detections" else None
        if item is not None and item.get("kind") == "scene":
            return item["view_radius_m"] * self.crop_radius_m / CROP_RADIUS_M
        return self.crop_radius_m

    def pan_step(self, dx, dy):
        step = self._view_radius() / 2  # a quarter of the full view width
        self._set_pan(self.pan_m[0] + dx * step, self.pan_m[1] + dy * step)

    def recenter(self):
        self._set_pan(0.0, 0.0)

    def _pan_press(self, event):
        if self.geo_transform is None:
            return
        self.pan_start = (event.x, event.y)
        self.pan_last = (event.x, event.y)
        self.canvas.config(cursor="fleur")

    def _pan_drag(self, event):
        if self.pan_start is None:
            return
        self.canvas.move("all", event.x - self.pan_last[0], event.y - self.pan_last[1])  # live feedback
        self.pan_last = (event.x, event.y)

    def _pan_release(self, event):
        if self.pan_start is None:
            return
        dx_px, dy_px = event.x - self.pan_start[0], event.y - self.pan_start[1]
        self.pan_start = None
        self.canvas.config(cursor="tcross" if (self.add_mode or self.edit_mode) else "crosshair")
        if abs(dx_px) < 3 and abs(dy_px) < 3:
            return  # a click, not a drag
        res = abs(self.geo_transform.a) / self.scale  # metres per canvas pixel
        # dragging the image right/down moves the view centre west/north
        self._set_pan(self.pan_m[0] - dx_px * res, self.pan_m[1] + dy_px * res)

    def _view_text(self):
        t = f"view: ±{int(self._view_radius())}m"
        e, n = self.pan_m
        if abs(e) >= 1 or abs(n) >= 1:
            t += f", moved {abs(e):.0f}m {'E' if e >= 0 else 'W'} {abs(n):.0f}m {'N' if n >= 0 else 'S'} (c = re-centre)"
        return t

    # -- per-scene progress ------------------------------------------------------
    def _scene_progress(self, item):
        """'Scene 3/60 | detection 2 of 5 (1 reviewed) | scene check: pending' for this item's pass."""
        key = (item["site"], item["item_id"])
        dets = [it for it in self.queue if (it["site"], it["item_id"]) == key and it.get("kind") != "scene"]
        scene = [it for it in self.queue if (it["site"], it["item_id"]) == key and it.get("kind") == "scene"]
        n_rev = sum(1 for it in dets if self.state.get(it["id"], {}).get("status"))
        n_added = sum(1 for f in self.additions["features"]
                      if (f["properties"].get("site"), f["properties"].get("item_id")) == key)
        parts = [f"Scene {self.pass_order.index(key) + 1}/{len(self.pass_order)}  ({item['site']}  {item['date']})"]
        if item.get("kind") == "scene":
            parts.append(f"{len(dets)} detection{'s' if len(dets) != 1 else ''} in this scene, {n_rev} reviewed")
        else:
            pos = next(i for i, it in enumerate(dets) if it["id"] == item["id"]) + 1
            parts.append(f"detection {pos} of {len(dets)} in this scene  ({n_rev} reviewed)")
        if scene:
            st = self.state.get(scene[0]["id"], {}).get("status")
            parts.append({"valid": "scene check: done", "invalid": "scene check: unreadable"}.get(st, "scene check: pending"))
        parts.append(f"{n_added} missed vessel{'s' if n_added != 1 else ''} added")
        left_d = sum(1 for it in self.queue if it.get("kind") != "scene" and not self.state.get(it["id"], {}).get("status"))
        left_s = sum(1 for it in self.queue if it.get("kind") == "scene" and not self.state.get(it["id"], {}).get("status"))
        parts.append(f"left: {left_d} undecided (u), {left_s} scene checks (n)")
        return "   |   ".join(parts)

    # -- display -------------------------------------------------------------
    def show_current(self):
        key = (self.mode, self.addition_index if self.mode == "additions" else self.index)
        if key != self.view_key:
            self.view_key = key
            self.pan_m = [0.0, 0.0]
        if self.mode == "additions":
            self._show_addition()
        else:
            self._show_detection()

    def _show_detection(self):
        self.add_mode = False
        self.edit_mode = False
        self.add_btn.state(["!pressed"])
        self.edit_btn.state(["!pressed"])
        self.canvas.config(cursor="crosshair")
        item = self.queue[self.index]
        is_scene = item.get("kind") == "scene"
        is_recheck = is_scene and bool(self.state.get(item["id"], {}).get("corrected_box"))
        self.instr_label.config(text=INSTRUCTIONS["recheck" if is_recheck else "scene" if is_scene else "detection"])
        prefix = ""
        if item["id"] in self.recheck_ids:
            prefix = f"RECHECK {self.recheck_ids.index(item['id']) + 1}/{len(self.recheck_ids)}" + \
                     ("" if is_recheck else " (old box cleared)") + "   |   "
        self.scene_label.config(text=prefix + self._scene_progress(item))
        # scene checks show the whole count area; zoom still scales it relative to the default
        radius = item["view_radius_m"] * self.crop_radius_m / CROP_RADIUS_M if is_scene else self.crop_radius_m
        img, geo = load_crop(item, radius_m=radius, offset_m=tuple(self.pan_m))
        n_reviewed = sum(1 for v in self.state.values() if v.get("status"))
        self.progress_label.config(text=f"{self.index+1} / {len(self.queue)}   ({n_reviewed} reviewed total)")
        self.zoom_label.config(text=self._view_text())

        if img is None:
            self.canvas.delete("all")
            self.canvas.create_text(CANVAS_SIZE // 2, CANVAS_SIZE // 2,
                                     text="source image not found", fill="white")
            self.geo_transform = None
            status = self.state.get(item["id"], {}).get("status", "unreviewed")
            self.info_label.config(text=f"{item['site']} | {item['date']} | "
                                         f"area={item['area_px']}px | status: {status}")
            self.status_label.config(text="")
            return

        self.geo_transform, self.geo_crs = geo
        self.scale = CANVAS_SIZE / max(img.size)
        disp = img.resize((max(1, int(img.width * self.scale)), max(1, int(img.height * self.scale))), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

        # mark the detection's footprint: a manually corrected box takes priority
        # (drawn via Edit Box) over the auto-detected bbox, padded a bit since the
        # flipped pixels the detector found can undershoot the ship's real extent
        rec = self.state.get(item["id"], {})
        corrected = rec.get("corrected_box")
        if is_scene:
            # no single detection to outline (all are drawn dashed below). An Edit Box saved on the
            # scene item itself (possible before 2026-10-08d) isn't linked to any detection; show it
            # in orange so it isn't silently lost.
            if corrected:
                self._draw_polygon(corrected, outline="#ffa500")
        elif corrected:
            self._draw_polygon(corrected, outline="#ffa500")
        else:
            cx, cy = self._lonlat_to_canvas(item["lon"], item["lat"])
            pad_px = 2
            half_w = (max(item.get("bbox_w_px") or 0, 3) / 2 + pad_px) * self.scale
            half_h = (max(item.get("bbox_h_px") or 0, 3) / 2 + pad_px) * self.scale
            self.canvas.create_rectangle(cx - half_w, cy - half_h, cx + half_w, cy + half_h,
                                          outline="#ff4030", width=3)

        # redraw any already-confirmed manual additions for this exact item
        for feat in self.additions["features"]:
            fp = feat["properties"]
            same_pass = fp.get("site") == item["site"] and fp.get("item_id") == item["item_id"]
            if fp.get("review_item_id") == item["id"] or (is_scene and same_pass):
                self._draw_saved_box(feat)

        self._draw_other_detections(item["site"], item["item_id"], exclude_id=item["id"])

        status = self.state.get(item["id"], {}).get("status", "unreviewed")
        color = {"valid": "#1a9c5c", "invalid": "#c7403a", "skipped": "#a98a1a"}.get(status, "#888")
        if is_scene:
            self.info_label.config(text=f"SCENE CHECK  {item['site']}  |  {item['date']}  -- flag every missed "
                                        f"ship (a), then Valid (v) = pass fully checked")
        else:
            src = f"  |  {item['source']}" if item.get("source") else ""
            self.info_label.config(
                text=f"{item['site']}  |  {item['date']}  |  area={item['area_px']}px{src}")
        self.status_label.config(text=f"status: {status}", foreground=color)

    def _show_addition(self):
        self.add_mode = False
        self.edit_mode = False
        self.add_btn.state(["!pressed"])
        self.edit_btn.state(["!pressed"])
        self.canvas.config(cursor="arrow")
        feat = self.additions["features"][self.addition_index]
        p = feat["properties"]
        coords = feat["geometry"]["coordinates"][0][:4]
        lon = sum(c[0] for c in coords) / 4
        lat = sum(c[1] for c in coords) / 4

        img, geo = crop_optical(p["site"], p["item_id"], lon, lat, radius_m=self.crop_radius_m,
                                offset_m=tuple(self.pan_m))
        self.progress_label.config(text=f"added box {self.addition_index+1} / {len(self.additions['features'])}")
        self.instr_label.config(text=INSTRUCTIONS["additions"])
        same = [f for f in self.additions["features"]
                if (f["properties"].get("site"), f["properties"].get("item_id")) == (p["site"], p["item_id"])]
        self.scene_label.config(text=f"{p['site']}  {p['date']}   |   added box {same.index(feat) + 1} of "
                                     f"{len(same)} in this scene")
        self.zoom_label.config(text=self._view_text())

        if img is None:
            self.canvas.delete("all")
            self.canvas.create_text(CANVAS_SIZE // 2, CANVAS_SIZE // 2,
                                     text="source image not found", fill="white")
            self.geo_transform = None
            self.info_label.config(text=f"{p['site']} | {p['date']} | source missing")
            self.status_label.config(text="")
            return

        self.geo_transform, self.geo_crs = geo
        self.scale = CANVAS_SIZE / max(img.size)
        disp = img.resize((max(1, int(img.width * self.scale)), max(1, int(img.height * self.scale))), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self._draw_polygon(feat["geometry"], outline="#3fd17a")
        self._draw_other_detections(p["site"], p["item_id"])

        self.info_label.config(text=f"{p['site']}  |  {p['date']}  |  added {p['added_at'][:16]}")
        self.status_label.config(text="manually-added box -- press Delete to remove it", foreground="#3fd17a")

    def _draw_saved_box(self, feat):
        self._draw_polygon(feat["geometry"], outline="#3fd17a")

    def _draw_polygon(self, geometry, outline, width=3, dash=None):
        corners = geometry["coordinates"][0][:4]
        tfm = Transformer.from_crs("EPSG:4326", self.geo_crs, always_xy=True)
        pts = []
        for lon, lat in corners:
            x, y = tfm.transform(lon, lat)
            col, row = ~self.geo_transform * (x, y)
            pts.append((col * self.scale, row * self.scale))
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        self.canvas.create_rectangle(min(xs), min(ys), max(xs), max(ys), outline=outline, width=width, dash=dash)

    def _lonlat_to_canvas(self, lon, lat):
        tfm = Transformer.from_crs("EPSG:4326", self.geo_crs, always_xy=True)
        x, y = tfm.transform(lon, lat)
        col, row = ~self.geo_transform * (x, y)
        return col * self.scale, row * self.scale

    def _draw_other_detections(self, site, item_id, exclude_id=None):
        """Dashed boxes for every other detection in this same scene, so a gap
        near the current one can be read as a genuine miss rather than a ship
        already caught by a neighboring detection just outside the crop."""
        status_color = {"valid": "#1a9c5c", "invalid": "#c7403a", "skipped": "#a98a1a"}
        for other in self.queue:
            if other["site"] != site or other["item_id"] != item_id or other["id"] == exclude_id:
                continue
            if other.get("kind") == "scene":
                continue
            rec = self.state.get(other["id"], {})
            color = status_color.get(rec.get("status"), "#4fb8ff")
            if rec.get("corrected_box"):  # your edited box takes priority over the auto-detected one
                self._draw_polygon(rec["corrected_box"], outline=color, width=2, dash=(4, 2))
                continue
            cx, cy = self._lonlat_to_canvas(other["lon"], other["lat"])
            pad_px = 2
            half_w = (max(other.get("bbox_w_px") or 0, 3) / 2 + pad_px) * self.scale
            half_h = (max(other.get("bbox_h_px") or 0, 3) / 2 + pad_px) * self.scale
            self.canvas.create_rectangle(cx - half_w, cy - half_h, cx + half_w, cy + half_h,
                                          outline=color, width=2, dash=(4, 2))

    # -- review actions ------------------------------------------------------
    def _set_status(self, status):
        item = self.queue[self.index]
        # UPDATE the existing record, don't replace it: replacing it silently discarded an edited
        # box (corrected_box etc.) whenever v/x/s was pressed after Edit Box (bug fixed 2026-10-08).
        rec = dict(self.state.get(item["id"]) or {})
        rec.update({
            "site": item["site"], "item_id": item["item_id"], "date": item["date"],
            "lon": item["lon"], "lat": item["lat"],
            "area_px": item["area_px"], "status": status, "reviewed_at": now_iso(),
        })
        self.state[item["id"]] = rec
        save_state(self.state)
        self.go_next()

    def mark_valid(self):
        if self.mode == "detections" and not self.add_mode:
            self._set_status("valid")

    def mark_invalid(self):
        if self.mode == "detections" and not self.add_mode:
            self._set_status("invalid")

    def mark_skip(self):
        if self.mode == "detections" and not self.add_mode:
            self._set_status("skipped")

    # -- flag missed ship / edit box ---------------------------------------------
    def toggle_add_mode(self):
        if self.mode != "detections" or self.geo_transform is None:
            return
        self.add_mode = not self.add_mode
        if self.add_mode:
            self.edit_mode = False
            self.edit_btn.state(["!pressed"])
        self.canvas.config(cursor="tcross" if self.add_mode else "crosshair")
        self.status_label.config(
            text="draw a box around the missed ship, then release to confirm" if self.add_mode else "")

    def toggle_edit_mode(self):
        if self.mode != "detections" or self.geo_transform is None:
            return
        if self.queue[self.index].get("kind") == "scene":
            self.status_label.config(
                text="Edit Box fixes ONE detection's box -- not available on a scene check. Use  a  to flag a "
                     "missed vessel here, or go back (←) to that detection to edit its box.", foreground="#c7403a")
            return
        self.edit_mode = not self.edit_mode
        if self.edit_mode:
            self.add_mode = False
            self.add_btn.state(["!pressed"])
        self.canvas.config(cursor="tcross" if self.edit_mode else "crosshair")
        self.status_label.config(
            text="draw a corrected box over the ship, then release to confirm" if self.edit_mode else "")

    def reset_box(self):
        if self.mode != "detections":
            return
        item = self.queue[self.index]
        rec = self.state.get(item["id"])
        if rec and rec.pop("corrected_box", None) is not None:
            rec.pop("corrected_bbox_w_px", None)
            rec.pop("corrected_bbox_h_px", None)
            rec.pop("box_edited_at", None)
            save_state(self.state)
        self.show_current()

    def _on_press(self, event):
        if not (self.add_mode or self.edit_mode):
            self._pan_press(event)
            return
        if self.mode != "detections" or self.geo_transform is None:
            return
        self.rect_start = (event.x, event.y)
        color = "#ffd23f" if self.add_mode else "#ffa500"
        self.rect_id = self.canvas.create_rectangle(event.x, event.y, event.x, event.y,
                                                      outline=color, width=2)

    def _on_drag(self, event):
        if self.pan_start is not None:
            self._pan_drag(event)
            return
        if not (self.add_mode or self.edit_mode) or self.rect_id is None:
            return
        x0, y0 = self.rect_start
        self.canvas.coords(self.rect_id, x0, y0, event.x, event.y)

    def _on_release(self, event):
        if self.pan_start is not None:
            self._pan_release(event)
            return
        if not (self.add_mode or self.edit_mode) or self.rect_id is None:
            return
        x0, y0 = self.rect_start
        x1, y1 = event.x, event.y
        self.canvas.delete(self.rect_id)
        self.rect_id = None
        if abs(x1 - x0) < 5 or abs(y1 - y0) < 5:
            return  # too small to be a real box, ignore (likely an accidental click)
        if self.add_mode:
            self._save_manual_box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        else:
            self._save_corrected_box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def _canvas_box_to_lonlat(self, cx0, cy0, cx1, cy1):
        tfm = Transformer.from_crs(self.geo_crs, "EPSG:4326", always_xy=True)
        corners_px = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
        corners_lonlat = []
        for col_disp, row_disp in corners_px:
            col, row = col_disp / self.scale, row_disp / self.scale
            x, y = self.geo_transform * (col, row)
            corners_lonlat.append(list(tfm.transform(x, y)))
        corners_lonlat.append(corners_lonlat[0])  # close the ring
        return corners_lonlat

    def _save_manual_box(self, cx0, cy0, cx1, cy1):
        item = self.queue[self.index]
        corners_lonlat = self._canvas_box_to_lonlat(cx0, cy0, cx1, cy1)

        feat = {
            "type": "Feature",
            "properties": {
                "site": item["site"], "item_id": item["item_id"], "date": item["date"],
                "review_item_id": item["id"], "added_at": now_iso(),
            },
            "geometry": {"type": "Polygon", "coordinates": [corners_lonlat]},
        }
        self.additions["features"].append(feat)
        save_additions(self.additions)
        self._draw_saved_box(feat)
        self.status_label.config(text=f"saved missed-ship box ({len(self.additions['features'])} total added)",
                                  foreground="#3fd17a")
        self.scene_label.config(text=self._scene_progress(item))

    def _save_corrected_box(self, cx0, cy0, cx1, cy1):
        item = self.queue[self.index]
        corners_lonlat = self._canvas_box_to_lonlat(cx0, cy0, cx1, cy1)
        geometry = {"type": "Polygon", "coordinates": [corners_lonlat]}

        rec = self.state.get(item["id"]) or {
            "site": item["site"], "item_id": item["item_id"], "date": item["date"],
            "lon": item["lon"], "lat": item["lat"], "area_px": item["area_px"],
            "status": None, "reviewed_at": None,
        }
        rec["corrected_box"] = geometry
        rec["corrected_bbox_w_px"] = round(abs(cx1 - cx0) / self.scale, 1)
        rec["corrected_bbox_h_px"] = round(abs(cy1 - cy0) / self.scale, 1)
        rec["box_edited_at"] = now_iso()
        self.state[item["id"]] = rec
        save_state(self.state)
        self.show_current()  # full redraw so the stale auto-detected box doesn't linger
        self.status_label.config(text="box corrected and saved", foreground="#ffa500")


def main():
    import argparse
    global OPTICAL_DOCKED_DIR, S2_BANDS_DIR, REVIEW_DATA_DIR, REVIEW_STATE_PATH, MANUAL_ADDITIONS_PATH, CANVAS_SIZE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections-dir", default=None,
                     help="review a different docked_detections_optical-style directory "
                          "(e.g. docked_detections_optical_union) instead of the production one. "
                          "review_state.json/manual_additions.geojson are shared either way -- "
                          "detection ids are location-based, so anything already reviewed at the "
                          "same spot shows as reviewed here too.")
    ap.add_argument("--bands-dir", default=None,
                     help="imagery for crops: <dir>/<site>/<item_id>.tif with blue,green,red as bands 1-3 "
                          "(default validation/s2_bands, which only covers the dock zones)")
    ap.add_argument("--review-data-dir", default=None,
                     help="write review_state.json / manual_additions.geojson here instead of the shared "
                          "review_data/ -- keeps a separate review campaign out of the production set")
    ap.add_argument("--canvas-size", type=int, default=None, help=f"canvas px (default {CANVAS_SIZE})")
    args = ap.parse_args()
    if args.detections_dir:
        OPTICAL_DOCKED_DIR = Path(args.detections_dir)
    if args.bands_dir:
        S2_BANDS_DIR = Path(args.bands_dir)
    if args.review_data_dir:
        REVIEW_DATA_DIR = Path(args.review_data_dir)
        REVIEW_STATE_PATH = REVIEW_DATA_DIR / "review_state.json"
        MANUAL_ADDITIONS_PATH = REVIEW_DATA_DIR / "manual_additions.geojson"
    if args.canvas_size:
        CANVAS_SIZE = args.canvas_size

    root = tk.Tk()
    app = ReviewApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
