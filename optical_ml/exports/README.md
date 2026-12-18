# Haiti Port Vessel Counts, 2017–2026

Daily and monthly counts of the vessels visible at three Haitian ports (**Port-au-Prince**,
**Cap-Haïtien** and **Port Lafito**), measured from free Sentinel-2 satellite imagery between
**1 January 2017 and 10 December 2026**, with Sentinel-1 radar counts alongside (from October 2021). The counts come from two automatic detectors (one for
vessels on open water, one for vessels tied up at a pier) and were checked against a human
review of 56 satellite passes.

## Executive summary

**Findings**
- **Port-au-Prince is the busiest it has been in ten years.** It held steady at 2.0–2.3 vessels
  per clear day every year from 2017 to 2024, then averaged 4.2 in 2025–26. The rise is almost
  entirely ships at anchor rather than at the piers, and it peaked in May 2026. Vessels of 60 m or
  more rose from 1.3 (2023–24) to 3.1 per day.
- **Cap-Haïtien rose and then fell back.** It had under one vessel per clear day from 2017 to 2020,
  climbed to about 3 in 2021–24 (mostly ships waiting at anchor; Oct 2023 showed a queue of 4–5),
  and fell to 1.8 in 2025–26 (−38% from 2023–24) as the anchorage emptied.
- **Port Lafito is quiet throughout**, under one vessel per clear day in every full year.

**What was delivered**
- **Two CSVs** (daily and monthly) covering Jan 2017 – 10 Dec 2026, built from **every cloud-free
  Sentinel-2 image** of the three ports: 1,411 images, 1,395 counted port-days.
- **Every Sentinel-1 radar pass since October 2021** is processed too (1,816). Radar sees through
  cloud and fills 1,101 port-days that have no clear optical image. Only its **pier counts**
  (Cap-Haïtien and Lafito, approximate) are exported, in their own columns, not part of `vessels`
  (section 8).
- **Each count is split** into open water vs docked, ≥ 60 m vs smaller, and cargo/tanker type.
- **All free:** public satellite imagery and published AI2 detectors, with no commercial data.

**How good the numbers are**
- **Checked against a human review of 56 satellite passes:** totals are 12% low (0.88×), and
  per-pass counts track the review closely (correlation 0.95; typical error 0.6 vessels per
  pass). 85% of detections are real vessels, and 75% of real vessels are found.
- **Accuracy differs by port:** Port-au-Prince reads about 25% low, Cap-Haïtien about 20% high,
  and Lafito about 15% high (very few vessels there, so least certain).
- **Fixed non-ship objects are masked.** A large stationary object on a shoal off Port-au-Prince
  (probably a wreck) had been counted on 70% of days; it's now excluded (section 8).
- **Trends are more reliable than exact levels.** The review covers 2023–2026; 2017–2022 is
  unreviewed.

**Before using the data**
- **Each count is a snapshot** of vessels present at about 15:25 UTC on a clear day, not port
  calls or cargo volume.
- **Each port gets a clear look roughly once a week.** Days without one are listed but have
  no count.
- **Ships at the piers are the hardest case;** sizes and types are model estimates. There is
  no ship-tracking (AIS) data to confirm them.

This folder holds the finished data. This document explains what the numbers mean, how they
were made, how accurate they are, and where they go wrong.

| | |
|---|---|
| **What is counted** | Vessels present in each port's count area at the moment the satellite passes (about 15:25 UTC) |
| **How often** | One clear look per port about every 7–8 days (443–479 counted days per port over 10 years) |
| **Accuracy** | Over all reviewed passes the counts total 0.88× the human count; per-pass correlation 0.95 |
| **Main limits** | Snapshots, not port calls; clear days only; docked vessels harder than open water; Lafito least certain |
| **Built** | October 2026; last updated 10 Dec 2026 (extended back to January 2017 and forward to 10 Dec 2026, section 13) |

---

## Contents

1. [Files in this folder](#1-files-in-this-folder)
2. [How to use the numbers (read this first)](#2-how-to-use-the-numbers-read-this-first)
3. [What the data shows](#3-what-the-data-shows)
4. [Where vessels are counted](#4-where-vessels-are-counted)
5. [When and how the imagery was collected](#5-when-and-how-the-imagery-was-collected)
6. [Method 1: vessels on open water](#6-method-1-vessels-on-open-water-ai2-detector)
7. [Method 2: vessels at the piers](#7-method-2-vessels-at-the-piers-water-flip-detector--learned-filter)
8. [Combining the methods, and vessel size](#8-combining-the-methods-and-vessel-size)
9. [Validation and estimated errors](#9-validation-and-estimated-errors)
10. [Known pitfalls](#10-known-pitfalls)
11. [Data dictionary](#11-data-dictionary)
12. [Reproducing or updating the data](#12-reproducing-or-updating-the-data)
13. [Project history: what was tried and dropped](#13-project-history-what-was-tried-and-dropped)
14. [Credits and licences](#14-credits-and-licences)

---

## 1. Files in this folder

| File | Contents |
|---|---|
| `haiti_ports_vessel_counts_daily.csv` | One row per port per calendar day: 10,893 rows (3,631 days × 3 ports), 1,395 with a count |
| `haiti_ports_vessel_counts_monthly.csv` | One row per port per month: 360 rows (120 months × 3 ports) |
| `all_passes_sentinel2.csv` | One row per clear Sentinel-2 pass (1,418, Jan 2017 – Dec 2026). Same counts as the daily file, per pass instead of averaged per day; 7 passes have no image in the archive |
| `all_passes_sentinel1.csv` | One row per Sentinel-1 pass (1,909, Jul 2021 – Dec 2026; Jul–Sep 2021 are comparison images only): open-water count (`open_water_ai2`) and the two radar pier counts (`piers_grd` weak, `piers_slc` approximate; section 8). None of these are part of `vessels` |
| `images/` | Figures 1–6 are made by `../make_readme_images.py` from the data; figure 7 is a screenshot of the review tool |
| `README.md` | This document |

## 2. How to use the numbers (read this first)

- **A count is a snapshot.** `vessels` is how many vessels were in the count area at about
  15:25 UTC (10:25 local standard time, 11:25 during daylight saving) on that day. It is not the
  number of port calls, arrivals or departures, and a ship that stays a week is counted every
  time it's seen.
- **Most days have no count.** Sentinel-2 passes over each port every 2–5 days, and many passes
  are cloudy. Those days are in the daily file with a `status` (`cloudy`, `no_pass` …) and
  **blank** counts. Never treat a blank as 0, and never sum daily rows to get a monthly total.
- **Use the monthly mean as "vessels on a typical clear day that month".** It's an average over
  the clear days only (`days_observed`). Months with fewer than 2 clear days are flagged
  `low_confidence`.
- **Use `vessels` (the best estimate) rather than `vessels_raw`.** The raw column is kept to show
  what the pier filter removed.
- **Trust the trends more than the exact level**, and Port-au-Prince more than the other two
  ports (see [section 9](#9-validation-and-estimated-errors)).

## 3. What the data shows

![Monthly mean vessels per clear day](images/fig5_monthly.png)

*Figure 5. Mean vessels per clear day, each month. Blue: open water; orange: docked. Rings mark
months with fewer than 2 clear days. Dec 2026 runs to the 10th.*

Mean vessels per clear day, by year (October–September). The ≥ 60 m and cargo/tanker columns are
subsets of "all vessels", explained in [section 8](#8-combining-the-methods-and-vessel-size):

| Port | Measure | 2016–17* | 2017–18 | 2018–19 | 2019–20 | 2020–21 | 2021–22 | 2022–23 | 2023–24 | 2024–25 | 2025–26 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Port-au-Prince | all vessels | 2.2 | 2.0 | 2.3 | 2.3 | 2.1 | 2.3 | 2.3 | 2.0 | 2.7 | **4.2** |
| | ≥ 60 m | 1.6 | 1.7 | 1.8 | 1.7 | 1.6 | 1.4 | 1.4 | 1.3 | 2.0 | 3.1 |
| | cargo / tanker type | 1.5 | 1.7 | 1.7 | 1.6 | 1.4 | 1.4 | 1.4 | 1.1 | 1.8 | 2.6 |
| Cap-Haïtien | all vessels | 0.3 | 0.6 | 0.5 | 0.6 | 1.3 | 2.8 | 3.0 | 2.9 | 1.9 | **1.8** |
| | ≥ 60 m | 0.1 | 0.4 | 0.2 | 0.4 | 0.8 | 1.6 | 1.9 | 2.1 | 1.0 | 1.4 |
| | cargo / tanker type | 0.1 | 0.3 | 0.1 | 0.3 | 0.7 | 0.9 | 1.1 | 1.8 | 0.8 | 1.1 |
| Port Lafito | all vessels | 1.2 | 0.5 | 0.5 | 0.7 | 0.8 | 0.6 | 0.7 | 0.2 | 0.4 | 0.2 |
| | ≥ 60 m | 1.0 | 0.4 | 0.3 | 0.4 | 0.4 | 0.3 | 0.2 | 0.1 | 0.3 | 0.1 |
| | cargo / tanker type | 1.0 | 0.4 | 0.3 | 0.4 | 0.4 | 0.3 | 0.3 | 0.0 | 0.3 | 0.2 |
| | clear days per year (per port) | 11–14 | 35–46 | 44–52 | 47–55 | 46–48 | 47–49 | 51–55 | 43–51 | 45–51 | 57–61 |

\* 2016–17 is January–September 2017 only, with 11–14 clear days per port; read it as indicative.

- **Port-au-Prince** held at about 2 vessels per clear day for seven years, 2017–2024. It then rose
  to 2.7, and to 4.2 in 2025–26, with a peak in May 2026; the rise is almost all ships at anchor.
- **Cap-Haïtien** had well under one vessel per clear day until 2020. Ships at anchor (0.2 per day
  before 2020) rose to 1.7–2.3 in 2021–24, taking the total to about 3, then the anchorage emptied
  and the total fell to 1.8.
- **Port Lafito** stays below one vessel per clear day in every full year.
- **2017–2021 is unreviewed** (section 9). Port-au-Prince's open-water level is the same before and
  after ESA's 2022 image-format change, which suggests that change is handled correctly.
- The table stops at September 2026. October–10 December 2026 has only 10–11 clear days per port,
  too few to compare with a full year.

## 4. Where vessels are counted

![Count areas and dock zones](images/fig1_count_areas.png)

*Figure 1. Count areas (white) and dock zones (orange). The blank strip left of Port-au-Prince is
outside the downloaded imagery.*

Only vessels inside each port's **count area** are counted. Inside it, the **dock zones** are the
water strips along the piers; that's where Method 2 (pier detector) applies.

| Port | Count area (lon, lat) | Size | Dock zones |
|---|---|---|---|
| Port-au-Prince (main terminal) | −72.4074 to −72.3280, 18.5226 to 18.5933 | 8.3 × 8.0 km | two pier faces of the main terminal |
| Cap-Haïtien | −72.2157 to −72.1673, 19.7367 to 19.7733 | 5.0 × 4.1 km | the main wharf and jetty |
| Port Lafito | −72.3988 to −72.3332, 18.6627 to 18.7123 | 6.8 × 5.6 km | the quay face |

All processing uses UTM zone 18N (EPSG:32618) on a 10 m grid. The polygons are in
`../../sar_pipeline/sar_bounds/<site>_dock_zone.geojson`; port centres are in
`../../ais_pipeline/sites.json`. Despite the folder name, no AIS data is used anywhere (see
[section 10](#10-known-pitfalls)).

## 5. When and how the imagery was collected

**Satellites:** Sentinel-2A, 2B and (from December 2024) 2C, operated by ESA under the EU
Copernicus programme. Each takes a 10 m-resolution multispectral image of Haiti every 10 days;
together they revisit every 2–5 days. All three ports are imaged on the same orbit, at about
**15:20–15:30 UTC**.

**Two versions of each image are used:**
- **Level-1C** (top-of-atmosphere), from Google's public Sentinel-2 archive
  (`gcp-public-data-sentinel-2`), for the open-water detector and the size model. Those models
  were trained on Level-1C.
- **Level-2A** (surface reflectance plus a cloud/scene classification layer, "SCL"), from the
  Element 84 Earth Search catalogue on AWS, for cloud screening and the pier detector.

No account or payment was needed for either.

**Selection, every pass from 1 Jan 2017 to 10 Dec 2026:**

| Step | Passes (all ports) |
|---|---|
| Sentinel-2 acquisitions over a port (per port, deduplicated) | 2,095 |
| Clear: ≥ 85% of the count area free of cloud, shadow and cirrus by SCL, and < 1% no-data | 1,418 |
| Counted (the Level-1C image was available) | 1,411 |
| Days with a count (`observed`), per port | 443 · 473 · 479 (PAP · Cap · Lafito) |

There is no tile-level cloud prefilter: a mostly cloudy tile is still used if the port itself is
clear. Seven clear passes (4 acquisitions) are missing from Google's archive and are marked
`no_imagery`: S2B 2025-04-17 (incomplete), S2B 2025-09-14, S2A 2025-10-01 (tile 18QYF), and
S2B 2025-10-04 (tile 18QYG).

**Processing versions:** ESA changed the image format on 25 Jan 2022 (processing baseline 04.00).
From then on, Level-1C values carry a +1000 offset. The data spans baselines 02.04–02.09 (2017–2019),
03.00–03.01 (2021), 04.00, 05.00 (ESA's reprocessing of many 2017–2021 dates, used wherever it
exists), 05.09–05.13, and 99.05 (Sentinel-2C commissioning images, 13 Dec 2024). The offset is removed per image according to its own
baseline. This was verified on open-water pixels: 2021 water reads B03/B08 ≈ 760/284, and 2024
water ≈ 702/151 after removing the offset. Earth Search Level-2A already has the offset removed,
so no correction is needed there.

## 6. Method 1: vessels on open water (AI2 detector)

**What it is:** the Allen Institute for AI (AI2) **Sentinel-2 vessel detector**
(`allenai/rslearn_projects`, model `sentinel2_vessels`, run `data_20250213_02_all_bands`). It's
a Swin-B transformer with a feature pyramid and a Faster R-CNN head, trained by AI2 on about 37,000
expert-labelled vessels worldwide. It was used **as published, without retraining on Haiti**.

**How it's applied:**
1. For each clear pass, cut a Level-1C chip covering the count area plus 320 m. It has nine bands
   on a 10 m grid: B04, B03, B02, B05, B06, B07, B08, B11, B12.
2. Remove the 1000 offset where present, scale (RGB ÷ 3000, others ÷ 8160) and clip to 0–1, exactly
   as AI2's own pipeline does.
3. Run the detector on 512 px tiles with 10% overlap, and merge detections closer than 10 px.
4. Keep detections with **score ≥ 0.8** (AI2's production threshold) whose centre is inside the
   count area.
5. Inside the dock zones, hand over to Method 2, unless the dock zone is cloudy that day.

![Ships at anchor at Cap-Haïtien](images/fig3_anchorage_cap.png)

*Figure 3. Ships at anchor off Cap-Haïtien. The "206 m" box sits on a faint speck: a size
estimate on a small or faint target can be badly wrong (see section 10).*

**Strengths:** very good for anchored and moving ships (open-water precision 0.79 in review).
Each image is judged on its own, so one day's result doesn't depend on any other day. It
handles old and new image formats alike: checked visually on 2021 imagery, but only formally
reviewed for 2023–2026.
**Weakness:** it almost never detects ships moored alongside a pier, which is why Method 2 exists.

## 7. Method 2: vessels at the piers (water-flip detector + learned filter)

At 10 m resolution a berthed ship merges with the quay, and the AI2 detector misses it. Method 2
instead asks: **is there something on water that is usually open?**

**Step 1, the water-flip detector** (`../../sar_pipeline/detect_docked_ships_optical.py`):
1. For every pass, classify each pixel in the dock zones as water or not with NDWI (green vs
   near-infrared, from Level-2A), ignoring pixels the SCL marks as cloud.
2. For each pixel, compute how often it is water across a **fixed set** of clear passes: those
   from 1 Oct 2021 to 2 Dec 2026 (257–273 per port, `../daily5y/baseline_passes.csv`), leaving
   out the pass being tested. Passes before and after that period are compared with the same set,
   so adding passes doesn't change existing counts.
3. A pixel is a candidate if it's water at least 60% of the time but **not water now**.
   Connected groups of 8–100 candidate pixels become detections.
4. **Sea-only check:** keep only detections on the connected sea surface (a water body of
   ≥ 0.2 km², widened by 30 m to keep berths). This removes inland ponds and wet ground that
   "flip" with the weather.

**Step 2, the learned filter** (`../dock_filter/`): the water-flip detector alone was right only
about 42% of the time. A **boosted-tree classifier** scores each detection from 25 measured
features, and only detections with probability ≥ 0.348 are counted. The features are:
- size and shape;
- how often the same spot flips across the filter's reference passes, Oct 2021 – Nov 2026 (busy berths recur, noise doesn't);
- contrast with the surrounding water in red, near-infrared and short-wave infrared;
- haze and nearby cloud;
- distance to land;
- whether the AI2 detector also sees something there.

The threshold is set to keep 90% of real vessels. The classifier was trained on **179 labelled
pier detections** (79 real vessels): the 60-pass review plus two targeted labelling rounds of
the most uncertain cases. Labels attach to detections by position, and after the 2026-11-06
alignment fix 9 earlier labels no longer had a matching detection.

![Pier filter examples](images/fig4_pier_filter.png)

*Figure 4. Pier detections with held-out filter scores: correct keeps, correct removals, and both
kinds of error. The errors are mostly ambiguous shapes at the Lafito quay edge.*

## 8. Combining the methods, and vessel size

**Per pass:** `vessels = vessels_open_water (Method 1) + vessels_docked (Method 2, filtered)`.
If the dock zone is more than 50% cloud, only the open-water count is kept
(`observed_dock_cloudy`, total left blank). If two passes fall on the same day (3 days), their
counts are averaged.

**Size and type:** each counted vessel is passed to AI2's **vessel attribute model**
(`sentinel2_vessel_attribute`, run `data_20250205_regress_00`). AI2 trained it on Sentinel-2
vessels matched to AIS ship-tracking records; that's AI2's training data, and this project uses
no AIS. From a 1.28 km chip around the vessel it estimates
**length**, **width** and **type** (cargo, tanker, passenger, service, tug, pleasure, fishing,
enforcement, search-and-rescue).
- `vessels_ge60m` counts vessels estimated **≥ 60 m**. That's a rough cut between small craft and
  freighters, feeders and tankers, and it can be changed (`--cutoff-m`).
- `vessels_cargo_tanker` counts vessels whose most likely type is cargo or tanker.
- The model can't measure much below about 20 m; very small boats read 20–40 m.

**Static-location mask** (`../static_mask/`): some spots produce a detection at the same place
day after day without being traffic. Every counted detection from Oct 2021 to Nov 2026 is clustered (40 m),
and each recurring spot is described by how often it appears, how tightly the detections sit
(a fixed object stays within a few metres), how long it persists, and what human reviewers said
about it. A spot is **masked** (its detections aren't counted) if it is either:
- a **static object**: within 15 m on ≥ 40% of clear days for ≥ 1 year; or
- **often mislabelled**: ≥ 5 review decisions, ≥ 70% Invalid, and at most 1 real vessel found
  there.

One location is masked: a large stationary object on a shoal west of the Port-au-Prince terminal
(probably a wreck). AI2 detected it in the same place on 171 of 244 clear days, 2021–2026, as a
"139 m vessel", and reviewers marked it not-a-vessel all 12 times. Masking it removes 0.5–0.9
from Port-au-Prince's daily count each year from 2021, and 0.3–0.4 in 2017–2020, when it was
detected less often (the trend shape is unchanged). The mask applies to all dates. On the reviewed
passes the mask removed 11 detections, all reviewer-Invalid, and no real vessels.

A spot along the Lafito quay is **flagged but not masked**: reviewers called it wrong 8 times but
also found 3 real ships there. It's Lafito's only berth, and masking it deleted real vessels in
testing, so it's left to the pier filter. The 36 other recurring spots (mostly busy berths and
the main anchorage) are kept. All 37 are listed with their statistics in
`../static_mask/clusters.csv`.

**Daily → monthly:** monthly values are plain means over the month's `observed` days.
`vessels_se` is the standard error of that mean: it reflects day-to-day variation and the number
of clear days, not detector error.

### Sentinel-1 radar (extra columns, not part of `vessels`)

Radar works at night and through cloud, so it fills days the optical images miss. Every Sentinel-1
IW pass from October 2021 to 10 December 2026 that Planetary Computer or ASF holds was cropped to each port and run
through AI2's Sentinel-1 vessel detector (score ≥ 0.7). It compares each pass with one from 30–90 days
earlier, to tell ships from fixed structures. These open-water counts
are not exported: Sentinel-2 covers open water. They stay in `../s1/pass_counts.csv`.

| Check | Result |
|---|---|
| Same-day optical open-water count (150 port-days) | total 1.04×, correlation 0.67 |
| Same-day human count of all ships (46 images) | correlation 0.51; only 0.13 at Port-au-Prince (17 images) |
| Ships at piers | almost none detected |

- The two satellites pass 5–8 hours apart, so ships move in between and agreement can't be perfect.
- Use it for **trends and cloudy periods**, not for a single day, and never add it to `vessels`.
- Three fixed objects at Cap-Haïtien (present on up to 68% of radar passes, 0–5% of optical ones)
  are masked. They were chosen by comparing with the optical data, so the scores above are slightly
  optimistic.
- Radar images come with ground control points at terrain height, which put ships up to ~400 m off.
  The crops are corrected to sea level (positions now within about 10–20 m at Port-au-Prince and
  Cap-Haïtien).
- Passes that cover less than 80% of a count area are left out. A port has one or more radar passes
  on 315 (Lafito), 316 (Port-au-Prince) and 651 (Cap-Haïtien) days.
- **No radar before October 2021.** Earlier days are `visual_only` (clear optical count) or blank.

**Radar at the piers (`radar_only_piers`).** The detector above misses moored ships, so pier counts
use Sentinel-1's full-detail (SLC) images instead (`../s1/slc/`). A place in the dock zone that is
normally water, but is much brighter than usual on that pass, counts as a ship. Settings were chosen on
dates without human labels, then tested on labelled same-day dates:

| Port | Labelled port-days | Ships, human | Ships, radar | Correlation, daily | Correlation with optical pier counts, monthly / quarterly means |
|---|---|---|---|---|---|
| Cap-Haïtien | 17 | 16 | 12 | 0.58 | 0.36 / 0.52 |
| Port Lafito | 13 | 5 | 6 | 0.85 | 0.11 / −0.04 |
| Port-au-Prince | 14 | 8 | 12 | 0.02 | not exported |

- **Cap-Haïtien:** counts run about a third below the optical pier counts. Use quarterly or longer
  averages, not single days.
- **Port Lafito:** the daily test rests on 5 ships, and the radar does not follow the optical trend.
  Don't read a trend from it.
- **Port-au-Prince** is blank because the radar counts don't match the human ones.
- Days covered only by relative orbit 69 are blank (too few labelled dates to test it).
- Each pixel's normal brightness comes from a fixed list of passes (`../s1/slc/baseline_dates.csv`, to
  2 Dec 2026), and passes are aligned to a fixed reference date, so adding passes doesn't change
  existing values.

## 9. Validation and estimated errors

**How it was checked:** a reviewer went through a stratified sample of **60 passes** (per port,
the 5 busiest, the 5 quietest and 10 random, across 2023–2026) in the project's review tool.
They marked every detection as vessel or not, and drew a box around every vessel the detectors
missed (a "scene check" of the whole count area). 56 passes were usable; 4 were too hazy to
judge. The pier filter's scores below come from **cross-validation grouped by date**, so no pass
is scored by a model trained on that date.

![Review tool](images/fig7_review_tool.png)

*Figure 7. The review tool (`../../sar_pipeline/review_tool.py`) during a scene check: dashed boxes
are detections, solid green boxes are vessels the reviewer added.*

![Per-pass count vs review](images/fig6_validation.png)

*Figure 6. Each dot is one reviewed pass: pipeline count (x) against the human count (y).*

**Results on the 56 reviewed passes (130 vessels):**

| | Pipeline vs reviewed total | Count error per pass (mean absolute) | Correlation (r) |
|---|---|---|---|
| **All ports** | 115 vs 130 (**0.88×**) | 0.59 vessels | **0.95** |
| Port-au-Prince | 67 vs 90 (0.74×, undercounts) | 1.47 | 0.96 |
| Cap-Haïtien | 41 vs 34 (1.21×, overcounts) | 0.37 | 0.96 |
| Port Lafito | 7 vs 6 (1.17×, overcounts) | 0.05 | 0.95 |

| Per detection | Precision (share of detections that were real) | Recall (share of real vessels found) |
|---|---|---|
| Open water (AI2), after the static mask | 0.90 (77 / 86) | n/a |
| Docked, after the filter | 0.72 (21 / 29) | the filter dropped 2 real docked vessels |
| **Whole pipeline** | **0.85** | **0.75** (98 / 130) |

**What this means for your numbers:**
- The pipeline misses about 1 real vessel in 4 and about 1 detection in 7 is false, so totals run
  low overall (0.88×), and **the bias differs by port**. Read Port-au-Prince as ~25% low (it has
  many small boats and berthed ships the detectors miss), Cap-Haïtien ~20% high and Lafito ~15%
  high, with wide uncertainty on Lafito (only 6 real vessels in its reviewed passes).
- Before the static mask, totals happened to balance (1.00×) because the Port-au-Prince wreck
  offset that port's missed vessels. The mask makes each count more correct, and makes the
  undercount visible.
- A single day's count is typically within ±1 vessel at Cap-Haïtien and Lafito, and within
  ±1–2 at Port-au-Prince, where counts are larger.
- **The noise floor of the labels themselves:** where two people labelled the same image, their
  counts differed by 0.70 vessels on average. Errors much smaller than that can't be measured.
- **Validation covers 2023–2026 only.** The 2017–2022 counts use the same models, but no reviewed
  sample exists for them. 2021–22 passed visual checks. For 2017–Sep 2021 there are two more
  reasons for care: the pier detector compares each pass with how the piers looked in 2021–26
  (pitfall 6), and the imagery uses older ESA processing versions (section 5).
- **Vessel length has no local ground truth.** On a pass with a known group of small boats, they
  read 23–58 m, and a cargo ship on the same pass read 146 m, which is plausible. (The "121 m ship"
  also on that pass turned out to be the masked static object, not a vessel.) Lengths of ships
  against a quay are less reliable.

## 10. Known pitfalls

**About what is measured**
1. **Snapshots, not traffic.** A vessel anchored for 10 days appears on every clear pass in that
   time. Counts measure presence (congestion, waiting ships), not throughput.
2. **One time of day.** Everything is measured at about 15:25 UTC. Ships that arrive and leave
   between passes are never seen.
3. **Clear days only.** Cloudy days are excluded. If ship activity differs on cloudy days (for
   example, in storm season), monthly means are biased toward fair weather. Storm-season months have
   fewer clear days.
4. **No AIS.** This project has no ship-tracking (AIS) data and never will. Vessel identities,
   port calls, cargo volumes and exact lengths can't be confirmed, and "type" is a model guess
   from the image.

**About the detectors**

5. **Docked ships are the hard case.** At 10 m a berthed hull merges with the quay. The pier
   detector infers a ship from "water that is normally open isn't water now", which can also be
   triggered by shadows, wet concrete, tide, moored barges or construction. The filter removes
   most of these, but Lafito's quay edge is still ambiguous (Figure 4).
6. **The pier detector depends on the history it compares against.** Its "usually water" baseline
   is a fixed set of clear passes (1 Oct 2021 – 2 Dec 2026). Changing that set changes its raw
   counts by about ±20%; this happened when the record grew from 3 to 5 years. Since 10 Dec 2026
   the set is fixed, so extending the record no longer changes existing counts. For 2017–2021 it
   means the piers are judged against how the port looked in 2021–26: a berth built, removed or
   dredged since then would be misread there. Open-water counts don't use this baseline.
7. **Small boats.** Boats under about 20 m are near the limit of 10 m imagery. Some are detected,
   many aren't, and their lengths read 20–40 m. Groups of small boats (fishing fleets) cause
   spikes, such as Port-au-Prince on 23 Dec 2025, when a group of about a dozen small boats
   was counted.
8. **Haze and thin cloud** can pass the cloud screen and either hide vessels or create false
   detections. Four reviewed passes were unusable for this reason.
9. **Size estimates can be badly wrong on faint targets** (e.g. the 206 m box in Figure 3).
   Treat `max_length_m` and the ≥ 60 m split as indicative.
10. **Fixed structures** (buoys, wrecks, reef edges) were the main error source for the earlier
    radar method (section 13). The optical method had one: a stationary object off Port-au-Prince
    counted on 70% of days from 2021 to 2026. It is now masked (section 8). The mask is built from the
    detections themselves, so a new fixed object will be caught at the next rebuild only once it
    has recurred for a year (or once reviewers flag it).

**About the data files**

11. **Fractional counts** (e.g. 2.5) occur on the 3 days with two passes, which are averaged.
12. **Dec 2026 is a partial month** (to the 10th), with 2 clear days per port.
13. **Missing archive images:** 7 port-days are `no_imagery`.
14. **Edge of the count area:** vessels just outside the rectangle aren't counted. Port-au-Prince's
    western edge is the edge of the downloaded imagery.

## 11. Data dictionary

### `haiti_ports_vessel_counts_daily.csv` (one row per port per day)

| Column | Type | Description |
|---|---|---|
| `port` | text | Port name: Port-au-Prince, Cap-Haitien, Port Lafito |
| `site_id` | text | Internal port id: `port_au_prince_main`, `cap_haitien_port`, `port_lafito` |
| `date` | date | Calendar date (UTC), YYYY-MM-DD |
| `status` | text | `observed`: clear pass, counts filled · `observed_dock_cloudy`: clear count area but the dock zone > 50% cloud; only `vessels_open_water` filled, and it excludes the dock zone · `observed_dock_missing`: as above but the dock-zone image failed to download · `cloudy`: a pass, but < 85% of the count area clear · `partial_coverage`: clear, but the image doesn't cover the whole count area · `unscreened`: a pass whose cloud check failed (re-run to retry) · `no_imagery`: clear pass missing from the image archive · `no_pass`: no satellite pass that day · `not_catalogued`: outside the searched date range |
| `satellite` | text | Sentinel-2 unit(s): S2A, S2B, S2C |
| `clear_fraction` | 0–1 | Share of the count area free of cloud, shadow and cirrus (Sentinel-2 SCL) |
| `vessels` | number | **Best estimate** of vessels present = `vessels_open_water` + `vessels_docked` |
| `vessels_open_water` | number | Vessels found on open water by the AI2 detector (score ≥ 0.8) |
| `vessels_docked` | number | Vessels at the piers kept by the pier filter |
| `vessels_ge60m` | number | Vessels with estimated length ≥ 60 m (subset of `vessels`) |
| `vessels_lt60m` | number | Vessels with estimated length < 60 m (`vessels` − `vessels_ge60m`) |
| `vessels_cargo_tanker` | number | Vessels whose most likely type is cargo or tanker (subset of `vessels`) |
| `median_length_m` | metres | Median estimated length of that day's counted vessels (blank if none) |
| `max_length_m` | metres | Longest estimated vessel that day (blank if none) |
| `vessels_masked_static` | number | Detections removed that day by the static-location mask (not included in `vessels`) |
| `vessels_raw` | number | Count before the pier filter and the static mask (open water + all pier detections), for reference |
| `vessels_docked_raw` | number | Pier detections before the filter |
| `n_passes` | integer | Sentinel-2 acquisitions used that day (0, 1 or 2) |
| `item_ids` | text | Sentinel-2 image ids (Earth Search Level-2A naming), space-separated |
| `pair_status` | text | `paired`: a usable radar pass and an optical count on the same day · `radar_only` · `visual_only` · blank: neither. Radar counts start 1 Oct 2021, so every earlier day is `visual_only` or blank |
| `radar_only_piers` | number | Ships at the piers estimated from radar, on `radar_only` days. Cap-Haïtien and Lafito only. **Approximate, see section 8;** not part of `vessels` |
| `visual_only_open_water` | number | `vessels_open_water`, repeated here on `visual_only` days only |

Counts are blank on every row whose status isn't `observed` (except `vessels_open_water` on
`observed_dock_cloudy`). Blank means "not measured", not zero.

### `haiti_ports_vessel_counts_monthly.csv` (one row per port per month)

| Column | Type | Description |
|---|---|---|
| `port`, `site_id` | text | As above |
| `month` | YYYY-MM | Calendar month |
| `days_observed` | integer | Days with status `observed` (the days the means use) |
| `days_dock_cloudy`, `days_cloudy`, `days_no_imagery`, `days_no_pass` | integer | Days with each other status; all five add up to the days in the month |
| `vessels_mean` | number | **Mean vessels per observed day**: the headline monthly figure |
| `vessels_se` | number | Standard error of `vessels_mean` (needs ≥ 2 observed days); sampling only, excludes detector error |
| `vessels_min`, `vessels_max` | number | Lowest and highest daily count that month |
| `open_water_mean`, `docked_mean` | number | Means of the two parts of `vessels` |
| `ge60m_mean`, `lt60m_mean` | number | Means of vessels ≥ 60 m and < 60 m |
| `cargo_tanker_mean` | number | Mean of cargo/tanker-type vessels |
| `masked_static_mean` | number | Mean detections removed per observed day by the static-location mask |
| `vessels_raw_mean` | number | Mean before the pier filter and the static mask, for reference |
| `low_confidence` | TRUE/FALSE | TRUE when fewer than 2 observed days (26 port-months, 17 of them in 2017) |

## 12. Reproducing or updating the data

All code is in this repository's `optical_ml/` folder; run the commands below from there. Each stage is a standalone script that writes
its output to disk and skips work already done. Environments (conda):
- `rslearn`: detectors, Level-1C fetch, size model; has the JPEG2000 driver.
- `spatial`: everything else; run `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"`
  after activating.

| Step | Command (run folder `daily5y/`) |
|---|---|
| 1. Find and cloud-screen passes | `ts_catalog.py --out-dir daily5y --start 2017-01-01 --end 2026-12-10 --max-tile-cloud 101 --per-month 0` |
| 2. Level-1C chips | `fetch_l1c.py --scenes daily5y/selected.csv --out-dir daily5y/chips` (split into shards to run in parallel) |
| 3. Level-2A dock-zone bands | `ts_fetch_bands.py --ts-dir daily5y` |
| 4. Open-water detector | `predict_ai2_s2.py --chips-dir daily5y/chips --out-dir daily5y/pred_ai2` |
| 5. Combine, daily table | `ts_count.py --ts-dir daily5y && ts_daily.py --ts-dir daily5y` |
| 6. Pier filter | `dock_filter/build_features.py && dock_filter/apply_filter.py` (run `train_eval.py` in between only to retrain; then replace `reference_passes.csv` with `daily5y/selected.csv`) |
| 7. Size and type | `vessel_size/predict_size.py` (`--cutoff-m` to change the 60 m line) |
| 8. Static-location mask | `static_mask/build_static_mask.py` (review `static_mask/clusters.csv`; `--also-mask` adds spots) |
| 8b. Sentinel-1 | `s1/fetch_s1.py`, `s1/fetch_s1_asf.py`, `s1/predict_s1.py` (`rslearn`), `s1/count_s1.py --no-static`, `s1/build_static_s1.py`, `s1/count_s1.py`, `s1/dock_s1.py`, `s1/slc/fetch_slc.py --full`, `s1/slc/count_slc.py` |
| 9. Exports and figures | `export_counts.py && make_readme_images.py` (`--no-static-mask` to export without it) |

To **extend to new dates**, set a later `--end` (or earlier `--start`) in step 1 and re-run
everything except `train_eval.py`. Three things are pinned so new passes don't rewrite old counts:
- the pier detector's "usually water" baseline: `daily5y/baseline_passes.csv`;
- the pier filter's history features: `dock_filter/reference_passes.csv`;
- the radar pier counts' normal brightness and alignment: `s1/slc/baseline_dates.csv`.

Replace them only on purpose (for example after retraining), and expect past counts to move.

To **improve the pier filter**, label more detections:
- `dock_filter/prepare_uncertain_review.py --round-dir dock_filter/review_round3` stages the most
  uncertain ones for the review tool.
- Steps 6–9 then pick the new labels up automatically.

Model weights go in `checkpoints/`; `scripts/download_weights.sh` at the repository root fetches
them from AI2's public bucket. Setup and data requirements are in the repository's top-level README.

## 13. Project history: what was tried and dropped

- **Radar (Sentinel-1) ship counting, 2026-08/09.** The first approach: a CFAR detector on
  Sentinel-1 radar, which sees through cloud. Its counts were essentially **uncorrelated** with
  real ships (r = 0.055), overcounting about 5×. Most false detections came from fixed coastal
  structures and shallow reefs. Masking those helped but didn't fix it, and that CFAR
  method is not used in these counts (a different radar detector now is, separately). Details are in `../../sar_pipeline/validation/README.md`.
- **Back to 2017 and up to 10 Dec 2026 (2026-12-10).** Sentinel-2 was extended back to January 2017
  (619 more clear passes) and both satellites forward to 10 Dec 2026. The first run changed pier
  counts on 290 already-published port-days, because the pier detector's "usually water" baseline
  was built from every pass in the folder. The radar pier counts moved on 49 days for the same
  reason, plus a moving alignment reference. All three are now fixed (section 12). After the fix,
  every previously published value is unchanged; the only differences are 5 radar pier counts filled
  in from newly found passes (28–30 May and 2 Dec 2026). Radar pairing now starts 1 Oct 2021, with
  the radar counts. One Level-2A download that failed on a dropped connection was retried.
- **All Sentinel-1 and new Sentinel-2 passes (2026-12-03).** Sentinel-2 was extended to 2 Dec 2026.
  AI2's Sentinel-1 detector replaced the old CFAR method (below) and is reported separately (section 8).
  Adding passes used to nudge the pier filter's history features and changed 52 past port-days; they are
  now pinned, and one past port-day changed (Port Lafito, 31 Jul 2025, 2 → 3).
- **Landsat 8/9 (30 m), 2026-10.** It saw only large open-water ships, with low confidence, and
  missed every berthed ship. It was dropped.
- **Label position bug (fixed 2026-10-07).** Early hand labels at Port-au-Prince were stored 500 m
  west of the real ships, a cropping error. It was found by checking labels against independent
  imagery, fixed at the source, and every affected analysis was re-run before these counts were
  made.
- **Code review fixes (2026-11-06).** An adversarial review of the pipeline found 10 issues; all
  were fixed and the data regenerated (previous outputs in `../_backup_pre_review_fixes_2026-11-06/`).
  - **The one that moved numbers:** the pier detector's 10 m bands were stored one pixel (10 m)
    off their map grid at Port-au-Prince, and partly at Cap-Haïtien, so they were misaligned with
    the cloud mask. Fixing it and retraining the pier filter changed 100 of 763 counted days
    (mostly by ±1 vessel). Port means moved by ≤ 0.07 vessels/day, and Cap-Haïtien 2025–26 went
    from 1.6 to 1.8. The per-pass error against the review improved from 0.66 to 0.59, and
    Lafito's overcount from 1.50× to 1.17×.
  - **Also fixed, without changing today's numbers:**
    - AI2 hits in a cloudy dock zone were counted as open water (3 passes).
    - Two-pass days could be averaged with the wrong divisor.
    - The pier-filter lookup could silently drop a vessel.
    - Failed cloud checks were cached forever.
    - Stale image versions could join the baseline.
    - Day statuses ignored the catalogue's settings.
    - A one-pixel rounding slip affected the filter's features.
- **Fewer, monthly-sampled passes (2026-10-07).** The first monthly series used at most 4 passes
  per month over 3 years. It was replaced by every clear pass over 5 years, extended to 10 years on 2026-12-10 (this dataset).

## 14. Credits and licences

- **Imagery:** contains modified Copernicus Sentinel data 2017–2026 (ESA / European Commission),
  accessed through Google Cloud Public Datasets (Level-1C) and Element 84 Earth Search on AWS
  Open Data (Level-2A).
- **Models:** Allen Institute for AI, [`rslearn_projects`](https://github.com/allenai/rslearn_projects).
  The Sentinel-2 vessel detector and vessel attribute model are used as published: code and
  weights under Apache-2.0, AI2's training annotations under CC-BY-4.0.
- **Pier detector, pier filter, cloud screening, review tool and all Haiti labels:** this project.
- **Licences for this project's work:** the counts in this folder and the Haiti labels are
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (credit "Mike Chirico, Haiti port vessel counts");
  the code is MIT.
