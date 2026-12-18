# Haiti port vessel counts

Code that counts the vessels visible at three Haitian ports (**Port-au-Prince**, **Cap-Haïtien** and
**Port Lafito**) from free satellite imagery. It downloads every clear Sentinel-2 pass since January 2017
and every Sentinel-1 radar pass since mid-2021, then runs two detectors:
- [AI2's Sentinel-2 vessel detector](https://github.com/allenai/rslearn_projects) for ships on open water;
- a water-change ("water-flip") detector with a learned filter for ships tied up at the piers.

The output is a daily and a monthly count per port.

The published counts (1 Jan 2017 – 10 Dec 2026) and a full write-up of the method, the accuracy checks and
the known pitfalls are in [`optical_ml/exports/`](optical_ml/exports/README.md). **Read that before using
the numbers.**

![Monthly mean vessels per clear day](optical_ml/exports/images/fig5_monthly.png)

## What's here

| Folder | Contents |
|---|---|
| `optical_ml/` | The pipeline: pass catalogue and cloud screening, imagery download, detectors, daily table, exports |
| `optical_ml/dock_filter/` | Pier-detection filter: features, training, the trained model and its human labels |
| `optical_ml/vessel_size/`, `static_mask/` | Vessel length and type per detection; mask for fixed objects that look like ships |
| `optical_ml/s1/` | Sentinel-1 radar: download, AI2 radar detector, radar pier counts (`slc/`) |
| `optical_ml/exports/` | Published counts (CSV), the methods write-up and its figures |
| `sar_pipeline/` | The water-flip pier detector, the Level-2A band download, port geometry (`sar_bounds/`) and the review tool used for labelling |
| `ais_pipeline/` | One small export helper the detectors import |
| `scripts/` | Downloads the model weights and AI2's code |

The folder names come from the original project, where the pier detector started out as part of a
radar pipeline. They are kept so the scripts' relative paths work unchanged.

## Setup

Two conda environments are used, because the AI2 models need a GDAL build that reads JPEG2000:

```bash
conda env create -f environment-spatial.yml   # everything else
conda env create -f environment-rslearn.yml   # AI2 detectors, Level-1C download, size model
scripts/setup_third_party.sh                  # AI2 rslearn_projects at the commit used
scripts/download_weights.sh                   # 3 checkpoints, about 3.5 GB, checked by SHA-256
```

After `conda activate spatial`, also run `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"`.

A GPU helps but isn't required. The published run used a 4 GB card.

**Sentinel-1 downloads** need a free [NASA Earthdata](https://urs.earthdata.nasa.gov/) login in
`~/.netrc`. Sentinel-2 needs no login:
- Level-1C comes from Google Cloud Public Datasets;
- Level-2A comes from Element 84 Earth Search;
- Sentinel-1 GRD comes from Microsoft Planetary Computer.

## Running it

Each stage is a standalone script that writes its output to disk and skips work already done. The
full step-by-step commands, with the environment for each, are in
[section 12 of the methods write-up](optical_ml/exports/README.md#12-reproducing-or-updating-the-data).
In outline:

1. `ts_catalog.py` finds and cloud-screens every Sentinel-2 pass in a date range.
2. `fetch_l1c.py` and `ts_fetch_bands.py` download the port crops.
3. `predict_ai2_s2.py`, `ts_count.py` and `ts_daily.py` produce per-pass and daily counts.
4. `dock_filter/`, `vessel_size/` and `static_mask/` add the pier filter, sizes and the fixed-object mask.
5. `s1/` adds the radar columns.
6. `export_counts.py` writes the final CSVs.

Three small files are **pinned** so that adding new dates doesn't change past counts:
- `daily5y/baseline_passes.csv`
- `dock_filter/reference_passes.csv`
- `s1/slc/baseline_dates.csv`

Replace them only on purpose.

### Data that isn't in this repository

- **Imagery and intermediate outputs** (about 70 GB). The pipeline downloads and rebuilds them.
- **Model weights.** Fetched by `scripts/download_weights.sh`.
- **The original Sentinel-2 labelling projects** (`SAR_validation/`, `SAR_validation_pairs/`) and
  the true-colour scenes they were cut from (`s2_pipeline/scenes/`), about 370 MB. These come from
  the project's data archive. Put them at the repository root under those names.

  Without them, the main pipeline still runs, but:
  - the catalogue no longer force-includes the labelled passes;
  - the validation scripts and figures that use those labels can't run.

  The review labels behind the pier filter and the 56-pass accuracy check are small and *are* included:
  - `dock_filter/review_round*/`
  - `timeseries/review_sample/review_data/`
  - `sar_pipeline/review_data/`

## Status

This is a research pipeline, paused in December 2026, not a packaged library. Known rough edges:
- The scripts assume this folder layout and are run from inside `optical_ml/` (or their own folder).
- Port names and geometry are specific to Haiti. Adding another port needs:
  - a dock zone and search area in `sar_pipeline/sar_bounds/`;
  - its entry in the port lists in the scripts.
- Tested on Linux only.
- No automated tests. Each stage was checked by inspecting its output, as described in the write-up.

## Credits and licences

- **Code in this repository:** MIT (see `LICENSE`).
- **Published counts and labels** (the CSVs in `optical_ml/exports/` and the review labels):
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Credit "Mike Chirico, Haiti port vessel counts".
- **Models:** Allen Institute for AI, [`rslearn_projects`](https://github.com/allenai/rslearn_projects).
  Code and weights are Apache-2.0; AI2's training annotations are CC-BY-4.0. They are not redistributed
  here.
- **Imagery:** contains modified Copernicus Sentinel data 2017–2026 (ESA / European Commission).
