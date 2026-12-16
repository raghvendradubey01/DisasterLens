# Issue #83 — Event-based Flood Dataset Splitting

This workspace contains a reproducible implementation for the event-level,
cross-modal STURM-Flood split requested in [Issue #83](https://github.com/opencodeiiita/DisasterLens/issues/83).

## Why event-level grouping?

A random image-level split can put tiles from the same flood activation in both
training and evaluation data. This can inflate evaluation scores. The pipeline
assigns each `ems_code` to exactly one split, so Sentinel-1 and Sentinel-2
rows belonging to the same event remain together.

## Inputs (kept outside Git)

Download the STURM-Flood dataset from the [official Zenodo record](https://zenodo.org/records/12748983).
The expected layout is:

```text
STURM_FLOOD/
├── Dataset/
│   ├── Sentinel1_metadata.csv
│   └── Sentinel2_metadata.csv
└── all_masks/
    └── Dataset/
        ├── Sentinel1/Floodmaps/
        └── Sentinel2/Floodmaps/
```

Do not commit downloaded imagery or mask GeoTIFFs.

## Run

Install dependencies:

```bash
python -m pip install numpy pandas rasterio
```

Run from this directory (adjust paths for your machine):

```bash
python event_based_split.py \
  --metadata-dir "/path/to/STURM_FLOOD/Dataset" \
  --mask-root "/path/to/STURM_FLOOD/all_masks/Dataset" \
  --output-dir "./outputs" \
  --seed 42 \
  --restarts 250
```

The pipeline writes:

- `outputs/splits.csv`: one row per sensor/tile, with event and split assignment.
- `outputs/split_summary.csv`: image counts, sensor counts, pixel totals, and water percentages.
- `outputs/verification.json`: reproducibility settings and successful integrity checks.

## Methodology

1. Load Sentinel-1 and Sentinel-2 metadata and validate required identifiers.
2. Read each matching ground-truth `Floodmaps` raster.
3. Count water as every positive class (`mask > 0`) after excluding class `99`
   and the raster's declared NoData value.
4. Aggregate image and pixel counts by `ems_code`.
5. Assign whole events to train/validation/test with a seeded multi-restart
   greedy optimizer. The objective balances total image count and per-sensor
   counts against 70:15:15, while softly discouraging large differences in
   water coverage.
6. Verify that every event occurs in exactly one split and pixel accounting
   is consistent before writing outputs.

The optimizer prioritizes event separation over exact image ratios. Since event
sizes are indivisible, small deviations from 70:15:15 may be unavoidable.

## Tests

Run:

```bash
python -m unittest -v
```

The tests cover NoData handling, deterministic assignments, and cross-modal
event grouping. The actual `splits.csv` and numeric summary must be generated
against the locally downloaded official dataset before submission; no dataset
or unverified result is committed here.
