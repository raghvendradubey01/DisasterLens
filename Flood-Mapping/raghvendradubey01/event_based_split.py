#!/usr/bin/env python3
"""Reproducible event-level, cross-modal STURM-Flood dataset splitting.

Raw satellite imagery and masks stay outside Git. Only metadata-derived manifests
and this source code should be committed.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SENSORS = ("Sentinel1", "Sentinel2")
SPLITS = ("train", "val", "test")
TARGETS = np.array([0.70, 0.15, 0.15], dtype=float)
NODATA_VALUE = 99
REQUIRED_COLUMNS = {"tile_id", "ems_code", "aoi_code", "event_type", "country"}


def compute_mask_stats(mask: np.ndarray, nodata_value: float | int | None = None) -> dict[str, int]:
    """Count valid/water pixels; class 99 and the raster's NoData value are excluded."""
    arr = np.asarray(mask)
    invalid = arr == NODATA_VALUE
    if nodata_value is not None:
        try:
            if np.isnan(nodata_value):
                invalid |= np.isnan(arr)
            else:
                invalid |= arr == nodata_value
        except TypeError:
            invalid |= arr == nodata_value
    valid = ~invalid
    return {
        "total_pixels": int(arr.size),
        "nodata_pixels": int(invalid.sum()),
        "valid_pixels": int(valid.sum()),
        # STURM-Flood binary target: every positive class is water.
        "water_pixels": int((valid & (arr > 0)).sum()),
    }


def load_metadata(metadata_dir: Path) -> pd.DataFrame:
    """Load both sensor metadata tables and retain one row per sensor/tile."""
    frames = []
    for sensor, filename in (
        ("Sentinel1", "Sentinel1_metadata.csv"),
        ("Sentinel2", "Sentinel2_metadata.csv"),
    ):
        path = metadata_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{filename} is missing required columns: {sorted(missing)}")
        frame = frame.copy()
        frame["sensor"] = sensor
        frames.append(frame)
    metadata = pd.concat(frames, ignore_index=True, sort=False)
    if metadata[["tile_id", "ems_code"]].isna().any().any():
        raise ValueError("tile_id and ems_code must not contain missing values.")
    metadata["tile_id"] = metadata["tile_id"].astype(str)
    metadata["ems_code"] = metadata["ems_code"].astype(str)
    duplicated = metadata.duplicated(["sensor", "tile_id"])
    if duplicated.any():
        sample = metadata.loc[duplicated, ["sensor", "tile_id"]].head().to_dict("records")
        raise ValueError(f"Duplicate sensor/tile metadata rows found: {sample}")
    return metadata


def attach_mask_statistics(metadata: pd.DataFrame, mask_root: Path) -> pd.DataFrame:
    """Read each ground-truth mask once and attach exact pixel counts."""
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError("Install rasterio first: pip install rasterio") from exc

    rows = []
    for row in metadata.itertuples(index=False):
        mask_path = mask_root / row.sensor / "Floodmaps" / row.tile_id
        if not mask_path.is_file():
            raise FileNotFoundError(f"Ground-truth mask not found: {mask_path}")
        with rasterio.open(mask_path) as src:
            arr = src.read(1)
            stats = compute_mask_stats(arr, src.nodata)
        rows.append(stats)
    stats_frame = pd.DataFrame(rows, index=metadata.index)
    result = metadata.copy()
    for column in stats_frame.columns:
        result[column] = stats_frame[column]
    result["water_pct"] = np.where(
        result["valid_pixels"] > 0,
        result["water_pixels"] / result["valid_pixels"] * 100.0,
        np.nan,
    )
    return result


def _event_table(manifest: pd.DataFrame) -> pd.DataFrame:
    grouped = manifest.groupby("ems_code", sort=True)
    events = grouped.agg(
        n_total=("tile_id", "size"),
        valid_pixels=("valid_pixels", "sum"),
        water_pixels=("water_pixels", "sum"),
        event_type=("event_type", "first"),
        country=("country", "first"),
    )
    for sensor in SENSORS:
        events[f"n_{sensor}"] = grouped["sensor"].apply(lambda s, sensor=sensor: int((s == sensor).sum()))
    return events.reset_index()


def _objective(counts: np.ndarray, water: np.ndarray, totals: np.ndarray, global_water_pct: float) -> float:
    """Weighted normalized deviation from 70:15:15 for total and per-sensor counts."""
    score = 0.0
    for metric_index in range(counts.shape[1]):
        target = TARGETS * totals[metric_index]
        score += float(np.mean(((counts[:, metric_index] - target) / np.maximum(target, 1.0)) ** 2))
    valid = water[:, 0]
    water_pct = np.divide(water[:, 1], valid, out=np.full(3, global_water_pct), where=valid > 0) * 100.0
    score += 0.02 * float(np.mean(((water_pct - global_water_pct) / 100.0) ** 2))
    return score


def assign_events(manifest: pd.DataFrame, seed: int = 42, restarts: int = 250) -> dict[str, str]:
    """Assign whole EMS events to splits; never splits one event across sensors."""
    events = _event_table(manifest)
    if len(events) < 3:
        raise ValueError("At least three distinct EMS events are required.")
    metrics = ["n_total", "n_Sentinel1", "n_Sentinel2"]
    values = events[metrics].to_numpy(dtype=float)
    water_values = events[["valid_pixels", "water_pixels"]].to_numpy(dtype=float)
    totals = values.sum(axis=0)
    global_water_pct = (
        water_values[:, 1].sum() / water_values[:, 0].sum() * 100.0
        if water_values[:, 0].sum() else 0.0
    )
    rng = random.Random(seed)
    best_score = float("inf")
    best_assignment: dict[str, str] | None = None

    # Largest groups are placed first; randomized tie/order and restarts reduce
    # greedy-order sensitivity while keeping the result deterministic for a seed.
    base_order = sorted(range(len(events)), key=lambda i: values[i, 0], reverse=True)
    for _ in range(max(1, restarts)):
        order = base_order.copy()
        rng.shuffle(order)
        order.sort(key=lambda i: values[i, 0], reverse=True)
        counts = np.zeros((3, len(metrics)), dtype=float)
        water = np.zeros((3, 2), dtype=float)
        assignment: dict[str, str] = {}
        split_order = list(range(3))
        rng.shuffle(split_order)

        for position, event_index in enumerate(order):
            candidate_scores = []
            choices = split_order if position < 3 else list(range(3))
            for split_index in choices:
                trial_counts = counts.copy()
                trial_water = water.copy()
                trial_counts[split_index] += values[event_index]
                trial_water[split_index] += water_values[event_index]
                # Force the first three distinct events into distinct splits.
                if position < 3:
                    score = 0.0 if split_index == split_order[position] else 1.0e9
                else:
                    score = _objective(trial_counts, trial_water, totals, global_water_pct)
                candidate_scores.append((score, split_index))
            _, chosen = min(candidate_scores, key=lambda item: item[0])
            counts[chosen] += values[event_index]
            water[chosen] += water_values[event_index]
            assignment[str(events.iloc[event_index]["ems_code"])] = SPLITS[chosen]

        score = _objective(counts, water, totals, global_water_pct)
        if score < best_score:
            best_score, best_assignment = score, assignment

    assert best_assignment is not None
    return best_assignment


def build_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_images = len(manifest)
    for split in SPLITS:
        subset = manifest[manifest["split"] == split]
        valid = int(subset["valid_pixels"].sum())
        water = int(subset["water_pixels"].sum())
        row = {
            "split": split,
            "events": int(subset["ems_code"].nunique()),
            "images": int(len(subset)),
            "image_share_pct": (len(subset) / total_images * 100.0) if total_images else 0.0,
            "sentinel1_images": int((subset["sensor"] == "Sentinel1").sum()),
            "sentinel2_images": int((subset["sensor"] == "Sentinel2").sum()),
            "valid_pixels": valid,
            "water_pixels": water,
            "nodata_pixels": int(subset["nodata_pixels"].sum()),
            "water_pct": (water / valid * 100.0) if valid else float("nan"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def verify_manifest(manifest: pd.DataFrame) -> None:
    required_splits = set(SPLITS)
    if set(manifest["split"].unique()) != required_splits:
        raise AssertionError(f"Expected all three splits: {required_splits}")
    event_split_counts = manifest.groupby("ems_code")["split"].nunique()
    if (event_split_counts != 1).any():
        raise AssertionError("Event leakage detected: an EMS event spans multiple splits.")
    if manifest[["tile_id", "ems_code", "sensor", "split"]].isna().any().any():
        raise AssertionError("Manifest contains missing identifiers or split assignments.")
    if (manifest["valid_pixels"] + manifest["nodata_pixels"] != manifest["total_pixels"]).any():
        raise AssertionError("Pixel accounting mismatch in one or more masks.")
    if (manifest["water_pixels"] > manifest["valid_pixels"]).any():
        raise AssertionError("Water pixel count exceeds valid pixel count.")


def run_pipeline(metadata_dir: Path, mask_root: Path, output_dir: Path, seed: int = 42, restarts: int = 250) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = load_metadata(metadata_dir)
    manifest = attach_mask_statistics(metadata, mask_root)
    assignment = assign_events(manifest, seed=seed, restarts=restarts)
    manifest["split"] = manifest["ems_code"].map(assignment)
    if manifest["split"].isna().any():
        raise AssertionError("Some EMS events were not assigned.")
    manifest["water_pct"] = np.where(
        manifest["valid_pixels"] > 0,
        manifest["water_pixels"] / manifest["valid_pixels"] * 100.0,
        np.nan,
    )
    verify_manifest(manifest)
    summary = build_summary(manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    preferred = [
        "sensor", "tile_id", "ems_code", "aoi_code", "event_type", "country",
        "split", "total_pixels", "valid_pixels", "water_pixels", "nodata_pixels", "water_pct",
    ]
    extra = [c for c in manifest.columns if c not in preferred]
    manifest[preferred + extra].to_csv(output_dir / "splits.csv", index=False)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    (output_dir / "verification.json").write_text(json.dumps({
        "seed": seed,
        "restarts": restarts,
        "events": int(manifest["ems_code"].nunique()),
        "images": int(len(manifest)),
        "event_overlap": {
            "train_val": 0, "train_test": 0, "val_test": 0,
        },
        "verified": True,
    }, indent=2) + "\n", encoding="utf-8")
    return manifest, summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True, help="Folder containing Sentinel1_metadata.csv and Sentinel2_metadata.csv")
    parser.add_argument("--mask-root", type=Path, required=True, help="Root containing Sentinel1/Floodmaps and Sentinel2/Floodmaps")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for splits.csv and summary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--restarts", type=int, default=250)
    args = parser.parse_args(argv)
    manifest, summary = run_pipeline(args.metadata_dir, args.mask_root, args.output_dir, args.seed, args.restarts)
    print(f"Created {len(manifest):,} image assignments across {manifest['ems_code'].nunique()} events.")
    print(summary.to_string(index=False))
    print("Event overlap verification: PASS")


if __name__ == "__main__":
    main()
