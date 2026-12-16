import unittest

import numpy as np
import pandas as pd

from event_based_split import assign_events, compute_mask_stats, verify_manifest


class MaskStatisticsTests(unittest.TestCase):
    def test_nodata_99_is_excluded_from_water(self):
        mask = np.array([[0, 1, 2, 99], [99, 5, 0, 99]], dtype=np.int16)
        stats = compute_mask_stats(mask)
        self.assertEqual(stats, {
            "total_pixels": 8,
            "nodata_pixels": 3,
            "valid_pixels": 5,
            "water_pixels": 3,
        })

    def test_raster_nodata_is_also_excluded(self):
        mask = np.array([[0, 1, -1, 99]], dtype=np.int16)
        stats = compute_mask_stats(mask, nodata_value=-1)
        self.assertEqual(stats["valid_pixels"], 2)
        self.assertEqual(stats["water_pixels"], 1)
        self.assertEqual(stats["nodata_pixels"], 2)


class EventSplitTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for event in range(12):
            for sensor in ("Sentinel1", "Sentinel2"):
                rows.append({
                    "ems_code": f"EMS{event:03d}",
                    "tile_id": f"tile_{event:03d}.tif",
                    "sensor": sensor,
                    "event_type": "Flood",
                    "country": "Test",
                    "valid_pixels": 100,
                    "water_pixels": 20 + event,
                    "nodata_pixels": 0,
                    "total_pixels": 100,
                })
        self.manifest = pd.DataFrame(rows)

    def test_assignments_are_reproducible(self):
        first = assign_events(self.manifest, seed=42, restarts=30)
        second = assign_events(self.manifest, seed=42, restarts=30)
        self.assertEqual(first, second)

    def test_cross_modal_rows_stay_in_same_split(self):
        assignment = assign_events(self.manifest, seed=7, restarts=30)
        manifest = self.manifest.copy()
        manifest["split"] = manifest["ems_code"].map(assignment)
        verify_manifest(manifest)
        for _, group in manifest.groupby("ems_code"):
            self.assertEqual(group["split"].nunique(), 1)
        self.assertEqual(set(manifest["split"]), {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
