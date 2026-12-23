"""Staging rules of the overview map: arcs of area names, fronts, hatching and shared wipes."""

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "atlas_gl"))
import presentation


class OverviewTests(unittest.TestCase):
    def test_only_area_names_bend(self):
        area = {"kind": "label", "role": "sea"}
        self.assertEqual(presentation.bend(area), 0.065)
        self.assertEqual(presentation.bend({"kind": "label", "role": "place", "curve": 0.1}), 0)
        self.assertEqual(presentation.bend({"kind": "date", "curve": 0.1}), 0)
        self.assertAlmostEqual(presentation.tilt({**area, "angle": -12}), math.radians(-12))
        for bad in ({"curve": 0.3}, {"curve": 0}):
            with self.assertRaises(ValueError):
                presentation.bend({**area, **bad})
        with self.assertRaises(ValueError):
            presentation.tilt({**area, "angle": 80})

    def test_frontline_example_is_sourced(self):
        spec = json.loads((ROOT / "examples/frontline.json").read_text(encoding="utf-8"))
        fronts = [e for e in spec["layers"] if e.get("represents") == "front"]
        self.assertEqual(len(fronts), 2)
        self.assertTrue(all(e["dated_source"] for e in fronts))
        self.assertTrue(any(e.get("hatch") for e in spec["layers"]))


if __name__ == "__main__":
    unittest.main()
