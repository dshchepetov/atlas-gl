"""Relief maps. Offline checks of scenes, names and geometry. The last test needs downloaded map data."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "atlas_gl/relief"))
import geo
import scene as sc

EXAMPLES = sorted((ROOT / "examples/relief").glob("*.json"))


def example(name="engraving"):
    return json.loads((ROOT / f"examples/relief/{name}.json").read_text(encoding="utf-8"))


class ReliefTests(unittest.TestCase):
    def refuse(self, change, text):
        spec = example()
        change(spec)
        with self.assertRaisesRegex(ValueError, text):
            sc.check(spec)

    def test_every_material_has_an_example(self):
        self.assertEqual({p.stem for p in EXAMPLES}, set(sc.MATERIALS))
        for path in EXAMPLES:
            spec = example(path.stem)
            sc.check(spec)
            self.assertEqual(spec["look"]["material"], path.stem)

    def test_refuses_an_unsourced_or_unreadable_scene(self):
        self.refuse(lambda s: s["layers"][0].update(text="1500"), "name the era")
        self.refuse(lambda s: s.update(look={"material": "neon"}), "material is one of")
        self.refuse(lambda s: s.update(seconds=30), "1.5 to 20 s")
        self.refuse(lambda s: s["layers"][-1].update(text="\u6c49"), "font lacks")

        def unsourced(spec):
            spec["layers"].append(
                {"kind": "realm", "slot": 0, "in": 0, "out": 9, "cue": "x", "rings": [[[0, 0]]]}
            )

        self.refuse(unsourced, "dated_source")

    def test_curve_passes_through_the_waypoints(self):
        points = np.array([[0, 0], [3, 1], [5, 4], [9, 4]], float)
        curve = geo.spline(points, 900)
        for point in points:
            self.assertLess(np.linalg.norm(curve - point, axis=1).min(), 0.02)

    def test_camera_reaches_its_keys(self):
        keys = example()["camera"]
        for key in keys:
            np.testing.assert_allclose(sc.camera(keys, key[0]), key[1:], atol=1e-9)

    @unittest.skipUnless(
        (geo.GEO / "ne/ne_10m_land.geojson").is_file(), "run atlas.py fetch-vectors first"
    )
    def test_ship_over_land_is_an_error(self):
        path = ROOT / "examples/relief/engraving.json"
        _, receipt, notes = sc.compile_scene(path)
        self.assertEqual(notes["errors"], [])
        self.assertFalse(receipt["metrics"]["routes"][0]["incompatible"])
        spec = example()
        route = next(e for e in spec["layers"] if e["kind"] == "route")
        route["path"] = [route["path"][0], [14.2, 41.6], route["path"][-1]]
        (ROOT / "cache").mkdir(exist_ok=True)
        broken = ROOT / "cache/test_relief.json"
        broken.write_text(json.dumps(spec), encoding="utf-8")
        try:
            _, _, notes = sc.compile_scene(broken)
        finally:
            broken.unlink()
        self.assertTrue(any("wrong surface" in e for e in notes["errors"]))


if __name__ == "__main__":
    unittest.main()
