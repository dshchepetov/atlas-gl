"""Small, offline checks. Run with python -m unittest discover -s tests."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "atlas_gl"))
from atlas_spatial import check_world
from contracts import project_file
from earth import Region
from spatial_gl import check_route, relation, sample_path


def load(path):
    return project_file(path).read_text(encoding="utf-8-sig")


class RouteTests(unittest.TestCase):
    def test_examples_are_local(self):
        for name in ("overview", "terrain"):
            spec = json.loads(load(f"examples/{name}.json"))
            region = Region(spec)
            elevation = region.grid()
            self.assertEqual(elevation.shape, (3072, 3072))
            self.assertEqual(len(region.tiles), 1)
            self.assertTrue(np.all(np.abs(region.xy(spec["layers"][0]["path"])) < 1536))
            self.assertTrue(np.isfinite(elevation).all())
            self.assertGreater(np.ptp(elevation), 300)

    def test_model_manifest(self):
        for name in ("diorama", "portrait", "flyover"):
            spec = json.loads(load(f"examples/{name}.json"))
            manifest = json.loads(load(spec["world"]))
            check_world(manifest, spec, True)
            manifest["site"] = "different-location"
            with self.assertRaises(ValueError):
                check_world(manifest, spec, True)

    def test_opening(self):
        probe = {"portal": [[0, -1, 0], [0, 1, 0]]}
        p = sample_path([[-3, 0, 1], [0, 0, 1], [3, 0, 1]])
        relation("inside", probe, p, None)
        with self.assertRaisesRegex(ValueError, "around the gate"):
            relation("inside", probe, p + [0, 2, 0], None)

    def test_wall(self):
        p = sample_path([[-3, 0, 1], [0, 0, 1], [3, 0, 1]])
        v = np.array([[0, -2, 0], [0, 2, 0], [0, 0, 4.0]])
        with self.assertRaisesRegex(ValueError, "intersects architecture"):
            check_route(p, v, np.array([[0, 1, 2]]), True)

    def test_repeated_waypoint(self):
        with self.assertRaises(ValueError):
            sample_path([[0, 0, 1], [0, 0, 1], [7, 2, 1]])

    def test_materials(self):
        for item in json.loads(load("atlas_gl/materials/sources.json")):
            p = project_file("atlas_gl/materials/" + item["file"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), item["sha256"])

    def test_path_guard(self):
        with self.assertRaises(ValueError):
            project_file(Path(sys.executable).resolve().anchor + "../outside.json")
