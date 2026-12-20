"""Local Atlas map invariants. No renderer, network, GPU or provider required."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas_gl"))
import sequence
from common import np


class Overview(unittest.TestCase):
    def test_islands_between_samples_and_near_ports(self):
        sea = np.full((2049, 2049), -6, dtype=np.float32)
        r = SimpleNamespace(origin=np.array([0.0, 0.0]), scale=np.ones(2), coast=sea, width=3072.0)
        points = np.column_stack((np.linspace(-1500, 1500, 540), np.zeros(540)))

        def check():
            return sequence.trace_surface(r, points, dict(style="gold", transport="ship"), 0)

        sea[:, 0:27] = 5  # Quay contiguous with the departure.
        self.assertFalse(check()["incompatible"])
        sea[:, 38:40] = 5
        a = check()
        self.assertGreater(a["samples"], 540)
        self.assertTrue(a["incompatible"])
        self.assertEqual(len(a["crossing_ll"]), 1)
        self.assertTrue(
            sequence.trace_surface(r, points[::-1], dict(style="gold", water=True), 0)[
                "incompatible"
            ]
        )

    def test_inland_water(self):
        coast = np.full((541, 541), 6, dtype=np.float32)
        r = SimpleNamespace(
            origin=np.array([0.0, 0.0]),
            scale=np.ones(2),
            coast=coast,
            width=3072.0,
            river=np.zeros_like(coast),
        )
        points = np.column_stack((np.linspace(-1536, 1536, 540), np.zeros(540)))

        def check():
            return sequence.trace_surface(r, points, dict(style="campaign"), 0)

        coast[:, 265:270] = -6
        r.river[:, 265:270] = 1
        self.assertEqual(check()["wrong_fraction"], 0)
        self.assertGreater(check()["river_samples"], 0)
        coast[:, 265:340] = -6
        self.assertTrue(check()["incompatible"])
        r.river[:, 265:340] = 1
        self.assertTrue(check()["incompatible"])


if __name__ == "__main__":
    unittest.main()
