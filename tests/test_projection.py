"""Prevent the road snapping straight when a trailing vertex passes behind the camera."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas_gl"))
from route_clip import visible_runs


class ProjectionTests(unittest.TestCase):
    def runs(self, xyz, margin=0):
        # A camera looking down the negative Z axis, with a near plane at one.
        vp = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.02, -2.02], [0, 0, -1, 0.0]])
        p = np.asarray(xyz, dtype=float)
        return list(visible_runs(p[:, :2], p[:, 2], 1, vp, [1920, 1080], margin))

    def test_passing_camera_preserves_visible_bend(self):
        for depth in (-0.02, 0, 0.02, 30):
            runs = self.runs(
                [[2, -6, depth], [1, -4, -2], [0.6, -0.6, -2], [-0.65, 0, -2], [0, 0.8, -2]]
            )
            self.assertEqual(len(runs), 1)
            p, tip = runs[0]
            self.assertTrue(tip)
            np.testing.assert_allclose(p[-3:], [[1248, 378], [648, 540], [960, 756]], atol=0.01)
            self.assertLess(np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), 2200)

    def test_hidden_vertices_split_strokes(self):
        runs = self.runs([[-1, 0, -2], [-4, 3, -2], [1, 1, -2]])
        self.assertEqual([tip for _, tip in runs], [False, True])

    def test_crossing_with_both_ends_outside(self):
        ((p, tip),) = self.runs([[-5, 0, -2], [5, 0, -2]])
        np.testing.assert_allclose(p, [[0, 540], [1920, 540]], atol=0.001)
        self.assertFalse(tip)

    def test_behind_camera(self):
        self.assertEqual(self.runs([[1, 2, 2], [0, 0, 1]]), [])
