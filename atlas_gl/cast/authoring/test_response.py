"""CPU-only regression tests for new scripts. No episode or service inputs."""

import unittest

from actor_response import facial_controls, inertia, response
from boris_model import np
from contact_rig import Paper, Upholstery
from costume_layers import lined_mesh
from dad_motion import INDEX, M
from reading import EDGE, GRIP_Z, reading


class ResponseTests(unittest.TestCase):
    def test_seek_across_cut(self):
        track = np.zeros((97, 2))
        track[48:] = (3, -4)
        np.testing.assert_array_equal(response(track, 3.8, cuts=(48,)), track)
        self.assertLess(float(np.linalg.norm(response(track, 3.8)[-1] - track[-1])), 0.001)

    def test_independent_lids_and_lips(self):
        eyes = np.zeros((42, 4))
        eyes[:, 0] = 1.0
        zero = np.zeros_like(eyes)
        controls = facial_controls(
            eyes, zero, zero, zero, {"left_eye": 0.0, "right_lip": 0.5, "jaw": 0.35}
        )
        np.testing.assert_array_equal(controls[:, 1, 0], 0.0)
        np.testing.assert_array_equal(controls[:, 0, 0], 1.0)
        np.testing.assert_array_equal(controls[:, 0, 3], 0.5)
        np.testing.assert_array_equal(controls[:, 1, 3], 0.0)
        np.testing.assert_allclose(controls[:, 2, 0], 0.35)

    def test_reader_clip_length(self):
        for n in (33, 157):
            pose = np.zeros((n, 12))
            book = np.tile([337.0, 122.0, 13.0, 0.0], (n, 1))
            still, mat = reading(book, pose)
            active, other = reading(book, pose, {"inhale": np.linspace(0, 1, n), "brace": 0.3})
            np.testing.assert_array_equal(mat, other)
            self.assertEqual(len(mat), n)
            key = INDEX["Upper_L"], "translation"
            self.assertGreater(float(np.ptp(active[key][:, 1])), 0.01)
            self.assertEqual(float(np.ptp(still[key][:, 1])), 0.0)
            foam = Upholstery(np.tile(np.eye(4), (n, len(INDEX), 1, 1)), n, -0.28, 0.721)
            self.assertEqual(float(foam.cat_depth.max()), 0.0)

    def test_inertia_and_gutter(self):
        m = np.tile(np.eye(4), (90, 1, 1))
        m[:, 1, 3] = np.arange(len(m)) * 0.002
        self.assertLess(abs(inertia(m, [[0, 0, 0]], [3.4], [0.01])).max(), 1.0e-9)
        m[40:, 1, 3] += 0.04
        sheet = Paper(m, EDGE, GRIP_Z)
        i = int(sheet.bow[:, 0, 0].argmax())
        v = np.array([[-2.0, 65.4, 60.0], [-74.0, 65.4, 40.0]]) * M
        rest = v.copy()
        sheet.bend(i, v, -1, 0)
        np.testing.assert_array_equal(v[0], rest[0])
        self.assertGreater(v[1, 1] - rest[1, 1], 0.005)

    def test_vest_lining(self):
        tri = lined_mesh(np.array([[0, 1, 2], [0, 2, 3]]), 4)
        self.assertEqual(len(tri), 12)
        a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
        np.testing.assert_array_equal(np.sort(8 * a + b), np.sort(8 * b + a))


if __name__ == "__main__":
    unittest.main()
