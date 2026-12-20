"""Offline tests. No OpenGL context, editor or encoder required."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kit import Model, build, profiles


class Casting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads((HERE / "duet.json").read_text())
        cls.models = build(cls.spec)

    def test_roundtrip(self):
        for name, m in self.models.items():
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder) / (name + ".glb")
                m.save(dest)
                n = Model(m.base, dest)
                self.assertEqual(m.joints, n.joints)
                self.assertEqual(m.actions, n.actions)
                self.assertEqual(m.buf, n.buf)
                self.assertEqual(len(m.joints), 49 if m.base == "Cat" else 61)
                self.assertEqual(len(m.actions), 28 if m.base == "Cat" else 14)
                for part in n.parts:
                    a = part["attributes"]
                    v = n.get(a["POSITION"])
                    self.assertLess(n.get(part["indices"]).max(), len(v))
                    self.assertLess(n.get(a["JOINTS_0"]).max(), len(m.joints))
                    np.testing.assert_allclose(
                        n.get(a["WEIGHTS_0"]).sum(axis=1), 1.0, atol=0.00001
                    )
                    self.assertEqual(
                        len(part.get("targets", [])), len(m.mesh.get("weights", []))
                    )
                    for target in part.get("targets", []):
                        self.assertEqual(n.get(target["POSITION"]).shape, v.shape)

    def test_actions(self):
        for m in self.models.values():
            self.assertEqual(set(m.actions), set(m.clips))
            for clip, info in m.actions.items():
                frames = info["frames"]
                for time in (0.0, frames / 120, frames / 60):
                    pose, weights = m.pose(clip, time)
                    self.assertTrue(
                        np.isfinite(pose).all() and np.isfinite(weights).all()
                    )
                    self.assertEqual(pose.shape, (len(m.joints), 4, 4))
                p = m.pose(clip, 0.21)
                m.pose(clip, 0.06)
                for x, y in zip(p, m.pose(clip, 0.21)):
                    np.testing.assert_array_equal(x, y)

    def test_shape_and_contacts(self):
        def points(name):
            m = self.models[name]
            return m.get(m.parts[0]["attributes"]["POSITION"])

        p, q = points("pepper"), points("maple")
        self.assertLess(np.ptp(q[:, 0]), np.ptp(p[:, 0]))
        np.testing.assert_array_equal(p[p[:, 1] < 0.05], q[p[:, 1] < 0.05])
        self.assertNotEqual(
            self.models["pepper"].materials["Coat"],
            self.models["maple"].materials["Coat"],
        )
        self.assertEqual(profiles(self.spec)["pepper"]["shape"], {})

    def test_accessory(self):
        m = self.models["reader"]
        pr = m.parts[-1]
        attr = pr["attributes"]
        self.assertTrue(np.all(m.get(attr["JOINTS_0"])[:, 0] == m.joints.index("Head")))
        self.assertEqual(len(m.mesh["weights"]), 56)
        self.assertGreater(np.max(np.abs(m.pose("walk", 0.24)[1])), 0.0)
        self.assertEqual(len(m.materials), 24)

    def test_errors(self):
        for row in [
            dict(extends="loop"),
            dict(base="Cat", shape={"ears": 3}),
            dict(base="Human", colors={"Hat": "#000000"}),
            dict(base="Cat", colors={"Coat": "xyz"}),
        ]:
            with self.assertRaises(ValueError):
                build({"profiles": {"loop": row}})
        s = copy.deepcopy(self.spec)
        s["actors"].append(dict(profile="pepper", action="listen"))
        with self.assertRaises(ValueError):
            build(s)


if __name__ == "__main__":
    unittest.main()
