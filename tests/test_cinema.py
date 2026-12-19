"""Numerical checks with metre fixtures. No GL context or network needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas_gl"))
from unittest.mock import patch

import direction as direct
import numpy as np
from contracts import ROOT
from direction import find, resolve
from staging import epochs
from survey import column, nearest, profile


class Geometry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.surface = self.folder / "surface.npz"
        np.savez(
            self.surface, v=[[-20.0, -20.0, 0], [20.0, -20.0, 0], [0.0, 20.0, 0]], f=[[0, 1, 2]]
        )
        self.route = np.array([[x, 0.0, 0.5] for x in range(-6, 7)], float)
        self.group = dict(
            count=6, files=2, size_m=[1.0, 1.0, 2.0], lane_m=1.6, spacing_m=3.0, source="fixture"
        )

    def test_slope_and_occlusion(self):
        p = profile([[0, 0, 50], [30, 40, 55], [60, 80, 54]])
        self.assertEqual(
            (p["climb_m"], p["descent_m"], p["net_pct"], p["steepest_pct"]), (5.0, 1.0, 4.0, 10.0)
        )
        with np.load(self.surface) as data:
            self.assertAlmostEqual(nearest([0, 0, 2], [0, 0, -1], data["v"], data["f"]), 2.0)
            self.assertIsNone(nearest([0, 0, 2], [0, 0, 1], data["v"], data["f"]))
        self.assertRaises(ValueError, profile, [[0, 0, 1], [0, 0, 2]])

    def test_lanes_ship_support_and_queue(self):
        for kind, subject, ground in [
            ("fleet", "ship", "water"),
            ("army", "army", "terrain"),
            ("caravan", "envoy", "terrain"),
        ]:
            g = dict(self.group, kind=kind)
            obj = dict(kind=ground, mesh=str(self.surface))
            poses, info = column(self.route, g, [obj], subject)
            self.assertEqual(len(poses(0)), 2)
            self.assertEqual(info["peak"], 6)
            m = poses(0.75)
            self.assertTrue(np.allclose(m[:, 2, 3], 0))
            self.assertTrue(np.allclose(m[::2, 0, 3], [3, 0, -3]))
            self.assertTrue(np.allclose(m[:, 1, 3], [-0.8, 0.8] * 3))
            self.assertTrue(np.allclose(np.linalg.det(m[:, :3, :3]), 1))
            self.assertRaises(
                ValueError, column, self.route, g, [obj], subject, [[0, 0, 0], [0, 2, 0]]
            )
            self.assertRaises(ValueError, column, self.route, g, [], subject)
            self.assertRaises(
                ValueError, column, self.route, dict(g, spacing_m=0.5), [obj], subject
            )
        self.assertRaises(
            ValueError,
            column,
            self.route,
            dict(self.group, kind="fleet"),
            [dict(kind="terrain", mesh=str(self.surface))],
            "ship",
        )

    def test_matching_snapshots(self):
        self.assertEqual(next(find("Vipiteno"))["site"], "sterzing")
        self.assertFalse(list(find("Vipiteno", 1600)))
        folder = self.folder / "temple"
        folder.mkdir()
        (folder / "site.json").write_text(
            json.dumps(
                dict(
                    site="temple",
                    aliases=["Ancient gate"],
                    era="Early",
                    rights="verified",
                    source="fixture",
                    precision="approximate",
                    years=[100, 200],
                    snapshots=[100, 200],
                )
            )
        )
        with patch.object(direct, "LIBRARY", self.folder):
            self.assertEqual(next(find("ancient", 100))["site"], "temple")
            self.assertFalse(list(find("gate", 150)))
        spec = direct.read("examples/gate.json")
        self.assertEqual(resolve(spec)[0], "examples/village/site.json")
        self.assertRaises(ValueError, resolve, dict(spec, era="XX"))
        self.assertRaises(ValueError, resolve, dict(spec, rights="verified"))

    def test_dual_pass_and_epoch_evidence(self):
        layers = [
            dict(kind="date", text=str(1854 + 30 * i), out=3 * i + 3, **{"in": 3 * i})
            for i in [0, 1]
        ]
        states = [
            dict(order=1854, at=0, show=[], date="1854", source="early"),
            dict(order=1884, at=3, show=["top"], date="1884", source="complete"),
        ]
        spec = dict(fps=30, seconds=6, layers=layers)
        select = epochs(states, spec, {"top"})
        self.assertEqual(select(2.97), [])
        for t in (2.995, 3, 3.005):
            self.assertEqual(select(t), ["top"])
        self.assertRaises(ValueError, epochs, states, spec, {"other"})
        self.assertRaises(
            ValueError, epochs, [states[0], dict(states[1], source="")], spec, {"top"}
        )

    def test_preserve_lenses_and_scale(self):
        m = dict(
            site="study-site",
            era="test",
            rights="demo",
            units="m",
            source="fixture",
            license="test",
            precision="approximate",
            anchor=[11, 46],
            anchor_source="test",
            approach_m=[2, 30],
            objects=[
                dict(kind=k, mesh="fixture", texture="unused", source="lab", license="test")
                for k in ("terrain", "structure")
            ],
        )
        p = self.folder / m["site"]
        p.mkdir()
        (p / "site.json").write_text(json.dumps(m))
        path = p / "street.npy"
        np.save(path, np.array([[x, 0, 0] for x in range(70)]))
        for aspect in ("16:9", "9:16"):
            shared = dict(
                source="fixture",
                format=aspect,
                rights="demo",
                era="test",
                fps=30,
                lang="en",
                seconds=3,
            )
            detail = dict(
                level="diorama",
                site=m["site"],
                precision=m["precision"],
                reason="inside",
                before="Outside street",
                after="Inside gate",
            )
            d = dict(
                shared,
                world=str(p / "site.json"),
                spatial=detail,
                layers=[dict(kind="route", path3d=str(path))],
            )
            t = dict(shared, spatial=dict(detail, level="terrain", reason="grade"))
            rows = direct.fly([dict(shared), t, d])
            self.assertEqual([r["cinema"]["flight"]["index"] for r in rows], [0, 1, 2])
            self.assertEqual(rows[1]["camera"][-1][-1], -90.0)
            direct.verify_flight(d, {})
            stale = dict(d, cinema={"flight": dict(d["cinema"]["flight"], revision="bad")})
            self.assertRaises(ValueError, direct.verify_flight, stale, {})
            self.assertEqual(rows[2]["camera"][-1][0], 3.0)
            self.assertTrue(all(r["format"] == aspect for r in rows))
            self.assertRaises(ValueError, direct.fly, [shared, t, dict(d, era="wrong")])

    def test_impact_requires_replay(self):
        from unittest.mock import patch

        from staging import impact

        effect = {
            "source": "simulation",
            "control": "miss",
            "payoff": "collapse",
            "solve": {"kind": "cascade", "start": 0, "frames": 2, "bodies": []},
            "parts": {"A": "stone"},
        }
        first = np.array([[[0, 0, 0, 0, 0, 0, 1]], [[2, 0, 0, 0, 0, 0, -1]]], float)
        proof = dict(objects=["A"])
        with patch("physics.compute", side_effect=[(dict(proof), first), (dict(proof), first + 1)]):
            self.assertRaises(ValueError, impact, effect, 30, 1)
        with patch("physics.compute", return_value=(proof, first)):
            at, stats = impact(effect, 30, 1)
            self.assertTrue(stats["replayed"])
            self.assertAlmostEqual(at(0.5 / 30)["stone"][0, 0, 3], 1.0)


if __name__ == "__main__":
    unittest.main()
