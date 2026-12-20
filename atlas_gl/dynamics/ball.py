"""Play and measure a Newton free-body track in the same space as the actor."""

import numpy as np
from network import check
from scipy.spatial.transform import Rotation
from stage import ROOT


class Roll:
    def __init__(self, path, frames, fps):
        path = (ROOT / path).resolve()
        check(
            path.is_relative_to(ROOT / "output") and path.suffix == ".npz", "Private ball archive"
        )
        with np.load(path, allow_pickle=False) as d:
            c, q, t = d["center"], d["quat"], d["tip"]
            self.r = float(d["radius"])
            check(
                str(d["solver"]) == "Newton XPBD"
                and int(d["fps"]) == fps
                and c.shape == t.shape == (frames, 3)
                and q.shape == (frames, 4)
                and 25 <= self.r <= 110
                and np.isfinite(c).all()
                and np.isfinite(t).all()
                and np.allclose(np.linalg.norm(q, axis=1), 1, atol=0.0002)
                and np.ptp(c[:, 1]) < 1.0
                and np.ptp(c[:, 0]) > 50,
                "Invalid tabletop simulation",
            )
            gap = np.linalg.norm(c - t, axis=1) - 12 - self.r
            check(-0.65 < gap.min() < 1 and gap[0] > 2 and gap[-1] > 10, "Check fingertip contact")
            self.xyz, self.tip, self.fps = c, t, fps
            # From the solver's right/away/up frame to Atlas right/down/toward.
            A = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]])
            self.matrices = A @ Rotation.from_quat(q).as_matrix() @ A.T

    def sample(self, time, pose, s):
        i = round(time * self.fps)
        arm = pose["hands"][1]
        tip = arm["w"] + arm["basis"] @ arm["paths"][0][-1]
        check(np.linalg.norm(tip - self.tip[i]) < 0.01, "Rebake the changed hand trajectory")
        c = self.xyz[i]
        if s:
            x, y, z = c
            r = self.r
            left = self.xyz[0, 0] - r - 12
            top = self.xyz[0, 1] + r
            for leg in (left + 43, left + 1160):
                s.rect(leg, top + 41, 260, 62, 1236, "56392E", 11)
                s.rect(leg + 5, top + 46, 261, 40, 1223, "965539", 8)
            s.rect(left - 4, top - 5, 323, 1790, 74, "56342A", 14)
            s.rect(left, top - 2, 324, 1782, 62, "AD5B37", 11)
            s.rect(left, top - 2, 325, 1782, 25, "E99C56", 9)
            s.rect(left + 5, top + 1, 326, 1770, 7, "FFD78C", 3)
            s.disc(x + 9, top + 1, 330, r * 0.81, 7, "955335")
            # Two ivory inlays rotate with the rigid body. Highlights stay in world space.
            s.transform(c, self.matrices[i])
            s.ball([0, 0, 0], r, "DA412F", 38, 64)
            for k in (-1, 1):
                u = np.linspace(0.19 * k - 0.06, 0.19 * k + 0.06, 5)[:, None]
                a = np.arange(80) * np.pi / 40
                verts = np.stack(
                    (np.cos(u) * np.cos(a), np.sin(u) * np.ones_like(a), np.cos(u) * np.sin(a)),
                    axis=2,
                )
                s.surface(verts * (r + 0.75), "FFDF8D", 38)
            s.transform()
            s.disc(x - 0.35 * r, y - 0.5 * r, z + 0.87 * r, r * 0.12, r * 0.07, "FFF5CF")
        return {"ball": c[:2], "pad": tip[:2], "stripe": (c + self.matrices[i][:, 0] * self.r)[:2]}
