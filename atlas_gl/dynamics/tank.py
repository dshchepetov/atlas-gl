"""An orthographic view of the baked SPH cloud. No particle advection in the renderer."""

import numpy as np
from network import check
from stage import rgb


class Liquid:
    def __init__(self, path, frames, fps):
        from stage import ROOT

        check(path.is_relative_to(ROOT / "output") and path.suffix == ".npz", "Private SPH archive")
        with np.load(path, allow_pickle=False) as data:
            self.size = float(data["spacing"])
            self.cloud = data["points"]
            check(
                str(data["solver"]) == "Genesis SPH"
                and int(data["fps"]) == fps
                and 0.02 <= self.size <= 0.05
                and self.cloud.ndim == 3
                and self.cloud.shape[2] == 3
                and self.cloud.shape[0] == frames
                and 50 <= self.cloud.shape[1] <= 6000
                and np.isfinite(self.cloud).all()
                and (self.cloud.min((0, 1)) >= [-0.421, -0.101, -0.001]).all()
                and (self.cloud.max((0, 1)) <= [0.421, 0.101, 1.051]).all(),
                "SPH bounds or timing mismatch",
            )

    def sample(self, i, s):
        pts = self.cloud[i]
        xy = pts[:, [0, 2]] * [1100, -1100] + [540, 1410]
        if s:
            self.draw(s, xy)
        marks = {
            "mass": xy.mean(0),
            "front": [xy[:, 0].max(), 1410.0],
            "crest": [540.0, xy[:, 1].min()],
        }
        marks.update({f"drop{k}": q for k, q in enumerate(xy[:: max(1, len(xy) // 9)])})
        return marks

    def draw(self, s, xy):
        import cv2

        s.wash(0, 0, -1600, 1080, 1920, "132541", "204A58")
        s.disc(540, 1480, -1300, 620, 64, "11243A")
        for x in (100, 852):
            s.rect(x, 1452, -700, 128, 56, "112233", 15)
            s.rect(x + 8, 1460, -699, 112, 29, "486176", 9)
        for z, margin, col in [
            (-800, 33, "091B31"),
            (-790, 27, "7596A8"),
            (-780, 21, "C9E6E7"),
            (-770, 16, "5491A5"),
            (-760, 8, "244459"),
        ]:
            s.rect(
                78 - margin, 255 - margin, z, 924 + margin * 2, 1155 + margin * 2, col, 32 + margin
            )
        s.wash(78, 255, -702, 924, 1155, "204159", "376A78")
        for i in range(1, 21):
            y = 1410 - i * 55
            s.rect(96, y, -202, 48 if i % 5 == 0 else 21, 3, "B1D7D8", 1)
            if i % 5 == 0:
                s.rect(162, y, -205, 822, 1, "497488")
        # Orthographic particle splats create a continuous refracting boundary.
        # Integrate through depth and illuminate the front gradient of the field.
        field = np.zeros((386, 309), np.float32)
        coords = (xy - [78, 255]) / 3
        ix, iy = np.floor(coords).astype(int).T
        a, b = (coords - np.floor(coords)).T
        for dx, wx in enumerate((1 - a, a)):
            for dy, wy in enumerate((1 - b, b)):
                np.add.at(field, ((iy + dy).clip(0, 385), (ix + dx).clip(0, 308)), wx * wy)
        sigma = self.size * 1100 / 3 * 0.71
        d = cv2.GaussianBlur(field, (0, 0), sigma) * sigma * sigma * 6.28
        yy, xx = np.mgrid[0:386, 0:309]
        ramp = np.clip((d - 0.18) / 0.23, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        gy, gx = np.gradient(d)
        edge = np.exp(-(((d - 1.6) / 1.25) ** 2))
        sky = np.clip((gx + gy) * 3.2, 0, 1) * edge
        rim = np.exp(-(((d - 0.51) / 0.28) ** 2))
        glint = np.clip(gy * 3, 0, 1) * edge
        depth = np.clip((yy - 85) / 275, 0, 1)
        water = rgb("09517B") + (1 - depth)[..., None] * [0.02, 0.27, 0.25]
        water += np.exp(-d / 4.0)[..., None] * [0.03, 0.22, 0.21]
        water += ((0.31 * rim + 0.50 * sky + 0.44 * glint)[..., None]) * [0.94, 0.97, 0.88]
        water += np.sin(yy * 0.083 + xx * 0.032 + 1.5 * d)[..., None] * [0.008, 0.026, 0.032]
        bg = rgb("204159") + (yy / 385)[..., None] * (rgb("376A78") - rgb("204159"))
        color = bg * (1 - ramp[..., None]) + water * ramp[..., None]
        s.surface(
            np.stack((78 + xx * 3, 255 + yy * 3, -500 + np.minimum(d * 80, 420)), axis=2),
            color,
            closed=False,
            shade=False,
        )
        for x in (84, 986):
            s.rect(x, 269, 350, 8, 1128, "8DB8C6", 4)
            s.rect(x, 294, 351, 7, 233, "DAFFFF", 3)
        for y in (235, 1419):
            s.rect(47, y, 360, 987, 22, "143247", 9)
            s.rect(48, y + 3, 361, 984, 10, "94B6C2", 5)
            for x in (68, 1010):
                s.disc(x, y + 11, 365, 13, 13, "142D3B")
                s.disc(x, y + 10, 366, 9, 9, "F5B456")
