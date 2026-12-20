"""Two fitted cloth surfaces with shared Newton motion and a compliant gap.

The coat is a closed, lined mesh. The underlayer has its own plaid grain,
slides under the knit and joins the sleeve caps at the cotton armholes.
"""

import numpy as np
from actor_response import response
from cat_surface import ramp
from dad_sculpt import M
from runtime import require


def lined_mesh(tri, count):
    """Join every free edge (armholes, waist and neckline) to its lining."""
    a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    boundary = ~np.isin(a * count + b, b * count + a)
    u, v = a[boundary], b[boundary]
    side = np.column_stack((v, u, u + count, v, u + count, v + count)).reshape(-1, 3)
    return np.vstack((tri, tri[:, ::-1] + count, side))


def arm_contact(grid):
    # Estimate pressure on wool from the moving inside forearm in thorax
    # coordinates. The two sides act independently even with a rigid prop.
    p = grid[:, 15:28, ::4]
    x, y, z = p.transpose(3, 0, 1, 2)
    distance = np.hypot(abs(x) / 98.0, (z - 6.0) / 88.0) - 1.0
    pressure = ramp(0.119 - distance, 0.0, 0.14) * ramp(y, 231, 275) * (1 - ramp(y, 333, 357))
    return np.max(pressure, axis=(1, 2))


class Layers:
    def __init__(self, cast, suit, torso, distance, cues):
        self.offset = len(cast.vertices)
        self.count = suit.body.size
        self.tissue = cast.tissue
        vi = suit.body + suit.offset["Vest"]
        guide = cast.vertices[vi.ravel()].copy()
        p = guide[:, :3].astype(float) / M + suit.shift.reshape(-1, 3)
        x, y, z = p.T
        # The opening tracks the inside of the turned V binding. It is
        # genuinely open so the cotton beneath can show through it.
        tri = (torso - suit.offset["Vest"]).astype(int)
        cx, cy, cz = p[tri].mean(axis=1).T
        half = np.interp(cy, [314, 326, 348, 366, 390], [0.0, 9.0, 26.0, 37.0, 47.0])
        tri = tri[~((cz > 0) & (abs(cx) < half))]
        tri[tri % 73 == 72] -= 72
        layer = lined_mesh(tri, self.count)
        self.tri = layer
        self.used = np.unique(tri)
        cast.faces = np.ascontiguousarray(np.r_[cast.faces, layer.ravel() + self.offset], "u4")
        wool = suit.layout["Vest"].copy()
        wool[:, :3] = p * M
        self.wool = np.vstack((wool, wool))
        tc = np.column_stack((distance.ravel(), y))
        cast.tc = np.ascontiguousarray(np.vstack((cast.tc, tc, tc)), "f4")
        cast.vertices = np.vstack((cast.vertices, self.wool))
        # The formerly capped torso is now the continuous shirt. Keep the
        # existing lapels and collar, drop the old V-shaped painted inset.
        cast.vertices[vi, 17] = 16
        suit.layout["Vest"][:, 17] = 16
        angle = np.arctan2(x, z - 5.0)
        cast.tc[vi.ravel()] = np.column_stack((angle * 4.05, (y + 0.18 * abs(x)) / 20.0))
        for ids in suit.sleeves:
            end = ids[0, 0] + suit.offset["Check"]
            start = end - 2 * 32 * 12
            require(np.all(cast.vertices[start:end, 17] == 16), "Collar and placket layout")
            faces = cast.faces.reshape(-1, 3)
            cast.faces = faces[~((faces >= start) & (faces < start + 32 * 12)).any(axis=1)].ravel()
        # Separate surface normals and masks for frictional slip over the
        # ribcage and inertial soft tissue. Back displacement flattens into
        # the upholstery. The hem inherits the pelvis.
        n = np.c_[x, 0.64 * np.maximum(y - 346, 0.0), z - 5.0]
        self.radial = n / np.linalg.norm(n, axis=1, keepdims=True).clip(min=1.0)
        self.belly = np.exp(-(((y - 264) / 46.0) ** 2)) * ramp(z, 8, 79) * ramp(y, 218, 238)
        self.free = ramp(y, 219, 251) * (1.0 - ramp(y, 314, 343))
        self.back = ramp(-z, 28, 66) * ramp(y, 230, 301)
        self.press = np.array(
            [
                np.exp(
                    -(((x - s * 93) / 25.0) ** 2) - ((y - 292) / 38.0) ** 2 - ((z - 25) / 49.0) ** 2
                )
                for s in (1, -1)
            ]
        )
        self.gap = 2.45 + 0.53 * self.free - 0.51 * np.exp(-((distance.ravel() / 8.0) ** 2))
        self.ease = np.sin(2.0 * angle + 0.104 * y) * self.free
        self.drape = response(
            np.stack((cues["inhale"], cues["reach"], cues["recoil"]), axis=1), 3.7, 0.74
        )
        self.lag = response(self.drape, 2.1, 0.78) - self.drape
        self.seam = 1.0 - ramp(distance.ravel(), 0.0, 8.0)

    def fit(self, i, guide, sleeves):
        outer = guide.reshape(-1, 3)
        air, reach, shock = self.drape[i]
        drift = self.tissue.belly[i] / M
        contact = arm_contact(sleeves) @ self.press
        outer += self.belly[:, None] * (drift + [0, 1.3 * air, 3.8 * air - 1.6 * shock])
        outer[:, 2] += self.back * (3.3 + 2.6 * shock - 2.2 * reach)
        outer += (
            self.radial * ((0.89 * air * self.free - 2.25 * contact + 1.01 * self.seam)[:, None])
        )
        # Slide tangentially then project the lining onto a finite minimum
        # gap from the occupied cotton surface, even on compressed folds.
        shift = self.lag[i]
        under = outer - self.radial * self.gap[:, None]
        under[:, 1] += self.free * (0.58 * self.ease + 1.2 * shift[0] - 1.9 * shift[1])
        under[:, 0] += self.free * 1.35 * shift[2]
        under += self.radial * (0.51 * self.ease - 0.6 * contact)[:, None]
        gap = np.sum((outer - under) * self.radial, axis=1)
        under -= self.radial * np.maximum(0.0, 1.95 - gap)[:, None]
        data = self.wool.copy()
        data[: self.count, :3] = M * outer
        data[self.count :, :3] = M * (outer - 1.52 * self.radial)
        guide[:] = under.reshape(guide.shape)
        return data
