"""Motion-driven cushion loads, hand shadows and free page edges for Atlas GL."""

from actor_response import inertia, response
from boris_model import np
from cat_surface import ramp
from dad_motion import INDEX, PIVOT
from dad_sculpt import M
from runtime import require


def patch_distance(x, z, cx, cz, rx, rz):
    return ((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2


class Paper:
    """Three sheet modes per board, flexing from fixed roots in book space."""

    def __init__(self, book, edge, depth):
        self.edge = edge
        anchors = np.array([[s * 0.9 * edge, 65, depth] for s in (-1, 1) for _ in range(3)]) * M
        delta = inertia(book, anchors, [4.6, 5.4, 6.6] * 2, [0.027] * 6) / M
        self.drive = (delta[:, :, 1] * 0.83 + delta[:, :, 2] * 0.94).reshape(-1, 2, 3)
        self.bow = response(np.maximum(abs(self.drive) - 0.135, 0.0), 6.2, 0.53)

    def bend(self, i, p, sign, layer):
        d = self.drive[i, int(sign > 0), layer]
        x = (abs(p[:, 0]) / M - 2.0) / (self.edge - 3.6)
        height = ramp(p[:, 1] / M, 54.0, 65.4)
        weight = ramp(x, 0.0, 0.22) * height
        lift = (1.0 - 0.21 * layer) * min(12.0, self.bow[i, int(sign > 0), layer] * 14.5)
        # Lift the outboard corners first and shorten the exposed chord as
        # the sheet bows. The inner end stays below the reader's mouth.
        p[:, 1] += M * weight * (0.5 + lift) * (0.08 + 0.92 * np.sin(2.2 * x * x) ** 2)
        p[:, 2] += M * weight * (0.88 + 0.34 * layer) * np.tanh(d * 0.81)
        # Absorb some of the bow in chord shortening at the fore edge.
        p[:, 0] -= M * sign * height * x * x * lift * lift / (self.edge * 1.14)


class Upholstery:
    """A pressure distribution per contact, with delayed foam recovery."""

    def __init__(self, m, arrival, arm, arm_top):
        self.arm, self.top = arm, arm_top

        def at(bone, shift=(0.0, 0.0, 0.0)):
            k = INDEX[bone]
            return (m[:, k] @ np.r_[PIVOT[k] + shift, 1.0])[:, :3]

        number = len(m)
        t = np.arange(number)
        self.hips = response(np.stack((at("Thigh_R"), at("Thigh_L")), axis=1), 3.7)
        self.scapula = response(np.stack((at("Upper_R"), at("Upper_L")), axis=1), 3.2)
        self.elbow = response(np.stack((at("Elbow_R"), at("Elbow_L")), axis=1), 5.0)
        load = np.clip(0.018 + (0.572 - self.hips[:, :, 1]) * 0.64, 0.009, 0.030)
        self.depth = response(load, 3.8, 0.66)
        self.lean = response(np.clip(0.051 - 0.36 * self.scapula[:, :, 2], 0.004, 0.081), 3.7, 0.67)
        right, left = self.elbow.transpose(1, 0, 2)
        # Pressure appears only inside the reach envelope of the padded corner.
        force = np.c_[
            ramp(0.102 - right[:, 0], 0.0, 0.050) * ramp(arm_top + 0.066 - right[:, 1], 0.0, 0.135),
            ramp(left[:, 0] - 0.67, 0.0, 0.04) * ramp(arm_top + 0.092 - left[:, 1], 0.0, 0.052),
        ]
        self.contact = response(force * 0.023, 5.2, 0.69)
        delta = t - arrival
        load = (delta >= 0) * (0.012 + 0.006 * np.exp(-((delta / 7.0) ** 2)))
        self.cat_depth = np.maximum(0.0, response(load, 4.7, 0.55))
        self.hand = np.stack(
            [
                at(name + suffix)
                for suffix in ("_L", "_R")
                for name in ("IndexTip", "MiddleTip", "RingTip", "LittleTip", "ThumbTip")
            ],
            axis=1,
        )

    def deform(self, i, p, name, center=None):
        x, y, z = p.T
        if name == "back":
            press = np.zeros(len(x))
            for v, depth in zip(self.scapula[i], self.lean[i]):
                d = patch_distance(x, y, v[0], v[1] - 0.073, 0.208, 0.25)
                press += depth * np.exp(-1.25 * d)
            z -= ramp(z, -0.264, -0.118) * press
        elif name == "seat":
            press = np.zeros(len(x))
            for v, depth in zip(self.hips[i], self.depth[i]):
                d = patch_distance(x, z, v[0], v[2], 0.184, 0.218)
                press += depth * (np.exp(-1.33 * d) - 0.21 * np.exp(-(((d - 2.1) / 0.92) ** 2)))
            y -= ramp(y, 0.329, 0.461) * press
            z += 0.25 * press * ramp(z, -0.08, 0.114)
        elif name == "arm":
            k = int(center != self.arm)
            q = self.elbow[i, k]
            d = patch_distance(x, z, q[0], q[2], 0.128, 0.128)
            press = self.contact[i, k] * np.exp(-d)
            if k == 0:
                # The full contact patch follows one datum. The bevel and the
                # piping receive a smaller displacement than the central foam.
                press += self.cat_depth[i] * (1.0 - 0.33 * ramp(abs(z - 0.065), 0.305, 0.448))
            y -= press * ramp(y, self.top - 0.18, self.top - 0.006)
        else:
            raise ValueError(name)


class Props:
    def __init__(self, cast, root, tags, arrival, arm, arm_top, edge, grip, clip="reading"):
        self.parts = [(tag, start, cast.vertices[start:end].copy()) for tag, start, end in tags]
        self.paper = Paper(cast.book, edge, grip)
        self.foam = Upholstery(root @ cast.dad[clip], arrival, arm, arm_top)
        require(
            len(self.parts) > 0 and np.isfinite(self.paper.drive).all(), "Missing prop surfaces"
        )

    def frame(self, i):
        for tag, start, base in self.parts:
            block = base.copy()
            if tag[0] == "page":
                self.paper.bend(i, block[:, :3], *tag[1:])
            else:
                self.foam.deform(i, block[:, :3], *tag)
            yield start, block
