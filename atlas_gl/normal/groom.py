"""Per-profile grooms. Each rendered lock has its own chain of constrained particles."""

from functools import lru_cache
from math import ceil

import numpy as np
import styles
from scipy.interpolate import PchipInterpolator
from stage import circle, curve, norm, rgb

# Centreline, widths, base pigment, ink group, highlights, depth, flexibility.
# Order the two tracked locks first. Their endpoints are used in actor.marks.
LOCKS = [
    (
        [
            (-122, -211, 85),
            (-41, -238, 97),
            (46, -249, 110),
            (128, -205, 110),
            (199, -181, 105),
            (251, -204, 88),
            (262, -245, 75),
        ],
        [46, 76, 72, 61, 44, 19, 0.35],
        "7B4227",
        4,
        0.82,
        1.18,
        1.05,
    ),
    (
        [
            (-146, -192, 112),
            (-103, -212, 160),
            (-47, -216, 170),
            (6, -197, 183),
            (23, -168, 189),
            (1, -130, 194),
        ],
        [13, 39, 44, 36, 21, 0.35],
        "784027",
        5,
        1.1,
        0.94,
        0.79,
    ),
    (
        [
            (-181, -146, 27),
            (-152, -206, 56),
            (-97, -245, 69),
            (-51, -288, 73),
            (-7, -321, 61),
            (5, -367, 26),
        ],
        [38, 76, 69, 44, 24, 0.45],
        "7D4329",
        3,
        0.7,
        1.37,
        0.96,
    ),
    (
        [(-110, -242, 104), (-94, -288, 96), (-42, -318, 84), (-14, -338, 46)],
        [15, 11, 6, 0.35],
        "783F26",
        3,
        0.7,
        0.73,
        1.03,
    ),
    (
        [(-157, -159, 57), (-205, -203, 64), (-243, -201, 65), (-260, -186, 66)],
        [39, 19, 10, 0.4],
        "6E3923",
        3,
        0.7,
        0.78,
        0.62,
    ),
    (
        [(-154, -186, 71), (-209, -229, 72), (-222, -267, 77), (-209, -296, 78)],
        [44, 19, 8, 0.35],
        "79402A",
        3,
        0.7,
        0.78,
        0.71,
    ),
    (
        [(-50, -218, 48), (49, -260, 57), (116, -284, 44), (176, -272, 47), (211, -238, 46)],
        [64, 56, 42, 20, 0.3],
        "773C23",
        3,
        0.7,
        0.78,
        0.87,
    ),
    (
        [(0, -264, 67), (80, -297, 71), (143, -301, 59), (187, -268, 53)],
        [27, 11, 4, 0.32],
        "894927",
        3,
        0.7,
        0.78,
        1.09,
    ),
    (
        [(61, -222, 132), (126, -185, 151), (187, -160, 135), (234, -168, 109), (265, -205, 91)],
        [33, 37, 22, 10, 0.4],
        "743A22",
        4,
        0.36,
        0.78,
        1.17,
    ),
    (
        [(139, -223, 142), (190, -196, 139), (232, -209, 120), (247, -238, 110)],
        [8, 6, 3, 0.4],
        "A05934",
        4,
        0.69,
        0.78,
        1.11,
    ),
    (
        [(-92, -204, 192), (-57, -201, 207), (-13, -185, 208), (6, -162, 201), (2, -145, 194)],
        [4, 10, 9, 5, 0.35],
        "88492B",
        5,
        0.77,
        0.57,
        0.85,
    ),
]
for m in (-1, 1):
    LOCKS.extend(
        [
            (
                [(161 * m, -191, -43), (193 * m, -131, 4), (184 * m, -64, 51), (182 * m, 6, 57)],
                [53, 52, 27, 0.3],
                "683522",
                3,
                0.7,
                1.48,
                0.24,
            ),
            (
                [
                    (154 * m, -101, -85),
                    (196 * m, 46, -101),
                    (178 * m, 101, -86),
                    (155 * m, 129, -58),
                ],
                [42, 31, 17, 0.4],
                "532C20",
                3,
                0.7,
                0.78,
                0.50,
            ),
            (
                [(161 * m, -85, -91), (202 * m, 46, -74), (206 * m, 99, -75)],
                [28, 17, 0.4],
                "60301F",
                3,
                0.7,
                0.78,
                0.45,
            ),
        ]
    )

RATE, NODES = 120, 9
ARC = np.linspace(0, 1, NODES)[None, :, None]


def constrain(displacement, geometry=None):
    """Project adjacent particles back to their cut length, root first."""
    guides, lengths = (GUIDES, REST_LENGTH) if geometry is None else geometry
    path = guides + displacement
    path[:, 0] = guides[:, 0]
    for j in range(1, NODES):
        prev = path[:, j - 1]
        path[:, j] = prev + norm(path[:, j] - prev) * lengths[:, j - 1]
    return path - guides


class Springs:
    """Bake once per take. Sampling and camera cuts never advance the solver."""

    def __init__(self, transform, duration, strength=1, style="quiff"):
        model = groom(style)
        self.geometry = model.guides, model.lengths
        flex = model.flex
        count = ceil(duration * RATE) + 1
        self.values = np.zeros((count, *model.guides.shape))
        if not strength:
            return
        x = self.values[0]
        velocity = np.zeros_like(x)
        prev = None
        last_speed = None
        # The reference groom is the equilibrium shape under gravity, upright.
        # Short sideburns are stiff. The crest and forelock have heavier ends.
        gravity = np.array([0.0, 2150.0, 0.0])
        omega = 14.0 / np.sqrt(flex) + 36.0 * (1.0 - ARC) ** 2
        drag = 10.4 + 22.0 * (1.0 - ARC) ** 2 + 5.0 * (1.0 - flex)
        limit = 52.0 * flex * ARC**1.55
        response = 1.28 * ARC**1.36 * flex**0.5 * strength
        for i in range(count):
            center, rotation, wind = transform(i / RATE)
            world = model.guides @ rotation.T + center
            if prev is not None:
                speed = (world - prev) * RATE
                accel = (speed - last_speed) * RATE if last_speed is not None else 0.0
                last_speed = speed
                air = np.array([wind * 10500.0, -abs(wind) * 2300.0, 0.0])
                force = ((gravity + air - accel) @ rotation - gravity) * response
                # Elastic bending is relative to the authored curl. Connected
                # particles exchange transverse force, including at the tip.
                delta = np.diff(x, axis=1) * 1350.0
                force[:, :-1] += delta
                force[:, 1:] -= delta
                velocity += (force - omega**2 * x - drag * velocity) / RATE
                guess = x + velocity / RATE
                guess *= np.minimum(
                    1, limit / np.maximum(np.linalg.norm(guess, axis=2, keepdims=True), 1.0e-10)
                )
                nxt = constrain(guess, self.geometry)
                nxt[np.abs(nxt) < 1.0e-11] = 0.0
                velocity = (nxt - x) * RATE
                x = self.values[i] = nxt
            prev = world

    def at(self, t):
        i = min(len(self.values) - 1, max(0, t * RATE))
        k = int(i)
        if i == k:
            return self.values[k]
        return constrain(
            self.values[k] + (i - k) * (self.values[k + 1] - self.values[k]), self.geometry
        )


# Interpolate displacement, retaining the exact drawn rest profile and pinned
# root. The same spline controls the ridges, ink and shine on each lock.
WEIGHTS = curve(np.eye(NODES), 44)


def lock(s, line, r, tint, group, shine, depth):
    u = np.linspace(0, 1, len(line))[:, None]
    tangent = norm(np.gradient(line, axis=0))
    across = norm(np.cross(tangent, [0.0, 0.0, 1.0]))
    outward = np.cross(across, tangent)
    x, y = circle(60)
    p = line[:, None] + r[:, :, None] * (
        across[:, None] * x[None, :, None] + outward[:, None] * y[None, :, None] * depth
    )
    # Brush marks vary along each lock and fade before the silhouette.
    gloss = np.exp(-(((u - 0.56) / 0.24) ** 4))
    flow = x + 0.15 * np.sin(5.1 * u + 0.27)
    band = np.exp(-(((flow - 0.27) / 0.19) ** 4)) * gloss
    strokes = np.exp(-(((flow - 0.57) / 0.042) ** 2)) * np.sin(np.pi * u) ** 3
    strokes += np.exp(-(((flow + 0.47) / 0.047) ** 2)) * gloss * 0.43
    shade = 0.90 + 0.10 * y + 0.045 * x - 0.12 * np.exp(-(((flow + 0.73) / 0.13) ** 2))
    c = rgb(tint) * shade[:, :, None] + (shine * (0.57 * band + strokes))[:, :, None] * [
        0.21,
        0.145,
        0.084,
    ]
    s.surface(p, c, group)


class Model:
    def __init__(self, locks):
        self.locks = locks
        self.guides = np.stack([curve(row[0], NODES) for row in locks])
        self.flex = np.array([row[-1] for row in locks])[:, None, None]
        self.lengths = np.linalg.norm(np.diff(self.guides, axis=1), axis=2, keepdims=True)
        self.lines = np.stack([curve(row[0], 44) for row in locks])
        self.radii = [
            PchipInterpolator(np.linspace(0, 1, len(row[1])), row[1])(np.linspace(0, 1, 44))[
                :, None
            ]
            for row in locks
        ]


@lru_cache(maxsize=3)
def groom(name):
    return Model({"quiff": lambda: LOCKS, "tousled": styles.tousled, "bun": styles.bun}[name]())


# Old studies also import the original guide arrays for measurements.
_base = groom("quiff")
GUIDES, REST_LENGTH, FLEX = _base.guides, _base.lengths, _base.flex
LINES, RADII = _base.lines, _base.radii


def draw(s, motion, style="quiff"):
    styles.cap(s, style)
    model = groom(style)
    lines = model.lines + WEIGHTS @ motion
    for i, (_, _, tint, group, shine, depth, _) in enumerate(model.locks):
        lock(s, lines[i], model.radii[i], tint, group, shine, depth)
