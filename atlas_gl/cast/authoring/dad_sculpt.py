"""Dad. Studio sheet coordinates, upright Y and forward Z. All paths are 3D surfaces."""

import numpy as np
from cat_sculpt import unit
from cat_surface import adjacency, inspect_shell, ramp, soft_min
from scipy.interpolate import CubicSpline, PchipInterpolator
from skimage.measure import marching_cubes

M = 0.00225
# Pigment and contour group. Closely related surfaces share the same group.
SWATCH = {
    "Skin": ("f3c5a4", 10),
    "Cheek": ("efa986", 17),
    "Nose": ("f4b996", 11),
    "Ear": ("f0b694", 10),
    "Hair": ("794937", 12),
    "Moustache": ("774531", 13),
    "Line": ("43241e", 18),
    "Soft": ("905340", 18),
    "Ivory": ("fff6df", 18),
    "White": ("fffdf0", 18),
    "Tongue": ("d57a69", 18),
    "Vest": ("d9b685", 14),
    "Knit": ("ebcda2", 15),
    "Thread": ("996942", 18),
    "Check": ("c6c29d", 16),
    "Cuff": ("d5cda9", 19),
    "Pants": ("855540", 20),
    "Hem": ("754737", 21),
    "Slipper": ("b4ad75", 22),
    "Sole": ("68513c", 23),
    "Trim": ("ded3a0", 24),
    "Palm": ("f5c29d", 25),
    "Sisal": ("ebcd90", 26),
    "Wood": ("b26237", 27),
    "Pin": ("cfa05d", 18),
}
HEAD = [
    (396, 6, 9, 24),
    (400, 42, 49, 26),
    (413, 73, 75, 22),
    (435, 94, 93, 15),
    (462, 103, 103, 9),
    (488, 100, 103, 3),
    (520, 94, 97, 0),
    (548, 90, 88, -2),
    (571, 76, 73, -3),
    (590, 53, 52, -2),
    (600, 27, 26, -2),
    (603, 1, 1, -1),
]
VEST = [
    (201, 79, 63, 7),
    (205, 96, 79, 9),
    (220, 101, 88, 11),
    (241, 105, 95, 13),
    (268, 104, 96, 12),
    (301, 97, 87, 6),
    (344, 90, 77, 1),
    (366, 89, 69, -2),
    (382, 75, 58, -3),
    (393, 49, 47, 0),
    (398, 31, 34, 0),
]
ARM = [
    (209, 23, 22, 0),
    (224, 28, 28, 0),
    (248, 30, 30, 0),
    (278, 31, 31, 0),
    (298, 30, 30, 0),
    (327, 32, 31, 0),
    (355, 32, 31, 0),
    (373, 28, 26, 0),
    (387, 14, 14, 0),
    (390, 1, 1, 0),
]


def profile(rows):
    a = np.array(rows, float)
    return PchipInterpolator(a[:, 0], a[:, 1:], axis=0)


def front(rows):
    param = profile(rows)

    def depth(x, y):
        rx, rz, offset = np.moveaxis(param(np.clip(y, rows[0][0], rows[-1][0])), -1, 0)
        return offset + rz * np.sqrt(np.maximum(0.001, 1 - (x / rx) ** 2))

    return depth


face = front(HEAD)
torso = front(VEST)


def surface(p, flip=False):
    a = np.arange(np.prod(p.shape[:2])).reshape(p.shape[:2])
    ids = np.stack((a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]), axis=2).reshape(-1, 4)
    t = ids[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return p.reshape(-1, 3), t[:, ::-1] if flip else t


def loft(rows, cx=0, n=52, j=24):
    h = np.linspace(rows[0][0], rows[-1][0], j)[:, None]
    rx, rz, offset = np.moveaxis(profile(rows)(h), -1, 0)
    angle = np.linspace(-np.pi, np.pi, n + 1)
    x = cx(h) if callable(cx) else cx
    p = np.stack(
        np.broadcast_arrays(x + rx * np.sin(angle), h, offset + rz * np.cos(angle)), axis=-1
    )
    pos, tri = surface(p)
    # Close both caps. Duplicate the UV seam while aligning its normals on export.
    caps = []
    for i in range(1, n - 1):
        end = (j - 1) * (n + 1)
        caps.extend([(0, i, i + 1), (end, end + i + 1, end + i)])
    return pos, np.vstack((tri, caps))


def ball(center, radii, n=32, j=20):
    y = np.linspace(-1.568, 1.568, j)[:, None]
    t = np.linspace(-np.pi, np.pi, n + 1)
    p = np.stack(
        np.broadcast_arrays(np.cos(y) * np.sin(t), np.sin(y), np.cos(y) * np.cos(t)), axis=-1
    )
    return surface(p * radii + center)


def cord(points, width, n=24, rings=9):
    u = np.linspace(0, 1, n)
    path = CubicSpline(np.linspace(0, 1, len(points)), points)(u)
    tangent = unit(np.gradient(path, axis=0))
    axis = np.eye(3)[np.argmin(np.max(np.abs(tangent), axis=0))]
    a = unit(np.cross(tangent, axis))
    b = unit(np.cross(tangent, a))
    t = np.linspace(-np.pi, np.pi, rings + 1)[None, :, None]
    radius = np.interp(u, np.linspace(0, 1, len(width)), width)
    return surface(
        path[:, None] + radius[:, None, None] * (np.cos(t) * a[:, None] + np.sin(t) * b[:, None]),
        True,
    )


def ink(xy, width, depth=face, z=2.8, n=28):
    points = [[x, y, depth(x, y) + z] for x, y in xy]
    return cord(points, width, n)


def sheet(path1, path2, depth=torso, z=3.0, n=32):
    def curve(path):
        return CubicSpline(np.linspace(0, 1, len(path)), path)(np.linspace(0, 1, n))[:, None]

    t = np.linspace(0, 1, 12)[None, :, None]
    x, y = np.moveaxis(curve(path1) * (1 - t) + curve(path2) * t, -1, 0)
    p = np.stack([x, y, depth(x, y) + z], axis=-1)
    return surface(p, p[0, 0, 0] > p[0, -1, 0])


def patch(cx, cy, rx, ry, z):
    t = np.linspace(-1.565, 1.565, 45)[:, None]
    x, y = np.broadcast_arrays(cx + rx * np.sin(t), cy + ry * np.cos(t) * np.linspace(-1, 1, 13))
    return surface(np.stack([x, y, face(x, y) + z], axis=2), True)


def mix(a, b, x):
    return {a: 1 - x, b: x}


KNUCKLES = [(42, 51), (43, 53), (41, 50), (38, 45)]


def sculpt_hand(s, side):
    # A welded palm with four unequal fingers, interdigital webs and an opposed thumb.
    # Start with the palm facing the leg, thumb forward. Model in the hand frame.
    step = 1.18
    lo = np.array([-24, -73, -36])
    x, y, z = np.meshgrid(*(np.arange(a, b, step) for a, b in zip(lo, [34, 21, 49])), indexing="ij")

    def blob(px, py, pz, rx, ry, rz):
        return min(rx, ry, rz) * (
            np.sqrt(((x - px) / rx) ** 2 + ((y - py) / ry) ** 2 + ((z - pz) / rz) ** 2) - 1.0
        )

    def capsule(a, b, r):
        delta = np.array(b) - a
        f = np.clip(
            sum((v - u) * d for v, u, d in zip((x, y, z), a, delta)) / (delta @ delta), 0, 1
        )
        return np.sqrt(sum((v - u - d * f) ** 2 for v, u, d in zip((x, y, z), a, delta))) - r

    field = soft_min(blob(0, -16, 0, 15.2, 22, 25.4), blob(0, 3, 0, 15, 14, 18), 7.0)
    fingers = []
    for i, (cz, length) in enumerate(zip((18, 6, -6, -18), (57, 59, 55, 48))):
        tip = [-1.4, -length, cz * 1.23]
        fingers.append(capsule((0, -24, cz), tip, 5.78 if i < 3 else 5.2))
    field = soft_min(field, np.minimum.reduce(fingers), 4.8)
    field = soft_min(field, capsule((-4, -8, 15), (-12, -27, 34), 7.8), 5.0)
    p, t, _, _ = marching_cubes(field, level=0, allow_degenerate=False, spacing=(step,) * 3)
    p = p + lo
    adj = adjacency(p, t)
    for k in range(4):
        p += 0.48 * (adj @ p - p)
    x, y, z = p.T

    def distance(a, b):
        axis = np.subtract(b, a)
        along = np.clip((p - a) @ axis / (axis @ axis), 0.0, 1.0)
        return np.linalg.norm(p - a - along[:, None] * axis, axis=1)

    thumb = ramp(
        distance([0, -24, 18], [-1.4, -57, 22.14]) - distance([-4, -8, 15], [-12, -27, 34]), -2, 5
    ) * ramp(z, 15, 27)
    digits = ramp(-y, 24, 39) * (1.0 - thumb)
    tip = ramp(-y + z * 0.44, 25, 38)
    weights = {
        "Hand" + side: (1 - digits - thumb),
        "Thumb" + side: thumb * (1 - tip),
        "ThumbTip" + side: thumb * tip,
    }
    local_z = z / (1 + 0.23 * np.clip((-y - 24) / 32, 0, 1))
    width = 3.2 - 2.95 * ramp(-y, 27, 42)
    edge = np.column_stack(
        [
            np.zeros(len(x)),
            *(ramp(local_z, c - width, c + width) for c in (12, 0, -12)),
            np.ones(len(x)),
        ]
    )
    for i, name in enumerate(("Index", "Middle", "Ring", "Little")):
        d = digits * (edge[:, i + 1] - edge[:, i])
        mid, dist = KNUCKLES[i]
        m = ramp(-y, mid - 6, mid + 6)
        end = ramp(-y, dist - 5, dist + 6)
        weights[name + side] = d * (1 - m)
        weights[name + "Mid" + side] = d * m * (1 - end)
        weights[name + "Tip" + side] = d * m * end
    p *= 1.0 + 0.15 * ramp(-y, 0, 21)[:, None]
    p[:, 0] = s * (p[:, 0] + 119)
    p[:, 1] += 212
    a, b, c = p[t].transpose(1, 0, 2)
    if np.einsum("ni,ni->", a, np.cross(b, c)) < 0:
        t = t[:, ::-1]
    inspect_shell(p, t)
    return (p, t), weights


def hair():
    # A swept, scalloped hairline with short sideburns cut around each ear.
    for sign in (-1, 1):
        a = np.linspace(0.90, np.pi, 71)[None, :]
        d = np.linspace(0, 1, 28)[:, None]
        high = 521.0 + 36.0 * ramp(a, 0.90, 1.42) + 5 * np.sin(4 * a) + 17 * ramp(a, 1.8, 2.96)
        low = 479.0 - 35.0 * ramp(a, 1.04, 1.48) - 12 * ramp(a, 1.52, 2.64)
        y = low + (high - low) * d
        theta = a + (
            0.155 - 0.237 * (4 * d * (1 - d)) ** 0.61 - 0.016 * np.sin(3 * np.pi * d)
        ) * np.exp(-2.0 * (a - 0.9))
        rx, rz, offset = np.moveaxis(profile(HEAD)(y), -1, 0)
        pad = 1.65 + np.sin(np.pi * d) ** 0.67 * (13.5 + 3 * np.cos(5 * theta)) * ramp(
            a, 0.90, 1.16
        )
        p = np.stack(
            [sign * (rx + pad) * np.sin(theta), y, offset + (rz + pad) * np.cos(theta)], axis=-1
        )
        yield "Hair", surface(p, sign < 0), "Head"
    for i in (-1, 0, 1):
        x = i * 17.0
        yield (
            "Hair",
            cord(
                [
                    (x, 593, 25),
                    (x + 1, 605, 27),
                    (x - 4, 617 - i * 4, 25),
                    (x - 14, 623 - i * 5, 21),
                    (x - 17, 622 - i * 5, 20),
                ],
                [2.6, 3.8, 3.5, 2.8, 0.24],
            ),
            "Tuft",
        )


def moustache():
    # Each edge is drawn once with a curved part over the philtrum.
    a = np.sin(np.linspace(-1.568, 1.568, 125))[:, None]
    b = np.abs(a)
    x = a * 53
    hi = 443.0 + 33.0 * np.sqrt(1 - b**2)
    lo = PchipInterpolator(
        [0, 0.20, 0.41, 0.69, 0.83, 0.94, 1], [443, 435, 440, 431, 431, 435, 443]
    )(b)
    u = np.linspace(0, 1, 18)
    y = lo + (hi - lo) * u
    x = np.broadcast_to(x, y.shape)
    z = face(x, y) + 3 + 14 * np.sin(np.pi * u) ** 0.66 * np.maximum(0, 1 - b**2) ** 0.42
    yield "Moustache", surface(np.stack([x, y, z], axis=-1), True), "Moustache"
    for line in (0, -1):
        k = line
        y = (hi if k else lo).ravel()
        yield (
            "Line",
            cord(
                np.stack((x[:, 0], y, face(x[:, 0], y) + 3.6), axis=1),
                [1.35, 2.25, 2.5, 2.25, 1.35],
                105,
            ),
            "Moustache",
        )


def features():
    yield "Skin", loft(HEAD, 0, 84, 53), "Head"
    yield "Skin", loft([(362, 39, 35, 0), (395, 34, 35, 4), (429, 41, 38, 5)]), "Neck"
    yield from hair()
    for s, side in ((1, "_L"), (-1, "_R")):
        x = 33 * s
        yield "Skin", ball([s * 97, 471, 24], [24, 27, 19]), "Head"
        yield "Ear", ball([s * 101, 471, 36], [13, 16, 8]), "Head"
        yield (
            "Soft",
            cord(
                [(s * 91, 475, 42), (s * 100, 481, 44), (s * 108, 472, 44), (s * 104, 465, 43)],
                [0.2, 1.45, 1.25, 0.25],
            ),
            "Head",
        )
        yield "Cheek", patch(61 * s, 471, 13, 5.4, 1.25), "Head"
        yield "Line", patch(x, 496, 19, 23, 2.8), "Eye" + side
        yield "White", patch(x, 496, 16, 20, 4.4), "Eye" + side
        yield "Line", ball([x, 496, face(x, 496) + 6.5], [5.3, 7.3, 3.6]), "Pupil" + side
        yield (
            "Ivory",
            ball([x - 1.6, 498.5, face(x, 496) + 9.8], [1.3, 1.4, 0.85], 16, 10),
            "Pupil" + side,
        )
        yield (
            "Line",
            ink(
                [(s * 18, 532), (s * 23, 536), (s * 36, 537), (s * 47, 531), (s * 48, 529)],
                [0.9, 3.45, 3.65, 2.7, 0.3],
                z=4.5,
            ),
            "Brow" + side,
        )
    for y in (554, 566):
        yield (
            "Soft",
            ink([(-19, y - 2), (-7, y), (9, y - 0.5), (18, y - 3)], [0.24, 1.9, 1.9, 0.26]),
            "Head",
        )
    yield from moustache()
    yield "Nose", ball([0, 477, 116], [18.6, 15.4, 17.4], 44, 26), "Head"
    yield "Line", ball([0, 420, face(0, 420) + 4.8], [12, 7, 3.8]), "Mouth"
    yield "Tongue", ball([0, 417, face(0, 420) + 7.5], [7.8, 2.5, 1.5]), "Mouth"


def sleeve_axis(s, y):
    return s * (119 - 23 * ramp(y, 286, 381))


def garments():
    shape = loft(VEST, n=72, j=49)
    x, y, z = shape[0].T
    # Match the cloth panel weights to the available space above the hem.
    a = ramp(y, 215, 304)
    fabric = ramp(y, 236, 263) * (1 - ramp(y, 274, 311)) * ramp(z, 39, 92)
    yield (
        "Vest",
        shape,
        {"Pelvis": (1 - a) * (1 - fabric), "Chest": a * (1 - fabric), "Drape": fabric},
    )
    yield (
        "Knit",
        loft([(201, 92, 76, 8), (204, 98, 83, 9), (224, 101, 92, 10), (226, 100, 90, 10)]),
        "Pelvis",
    )
    for t in np.arange(-3, 3.01, 0.148):
        points = [
            ((rx + 1) * np.sin(t), y, offset + (rz + 1) * np.cos(t))
            for y, rx, rz, offset in [(204, 98, 83, 9), (213, 100, 88, 9.5), (222, 101, 92, 10)]
        ]
        yield "Thread", cord(points, [0.4, 1.35, 0.76], 8, 6), "Pelvis"

    def neck(x, y):
        return torso(x, y) + ramp(y, 376, 405) * 15

    for s, side in ((1, "_L"), (-1, "_R")):

        def curve(*xy):
            return [(s * x, y) for x, y in xy]

        outer = curve((0, 309), (16, 324), (40, 354), (54, 386))
        inner = curve((0, 329), (12, 341), (26, 361), (38, 388))
        yield "Knit", sheet(outer, inner, neck, 4.0), "Chest"
        yield "Check", sheet([(0, 329), (0, 357), (0, 383), (0, 393)], inner, neck, 6.0), "Chest"
        for xx in (outer, inner):
            yield "Thread", ink(xx, [1.45, 1.65], neck, 5.0), "Chest"
        for h in np.arange(0.09, 0.96, 0.135):

            def interp(path):
                return CubicSpline(np.linspace(0, 1, len(path)), path)(h)

            a, b = interp(outer), interp(inner)
            yield (
                "Thread",
                ink([0.9 * a + 0.1 * b, 0.24 * a + 0.76 * b], [0.8, 1.4], neck, 5.0, 9),
                "Chest",
            )
        left = curve((1, 367), (22, 386), (31, 397))
        right = curve((1, 367), (34, 353), (43, 388))
        yield "Check", sheet(left, right, neck, 10.0), "Chest"
        yield "Line", ink(left + right[::-1], [1.3, 1.9, 1.7], neck, 11.0), "Chest"
        # Continuous shirt. Bend through an intermediate joint at half the flexion.
        shape = loft(ARM, lambda y: sleeve_axis(s, y), 56, 59)
        x, y, z = shape[0].T
        a, b = ramp(y, 289, 330), 1 - ramp(y, 258, 291)
        f = ramp(y, 230, 252) * (1 - ramp(y, 257, 280)) * ramp(s * x, 116, 146)
        yield (
            "Check",
            shape,
            {
                "Upper" + side: a,
                "Elbow" + side: (1 - a - b) * (1 - f),
                "Lower" + side: b * (1 - f),
                "Sleeve" + side: f,
            },
        )
        yield (
            "Cuff",
            loft([(210, 23, 23, 0), (213, 26, 26, 0), (230, 30, 30, 0), (233, 27, 27, 0)], s * 119),
            "Lower" + side,
        )
        for height, radius in ((212, 26), (231, 30)):
            yield (
                "Line",
                loft(
                    [(height - 1.6, radius, radius, 0), (height + 1.6, radius, radius, 0)],
                    s * 119,
                    48,
                    3,
                ),
                "Lower" + side,
            )
        yield "Ivory", ball([s * 136, 218, 23], [3.3, 3.3, 2.4], 20, 14), "Lower" + side
        hand, weights = sculpt_hand(s, side)
        yield "Palm", hand, weights
        shape = loft(
            [
                (46, 35, 38, 0),
                (56, 39, 42, 0),
                (100, 43, 47, 2),
                (135, 43, 47, 4),
                (167, 45, 51, 2),
                (198, 46, 58, 2),
                (225, 42, 56, 4),
                (237, 34, 41, 3),
            ],
            s * 47,
            56,
            48,
        )
        y = shape[0][:, 1]
        a, b = ramp(y, 126, 180), 1.0 - ramp(y, 75, 127)
        yield "Pants", shape, {"Thigh" + side: a, "Knee" + side: 1 - a - b, "Calf" + side: b}
        yield (
            "Hem",
            loft([(46, 37, 41, 0), (49, 39, 42, 0), (57, 39, 43, 0)], s * 47, 44, 6),
            "Calf" + side,
        )
        yield "Skin", ball([s * 47, 42, 0], [25, 32, 28]), "Calf" + side
        yield (
            "Slipper",
            loft(
                [
                    (5, 40, 65, 21),
                    (11, 43, 69, 21),
                    (27, 40, 65, 24),
                    (36, 33, 51, 38),
                    (43, 24, 29, 50),
                    (46, 2, 2, 51),
                ],
                s * 47,
                48,
                18,
            ),
            "Foot" + side,
        )
        yield (
            "Sole",
            loft([(0, 38, 64, 21), (4, 44, 70, 21), (9, 43, 69, 21)], s * 47, 52, 6),
            "Foot" + side,
        )
        yield "Trim", loft([(8, 43.6, 70, 21), (11, 43, 69.5, 21)], s * 47, 48, 3), "Foot" + side
    yield "Pants", ball([0, 202, 5], [89, 43, 68]), "Pelvis"
    yield "Line", ball([0, 348, neck(0, 348) + 8], [4.0, 4.0, 3.0]), "Chest"


def post():
    # A short sisal scratcher, with a wooden foot, cap and turned finial.
    yield "Wood", loft([(0, 50, 50, 0), (2, 55, 55, 0), (8, 55, 55, 0), (12, 49, 49, 0)]), "Root"
    yield (
        "Sisal",
        loft([(10, 25, 25, 0), (14, 27, 27, 0), (170, 27, 27, 0), (173, 25, 25, 0)]),
        "Root",
    )
    yield (
        "Wood",
        loft([(168, 29, 29, 0), (173, 33, 33, 0), (184, 33, 33, 0), (187, 30, 30, 0)]),
        "Root",
    )
    yield "Pin", ball([0, 188, 0], [11, 8, 11]), "Root"
