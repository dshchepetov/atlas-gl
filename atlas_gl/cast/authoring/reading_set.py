"""Modular hardback, upholstery and side table. Positive Z faces the lens."""

import numpy as np
from cat_surface import ramp
from dad_sculpt import M, ball, cord, loft, surface
from reading import EDGE, GRIP_Z, HEIGHT, SLOPE, THICK

CHAIR_X = 0.427
ARM = -0.280
ARM_TOP = 0.721
SEAT_LIFT = 0.111
TABLE = 0.688
ROOM = 111
BOOK = 112


def bevel(center, size, r=0.01, n=9, divisions=1):
    # Round the Minkowski sum of a box and a sphere. Sample circular corners
    # independently of the size of the straight panels.
    h = np.array(size) * 0.5
    r = min(r, 0.999 * h.min())
    a = np.linspace(0, np.pi / 2, n)

    def edge(v):
        edge = v - r + r * np.sin(a)
        # A soft panel needs vertices across its flat surface too.
        return np.r_[-edge[::-1], np.linspace(-edge[0], edge[0], divisions + 1)[1:-1], edge]

    rows = []
    offset = 0
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        u, v = np.meshgrid(edge(h[j]), edge(h[k]))
        for side in (-1, 1):
            p = np.empty((*u.shape, 3))
            p[:, :, axis], p[:, :, j], p[:, :, k] = side * h[axis], u, v
            b = p.clip(-h + r, h - r)
            p = b + r * (p - b) / np.linalg.norm(p - b, axis=2, keepdims=True)
            xyz, tri = surface(p + center, side < 0)
            rows.append((xyz, tri + offset))
            offset += len(xyz)
    return tuple(map(np.vstack, zip(*rows)))


def seam(center, width, height, r, radius, plane="xy"):
    path = []
    for i, (u, v) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for a in np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 11):
            x, y = u * (width * 0.5 - r) + r * np.cos(a), v * (height * 0.5 - r) + r * np.sin(a)
            path.append([x, y, 0] if plane == "xy" else [x, 0, y])
    # Straight spans need constant spacing for cubic cord interpolation.
    points = []
    for a, b in zip(path, path[1:] + path[:1]):
        points.extend(
            np.linspace(
                a, b, max(1, int(np.linalg.norm(np.subtract(a, b)) / 0.012)), endpoint=False
            )
        )
    return cord(np.array(points + [points[0]]) + center, [radius, radius], len(points) * 2)


def library_book():
    # Coordinates are local to the midpoint between the wrists. One rigid
    # piece with a readable gutter, embossed boards and recessed page blocks.
    for s in (-1, 1):

        def leaf(shape):
            p, t = shape
            p[:, 2] += GRIP_Z + SLOPE * (EDGE - s * p[:, 0])
            return p * M, t

        def slab(x, y, z, w, h, d, r):
            return leaf(bevel([s * x, y, z], [w, h, d], r, 6))

        yield "f4d69f", 34, slab(EDGE * 0.5, 0, 0, EDGE - 1.0, HEIGHT - 5, 2 * THICK - 3, 1.3)
        for side in (-1, 1):
            # The inner endpapers wrap a slightly thicker board under the thumb.
            lip = 0.49 if side < 0 else 0.0
            yield (
                "245563",
                35,
                slab(
                    (EDGE + lip * 0.48) * 0.5,
                    0,
                    side * (THICK - 1 + 0.5 * lip),
                    EDGE + lip * 0.48,
                    HEIGHT,
                    2.0 + lip,
                    0.89,
                ),
            )
        for k in (-4, -2, 0, 2, 4):
            yield "ba8c64", 34, slab(EDGE * 0.5, HEIGHT * 0.5 - 2.46, k, EDGE - 4, 0.32, 0.28, 0.1)
        for inset, thickness in ((6.0, 0.84), (9.0, 0.39)):
            a, b = EDGE - 2 * inset - 4, HEIGHT - 2 * inset
            for sign in (-1, 1):
                yield (
                    "dbaa5e",
                    36,
                    slab(EDGE * 0.5 + 2 + sign * a / 2, 0, THICK + 0.13, thickness, b, 0.44, 0.17),
                )
                yield (
                    "dbaa5e",
                    36,
                    slab(EDGE * 0.5 + 2, sign * b / 2, THICK + 0.13, a, thickness, 0.44, 0.17),
                )
        if s > 0:
            # Small foil rising sun and a fan of rays.
            a = np.linspace(-np.pi, np.pi, 56)
            ring = np.stack((44 + 22 * np.sin(a), 6 + 22 * np.cos(a), 0 * a + THICK + 0.45), axis=1)
            yield "f2c877", 36, leaf(cord(ring, [0.75, 0.75], 72))
            yield "f5cd79", 36, leaf(ball([44, 6, THICK + 0.44], [10, 10, 0.63], 32, 16))
            for theta in np.arange(16) * np.pi / 8:
                ray = np.array([np.sin(theta), np.cos(theta), 0])
                center = np.array([44, 6, THICK + 0.72])
                yield (
                    "efbd65",
                    36,
                    leaf(cord([center + ray * r for r in (12, 15, 19)], [0.32, 0.82, 0.16], 9, 6)),
                )
            for j in range(3):
                yield "efbd65", 36, slab(44, -25 - 5 * j, THICK + 0.32, 34 - 7 * j, 0.92, 0.6, 0.23)
    yield (
        "143445",
        35,
        (lambda p, t: (p * M, t))(
            *bevel([0, 0, GRIP_Z + SLOPE * EDGE + 1], [10, HEIGHT + 1, 2 * THICK], 3.0)
        ),
    )
    for h in (-58, -49, 48, 57):
        p, t = bevel([0, h, GRIP_Z + SLOPE * EDGE + 1.5], [10.5, 2.0, 2 * THICK + 0.8], 0.86)
        yield "d8a75c", 36, (p * M, t)
    # Individual free page edges, ordered inside the boards. The driver
    # bends them in book space while keeping the gutter fixed.
    for sign in (-1, 1):
        x, y = np.meshgrid(np.linspace(2.0, EDGE - 1.6, 41), np.linspace(54.0, 65.4, 8))
        for layer in range(3):
            z = GRIP_Z + SLOPE * (EDGE - x) - 3.0 + 3.0 * layer
            p, t = surface(np.stack((sign * x, y, z), axis=-1), sign < 0)
            yield ("e5bf89", "fff1c8", "ffdb99")[layer], 34, (p * M, t), ("page", sign, layer)


def upholstery(center, radii, exponent=0.55, lean=0.0, dents=()):
    """Stuffed superellipsoid with a raked back and optional pulled buttons."""

    def rounded(u):
        return np.sign(u) * np.abs(u) ** exponent

    a = np.linspace(-np.pi, np.pi, 115)
    b = np.linspace(-np.pi / 2, np.pi / 2, 87)[:, None]
    p = (
        np.stack(
            np.broadcast_arrays(
                rounded(np.sin(a) * np.cos(b)), rounded(np.sin(b)), rounded(np.cos(a) * np.cos(b))
            ),
            axis=-1,
        )
        * radii
    )
    p[..., 2] += lean * p[..., 1]
    p += center
    for x, y in dents:
        dist2 = ((p[..., 0] - x) / 0.047) ** 2 + ((p[..., 1] - y) / 0.045) ** 2
        p[..., 2] -= 0.024 * np.exp(-dist2)
    return surface(p)


def living_room():
    # A low, single curved back, sprung seat, turned beech legs and padded
    # rolls. The inner edge of the wide arm stays clear of the reader.
    x = CHAIR_X
    mid = x - 0.085
    seat = 0.363 + SEAT_LIFT
    feet = 0.156 + SEAT_LIFT
    yield "35565a", 28, upholstery([mid, 0.739, -0.261], [0.621, 0.474, 0.134], 0.51, -0.14)
    dents = [(mid + i * 0.236, 0.913) for i in (-1, 0, 1)]
    yield (
        "68958a",
        29,
        upholstery([mid, 0.786, -0.197], [0.561, 0.395, 0.116], 0.59, -0.14, dents),
        ("back",),
    )
    for u, v in dents:
        yield "375c57", 28, ball([u, v, -0.124], [0.019, 0.019, 0.012]), ("back",)
        yield "94afa0", 30, ball([u - 0.003, v + 0.003, -0.115], [0.009, 0.008, 0.005]), ("back",)
    # Contrasting welt follows the raised outside edge of the back.
    phi = np.linspace(-np.pi, np.pi, 134)

    def contour(u):
        return np.sign(u) * abs(u) ** 0.51

    path = np.c_[
        mid + 0.598 * contour(np.sin(phi)),
        0.739 + 0.450 * contour(np.cos(phi)),
        -0.189 - 0.063 * contour(np.cos(phi)),
    ]
    yield "bed0ac", 30, cord(path, [0.005, 0.005], 248)
    yield "3e6965", 28, upholstery([mid, 0.256, -0.114], [0.491, 0.115, 0.229], 0.38)
    yield "794533", 31, bevel([mid, 0.158, -0.101], [0.975, 0.063, 0.447], 0.022)
    yield (
        "80a79a",
        29,
        upholstery([mid, seat - 0.085, -0.117], [0.473, 0.085, 0.229], 0.47),
        ("seat",),
    )
    yield (
        "d4d7b1",
        30,
        seam([mid, seat - 0.080, -0.117], 0.951, 0.461, 0.089, 0.0055, "xz"),
        ("seat",),
    )
    # Separate matching footstool with a gathered edge. Keep its top at the
    # actual shoe sole height rather than sinking the seat towards the floor.
    yield "855038", 31, bevel([x, 0.137, 0.26], [0.614, 0.054, 0.369], 0.024)
    yield "537d72", 28, upholstery([x, feet - 0.066, 0.263], [0.338, 0.066, 0.212], 0.44)
    yield "adc7a4", 30, seam([x, feet - 0.054, 0.263], 0.674, 0.426, 0.072, 0.005, "xz")
    for xx, width in ((ARM, 0.474), (0.894, 0.342)):
        yield "476f68", 28, upholstery([xx, 0.391, 0.03], [width * 0.445, 0.25, 0.37], 0.47)
        # One rolled arm with a gently rounded toe, a flat crown and a piped
        # end cap. Preserve the full support rectangle under all four paws.
        p, t = bevel([xx, ARM_TOP - 0.102, 0.056], [width, 0.204, 0.854], 0.098, 16, 19)
        u = 1.0 - np.clip((width * 0.5 - abs(p[:, 0] - xx)) / 0.098, 0.0, 1.0)
        s = 1.0 - np.clip((0.427 - abs(p[:, 2] - 0.056)) / 0.098, 0.0, 1.0)
        horiz = np.clip((p[:, 0] - xx) / (width * 0.5 - 0.098), -1.0, 1.0)
        along = np.clip((p[:, 2] - 0.056) / (0.427 - 0.098), -1.0, 1.0)
        p[:, 0] = xx + horiz * (
            width * 0.5 - 0.032 + 0.032 * u - 0.038 * ramp(ARM_TOP - p[:, 1], 0.12, 0.204)
        )
        p[:, 2] = 0.056 + along * (0.371 + 0.073 * s)
        # Softer bolster towards the sitter. Preserve the flat landing.
        inward = 1.0 if xx == ARM else -1.0
        # Taper the inside at the wrist. The broader elbow pad stays behind.
        extension = (0.054 if xx == ARM else 0.034) * (1.0 - ramp(p[:, 2], 0.067, 0.335))
        p[:, 0] += inward * extension * ramp(inward * (p[:, 0] - xx), width * 0.27, width * 0.49)
        yield "6d998a", 29, (p, t), ("arm", xx)
        # The piping follows the live arm surface in its bind coordinates.
        yield "80a69a", 29, upholstery([xx, 0.382, 0.394], [width * 0.326, 0.180, 0.027], 0.56)
        yield "aac4a5", 30, seam([xx, 0.382, 0.412], width * 0.566, 0.325, 0.075, 0.004)
        for z in (-0.188, 0.292):
            p, t = loft(
                [
                    (0, 0.041, 0.041, 0),
                    (0.026, 0.05, 0.05, 0),
                    (0.101, 0.056, 0.056, 0),
                    (0.162, 0.069, 0.069, 0),
                    (0.193, 0.066, 0.066, 0),
                ],
                n=27,
                j=24,
            )
            yield "724331", 31, (p + [xx, 0, z], t)
            yield "bd8551", 33, ball([xx, 0.035, z], [0.052, 0.008, 0.052])
    for s in (-1, 1):
        for z in (0.131, 0.397):
            p, t = loft(
                [
                    (0, 0.021, 0.021, 0),
                    (0.018, 0.031, 0.031, 0),
                    (0.067, 0.023, 0.023, 0),
                    (0.128, 0.039, 0.039, 0),
                ],
                n=22,
                j=14,
            )
            yield "76432d", 31, (p + [x + s * 0.248, 0, z], t)
    # A long writing table with a warm edge band, turned feet and shallow drawer.
    mid = -1.11
    yield "82412b", 31, bevel([mid, TABLE - 0.042, 0.291], [1.168, 0.084, 0.962], 0.027, 12)
    yield "bd7142", 32, bevel([mid, TABLE - 0.021, 0.291], [1.163, 0.041, 0.957], 0.016)
    yield "e39f57", 33, bevel([mid, TABLE - 0.052, 0.291], [1.166, 0.009, 0.966], 0.004)
    yield "83432e", 31, bevel([mid, TABLE - 0.138, 0.29], [1.037, 0.139, 0.79], 0.02)
    yield "d08748", 33, seam([mid, TABLE - 0.141, 0.715], 0.644, 0.081, 0.017, 0.0026)
    yield "ab613b", 32, bevel([mid, TABLE - 0.142, 0.695], [0.69, 0.105, 0.039], 0.015)
    for s in (-1, 1):
        yield "ecae57", 33, ball([mid + 0.203 * s, TABLE - 0.138, 0.73], [0.027, 0.023, 0.023])
        for z in (-0.037, 0.624):
            p, t = loft(
                [
                    (0, 0.039, 0.039, 0),
                    (0.04, 0.053, 0.053, 0),
                    (0.09, 0.039, 0.039, 0),
                    (0.31, 0.051, 0.051, 0),
                    (0.36, 0.039, 0.039, 0),
                    (0.41, 0.069, 0.069, 0),
                    (0.47, 0.05, 0.05, 0),
                    (0.571, 0.069, 0.069, 0),
                ],
                n=34,
                j=39,
            )
            yield "84412c", 31, (p + [mid + s * 0.449, 0, z], t)
    # Warm practical just behind the chair on camera right.
    for tint, slot, pts in (
        ("9f653a", 33, [(0.03, 0.026), (1.2, 0.026), (1.23, 0.067), (1.36, 0.039), (1.63, 0.036)]),
        ("f3b563", 37, [(1.226, 0.267), (1.244, 0.27), (1.585, 0.154), (1.604, 0.15)]),
        ("b76940", 33, [(1.22, 0.269), (1.244, 0.273)]),
        ("ca7f47", 33, [(1.575, 0.162), (1.597, 0.155)]),
    ):
        p, t = loft([(y, r, r, 0) for y, r in pts], n=64, j=32)
        yield tint, slot, (p + [1.077, 0, -0.415], t)


def pieces():
    for anchor, objects in ((ROOM, living_room()), (BOOK, library_book())):
        for hexcolor, slot, (p, t), *tag in objects:
            yield (
                anchor,
                np.array(list(bytes.fromhex(hexcolor))) / 255.0,
                slot,
                p,
                t,
                (tag[0] if tag else None),
            )
