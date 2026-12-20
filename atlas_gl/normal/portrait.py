"""Skull lofts, facial landmarks and paint in the head's own coordinate system."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from stage import circle, rgb

# Height, half width, sagittal radius and centre. The neck sits behind the
# chin. Move the lower rings forward as the ramus ends below the ear.
CONTOURS = {
    "oval": [
        (-264, 1, 1, -17),
        (-193, 160, 169, -12),
        (-82, 197, 187, -4),
        (-4, 177, 185, 0),
        (70, 185, 180, 10),
        (104, 182, 171, 17),
        (139, 168, 151, 31),
        (165, 146, 128, 50),
        (202, 99, 96, 81),
        (220, 69, 68, 106),
        (229, 45, 45, 118),
        (232, 24, 23, 125),
        (233, 1, 1, 129),
    ],
    "heart": [
        (-264, 1, 1, -17),
        (-190, 167, 169, -12),
        (-86, 203, 187, -4),
        (-9, 180, 184, 1),
        (50, 183, 179, 10),
        (84, 176, 171, 17),
        (115, 158, 155, 29),
        (142, 130, 135, 45),
        (174, 87, 111, 67),
        (197, 58, 81, 94),
        (210, 38, 53, 113),
        (215, 18, 29, 121),
        (216, 1, 1, 125),
    ],
    "long": [
        (-264, 1, 1, -17),
        (-193, 160, 169, -12),
        (-82, 201, 187, -4),
        (0, 181, 185, 0),
        (50, 178, 180, 6),
        (108, 169, 166, 19),
        (143, 162, 151, 29),
        (166, 150, 137, 39),
        (194, 119, 116, 58),
        (222, 81, 82, 90),
        (235, 57, 56, 109),
        (240, 33, 35, 119),
        (241, 1, 1, 125),
    ],
}


@lru_cache(None)
def section(key):
    a = np.array(CONTOURS[key])
    return PchipInterpolator(a[:, 0], a[:, 1:])


def jaw_y(y, jaw):
    return y + np.maximum(0.0, y - 106.0) * (0.125 * jaw)


def relief(rig, x, y, forward):
    """Local planes of the cheek and chin, shared by skin, ink and contact points."""
    h = CONTOURS[rig.contour][-1][0]
    cheek = np.exp(-(((np.abs(x) - 114) / 49) ** 2) - ((y - 77) / 45) ** 2)
    pad = np.exp(-((x / (61 - 10 * rig.lash)) ** 2) - ((y - h + 29) / 24) ** 2)
    crease = np.exp(-((x / 48) ** 2) - ((y - h + 61) / 14) ** 2)
    return (5 * cheek + (9 + 3 * rig.beard) * pad - 4 * crease) * np.maximum(0.0, forward) ** 2


def front(rig, x, y, jaw=0.0):
    rest = y - np.maximum(0.0, y - 106.0) * (0.125 * jaw) / (1 + 0.125 * jaw)
    width, depth, centre = np.moveaxis(section(rig.contour)(rest), -1, 0)
    forward = np.sqrt(np.maximum(0.0, 1 - (x / width) ** 2))
    return centre + depth * forward + relief(rig, x, rest, forward)


def nose(rig):
    return np.array([0.0, rig.nose_y, 185 + rig.nose * 40])


def chin(rig, jaw=0.0):
    y = CONTOURS[rig.contour][-1][0] - 34
    return np.array([32.0, jaw_y(y, jaw), front(rig, 32.0, y)])


@lru_cache(maxsize=24)
def head(rig):
    rows = CONTOURS[rig.contour]
    t = np.linspace(0, np.pi, 106)
    y = rows[0][0] + (rows[-1][0] - rows[0][0]) * (1 - np.cos(t)) / 2
    width, depth, centre = section(rig.contour)(y).T
    u, v = circle(128)
    x = width[:, None] * u
    y = np.broadcast_to(y[:, None], x.shape)
    z = centre[:, None] + depth[:, None] * v + relief(rig, x, y, v)
    # A quiet wash under the eye, stronger on the cheekbone. It rotates
    # with the skin and vanishes on the far side of the skull.
    cheek = np.exp(-(((np.abs(x) - 122) / 48) ** 2) - ((y - 68) / 34) ** 2) * np.clip(v * 2, 0, 1)
    warm = np.array([0.008, -0.091, -0.073]) * (0.66 + 0.48 * rig.lash)
    paint = rgb(rig.skin) + cheek[..., None] * warm
    return np.stack((x, y, z), axis=-1), paint


def draw(s, rig, p):
    surface, paint = head(rig)
    # Work in the actor's local space. The cached rest mesh is shared by the cast.
    surface = surface.copy()
    x, y, z = surface.transpose(2, 0, 1)
    jaw = p.get("jaw", 0.0) * p.get("life", 1.0)
    y[:] = jaw_y(y, jaw)
    lifted = max(0.0, p["smile"]) + 0.22 * p.get("squint", 0)
    cheek = np.exp(-(((abs(x) - 119) / 53) ** 2) - ((y - 70 + 13 * lifted) / 38) ** 2) * np.clip(
        z / 77, 0, 1
    )
    warm = cheek[..., None] * (0.35 + 0.63 * lifted)
    paint = paint + warm * [0.012, -0.071, -0.046]
    socket = np.exp(-(((abs(x) - 91) / 64) ** 2) - ((y + 45) / 39) ** 2) * np.clip(z / 103, 0, 1)
    paint -= socket[..., None] * [0.028, 0.077, 0.055]
    if rig.beard:
        shade = np.clip((y - 102 + abs(x) * 0.24) / 112, 0.0, 1.0)
        paint -= shade[..., None] * [0.102, 0.071, 0.036]
    s.surface(surface, paint, 1)
    for m in (-1, 1):
        # A soft helix and a single tapered hook inside the ear.
        s.ball((m * 195, 25, -2), (51, 63, 43), rig.cheeks, 2, 40)
        s.ball((m * 205, 25, 36), (26, 40, 9), "DE906B", 2)
        s.tube(
            [(m * 189, 40, 45), (m * 199, 13, 48), (m * 214, 7, 48), (m * 225, 18, 44)],
            [0.7, 5.1, 4.7, 0.45],
            "723733",
            2,
            n=20,
        )
        s.tube(
            [(m * 205, 10, 49), (m * 209, 24, 49), (m * 218, 30, 44)],
            [3.8, 3.2, 0.35],
            "904A38",
            2,
            n=16,
        )


def bridge(s, rig, yaw=0.0):
    # A taper into the skin at the bridge, with a warmer underside. Only the
    # underside gets the dark line, even on a three-quarter view.
    k = rig.nose
    y = rig.nose_y
    a, b = circle(60)
    t = np.linspace(0, 1, 24)[:, None]
    x = 43 * k * t * a
    dy = k * t * b * (30 - 9 * np.maximum(0, -b))
    xyz = np.stack((x, y + dy, 185 + 40 * k * np.sqrt(np.maximum(0, 1 - t * t)) + 0 * x), axis=2)
    amount = np.clip((0.46 + 0.47 * b * t) * (1 - t**6) + np.maximum(b, 0) * t * 0.92, 0, 1)
    pigment = rgb(rig.skin) + (rgb("CD7051") - rgb(rig.skin)) * amount[..., None] * 0.98
    s.surface(xyz, pigment, -1, shade=False)
    arc = np.linspace(-1.31, 1.49, 27)
    # Follow the same rounded tip a short distance inside its rim.
    a, b = np.sin(arc), np.cos(arc)
    line = np.c_[41 * k * a, y + k * (27 * b - 4 * a), 185 + k * (14 + 5 * b)]
    s.tube(line, [0.35, 3.1, 5.7, 5.6, 2.4, 0.28], "59201D", -1, n=36)
    # The far nostril turns into the outside edge of the nose in three-quarter view.
    # Keep the contour narrow at its join with the brow.
    side = np.sign(yaw)
    reveal = np.clip((abs(yaw) - 0.045) / 0.32, 0.0, 1.0)
    if reveal > 0.001:
        profile = np.array(
            [
                [19, -50, 7],
                [20, -34, 11],
                [29, -21, 14],
                [38, -12, 16],
                [41, -2, 16],
                [39, 6, 17],
                [32, 14, 18],
                [22, 20, 19],
            ],
            float,
        )
        edge = profile * [k * side, k, k] + [0, y, 185]
        s.tube(
            edge, np.array([0.18, 1.35, 1.9, 2.6, 3.0, 3.0, 2.8, 0.4]) * reveal, "743529", -1, n=26
        )
