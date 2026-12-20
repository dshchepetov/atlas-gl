"""Pose space for character eyes, eyebrows and mouth. All controls can be blended."""

import groom
import numpy as np
import portrait
from characters import DEFAULT
from stage import ease, rgb

# smile, aperture, lip rounding, teeth, brow height, side difference, tension,
# eyelid squeeze, surprise, crooked mouth, pupil scale
FIELDS = "smile jaw round teeth brow asym tense squint surprise crooked pupil".split()
FACES = {
    "neutral": (0.31, 0, 0, 0, 0.03, 0.07, 0, 0.04, 0, 0.06, 1),
    "smile": (0.94, 0, 0, 0, 0.18, 0, 0, 0.08, 0, 0.2, 1),
    "grin": (1, 0.56, 0, 0.97, 0.35, 0, 0, 0.22, 0, 0, 1),
    "laugh": (1, 0.98, 0, 0.87, 0.37, 0, 0, 1, 0, 0, 1),
    "delighted": (0.9, 0.86, 0, 0.9, 0.82, 0, 0, 0, 0.8, 0, 1.14),
    "awe": (0.41, 0.62, 0.58, 0.1, 1, 0, 0, 0, 0.87, 0, 1.24),
    "curious": (0.23, 0.12, 0.19, 0.04, 0.48, 0.56, 0, 0, 0.22, 0.33, 1.03),
    "thinking": (-0.1, 0, 0.41, 0, 0.02, -0.48, 0.35, 0.29, 0, 0.82, 1),
    "skeptical": (-0.24, 0, 0.11, 0, 0.01, 0.9, 0.4, 0.51, 0, -0.8, 0.93),
    "smirk": (0.56, 0, 0.02, 0, 0.04, -0.63, 0.24, 0.31, 0, 1, 1),
    "confused": (-0.23, 0.22, 0.21, 0.23, 0.17, -0.86, 0.13, 0.15, 0.13, 0.76, 0.98),
    "startled": (-0.29, 0.8, 0.58, 0.38, 1.08, 0, -0.42, 0, 1, 0, 0.76),
    "panic": (-0.76, 1, 0, 0.54, 0.75, 0.22, -0.76, 0, 1, 0.21, 0.71),
    "worried": (-0.62, 0.17, 0.1, 0.3, 0.22, 0.35, -0.84, 0.12, 0.17, 0.17, 1),
    "sad": (-0.94, 0, 0, 0, 0.16, 0, -0.99, 0.29, 0, 0, 1.12),
    "pleading": (-0.46, 0.32, 0.28, 0.37, 0.31, 0, -0.97, 0.04, 0.49, 0, 1.24),
    "embarrassed": (0.42, 0.28, 0.11, 0.86, 0.27, 0.68, -0.58, 0.22, 0, 0.72, 0.92),
    "annoyed": (-0.53, 0, 0, 0, -0.28, -0.21, 0.66, 0.55, 0, 0.53, 0.9),
    "angry": (-0.73, 0.34, 0.06, 1, -0.38, 0, 1, 0.18, 0, 0, 0.94),
    "wince": (-0.76, 0.41, 0.13, 1, -0.34, 0.19, 1, 0.99, 0, 0.56, 0.91),
    "disgust": (-0.86, 0.27, 0.11, 0.6, -0.2, 0.43, 0.65, 0.59, 0, -0.78, 0.98),
    "determined": (0.08, 0, 0, 0, -0.34, 0, 0.94, 0.18, 0, 0, 1),
    "sleepy": (-0.14, 0, 0.17, 0, -0.23, 0, -0.21, 0.72, 0, 0, 0.99),
    "yawn": (-0.28, 1, 0.77, 0.13, 0.15, 0, -0.38, 0.96, 0, 0, 1),
    "relief": (0.49, 0.12, 0.28, 0, 0.13, 0, -0.36, 0.98, 0, 0, 1),
    "whistle": (0.1, 0.34, 1, 0, 0.36, 0, 0, 0.13, 0.1, 0, 1),
    "deadpan": (-0.04, 0, 0, 0, -0.27, 0, 0, 0.41, 0, 0, 0.96),
    "gasp": (-0.08, 0.67, 0.91, 0.06, 0.96, 0, -0.16, 0, 0.98, 0, 0.69),
}

# Key these against recorded speech, or use them for breathing and effort.
VISEMES = {
    "rest": (0, 0, 0, 0),
    "MBP": (-0.15, 0, 0.25, 0),
    "FV": (0.16, 0.18, 0.12, 1),
    "AA": (0.06, 0.89, 0.1, 0.4),
    "EE": (0.82, 0.36, 0, 0.96),
    "OH": (0.11, 0.7, 0.84, 0.13),
    "OO": (0.01, 0.37, 1, 0),
    "TH": (0.05, 0.4, 0.22, 0.54),
    "L": (0.33, 0.56, 0.08, 0.51),
    "CH": (0.24, 0.27, 0.52, 0.9),
    "SS": (0.41, 0.19, 0.05, 1),
}


def closure(p, m):
    return max(p["blink"], p.get("wink_l" if m < 0 else "wink_r", 0))


def cornea(x, y, width, xx, yy):
    # The eyeball holds its curvature as the eyelids slide over it.
    dome = np.maximum(0.0, 1.0 - ((xx - x) / width) ** 2 - ((yy - y) / 76.0) ** 2)
    return 193 - xx**2 / 474 + 13 * dome


def eye(p, m):
    rig = p.get("rig", DEFAULT)
    gaze = p["gaze"]
    # Squeezing raises the cheek. A blink travels over the existing expression.
    squeeze = p.get("squint", 0)
    surprise = p["surprise"]
    opening = rig.lids + (1.12 - rig.lids) * surprise + p.get("lid_lift", 0)
    opening += m * 0.062 * p.get("asym", 0) - 0.12 * max(0.0, gaze[1]) * (1.0 - surprise)
    op = (1 - closure(p, m)) * (1 - squeeze**1.45) * np.clip(opening, 0.37, 1.14)
    x, y = m * (79 + rig.lash * 2), rig.eye_y - 6 * surprise
    px = x + gaze[0] * (0.39 * rig.eye_width) - m * 4.8
    py = y + gaze[1] * (14 + 8 * rig.lids) + rig.lash
    return x, y, op, np.array([px, py, cornea(x, y, rig.eye_width, px, py) + 2.4])


def eyelids(p, m, xx):
    """Both lids meet on one curve. The iris never scales or leaves the socket in a blink."""
    rig = p.get("rig", DEFAULT)
    x, y, op, _ = eye(p, m)
    u = (xx - x) / rig.eye_width
    q = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    high = q**1.14
    low = q**1.24
    smile = max(0.0, p["smile"])
    tension = p.get("tense", 0)
    squeeze = p.get("squint", 0)
    lift = rig.lash * 8 + 2 + 8 * tension
    tilt = -m * u * lift
    arc = y + tilt + (9 * p["gaze"][1] - m * 3 * p.get("asym", 0)) * q
    # A resting heavy lid closes from above. Keep the lower arc round and readable.
    h = (59 + 4 * rig.lash) * op
    bias = (1 - rig.lids) * 19 * (1 - p["surprise"]) * (1 - squeeze) * ease(0.0, 0.26, op)
    closed = (14 - 27 * tension - 30 * smile - 7 * squeeze) * q
    meeting = arc + closed * (1 - ease(0.0, 0.39, op))
    upper = meeting + high * (bias - h) * (1 - 0.05 * m * u) - 3 * high * op * p["surprise"]
    lower = meeting + low * (bias + h * (1 - (0.24 + 0.04 * rig.lash) * smile))
    return upper, lower


def eye_marks(p, m):
    x, y, _, center = eye(p, m)
    width = p.get("rig", DEFAULT).eye_width
    top, low = eyelids(p, m, x)
    return {
        "eye": center,
        "lid_top": np.array([x, top, cornea(x, y, width, x, top) + 5.0]),
        "lid_bottom": np.array([x, low, cornea(x, y, width, x, low) + 3.6]),
    }


def brow(p, m):
    rig = p.get("rig", DEFAULT)
    # Let the arch lift with the cheek. The travelling end wraps towards
    # the temple so it still reads when the head turns.
    dy = (
        rig.eye_y
        - 92
        + rig.lash * 2
        - p["brow"] * 22
        - m * (21 * p.get("asym", 0) + 3.6 * p["smile"])
    )
    dy += 4 * closure(p, m) + 6 * p.get("squint", 0)
    tension = p.get("tense", 0)
    arch = rig.lash * 2 + 2 * p["smile"]
    x = m * np.array([30.0, 58.0, 97.0, 138.0])
    y = dy + np.array(
        [5 + 21 * tension, -6 + 11 * tension - arch, -4 - 6 * tension - arch, 18 - 16 * tension]
    )
    z = portrait.front(rig, x, y) + 7
    return np.c_[x, y, z]


def lip(p):
    rig = p.get("rig", DEFAULT)
    u = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 61))
    smile, jaw = p["smile"], p.get("jaw", 0)
    rounded = p.get("round", 0)
    cheerful = max(0.0, smile)
    wide = rig.smile_width
    x = u * ((wide - 15 * (1 - cheerful)) * (1 - 0.64 * rounded) + jaw * 7)
    r = np.sqrt(np.maximum(0, 1 - u * u))
    # Lift the corners of a grin but keep the upper lip away from the nose.
    skew = 13 * p.get("crooked", 0) + cheerful * (6 + 3 * rig.lash)
    y = rig.nose_y + 72 - 34 * smile * (u * u - 0.38) - u * skew
    opening = jaw * (1 + 0.23 * cheerful)
    top = y - opening * (26 + 5 * cheerful) * r**0.95
    low = y + opening * (50 - 5 * rig.lash) * r**1.8
    return x, top, low, r


def lip_point(p, lower=False):
    rig = p.get("rig", DEFAULT)
    samples = lip(p)[2 if lower else 1]
    y = samples[len(samples) // 2]
    return np.array([0, y, portrait.front(rig, 0.0, y, p.get("jaw", 0) * p.get("life", 1.0)) + 9])


def mouth(s, p):
    rig = p.get("rig", DEFAULT)
    x, top, low, r = lip(p)
    jaw = p.get("jaw", 0)

    def row(y, extra):
        return np.c_[
            x,
            y,
            portrait.front(rig, x, y, jaw * p.get("life", 1.0))
            + 9
            + extra * np.minimum(1.0, r * 3.4),
        ]

    def band(y1, y2, d, col):
        # A curved surface follows the cheeks even on wide open mouths.
        pts = np.stack([row(y, d) for y in np.linspace(y1, y2, 7)])
        if isinstance(col, tuple):
            col = np.linspace(rgb(col[0]), rgb(col[1]), 7)[:, None, :] + np.zeros_like(pts)
            col -= (1 - r[None, :, None]) ** 2 * [0.042, 0.089, 0.08]
        s.surface(pts, col, -1, closed=False, shade=False)

    border = 1.1 + 4.2 * r**0.7
    band(top - border, low + border, 0, "4B2021")
    if jaw > 0.03:
        height = low - top
        band(top, low, 1, ("41161F", "8F4240"))
        # A dark rim under the teeth and a rounded off-centre tongue.
        teeth = p.get("teeth", 0)
        enamel = (0.32 + 0.23 * (1 - jaw)) * teeth * np.minimum(1.0, r * 2.7)
        tongue = 0.33 * np.sqrt(np.maximum(0.0, 1 - ((x - 9) / (max(x) * 0.68)) ** 2))
        band(low - height * tongue, low, 2, ("EC9380", "CD625F"))
        if teeth > 0.02:
            band(top, top + height * enamel * 1.14, 3, "39161A")
            band(top, top + height * enamel, 4, ("F7E5D2", "FFFCF2"))
            lower = (
                0.24
                * ease(0.82, 1.0, teeth)
                * (1.0 - ease(0.35, 0.58, jaw))
                * (1.0 - ease(0.2, 0.8, p["smile"]))
            )
            if lower > 0.001:
                band(low - height * lower, low, 3, "FDE6CD")
    if p["smile"] > 0.16:
        pt = row(top, 2)[-1]
        weight = ease(0.16, 0.66, p["smile"])
        s.tube(
            [pt + [-8, -7, 2], pt + [1, -2, 0], pt + [7, 7, -3]],
            np.array([0.3, 3.1, 0.4]) * weight,
            "763729",
            -1,
            n=12,
        )
    if p["smile"] < 0.21:
        mid = lip_point(p, True) + [0, 15, -8]
        weight = 1 - ease(-0.11, 0.21, p["smile"])
        s.tube(
            [mid + [-17, -2, -1], mid, mid + [16, -2, -1]],
            np.array([0.6, 2.7, 0.6]) * weight,
            "D78664",
            -1,
            n=12,
        )


def stubble(s, p):
    # Sparse tapered strokes rooted on the moving chin. Density falls near the lip.
    rig = p["rig"]
    jaw = p.get("jaw", 0.0) * p.get("life", 1.0)
    for i in range(-19, 20):
        x = i * 6.6 + 1.6 * np.cos(2.4 * i)
        y = portrait.jaw_y(222 - 0.0036 * x * x + 7 * np.sin(i * 7.7), jaw)
        dx = -1.25 + 0.018 * x
        dy = 4.0 + 1.2 * np.sin(1.67 * i)
        u = np.array([-1.0, 0.0, 1.0])
        sx, sy = x + dx * u, y + dy * u
        line = np.c_[sx, sy, portrait.front(rig, sx, sy, jaw) + 2.0]
        s.tube(line, [0.3, 1.28, 0.21], "B58063", -1, n=6, sides=6)


def draw_eye(s, p, m, rig):
    x, y, op, center = eye(p, m)
    width = rig.eye_width

    def bounds(xx):
        return eyelids(p, m, xx)

    def depth(xx, yy):
        return cornea(x, y, width, xx, yy)

    arc = np.linspace(-np.pi / 2, np.pi / 2, 69)
    xx = x + m * width * np.sin(arc)
    top, low = bounds(xx)
    if op > 0.016:
        yy = np.linspace(top, low, 24)
        grid = np.broadcast_to(xx, yy.shape)
        # Occlusion follows the upper lid, with a warm reflected light below it.
        corner = ((grid - x) / width) ** 4
        pigment = (
            rgb("FFFBF1")
            - np.exp(-(yy - top)[..., None] / 12) * [0.18, 0.21, 0.21]
            - corner[..., None] * [0.02, 0.08, 0.08]
            + np.exp(-(low - yy)[..., None] / 8) * [0.0, -0.021, -0.026]
        )
        s.surface(
            np.stack([grid, yy, depth(grid, yy)], axis=2), pigment, -1, closed=False, shade=False
        )

        def patch(dx, dy, rx, ry, z, tint):
            # Each sampled column is trimmed to the eyelids, including reflections.
            cx, cy = center[:2] + [dx, dy]
            span = np.linspace(max(x - width, cx - rx), min(x + width, cx + rx), 57)
            radius = ry * np.sqrt(np.maximum(0, 1 - ((span - cx) / rx) ** 2))
            upper, lower = bounds(span)
            lo = np.maximum(upper + 1, cy - radius)
            hi = np.minimum(lower - 1, cy + radius)
            valid = hi > lo
            if not valid.any():
                return
            # Collapse invisible columns at the closest lid without stray triangles.
            lo = np.where(valid, lo, np.clip(cy, upper, lower))
            hi = np.where(valid, hi, lo)
            sy = np.linspace(lo, hi, 32 if callable(tint) else 12)
            sx = np.broadcast_to(span, sy.shape)
            sz = depth(sx, sy)
            paint = tint((sx - cx) / rx, (sy - cy) / ry, sy - upper) if callable(tint) else tint
            s.surface(np.stack([sx, sy, sz + z], axis=2), paint, -1, closed=False, shade=False)

        def iris(u, v, clearance):
            radius = np.hypot(u, v)
            angle = np.arctan2(v, u)
            amber = np.exp(-(((radius - 0.78) / 0.19) ** 2)) * np.clip(0.36 + 0.6 * v, 0.0, 1.0)
            fibres = (
                0.94
                + 0.055 * np.cos(21 * angle + radius * 2.7)
                + 0.035 * np.cos(33 * angle - 1.6 * radius)
            )
            base = rgb(rig.iris) + ((v + 0.48) * 0.14)[..., None] * [0.8, 0.46, 0.24]
            base += (amber * fibres)[..., None] * [0.35, 0.245, 0.097]
            dark = np.clip((radius - 0.83) * 7.0, 0.0, 1.0)
            base = base * (1.0 - dark[..., None]) + rgb("361D21") * dark[..., None]
            return base * (1.0 - 0.37 * np.exp(-clearance[..., None] / 17.0))

        def pupil(u, v, clearance):
            return rgb("28161B") + np.exp(-(((v + 0.63) / 0.52) ** 2))[..., None] * [
                0.053,
                0.052,
                0.065,
            ]

        k = rig.iris_size * (1 - 0.055 * p["surprise"])
        r = k * (0.43 + 0.57 * p.get("pupil", 1))
        patch(0, 0, 29 * k, 36 * k, 1.4, iris)
        patch(0, -2 * k, 18.1 * r, 23.2 * r, 2.4, pupil)
        patch(-8 * k, -13 * k, 8.0 * k, 8.7 * k, 3.8, "FFFFFC")
        patch(10 * k, 6 * k, 3.7 * k, 3.9 * k, 3.9, "FFF3D7")
        patch(5 * k, 25 * k, 3.6 * k, 1.6 * k, 3.7, "FBB776")
        weight = ease(0.016, 0.27, op)
        s.tube(
            np.c_[xx, low, depth(xx, low) + 3.6],
            np.array([0.22, 1.4, 1.9, 2.1, 2.7, 1.2]) * weight,
            "6A362B",
            -1,
            n=55,
            sides=10,
        )
    ly = top
    z = depth(xx, ly) + 5.0
    thickness = np.array([0.5, 2.3, 4.2, 5.1, 5.6, 4.2, 1.3]) + rig.lash * np.array(
        [0, 0.6, 1.2, 2.0, 2.8, 3.0, 0.6]
    )
    s.tube(np.c_[xx, ly, z], thickness, "3E2022", -1, n=54, sides=12)
    if rig.lash:
        for i, length in ((-10, 21), (-16, 15)):
            pt = np.array([xx[i], ly[i], z[i]])
            s.tube(
                [pt, pt + [m * 10, -3, -5], pt + [m * length, -15, -11]],
                [5.9, 3.9, 0.35],
                "3A1D20",
                -1,
                n=14,
            )
    s.tube(
        brow(p, m),
        np.array([5.6, 14.0, 11.8, 0.65]) * (1 - 0.34 * rig.lash),
        rig.brows,
        8,
        depth=0.68,
    )


def draw(s, p):
    rig = p.get("rig", DEFAULT)
    hair = p["hair"] if "hair" in p else np.zeros_like(groom.groom(rig.hair).guides)
    groom.draw(s, hair, rig.hair)
    if rig.beard:
        stubble(s, p)
    for m in (-1, 1):
        draw_eye(s, p, m, rig)
    portrait.bridge(s, rig, p["rotation"][0, 2])
    mouth(s, p)
