"""Controlled diagrams. Coordinates are illustrative, never experimental measurements."""

from math import cos, pi, sin

import numpy as np
from signals import AIR, BONE, Route, membrane, stream
from stage import ease, mix, norm, rgb
from voice import backdrop

nerve = Route(
    [(121, 1940), (193, 1605), (315, 1294), (495, 981), (626, 715), (812, 427), (930, -20)]
)
inlet = Route(
    [(-156, 883), (185, 864), (309, 898), (497, 875), (662, 844), (832, 884), (1220, 906)]
)


def squeeze(t):
    return ease(0.73, 1.66, t) - ease(3.12, 3.98, t)


def bend(t):
    u = max(t - 2.27, 0)
    return (
        ease(0.31, 1.69, t)
        - ease(2.27, 3.58, t)
        + 0.075 * sin(10 * u) * sin(pi * ease(2.27, 4.2, t))
    )


def route_geometry(q):
    p = nerve.at(q)
    tangent = norm(nerve.at(q + 0.0005) - nerve.at(q - 0.0005))
    return p, tangent[..., ::-1] * [1, -1]


def near_pinch(q, amount):
    return 1 - 0.76 * amount * np.exp(-(((q - 0.51) / 0.066) ** 2))


def pulse_at(t, index):
    # A finite train. Each leading end stays at its last sampled location on exit.
    start = index * 0.56 - 0.65
    a = min(1.0, max(0.0, (t - start) / 1.62))
    blocked = squeeze(start + 0.8) > 0.68
    return (min(0.493, a) if blocked else a), (max(0.0, 1 - ease(0.43, 0.58, a)) if blocked else 1)


def points(name, t):
    if name == "nerve":
        center, side = route_geometry(0.51)
        amount = squeeze(t)
        edge = 136 * near_pinch(0.51, amount) + 105 * (1 - ease(0.74, 1.25, t) + ease(3.65, 4.1, t))
        return {
            **{f"wave{j}": nerve.at(pulse_at(t, j)[0]) for j in range(11)},
            "left_wall": center - 107.5 * side * near_pinch(0.51, amount),
            "right_wall": center + 107.5 * side * near_pinch(0.51, amount),
            "pressure_a": center - side * (edge + 231),
            "pressure_b": center + side * (edge + 231),
        }
    if name == "membrane":
        p = membrane((502, 544), (504, 1228), bend(t), 187, 61)
        return {"top": p[0], "bottom": p[-1], "middle": p[30]}
    if name == "flow":
        return {
            f"front{j}": inlet.at(min(1.0, max(0.0, (t - j * 0.48 + 0.75) / 2.69)))
            for j in range(10)
        }
    raise ValueError(name)


def nerve_view(s, t):
    backdrop(s)
    pinch = squeeze(t)
    rng = np.random.default_rng(42)
    # Receding fascicles behind the active fibre.
    for i in range(24):
        shift = (-1 if i % 2 else 1) * rng.uniform(266, 980)
        p = nerve.at(np.linspace(0, 1, 71))
        p[:, 0] += shift + np.sin(0.005 * p[:, 1] + i) * 47
        s.ribbon(p, -1100 + i, rng.uniform(8, 51), ("286478", "1A4D62", "275569")[i % 3])
    q = np.linspace(0, 1, 240)
    p, v = route_geometry(q)
    envelope = near_pinch(q, pinch)
    for i, (w, c) in enumerate(
        [(215, "412C38"), (200, "B77053"), (188, "F4B866"), (135, "96462A"), (98, "6B3541")]
    ):
        s.ribbon(p, -908 + i, envelope * w, c)
    for j in range(8):
        q = np.linspace(0.128 * j + 0.006, 0.128 * j + 0.108, 40)
        r, n = route_geometry(q)
        e = near_pinch(q, pinch)[:, None]
        for side in (-1, 1):
            band = r + side * n * e * 85
            w = (0.78 + 0.22 * np.sin(np.linspace(0, pi, len(q))) ** 0.25) * e[:, 0]
            for i, (width, col) in enumerate(
                [(99, "542F31"), (87, "D86141"), (72, "F58C54"), (49, "FFCA75")]
            ):
                s.ribbon(band + side * n * e * i * 3, -861 + i, width * w, col)
            s.ribbon(band + n * side * 10 * e, -852, 10 * w, "FFE1A6")
    for j in range(11):
        u, k = pulse_at(t, j)
        if 0.001 < u < 0.999 and k > 0.01:
            nerve.pulse(s, -701, u, k * 37, BONE, trail=192 * k)
    # Rounded external pressure surfaces move with the envelope, never with the lens.
    center, v = route_geometry(0.51)
    for side in (-1, 1):
        nose = center + v * side * (
            136 * near_pinch(0.51, pinch) + 105 * (1 - ease(0.74, 1.25, t) + ease(3.65, 4.1, t))
        )
        angle = np.arctan2(v[1], v[0])
        arc = np.linspace(-pi, pi, 122)
        d = np.column_stack((np.cos(angle + arc), np.sin(angle + arc)))
        for i, col in enumerate(("472736", "A4594D", "DC8466", "FAB48B")):
            s.fill(nose + side * (v * 231 - d * (230 - i * 12)), -579 + i, col)
        for i in range(3):
            s.ribbon(nose + side * (v * 231 - d[43:79] * (135 - i * 32)), -513, 6, "DC886A")
    s.camera([531, 968], 1 + 0.15 * ease(0.62, 2.52, t))


def membrane_view(s, t):
    backdrop(s)
    p = membrane((502, 544), (504, 1228), bend(t), 187, 61)
    u = np.linspace(0, 1, 61)
    # Tissue edge and separate pressure fields, bounded by the animated contour.
    for side in (-1, 1):
        xy = np.empty((len(u), 2, 3))
        xy[:, 0, :2] = p
        xy[:, 1, :2] = np.column_stack((np.full(len(u), side * 860 + 543), p[:, 1]))
        xy[:, :, 2] = -1050
        xy[0, :, 1] -= 96
        xy[-1, :, 1] += 96
        s.surface(xy, "22657D" if side < 0 else "403851", closed=False, shade=False)
        rng = np.random.default_rng(38 + side)
        for i, (x, y) in enumerate(rng.random((64, 2))):
            gap = 48 + 878 * x
            dx = 13 * sin(i + t * 2.7) + np.interp(y, u, p[:, 0]) + side * gap
            dy = 575 + y * 625 + 16 * cos(t * 2.2 + i)
            r = 3 + 7 * ((i * 17) % 11) / 10
            s.disc(dx, dy, -810, r, r, ("54A6BC" if side < 0 else "956981"), n=12)
    for side in (-1, 1):
        a = p[0] if side < 0 else p[-1]
        x = np.arange(-310, 1450, 10)
        rim = a[1] + side * (0.00031 * (x - a[0]) ** 2)
        for i, (dy, c) in enumerate(
            ((284, "B25D4E"), (187, "D98160"), (102, "F0A573"), (35, "FBC690"))
        ):
            line = np.c_[x, rim + side * dy]
            s.ribbon(line, -740 + i, 113, c)
        for j in range(3):
            xx = np.arange(-300, 1400, 77)
            for k, fx in enumerate(xx):
                yy = np.interp(fx, x, rim) + side * (96 + j * 83) + 17 * sin(k + j)
                s.disc(fx + 19 * (j % 2), yy, -715, 27, 17, "C97458", n=18)
                s.disc(fx + 17 * (j % 2), yy, -714, 19, 10, "E99A72", n=16)
    for i, (width, c) in enumerate(((41, "492735"), (29, "FFAD65"), (12, "FFE9AF"))):
        s.ribbon(p, -503 + i, width, c)
    for endpoint in p[[0, -1]]:
        s.disc(*endpoint, -492, 29, 29, "863F32")
        s.disc(*endpoint, -491, 18, 18, "FFD599")
    pressure = max(0, bend(t))
    for j in range(3):
        q = (t * 0.6 + j / 3) % 1.0
        xy = p[13:49] - np.array([(1 - q) * 459 + 45, 0])
        if pressure > 0.01:
            s.ribbon(xy, -420, 11 * pressure * sin(q * pi), AIR[2])


def flow_view(s, t):
    backdrop(s)
    x = np.linspace(-180, 1300, 300)
    # Curved airway with a warm lining and cilia. Cyan air warms along the passage.
    for side in (-1, 1):
        lining = 875 + side * (290 + 52 * np.cos(x / 135)) + 35 * np.cos(x / 99)
        for i, (offset, width, c) in enumerate(
            ((172, 412, "7A4450"), (151, 350, "C56659"), (122, 262, "EB8B6D"), (19, 80, "FEBD88"))
        ):
            s.ribbon(np.c_[x, lining + side * offset], -1060 + i, width, c)
        for j in range(2):
            for k in range(21):
                u = 66 * k - 95 + j * 32
                y = np.interp(u, x, lining) + side * (98 + j * 71 + 7 * sin(k * 2))
                s.disc(u, y, -1020, 28, 21, "C96E5A", n=20)
                s.disc(u, y, -1019, 21, 17, "EE9373", n=18)
                s.disc(u + 2, y, -1018, 8, 7, "AE5F59", n=12)
        for k in range(83):
            u = k * 15 - 80
            y = np.interp(u, x, lining)
            v = sin(k * 0.32 - 6 * t) * 12
            s.stroke(
                [(u, y - side * 8), (u + 3 + v * 0.45, y - side * 48), (u + v + 19, y - side * 77)],
                -931,
                [6, 6, 2],
                "FFCF96",
                n=8,
            )
    dots, radii, phase = stream(inlet, t, 102, 108, 0.32)
    for (x, y), r, q in zip(dots, radii, phase):
        s.disc(x, y, -815, r * 8, r * 8, mix(rgb(AIR[2]), rgb(BONE[2]), ease(0.24, 0.81, q)), n=12)
    for j in range(10):
        u = min(1.0, max(0.0, (t - j * 0.48 + 0.75) / 2.69))
        if 0 < u < 1:
            palette = [mix(rgb(a), rgb(b), ease(0.25, 0.78, u)) for a, b in zip(AIR, BONE)]
            inlet.pulse(s, -720, u, 20, palette, 132)
    s.camera([486 + 121 * ease(0.3, 3.9, t), 903], 1.28)


def draw(s, name, t):
    {"flow": flow_view, "membrane": membrane_view, "nerve": nerve_view}[name](s, t)
