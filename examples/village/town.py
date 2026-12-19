"""Generate masonry, tiled roofs, windows and the arched bridge in local metres."""

import math
from math import cos, pi, sin
from random import Random

import numpy as np
from layers import mesh, noise, save
from stage import ground, mix, river, width

r = Random(3442)
G = ground()


def paint():
    mat = [
        "dcc49c",
        "e7d8b8",
        "c49261",
        "c5b39a",
        "b9866a",
        "daa26b",
        "e9dcbf",
        "d3a68a",
        "934534",
        "b25a39",
        "9c4b33",
        "743930",
        "894230",
        "55535a",
        "396262",
        "325354",
        "a1927f",
        "b8a78c",
        "d7c6a9",
        "827365",
        "463129",
        "291e1a",
        "202028",
        "eecb78",
        "ad2920",
        "f2dbc0",
        "79543c",
        "5a3c2b",
        "6d2822",
        "131e25",
        "7b9581",
        "c79244",
    ]
    n = 256
    img = np.zeros((4 * n, 8 * n, 3), "f4")
    y, x = np.indices((n, n))
    for k, color in enumerate(mat):
        c = np.array(list(bytes.fromhex(color)))
        tone = 1.0 + 0.037 * noise(n, 15) + 0.025 * noise(n, 182) + 0.06 * noise(n, 4)
        if 8 <= k < 20:
            h = 10 if k < 16 else 14
            Y = y + 0.87 * noise(n, 8)
            row = np.floor(Y / h)
            X = x + row % 2 * 9 + 0.8 * noise(n, 13)
            i = np.floor(X / (8 if k < 16 else 29))
            tone += (
                0.078 * np.sin(21.3 * row + 5.46 * i)
                - 0.24 * (np.mod(Y, h) < 1.9)
                - 0.16 * (np.mod(X, (8 if k < 16 else 29)) < 1.6)
                + 0.08 * (np.mod(Y, h) > h - 2)
            )
        elif k in (20, 21, 26, 27):
            tone += 0.051 * np.cos(x * 2 + noise(n, 6) * 2) - 0.18 * (x % 24 < 2)
        elif k < 8:
            tone -= 0.18 * np.exp(-y / 55) + 0.12 * np.exp((y - n) / 16)
        a, b = k % 8 * n, k // 8 * n
        img[b : b + n, a : a + n] = c * tone[..., None]
    save("Town", img)


v = []
uv = []
f = []


def poly(p, c):
    a = len(v)
    v.extend(p)
    u, t = c % 8, c // 8
    for i, j in [(0.031, 0.031), (0.969, 0.031), (0.969, 0.969), (0.031, 0.969)][: len(p)]:
        uv.append(((u + i) / 8, (t + j) / 4))
    f.append((a, a + 1, a + 2))
    if len(p) == 4:
        f.append((a, a + 2, a + 3))


def box(x, y, z, w, d, h, c):
    x -= w / 2
    y -= d / 2
    P = [(x, y, z), (x + w, y, z), (x + w, y + d, z), (x, y + d, z)]
    Q = [(a, b, z + h) for a, b, _ in P]
    poly(Q, c)
    for i in range(4):
        poly([P[i - 1], P[i], Q[i], Q[i - 1]], c)
    poly(P[::-1], c)


def block(a, b, z, w, h, c):
    x, y = a
    u, t = b
    L = math.hypot(u - x, t - y)
    l = (y - t) * w * 0.5 / L
    m = (u - x) * w * 0.5 / L
    P = [(x - l, y - m, z), (u - l, t - m, z), (u + l, t + m, z), (x + l, y + m, z)]
    Q = [(a, b, z + h) for a, b, _ in P]
    poly(Q, c)
    for i in range(4):
        poly([P[i - 1], P[i], Q[i], Q[i - 1]], c)
    poly(P[::-1], c)


def drum(x, y, z, w, h, c, n=12, t=None):
    if t is None:
        t = w

    def p(i, s, h):
        return x + s * cos(i * 2 * pi / n), y + s * sin(i * 2 * pi / n), z + h

    for i in range(n):
        poly([p(i - 1, w, 0), p(i, w, 0), p(i, t, h), p(i - 1, t, h)], c)
        poly([p(i - 1, t, h), p(i, t, h), (x, y, z + h)], c)


def roof(x, y, z, w, d, h, c, wall, swap=False):
    if swap:
        w, d = d, w

    def p(a, b, k):
        return (x - b * d, y + a * w, z + k * h) if swap else (x + a * w, y + b * d, z + k * h)

    for s in (-1, 1):
        poly([p(s * 0.5, s * 0.499, 0), p(-s * 0.5, s * 0.499, 0), p(0, s * 0.499, 1)], wall)
        poly(
            [
                p(0.55 * s, -s * 0.55, -0.10),
                p(0.55 * s, s * 0.55, -0.10),
                p(0, s * 0.55, 1),
                p(0, -s * 0.55, 1),
            ],
            c,
        )
        for q in (-0.545, 0.545):
            a = p(0.55 * s, q, -0.10)
            b = p(0, q, 1)
            poly([a, b, (*b[:2], b[2] - 0.28), (*a[:2], a[2] - 0.28)], 20)
    box(x, y, z + h - 0.09, (1.12 * d if swap else 0.28), (0.28 if swap else 1.12 * d), 0.24, c)


def house(x, y, w, d, h, z=None, close=True):
    if z is None:
        z = float(G(x, y)) - 0.4
    top = z + h
    wall = r.randrange(8)
    c = r.choice([8, 8, 9, 10, 10, 11, 12, 13, 13])
    box(x, y, z - 4, w, d, h + 4, wall)
    box(x, y, z - 2, w + 0.32, d + 0.32, 3.55, 16)
    box(x, y, top - 0.69, w + 0.38, d + 0.38, 0.5, 20)
    H = min(w, d) * r.uniform(0.42, 0.75)
    roof(x, y, top, w, d, H, c, wall, w > d)
    box(x + w * 0.14, y + d * 0.17, top + H * 0.41, 1.08, 1.02, H * 0.53 + 1.6, wall)
    box(x + w * 0.14, y + d * 0.17, top + H * 0.94 + 1.42, 1.32, 1.21, 0.32, 19)
    if not close:
        return
    beam = r.random() < 0.45
    for i in range(4):
        u, t = [(1, 0), (0, 1), (-1, 0), (0, -1)][i]
        length = abs(w * u + d * t)

        def band(a, b, W, H, m, depth=0.18):
            box(
                x + a * u + t * w / 2,
                y + a * t - u * d / 2,
                b,
                abs(u * W) + abs(t * depth),
                abs(t * W) + abs(u * depth),
                H,
                m,
            )

        band(0, z + 0.1, 1.65, 2.7, 21)
        n = max(2, round(length / 3.5))
        for j in range(1, int((h - 1.6) / 3.12) + 1):
            b = top - 2.94 - (j - 1) * 3.1
            if beam:
                band(0, b - 0.46, length, 0.24, 27)
            for k in range(n):
                a = ((k + 0.5) / n - 0.5) * length
                band(a, b, 1.14, 1.76, 22 if r.random() < 0.968 else 23)
                band(a, b - 0.16, 1.43, 0.17, 18, 0.5)
                if beam:
                    band(a - length / n / 2 + 0.18, b - 0.46, 0.18, 3.0, 20)
                if j == 1:
                    band(a, b + 0.68, 1.15, 0.095, 26, 0.24)
                    band(a, b, 0.09, 1.71, 26, 0.245)


def flag(x, y, z):
    drum(x, y, z, 0.119, 6.0, 27, 7)
    for i in range(8):

        def p(k, a):
            return (
                x - k * 0.64,
                y + 0.38 * sin(k * 1.23),
                z + 5.85 - a * (1.0 - k * 0.09) + 0.15 * cos(k * 1.5) - 0.08 * k,
            )

        for a, b, c in [(0, 0.75, 24), (0.75, 1.31, 25), (1.31, 2.1, 24)]:
            poly([p(i, b), p(i + 1, b), p(i + 1, a), p(i, a)], c)


def tower(x, y, z, w, h, top=0):
    c = r.choice([16, 17, 18])
    box(x, y, z - 16, w, w, h + 16, c)
    box(x, y, z + h - 3, w + 0.66, w + 0.66, 0.56, 19)
    box(x, y, z + h - 2.46, w + 0.95, w + 0.95, 2.43, c)
    for d in (-1, 1):
        for i in (-0.25, 0, 0.25):
            box(x + i * w, y + d * (w / 2 + 0.49), z + h - 2.10, 0.67, 0.22, 1.41, 22)
            box(x + d * (w / 2 + 0.49), y + i * w, z + h - 2.10, 0.22, 0.67, 1.41, 22)
        box(x, y + d * w / 2, z + h - 7, 0.55, 0.3, 2.0, 21)
        box(x + d * w / 2, y, z + h - 7, 0.3, 0.55, 2.0, 21)
    if top:
        box(x, y, z + h, w + 1.72, w + 1.72, 0.56, 20)
        spire(x, y, z + h + 0.45, w + 2.25, top * w, 10 if top == 1 else 14)
    else:
        for i in range(5):
            a = (i - 2) * w * 0.25
            for b in (-w / 2, w / 2):
                box(x + a, y + b, z + h, 1.15, 1.04, 1.32, c)
                if i not in (0, 4):
                    box(x + b, y + a, z + h, 1.04, 1.15, 1.32, c)


def spire(x, y, z, w, h, c):
    for i in range(4):
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]

        def p(j, sz, Z):
            return x + corners[j][0] * sz * 0.5, y + corners[j][1] * sz * 0.5, z + Z

        poly(
            [p(i - 1, w, 0), p(i, w, 0), p(i, w * 0.67, h * 0.15), p(i - 1, w * 0.67, h * 0.15)], c
        )
        poly([p(i - 1, w * 0.67, h * 0.15), p(i, w * 0.67, h * 0.15), (x, y, z + h)], c)
    drum(x, y, z + h - 0.54, 0.32, 1.22, 31, 8, 0.18)


def wall(a, b, z, H, w=3.0):
    block(a, b, z - 18, w, H + 18, 16)
    block(a, b, z + H - 0.44, w + 0.53, 0.51, 18)
    L = math.dist(a, b)
    for k in range(round(L / 2.95)):
        A = np.array(a)
        B = np.array(b)
        block(
            mix(A, B, k / round(L / 2.95)),
            mix(A, B, (k + 0.50) / round(L / 2.95)),
            z + H,
            w,
            1.36,
            17,
        )


def church(x, y, z):
    box(x, y, z - 4, 17, 31, 21, 6)
    roof(x, y, z + 17, 17, 31, 11, 13, 6)
    for s in (-1, 1):
        for i in range(-2, 3):
            box(x + s * 8.6, y + i * 6, z, 1.75, 1, 16, 17)
            box(x + s * 8.5, y + i * 6 + 2.7, z + 5, 0.3, 1.95, 9, 29)
    for i in range(-1, 2):
        box(x + i * 4.5, y - 15.51, z + 7, 2.1, 0.28, 8.0, 22)
    x += 12.0
    y -= 9.0
    box(x, y, z - 4, 9.0, 9.0, 42, 6)
    for a in [9, 20, 29, 30, 37.5]:
        box(x, y, z + a, 9.85, 9.85, 0.56, 17)
    for a in [-4.5, 4.5]:
        for b in (-1.9, 1.9):
            box(x + a, y + b, z + 31, 0.2, 2, 5.6, 22)
            box(x + b, y + a, z + 31, 2, 0.2, 5.6, 22)
        box(x + a, y, z + 12, 0.21, 0.9, 5, 21)
        box(x, y + a, z + 12, 0.9, 0.21, 5, 21)
        for i in range(24):

            def P(k, R):
                return R * cos(k * pi / 12), z + 24.9 + R * sin(k * pi / 12)

            for R, D, c in [(3.2, 0, 31), (2.85, 0.05, 29)]:
                A, Z = P(i - 1, R)
                B, W = P(i, R)
                p = a + math.copysign(0.08 + D, a)
                poly([(x + A, y + p, Z), (x + B, y + p, W), (x, y + p, z + 24.9)], c)
                poly([(x + p, y + A, Z), (x + p, y + B, W), (x + p, y, z + 24.9)], c)
        box(x + 0.81, y + a, z + 24.8, 1.62, 0.42, 0.24, 23)
        box(x, y + a, z + 24.9, 0.2, 0.44, 2.4, 23)
        box(x + a, y + 0.81, z + 24.8, 0.42, 1.62, 0.24, 23)
        box(x + a, y, z + 24.9, 0.44, 0.2, 2.4, 23)
    spire(x, y, z + 38.0, 11.5, 26.0, 14)
    box(x, y, z + 64, 0.21, 0.21, 3.8, 31)
    box(x, y, z + 66.4, 1.93, 0.19, 0.24, 31)


def town():
    # Keep, inner ward, belfry and outer circuit.
    for a, b in [
        ((-132, 30), (-78, 30)),
        ((-78, 30), (-78, 74)),
        ((-78, 74), (-132, 74)),
        ((-132, 74), (-132, 30)),
    ]:
        wall(a, b, 26.8, 8.5)
    for x in [-132, -78]:
        for y in [30, 74]:
            tower(x, y, 26.8, 9, r.uniform(13, 17), 1 if x == -132 else 0)
    tower(-110, 60, 26.8, 17, 29)
    flag(-110, 60, 55.8)
    house(-94, 56, 11, 27, 17, 26.8)
    house(-113, 40, 22, 10, 12, 26.8)
    house(-123, 57, 7, 24, 14, 26.8)
    church(-36, -16, 6.65)
    loop = [
        (34, -42),
        (30, 14),
        (6, 60),
        (-32, 83),
        (-64, 96),
        (-118, 102),
        (-155, 70),
        (-167, 29),
        (-162, -7),
        (-159, -54),
        (-143, -97),
        (-104, -98),
        (-65, -99),
        (-21, -98),
        (9, -91),
        (34, -54),
    ]
    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        g = 6.45 if i < 4 or i > 8 else 12.3
        if i not in (3, 15):
            wall(a, b, g, 8.5)
        if i == 3:
            wall(a, (-51, 91), g, 8.5)
        if i != 15 and i != 0:
            tower(*a, g, 8.1, r.uniform(11, 14), r.choice([0, 0, 0, 1]))
    for y in (-57.5, -38.5):
        tower(34, y, 6.4, 9.9, 16.0, 1)
    box(34, -48, 15.8, 8.5, 10, 5.4, 17)
    roof(34, -48, 21.2, 8.8, 10, 4.2, 10, 16)
    for x in [-138, -121, -105, -89, -73, -42, -26, -10, 6, 20]:
        for y in [-86, -67, -31, -14, 4, 22, 40, 55, 72]:
            if y < -63 and x >= 11 or x > 13 and y > 24 or x > 3 and y > 42 or x > -18 and y > 59:
                continue
            if -49 < x < -14 and -43 <= y <= 5:
                continue
            if x < -64 and y > 7:
                continue
            if x < -114 and y > 1:
                continue
            if x < -124 and y < -82:
                continue
            if r.random() < 0.09:
                continue
            house(
                x + r.uniform(-0.6, 0.6),
                y + r.uniform(-1, 1),
                r.uniform(9.0, 13.4),
                r.uniform(10.3, 14.4),
                r.uniform(7.0, 14.1),
            )
    for x, y in [
        (-181, -148),
        (-84, -155),
        (-33, -136),
        (-68, -122),
        (-216, -49),
        (-227, 98),
        (202, -45),
        (168, -6),
        (215, 71),
        (12, 157),
        (125, 381),
        (-124, 217),
        (-90, -232),
        (-270, -199),
        (-295, 182),
        (285, -209),
        (23, 303),
        (150, -303),
        (-21, 435),
        (-141, 400),
    ]:
        for i in range(r.randrange(2, 7)):
            X = x + 19 * (i % 3)
            Y = y + 19 * (i // 3)
            if abs(X - river(Y)) < width(Y) + 14 or float(G(X, Y)) > 33:
                continue
            house(X, Y, r.uniform(8, 15), r.uniform(9, 15), r.uniform(6, 10), close=Y < 230)


def bridge():
    y = -48.0
    box(93, y, 7.88, 119, 10.0, 1.02, 17)
    for s in (-1, 1):
        box(93, y + s * 4.69, 8.9, 119, 0.75, 0.91, 18)
        box(93, y + s * 4.69, 9.81, 119, 0.99, 0.22, 19)
    for i in range(7):
        x = 34 + i * 19.7
        box(x, y, -7.0, 3.4, 10.6, 15, 16)
        for s in (-1, 1):
            drum(x, y + s * 5.25, -3, 1.66, 9.9, 17, 8)
            drum(x, y + s * 5.25, 6.88, 1.8, 1.52, 18, 8, 0.35)
            box(x, y + s * 4.68, 9.4, 1.57, 1.47, 1.37, 16)
        if i == 6:
            continue
        X = x + 9.85
        for j in range(16):

            def point(k, s=0, ext=0):
                return (
                    X - (8.22 + ext) * cos(k * pi / 16),
                    y + s * (5.01 + ext * 0.1),
                    0.85 + (6.17 + ext) * sin(k * pi / 16),
                )

            poly([point(j, -1), point(j, 1), point(j + 1, 1), point(j + 1, -1)], 16)
            for s in (-1, 1):
                a = point(j, s)
                b = point(j + 1, s)
                poly([a, b, (*b[:2], 7.93), (*a[:2], 7.93)], 16)
                poly(
                    [
                        point(j, s, 0.02),
                        point(j + 1, s, 0.02),
                        point(j + 1, s, 0.87),
                        point(j, s, 0.87),
                    ],
                    17 if j % 2 else 18,
                )
    for x in (153,):
        block((x - 1, y), (x + 13, y), 6.2, 10, 1.15, 17)
        for off in (-4.2, -2.1, 0, 2.1, 4.2):
            A = (x - 2, y + off, 8.89)
            B = (x + 14, y + off, 6.8)
            poly([A, B, (B[0], B[1] + 2.1, B[2]), (A[0], A[1] + 2.1, A[2])], 17)


if __name__ == "__main__":
    paint()
    town()
    bridge()
    mesh("Town", v, uv, f)
