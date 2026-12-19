"""Scatter low-poly trees, excluding the paths, town and water."""

from math import pi

import numpy as np
from layers import mesh, noise, rng, save
from scipy.spatial import cKDTree
from stage import ground, out, river, sm, width

G = ground()
P = []
U = []
F = []


def join(v, f, col, bright):
    n = v.shape[0]
    off = sum(len(a) for a in P)
    F.append(
        (np.array(f).reshape(1, -1, 3) + np.arange(n)[:, None, None] * v.shape[1] + off).reshape(
            -1, 3
        )
    )
    P.append(v.reshape(-1, 3))
    U.append(
        np.stack(
            [np.broadcast_to(col[:, None], v.shape[:2]), np.broadcast_to(bright, v.shape[:2])],
            axis=-1,
        ).reshape(-1, 2)
    )


def rand(m, *n):
    return rng.random((m, *n))


def bush(x, y, z, h, N, L, mode):
    n = len(x)
    print(mode, n, N, L)
    # Tapered needle whorls, twigs, trunks and riparian boulders.
    start = rand(n, 1) * 2 * pi
    col = rand(n)
    depth = rand(n, 1) * 0.31
    w = (0.136 + 0.069 * rand(n, 1)) * h[:, None]
    if mode == "pine":
        col = col * 0.44 + 0.033
        if L > 2:
            bush(x, y, z, h * 0.75, 5, 1, "trunk")
    elif mode == "oak":
        col = 0.5 + 0.24 * col
        w *= 1.77
        bush(x, y, z, h * 0.64, 5, 1, "trunk")
    elif mode == "stone":
        col = 0.79 + 0.129 * col
        w *= 6.0
    else:
        col = 0.961 + col * 0.013
        w *= 0.164
    h = h[:, None]
    for l in range(L):
        k = l / L
        a = start + np.arange(N)[None, :] * 2 * pi / N + l * 2.424 + 0.38 * rand(n, N)
        R = w * (1 - 0.63 * k) * (0.52 + 0.70 * rand(n, N))
        if mode == "pine":
            rim = 0.071 + k * 0.764 + 0.093 * rand(n, N)
            top = np.full((n, 1), min(1.0, 0.51 + k * 0.765)) if l < L - 1 else np.ones((n, 1))
            R *= 1.27 if L == 2 else 1.0
            inside = 0.27 + 0.15 * rand(n, N)
        elif mode == "oak":
            rim = 0.17 + k * 0.51 + 0.20 * rand(n, N)
            top = np.full((n, 1), 0.64 + k * 0.5)
            R *= 1.35
            inside = 0.6 + 0.19 * rand(n, N)
        elif mode == "stone":
            rim = 0.26 * rand(n, N)
            top = 0.66 + 0.25 * rand(n, 1)
            inside = 0.27 + 0.6 * rand(n, N)
        else:
            rim = -0.2 + 0 * a
            top = np.ones((n, 1))
            inside = 0.64 + 0 * a
        dx = np.cos(a) * R
        dy = np.sin(a) * R
        ring = np.stack([dx, dy, rim * h], -1)
        mid = np.stack(
            [dx * inside, dy * inside, (rim + (top - rim) * (0.44 + 0.24 * rand(n, N))) * h], -1
        )
        tip = np.stack([0 * top, 0 * top, top * h], -1)
        p = np.concatenate([ring, mid, tip], axis=1)
        b = np.concatenate(
            [0.24 + 0.17 * rand(n, N), 0.39 + 0.31 * rand(n, N), 0.74 + top * 0.12], axis=1
        )
        if L == 2 and mode == "pine":
            p = np.concatenate([ring, tip], axis=1)
            b = np.concatenate([b[:, :N], b[:, -1:]], axis=1)
        p += np.stack([x, y, z], axis=1)[:, None, :]
        f = []
        for i in range(N):
            j = (i + 1) % N
            if p.shape[1] == N + 1:
                f.append([i, j, N])
            else:
                f.extend([[i, j, j + N], [i, j + N, i + N], [i + N, j + N, 2 * N]])
        join(p, f, col, np.clip(b + depth - 0.2 + 0.17 * k, 0.05, 0.97))


def deciduous(x, y, z, h):
    from scipy.spatial import ConvexHull

    n = len(x)
    bush(x, y, z, h * 0.67, 6, 1, "trunk")
    k = 13
    density = rand(n)
    theta = np.arange(k)[None, :] * 2.39996 + rand(n, 1) * 2 * pi
    q = np.arange(k)[None, :] / k + 0.09 * rand(n, k)
    rad = (0.083 + 0.177 * rand(n, k)) * (1.0 - q * 0.48) * h[:, None]
    X = x[:, None] + np.cos(theta) * rad
    Y = y[:, None] + np.sin(theta) * rad
    Z = z[:, None] + h[:, None] * (0.34 + 0.513 * q + 0.074 * rand(n, k))
    pos = np.stack([X, Y, Z], axis=2).reshape(-1, 1, 3)
    c = np.clip(
        (0.477 + 0.237 * density[:, None] + 0.025 * rng.standard_normal((n, k))).ravel(),
        0.485,
        0.741,
    )
    radius = (h[:, None] * (0.134 + rand(n, k) * 0.079)).reshape(-1, 1, 1)
    count = 20
    a = np.arange(count) * 2.39996
    b = np.arccos(np.linspace(-0.97, 0.97, count))
    sphere = np.c_[np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)]
    face = ConvexHull(sphere).simplices.copy()
    p = sphere[face]
    inv = np.sum(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * p[:, 0], axis=1) < 0
    face[inv] = face[inv, ::-1]
    v = pos + sphere[None, :, :] * radius * (0.68 + rand(n * k, count, 1) * 0.66) * np.array(
        [1.0, 1.0, 1.26]
    )
    join(
        v,
        face,
        c,
        np.clip(0.41 + 0.20 * sphere[None, :, 2] + 0.32 * rand(n * k, count), 0.03, 0.96),
    )


def main():
    route = cKDTree(np.load(out / "route.npy")[:, :2])
    for n, X0, X1, Y0, Y1, zone in [
        (79400, -420, 422, -511, 506, 0),
        (860000, -1980, 1940, -400, 2220, 1),
    ]:
        x = rng.uniform(X0, X1, n)
        y = rng.uniform(Y0, Y1, n)
        z = G(x, y)
        d = abs(x - river(y)) - width(y)
        S = np.hypot(G(x + 2, y) - z, G(x, y + 2) - z) / 2
        w = route.query(np.stack([x, y], 1))[0]
        wave = (
            0.79 * np.sin(0.032 * x + 0.5 * np.cos(0.047 * y))
            + 0.84 * np.sin(y * 0.048 - x * 0.014)
            + 0.44 * np.sin(y * 0.082 + x * 0.096)
            + np.sin(y * 0.029 - x * 0.08) * 0.33
        )
        keep = (
            (d > 2)
            & (z < 344 + 28 * wave)
            & (S < 0.98)
            & (w > 6.25)
            & ((x < -170) | (x > 40) | (y < -106) | (y > 110))
        )
        keep &= (abs(y + 48) > 10) | (x < -185) | (x > 175)
        keep &= (abs(x + 57) > 6) | (y > 0) | (y < -169)
        keep &= (np.maximum(abs(x) / 420, np.maximum(y / 506, -y / 512)) > 1) == bool(zone)
        keep &= rand(n) < (
            0.037 + 0.55 * sm(2.0, 65.0, z) + 0.54 * sm(26, 3, d) + 0.158 * sm(0.5, 1.43, wave)
        ) * (0.09 + 0.91 * sm(-1.32, 0.4, wave))
        keep &= (x > -1.31 * y - 736) & (x < 0.85 * y + 849)
        x, y, z, d = x[keep], y[keep], z[keep], d[keep]
        q = 0.12 + 0.48 * (d < 31) + 0.17 * (z < 32)
        oak = (rand(len(x)) < q) & (z < 94) & (zone == 0)
        h = (8.6 + rand(len(x)) * 13.5) * (1 - 0.32 * sm(172.0, 360.0, z))
        if oak.any():
            deciduous(x[oak], y[oak], z[oak] - 0.84, h[oak] * 0.76)
        b = ~oak
        bush(x[b], y[b], z[b] - 1.23, h[b], 6 if zone else 12, 2 if zone else 7, "pine")
    y = rng.uniform(-560, 1250, 4300)
    x = river(y) + rng.choice([-1, 1], len(y)) * (width(y) + rng.normal(size=len(y)) * 3.35)
    bush(x, y, G(x, y) - 0.25, 0.25 + rand(len(y)) ** 3 * 1.72, 7, 1, "stone")
    col = np.array(
        [
            [19, 52, 48],
            [37, 62, 43],
            [46, 66, 33],
            [68, 83, 45],
            [98, 110, 43],
            [172, 97, 35],
            [215, 151, 57],
            [119, 116, 100],
            [93, 83, 68],
            [57, 39, 26],
        ]
    )
    x = np.arange(1024) / 1024
    rgb = np.stack(
        [
            np.interp(x, [0, 0.15, 0.28, 0.482, 0.49, 0.59, 0.729, 0.77, 0.91, 0.94], a)
            for a in col.T
        ],
        1,
    )
    save(
        "Grove",
        rgb[None, :, :]
        * (0.58 + 0.93 * x[:, None, None])
        * (1.0 + 0.059 * noise(1024, 577)[:, :, None]),
    )
    mesh("Grove", np.concatenate(P), np.concatenate(U), np.concatenate(F))


if __name__ == "__main__":
    main()
