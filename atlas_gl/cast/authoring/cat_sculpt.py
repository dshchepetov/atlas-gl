"""Reshape the welded Vuena surfaces in millimetres. Keep skin influences across UV seams."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HEAD = np.array([0.0, 253.0, 157.0])
RADII = np.array([147.0, 114.0, 125.0])
# Joint indices in Vuena skin order. Extra eye-control joint under Lids.
PIVOTS = {
    4: [0, 226, 116],
    5: [0, 213, 277],
    6: [0, 269, 157],
    7: [101, 349, 155],
    8: [-101, 349, 155],
    9: [66, 121, 141],
    10: [66, 50, 141],
    11: [-66, 121, 141],
    12: [-66, 50, 141],
    13: [0, 153, -183],
    14: [0, 134, -338],
    15: [113, 121, -123],
    16: [113, 50, -123],
    17: [-113, 121, -123],
    18: [-113, 50, -123],
}
PALETTE = dict(
    Coat="887987",
    Cheeks="8c7e89",
    Paws="887987",
    Plume="81717d",
    Rose="ed9b95",
    Liner="311b22",
    Honey="ffebba",
    Pupil="28161c",
    Gleam="fff8dd",
    Nose="4a2930",
    Mauve="69545f",
    Mouth="aa5357",
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-16)


def normals(p, t):
    a, b, c = p[t].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    return unit(
        np.column_stack(
            [np.bincount(t.ravel(), np.repeat(col, 3), minlength=len(p)) for col in face.T]
        )
    )


def subdivide(p, t):
    # Split and relax the welded vertices, including the soft weights.
    n = len(p)
    pairs = np.stack((t, np.roll(t, -1, axis=1)), axis=2).reshape(-1, 2)
    edges, inv = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    mid = p[edges].mean(1)
    ab, bc, ca = (n + inv).reshape(-1, 3).T
    a, b, c = t.T
    f = np.concatenate(
        [np.column_stack(q) for q in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
    )
    i, j = np.vstack((edges, edges[:, ::-1])).T
    count = np.bincount(i, minlength=n)
    adj = coo_matrix((1 / count[i], (i, j)), shape=(n, n)).tocsr()
    smoothed = 0.64 * p + 0.36 * (adj @ p)
    return np.vstack((smoothed, 0.65 * mid + 0.35 * smoothed[edges].mean(1))), f


def surface(p, r, power):
    q = p / r
    return q / np.maximum((np.abs(q) ** power).sum(1, keepdims=True), 1.0e-10) ** (1 / power)


def cheek(y):
    return 1.0 - 0.105 * y + 0.042 * np.exp(-(((y + 0.32) / 0.32) ** 2))


def muzzle(x, y):
    # Coordinates on the forward surface, measured from the head centre.
    v = y / RADII[1]
    u = x / (RADII[0] * cheek(v))
    return HEAD[2] + RADII[2] * np.maximum(0.001, 1 - np.abs(u) ** 2.23 - np.abs(v) ** 2.23) ** (
        1 / 2.23
    )


def plume(p):
    old = np.array(
        [
            [170, -145],
            [175, -198],
            [190, -237],
            [215, -261],
            [245, -280],
            [280, -292],
            [318, -295],
            [350, -288],
            [379, -273],
            [405, -255],
        ]
    )
    new = np.array(
        [
            [157, -163],
            [143, -214],
            [132, -255],
            [127, -285],
            [127, -313],
            [133, -341],
            [147, -366],
            [168, -385],
            [193, -395],
            [220, -396],
        ]
    )
    x = np.linalg.norm(np.diff(old, axis=0), axis=1).cumsum()
    phases = np.linspace(0, x[-1], 700)
    a, b = [CubicSpline(np.r_[0, x], q) for q in (old, new)]
    t = phases[np.argmin(((p[:, None, 1:] - a(phases)) ** 2).sum(2), axis=1)]
    delta = p[:, 1:] - a(t)
    old_dir, new_dir = unit(a(t, 1)), unit(b(t, 1))
    widen = (1.41 + 0.38 * t / x[-1])[:, None]

    def normal(v):
        return v[:, ::-1] * [1, -1]

    side = (delta * normal(old_dir)).sum(1, keepdims=True)
    along = (delta * old_dir).sum(1, keepdims=True)
    p[:, 1:] = b(t) + widen * (side * normal(new_dir) + along * new_dir)
    p[:, 0] *= widen.ravel()
    p[:, 0] -= 72 * (t / x[-1]) ** 1.4


def reshape(k, p):
    x, y, z = p.T.copy()
    if k == 0:
        q = surface(p - [0, 333, 85], [200, 159, 141], 2.23)
        q[:, 0] *= cheek(q[:, 1])
        return "Cheeks", HEAD + q * RADII
    if k == 3:
        q = surface(p - [0, 149, -25], [121, 93, 145], 2.27)
        q[:, 0] *= 1 - 0.118 * q[:, 1] - 0.04 * q[:, 2]
        q[:, 1] *= 1 - 0.077 * q[:, 2] + 0.025 * np.maximum(0, -q[:, 1])
        q[:, 2] += 0.065 * np.maximum(0, q[:, 2]) * (1 - q[:, 1])
        return "Coat", q * [193, 160, 225] + [0, 181, -27]
    if k in (1, 13):
        # The outer pinnae are the original weighted surfaces.
        return "Cheeks", np.column_stack((x * 0.805, 253 + (y - 334) * 0.76, 156 + (z - 73) * 1.12))
    if k in (4, 5, 10, 11):
        front = k in (5, 10)
        s = 1 if k in (10, 11) else -1
        u = np.clip((y - 28) / 92, 0, 1)
        radius = 0.85 - 0.10 * np.exp(-(((y - 48) / 28) ** 2)) + (0.42 if front else 0.87) * u
        p[:, 0] = s * (66 if front else 113) + (x - s * (58 if front else 64)) * radius
        p[:, 1] = y * 1.25
        shoulder = 141 + 11 * np.exp(-(((y - 46) / 39) ** 2)) - 36 * u**2
        p[:, 2] = (
            (shoulder if front else -123)
            + (z - (75 if front else -105)) * radius
            + 8 * np.exp(-(((y - 19) / 16) ** 2))
        )
        return "Paws", p
    if k == 6:
        plume(p)
        return "Plume", p
    raise ValueError(k)


def resculpt(model, data):
    (primitive,) = model["meshes"][0]["primitives"]
    a = {name: data(i) for name, i in primitive["attributes"].items()}
    p, back = np.unique(a["POSITION"].round(6), axis=0, return_inverse=True)
    t = back.ravel()[data(primitive["indices"]).reshape(-1, 3)]
    edge = t.ravel(), np.roll(t, -1, axis=1).ravel()
    count, label = connected_components(
        coo_matrix((np.ones(t.size), edge), shape=(len(p),) * 2), directed=False
    )
    if count != 14:
        raise ValueError("Unexpected Vuena geometry")
    weights = np.zeros((len(p), 20))
    np.add.at(weights, (back.reshape(-1, 1), a["JOINTS_0"]), a["WEIGHTS_0"])
    weights /= weights.sum(1, keepdims=True)
    for k in (3, 6, 4, 5, 10, 11, 0, 1, 13):
        ids = np.where(label == k)[0]
        tri = np.searchsorted(ids, t[label[t[:, 0]] == k])
        cloud = np.column_stack((1000.0 * p[ids], weights[ids]))
        for _ in range(1 if k == 0 else 2):
            cloud, tri = subdivide(cloud, tri)
        color, pos = reshape(k, cloud[:, :3].copy())
        if k == 6:
            i, j = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
            adj = coo_matrix((1 / np.bincount(i)[i], (i, j)), shape=(len(pos),) * 2).tocsr()
            for _ in range(6):
                pos = 0.37 * pos + 0.63 * (adj @ pos)
        yield f"Vuena.{k}", color, pos, tri, cloud[:, 3:]


def grid(x, y, z):
    p = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    ids = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    a, b, c, d = [f.ravel() for f in (ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:])]
    t = np.vstack([np.column_stack(q) for q in ((a, b, c), (a, c, d))])
    p = p.reshape(-1, 3)
    if np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 2].sum() < 0:
        t = t[:, ::-1]
    return p, t


def stroke(points, width, offset=2.0, depth=muzzle, steps=32):
    v = np.linspace(0, 1, steps)
    xy = CubicSpline(np.linspace(0, 1, len(points)), points)(v)
    r = np.interp(v, np.linspace(0, 1, len(width)), width)
    normal = unit(np.gradient(xy, axis=0)[:, ::-1]) * [1, -1]
    x, y = (
        xy[:, None] + (r[:, None] * normal)[:, None] * np.linspace(-0.5, 0.5, 4)[None, :, None]
    ).T
    return grid(x, y, depth(x, y) + offset)


def patch(cx, cy, rx, hi, lo, offset, depth=muzzle):
    u = np.sin(np.linspace(-1.56, 1.56, 41))[:, None]
    x = cx + rx * u
    v = np.linspace(0, 1, 9)
    y = cy + hi(u) * v + lo(u) * (1 - v)
    return grid(x, y, depth(x, y) + offset)


def disc(cx, cy, rx, ry, offset):
    return patch(
        cx, cy, rx, lambda u: ry * np.sqrt(1 - u * u), lambda u: -ry * np.sqrt(1 - u * u), offset
    )


def features():
    # The ink and eyes are real skinned surfaces, usable from another camera.
    def face(name, slot, mesh, bone=4):
        p, t = mesh
        p[:, :2] += HEAD[:2]
        return name, slot, p, t, bone

    for s in (-1, 1):
        cx = s * 52
        for radius, high, low, z, slot in (
            (40, 3.0, 33, 2.4, "Liner"),
            (34.8, -1.0, 26, 3.8, "Honey"),
        ):
            yield face(
                "Eye",
                slot,
                patch(
                    cx,
                    17,
                    radius,
                    lambda u: high + 3 * s * u + 1.4 * (1 - u * u),
                    lambda u: high + 3 * s * u - low * np.sqrt(1 - u * u),
                    z,
                ),
                6,
            )
        yield face(
            "Look",
            "Pupil",
            patch(
                s * 47,
                15,
                12,
                lambda u: 1.2 + 1.3 * s * u,
                lambda u: 1.2 + 1.3 * s * u - 19 * np.sqrt(1 - u * u),
                7.2,
            ),
            19,
        )
        yield face("Catchlight", "Gleam", disc(s * 47 - 4, 10, 2.15, 2.35, 8.4), 19)

        def pair(*pts):
            return [(s * x, y) for x, y in pts]

        yield face(
            "Lid", "Liner", stroke(pair((12, 14), (33, 17), (67, 20), (96, 20)), [4, 6, 5, 0.3], 9)
        )
        yield face(
            "Lower lid",
            "Liner",
            stroke(pair((15, 15), (35, 18), (71, 20), (89, 20)), [0.9, 6, 5, 0.3], 9.2),
            6,
        )
        yield face("Brow", "Liner", stroke(pair((16, 38), (19, 46), (26, 54)), [0.22, 3.7, 0.32]))
        for i in range(3):

            def sweep(x, y):
                a = np.abs(x)
                return muzzle(np.minimum(a, 113), y) - np.maximum(a - 113, 0) * 0.26

            y0 = -9 - 11 * i
            dest = (4, -21, -52)[i]
            yield face(
                "Whisker",
                "Liner",
                stroke(
                    pair(
                        (87, y0),
                        (113, 0.52 * y0 + 0.48 * dest + 1.5),
                        (145, dest + 2),
                        (166 - 4 * i, dest),
                    ),
                    [0.8, 4.1, 3.7, 0.22],
                    2.7,
                    sweep,
                ),
            )
        yield face(
            "Lip",
            "Liner",
            stroke(pair((0, -30), (3, -38), (10, -44), (19, -47)), [3, 5, 4, 0.27], 5),
        )

        # Pink ear lining with a narrow border. Pin it to the same ear rotation as the tip.
        def ear(x, y):
            return 201.0 - 0.0035 * (y - 116) ** 2 + 0.09 * (s * x - 90)

        for slot, size, d in (("Mauve", 1.0, 0), ("Rose", 0.84, 1.2)):
            u = np.linspace(0.001, 0.999, 34)[:, None]
            v = np.linspace(-1, 1, 14)
            x = s * (90 + 21 * u + 29 * size * (1 - u**1.4) ** 0.65 * v)
            y = 92 + size * (67 * u + 6 * (1 - v * v) * (1 - u)) - 6 * s * (x - s * 90) / 33
            yield face("InnerEar", slot, grid(x, y, ear(x, y) + d), 7 if s > 0 else 8)
    yield face(
        "Nose",
        "Nose",
        patch(
            0,
            -18,
            14.7,
            lambda u: 6 * np.sqrt(1 - u * u),
            lambda u: -11 * (1 - np.abs(u) ** 1.5) ** 0.67,
            6,
        ),
    )
    yield face("Bridge", "Liner", stroke([(0, -24), (0, -31), (0, -36)], [3.6, 4.2, 3.0], 4))
    yield face("Nose light", "Mauve", disc(-3, -16, 5.2, 1.2, 7.2))
    yield face("Chin", "Mauve", stroke([(-19, -77), (0, -81), (17, -75)], [0.2, 4.9, 0.2], 2))
    for cy, w, h, z, color in [(-52, 16, 16, 3.7, "Liner"), (-59, 10, 5.6, 4.7, "Mouth")]:
        p, t = disc(0, cy, w, h, z)
        p[:, 2] = muzzle(p[:, 0], -40.0) + z
        yield face("Meow", color, (p, t), 5)


def project(p, source, lift):
    # Project ears and toe lines onto the visible triangles and interpolate the
    # exact skin weights, including across the ankle and ear base.
    _, _, q, tri, w = source
    a, b, c = q[tri].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    weights = []
    for r in p:
        x, y = (r[:2] - a[:, :2]).T
        i, j = x * v[:, 1] - y * v[:, 0], y * u[:, 0] - x * u[:, 1]
        inside = np.where((i >= 0) & (j >= 0) & (i + j <= det) & (det > 1.0e-8))[0]
        if not len(inside):
            raise ValueError(f"Outside the {source[0]} surface {r}")
        z = a[inside, 2] + ((i * u[:, 2] + j * v[:, 2])[inside] / det[inside])
        k = inside[z.argmax()]
        r[2] = z.max() + lift
        s, t = i[k] / det[k], j[k] / det[k]
        weights.append([1 - s - t, s, t] @ w[tri[k]])
    return np.array(weights)


def character(model, data):
    skin = {k[0]: k for k in resculpt(model, data)}
    yield from skin.values()
    for name, color, p, t, j in features():
        if name == "InnerEar":
            j = project(
                p, skin["Vuena.13" if j == 7 else "Vuena.1"], 1.1 if color == "Mauve" else 2.2
            )
        yield name, color, p, t, j
    for k in (4, 5, 10, 11):
        cx = (66 if k in (5, 10) else 113) * (-1 if k in (4, 5) else 1)
        for s in (-1, 1):
            p, t = stroke(
                [(cx + 10 * s, 5), (cx + 10 * s, 15), (cx + 8 * s, 24), (cx + 6 * s, 27)],
                [1.9, 2.7, 1.8, 0.1],
                steps=12,
            )
            yield "Toe", "Liner", p, t, project(p, skin[f"Vuena.{k}"], 1.0)
