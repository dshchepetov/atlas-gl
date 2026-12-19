"""Build the example lorry, dressed stone, masonry wall and shot in metres."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "cache" / "cinema"
D.mkdir(parents=True, exist_ok=True)
bodies = [
    dict(name="deck", static=True, box=[119, 10, 1.02], position=[93, -48, 8.39]),
    *[
        dict(
            name="side" + str(s),
            static=True,
            box=[119, 0.75, 1.13],
            position=[93, -48 + s * 4.69, 9.465],
        )
        for s in [-1, 1]
    ],
    dict(name="shot", position=[68, -48, 10.43], velocity=[-18.5, 0, 3.8], mass=650, sphere=0.56),
]
parts = dict(shot="Shot")
size = [0.85, 1.08, 0.72]
for j in range(5):
    for i in range(-3, 4):
        name = "s%d_%d" % (j, i + 4)
        bodies.append(
            dict(
                name=name,
                box=size,
                position=[55, -48 + i * 1.086 + 0.12 * (j % 2), 8.9 + 0.36 + j * 0.72005],
                mass=380,
            )
        )
        parts[name] = "Stone"
sim = dict(
    source="Illustrative masonry impact",
    control="Shot passes above the wall",
    payoff="The top courses lose support",
    parts=parts,
    solve=dict(
        id="wall",
        kind="cascade",
        frames=123,
        start=27,
        driver="shot",
        witness="s2_4",
        miss_offset=[0, 0, 24],
        bodies=bodies,
    ),
)

rng = np.random.default_rng(1168)
v = []
uv = []
f = []


def face(vertices, cell):
    idx = len(v)
    v.extend(vertices)
    for k in range(1, len(vertices) - 1):
        f.append((idx, idx + k, idx + k + 1))
    u0 = (cell % 4) / 4
    v0 = (cell // 4) / 4
    uv.extend(
        [
            (u0 + 0.02 + x * 0.20, v0 + 0.02 + y * 0.20)
            for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)][: len(vertices)]
        ]
    )


def box(origin, dim, cell, R=None):
    points = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]) * 0.5 * dim
    points = points if R is None else points @ R.T
    points += origin
    for ids in [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]]:
        face(points[ids], cell)


def cyl(c, r, h, cell, axis=1, n=24):
    sides = []
    for a in np.linspace(0, np.pi * 2, n + 1):
        p = np.array([r * np.cos(a), r * np.sin(a), 0])
        p[[axis, 2]] = p[[2, axis]]
        sides.append([c + p + np.eye(3)[axis] * s * h for s in [-0.5, 0.5]])
    for a, b in zip(sides, sides[1:]):
        face([a[0], a[1], b[1], b[0]], cell)
        for k in [0, 1]:
            face([a[k], b[k], c + np.eye(3)[axis] * (k - 0.5) * h], cell)


def save(name):
    np.savez_compressed(
        D / (name + ".npz"),
        v=np.asarray(v, "f4"),
        uv=np.asarray(uv, "f4"),
        f=np.asarray(f, "u4"),
        smooth=False,
    )
    Image.fromarray(palette[::-1].copy()).save(D / (name + ".png"))
    v.clear()
    uv.clear()
    f.clear()


colors = [
    "#211f20",
    "#41403e",
    "#8f502b",
    "#bc783b",
    "#963022",
    "#ddb775",
    "#214250",
    "#dbb071",
    "#a99f79",
    "#524d43",
    "#ab8a62",
    "#ffc85a",
    "#25242b",
    "#827160",
    "#c5b6a1",
    "#7a2c20",
]
palette = np.zeros((1024, 1024, 3), dtype="u1")
for idx, h in enumerate(colors):
    y, x = (idx // 4) * 256, (idx % 4) * 256
    noise = rng.normal(0, 7, (256, 256, 1)) + rng.normal(0, 6, (256, 1, 1))
    palette[y : y + 256, x : x + 256] = np.clip(np.array(ImageColor.getrgb(h)) + noise, 0, 255)
box([0, 0, 0.68], [5.98, 1.66, 0.25], 0)
box([-1.11, 0, 1], [3.85, 2.1, 0.19], 3)
for j in range(6):
    for sign in [-1, 1]:
        box([-1.08, sign * 1.02, 1.11 + 0.14 * j], [3.86, 0.075, 0.132], 2 + j % 2)
for sign in [-1, 1]:
    for x in np.linspace(-2.95, 0.79, 5):
        box([x, sign * 1.07, 1.44], [0.085, 0.08, 1.04], 1)
    for x in [-2.84, 0.77]:
        box([x, 0, 1.44], [0.12, 2.07, 0.91], 2)
# Stitched canvas canopy with radial ribs, riveted oak cab, brass radiator, running boards.
for i in range(14):
    a, b = np.pi * i / 14, np.pi * (i + 1) / 14

    def hood(x, t, r=1.0):
        return [x, r * 1.04 * np.cos(t), 1.85 + r * 1.15 * np.sin(t)]

    face([hood(-3, a), hood(0.83, a), hood(0.83, b), hood(-3, b)], 8)
    for x in [-3, 0.83]:
        face([[x, 0, 1.85], hood(x, a), hood(x, b)], 8)
    for x in [-2.91, -1.68, -0.46, 0.65]:
        face(
            [hood(x, a, 1.01), hood(x + 0.05, a, 1.01), hood(x + 0.05, b, 1.01), hood(x, b, 1.01)],
            9,
        )
box([1.37, 0, 1.27], [1.18, 1.9, 1.16], 4)
box([1.37, 0, 2.14], [1.17, 1.89, 0.81], 6)
box([1.37, 0, 2.65], [1.47, 2.15, 0.16], 0)
box([2.53, 0, 1.26], [1.17, 1.44, 1.02], 4)
box([3.12, 0, 1.28], [0.09, 1.34, 0.9], 7)
for j in range(14):
    box([3.173, -0.55 + j * 0.085, 1.28], [0.022, 0.058, 0.8], 0)
box([3.1, 0, 0.67], [0.17, 2.24, 0.18], 1)
for sign in [-1, 1]:
    for x in [0.82, 1.35, 1.93]:
        box([x, sign * 0.948, 2.14], [0.056, 0.063, 0.95], 3)
    box([1.26, sign * 0.99, 0.69], [1.47, 0.34, 0.1], 2)
    box([1.29, sign * 0.97, 1.47], [0.85, 0.05, 0.41], 15)
    box([1.55, sign * 1.01, 1.64], [0.18, 0.06, 0.05], 7)
    cyl([2.94, sign * 0.87, 1.39], 0.155, 0.24, 7, 0)
    cyl([3.07, sign * 0.87, 1.39], 0.125, 0.05, 11, 0)
    for x in [-2.04, 2.39]:
        y = sign * 1.01
        cyl([x, y, 0.54], 0.54, 0.34, 0)
        cyl([x, sign * 1.18, 0.54], 0.405, 0.038, 3)
        cyl([x, sign * 1.21, 0.54], 0.315, 0.026, 1)
        cyl([x, sign * 1.22, 0.54], 0.15, 0.052, 7)
        for j in range(8):
            a = 2 * np.pi * j / 8
            cyl(
                [x + 0.243 * np.cos(a), sign * 1.234, 0.54 + 0.243 * np.sin(a)], 0.034, 0.02, 7, n=8
            )
        box([x, y, 1.13], [1.4, 0.42, 0.06], 0)
save("Wagon")
stone = Image.open(ROOT / "atlas_gl/materials/rock_face_03_diff_1k.jpg").convert("RGB")
stone = np.array(stone.resize((256, 256))).astype(float)
for idx in range(16):
    y, x = (idx // 4) * 256, (idx % 4) * 256
    palette[y : y + 256, x : x + 256] = np.clip(
        stone * rng.uniform(0.64, 1.07) * [1.05, 1.0, 0.92], 0, 255
    )


def masonry(c, d, color):
    # Recessed mortar joints, chamfered edges and end faces.
    q = np.array(d) * 0.5
    for axis in range(3):
        e, x, y = np.roll(np.eye(3), axis, axis=0)
        for s in [-1, 1]:
            corners = [
                c + (e * s + a * x + b * y) * (q - 0.032)
                for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            ]
            inner = np.array(corners) + s * 0.032 * e
            face(inner, color)
            for k in range(4):
                face([inner[k - 1], inner[k], corners[k], corners[k - 1]], color)
    box(c, np.array(d) - 0.055, 9)


masonry([0, 0, 0], size, 5)
save("Stone")
for j, b in enumerate(bodies):
    if b["name"].startswith("s") and b["name"] != "shot" and not b.get("static"):
        masonry(b["position"], size, j % 16)
save("Wall")
palette[:] = np.clip(palette.astype(float) * 0.21, 0, 255)


def orb(a, t):
    return [0.56 * np.cos(a) * np.sin(t), 0.56 * np.sin(a) * np.sin(t), 0.56 * np.cos(t)]


for i in range(32):
    for j in range(16):
        a, b = i * np.pi / 16, (i + 1) * np.pi / 16
        t, u = j * np.pi / 16, (j + 1) * np.pi / 16
        face([orb(a, t), orb(a, u), orb(b, u), orb(b, t)], 4)
save("Shot")
