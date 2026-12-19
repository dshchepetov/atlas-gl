"""Bake the meadow and river meshes, their UVs and the procedural colour plates."""

import cv2
import numpy as np
from stage import out, river, sm, width, xs, ys

rng = np.random.default_rng(9073)


def noise(n, f, h=None):
    return cv2.resize(
        rng.standard_normal((f, f), dtype="f4"), (n, h or n), interpolation=cv2.INTER_CUBIC
    )


def save(name, col):
    buf = np.uint8(np.clip(col, 0.0, 255.0))
    assert cv2.imwrite(
        str(out / (name + ".png")),
        np.ascontiguousarray(buf[::-1, :, ::-1]),
        [cv2.IMWRITE_PNG_COMPRESSION, 2],
    )


def mesh(name, verts, uv, faces, smooth=False):
    v = np.asarray(verts, "f4").reshape(-1, 3)
    i = np.asarray(faces, "i4").reshape(-1, 3)
    tex = np.asarray(uv, "f4").reshape(-1, 2)
    assert np.isfinite(v).all() and len(v) == len(tex)
    np.savez(out / (name + ".npz"), v=v, uv=tex, f=i, smooth=smooth)
    print(name, len(v), len(i), flush=True)


def surface(name, x, y, z):
    h, w = z.shape
    uv = np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), axis=-1).astype("f4")
    k = np.arange(h * w, dtype="i4").reshape(h, w)[:-1, :-1].ravel()
    f = np.c_[k, k + 1, k + w + 1, k, k + w + 1, k + w].reshape(-1, 3)
    mesh(name, np.stack([x, y, z], axis=-1), uv, f, True)


def terrain():
    H = np.load(out / "H.npy")
    X, Y = np.meshgrid(xs, ys)
    surface("Meadow", X, Y, H)
    dy, dx = np.gradient(H, ys, xs)
    n = 4096
    v, u = np.meshgrid(
        np.arange(n, dtype="f4") * (len(ys) - 1) / (n - 1),
        np.arange(n, dtype="f4") * (len(xs) - 1) / (n - 1),
        indexing="ij",
    )

    def interp(arr):
        return cv2.remap(arr, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    x, y, z = interp(X), interp(Y), interp(H)
    slope = cv2.GaussianBlur(interp(np.hypot(dx, dy)), (0, 0), 2)
    k1, k2, k3, k4, k5 = [noise(n, p) for p in (25, 70, 200, 770, 2480)]
    grit = 0.64 * k5 + 0.24 * k4 + 0.12 * k3
    grain = 0.62 * k1 + 0.47 * k2 + 0.36 * k3 + 0.22 * k4 + 0.18 * k5

    def rgb(a):
        return np.array(a, "f4")

    def grade(col, b, t):
        return col + (rgb(b) - col) * t[..., None]

    ice = sm(374, 684, z - 108 * slope + 27 * grain + 23 * k2 - 45 * interp(dy))
    cliff = sm(0.38, 1.22, slope + grain * 0.19 + grit * 0.15)
    pine = (
        sm(0.04, 0.53, 0.30 + 0.32 * k1 + 0.11 * k2 + 0.09 * k3 + grit * 0.12)
        * sm(3.0, 68, z)
        * sm(446.0, 201.0, z)
        * (1.0 - cliff)
    )
    meadow = grade(
        rgb((140, 152, 91)),
        (176, 143, 69),
        sm(-0.85, 1.7, 0.64 * k1 + 0.7 * k2 + 0.37 * k3 + 0.17 * k4),
    )
    meadow = grade(meadow, (128, 133, 109), sm(90, 510, z))
    cliffCol = grade(rgb((73, 77, 80)), (159, 153, 146), sm(-0.45, 1.0, grain + 0.24 * k5))
    col = grade(meadow, cliffCol, cliff)
    col = grade(col, (35, 63, 51), pine)
    # Tiny plots laid out in strips across the valley floor.
    fields = sm(28, 6, z) * sm(0.31, 0.09, slope) * sm(156, 223, np.hypot(x + 40, y))
    r = x * 0.92 + y * 0.38 + 3 * k1 + 0.30 * k2
    s = y * 0.92 - x * 0.38 + 3 * k2
    plaid = np.sin(np.floor(r / 30) * 6.935 + np.floor(s / 80) * 11.15)
    fcol = grade(rgb((116, 130, 67)), (192, 163, 91), 0.5 + 0.45 * plaid)
    fcol *= 1 + 0.038 * np.sin(r * 7.5)[:, :, None] - 0.23 * (np.mod(r, 30) < 1.9)[:, :, None]
    col = grade(col, fcol, fields * 0.94)
    # Layered seams, ice-filled gullies and shaded pockets.
    seams = np.sin(z * 1.76 + x * 0.42 + grain * 3.1)
    col *= np.maximum(
        0.35,
        1.0 + grit * 0.16 + grain * 0.11 + 0.11 * seams * cliff - 0.14 * cliff * (abs(k4) < 0.18),
    )[:, :, None]
    col = grade(col, (228, 236, 240), ice)
    col = grade(col, (203, 215, 221), sm(0.45, 1.0, ice) * sm(-0.12, 0.68, grit))
    # A dirt road and worn paths through the settlement.
    route = np.load(out / "route.npy")
    mask = np.full((n, n), 255, "u1")

    def line(xy, l):
        xy = np.array(xy)
        pts = (
            np.c_[
                np.interp(xy[:, 0], xs, np.arange(len(xs))) * (n - 1) / (len(xs) - 1),
                np.interp(xy[:, 1], ys, np.arange(len(ys))) * (n - 1) / (len(ys) - 1),
            ]
            .round()
            .astype("i4")
        )
        cv2.polylines(mask, [pts], False, 0, l)

    line(route[:, :2], 5)
    line([(-57, 0), (-57, -160), (-127, -225), (-295, -254), (-520, -276)], 3)
    line([(-189, -40), (-144, -48), (18, -48)], 4)
    for X0 in [-128, -94, -19, 8]:
        line([(X0, -97), (X0, 40)], 2)
    for Y0 in [-78, -10, 24]:
        line([(-131, Y0), (18, Y0)], 2)
    road = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    col = grade(col, (195, 168, 122), sm(5.0, 1.0, road + 0.6 * k4) * 0.83)
    shore = abs(x - river(y).astype("f4")) - width(y)
    col = grade(col, (153, 138, 111), sm(6.0, 0.0, shore + 1.6 * grit))
    col *= np.maximum(0.35, 1.0 + 0.066 * k5 + 0.056 * k4 + 0.063 * k3)[:, :, None]
    for sigma, weight in [(6, 0.060), (30, 0.08), (100, 0.105)]:
        lo = cv2.resize(cv2.GaussianBlur(H, (0, 0), sigma * 0.4), (n, n))
        col *= (1 - weight * sm(0.02, 0.63, (lo - z) / sigma))[:, :, None]
    save("Meadow", cv2.GaussianBlur(col, (0, 0), 0.43) * np.array([0.78, 0.815, 0.76], "f4"))
    del col, cliffCol, meadow, plaid, fcol
    # Water surface, moving specular glints come from the changing viewing angle.
    curveY = np.sinh(np.linspace(np.arcsinh(-1450 / 480), np.arcsinh(1780 / 480), 1640)) * 480
    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, 158), curveY)
    xx = river(yy) + xx * (width(yy) + 5)
    zz = (
        0.043 * np.sin(yy * 1.7 + xx * 0.62)
        + 0.059 * np.sin(1.48 * xx + yy * 0.81)
        + 0.054 * rng.normal(size=xx.shape)
    )
    surface("Stream", xx, yy, zz)
    U, V = np.meshgrid(np.linspace(-1.0, 1.0, 1024), np.linspace(0.0, 1.0, 2048))
    fl = noise(1024, 143, 2048)
    water = grade(
        rgb((18, 70, 81)),
        (77, 156, 139),
        np.clip(0.19 + 0.16 * noise(1024, 42, 2048) + sm(0.31, 0.94, abs(U) + 0.08 * fl), 0, 1),
    )
    water *= np.maximum(0.4, 1.0 + 0.069 * fl + 0.045 * noise(1024, 512, 2048))[:, :, None]
    save("Stream", water)


def paving():
    """A coursed stone street with a shallow ramp from the gate to the square."""
    x, y = np.meshgrid(np.linspace(-78, 33.6, 321), np.linspace(-59, 20, 245))
    z = 6.67 + 2.22 * sm(14, 33.6, x)
    v = np.stack([x, y, z], axis=-1)
    uv = np.stack([(x + 78) / 111.6, (y + 59) / 79], axis=-1)
    k = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    lane = np.abs(x[:-1, :-1] + 57) < 9.7
    plaza = (y[:-1, :-1] < -34) & ((np.abs(y[:-1, :-1] + 48) < 4.03) | (x[:-1, :-1] < 11))
    k = k[lane | plaza]
    n = x.shape[1]
    mesh("Paving", v, uv, np.c_[k, k + 1, k + n + 1, k, k + n + 1, k + n], True)
    # Stagger the joints and bake a small bevel and wear into each block.
    iy, ix = np.indices((1536, 2048), dtype="f4")
    iy = iy / 6.4
    ix = ix / 10.8 + 0.5 * (np.floor(iy) % 2)
    tones = np.random.default_rng(42).normal(1, 0.092, (242, 194)).astype("f4")
    value = tones[iy.astype(int), ix.astype(int)]
    seam = np.minimum(0.5 - abs(ix % 1 - 0.5), 0.5 - abs(iy % 1 - 0.5))
    value *= 0.55 + 0.45 * sm(0, 0.15, seam)
    value += 0.035 * noise(2048, 720, 1536) + 0.049 * noise(2048, 42, 1536)
    save("Paving", value[..., None] * np.array([158, 144, 122], "f4"))


if __name__ == "__main__":
    terrain()
    paving()
