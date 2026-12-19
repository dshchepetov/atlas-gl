"""Set up the valley with a nonuniform grid, concentrating samples at the bridge."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator

here = Path(__file__).parent.resolve()
out = here.parents[1] / "cache" / "village"
out.mkdir(exist_ok=True, parents=True)


def sm(a, b, x):
    q = np.clip((x - a) / (b - a), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def mix(a, b, x):
    return a + (b - a) * x


def norm(p):
    p = np.asarray(p, dtype=float)
    return p / np.linalg.norm(p)


def curve(pts):
    pts = np.array(pts)
    return CubicSpline(pts[:, 0], pts[:, 1], bc_type="natural")


channel = curve(
    [
        [-1800, 390],
        [-1040, 365],
        [-820, 211],
        [-585, 58],
        [-440, 18],
        [-285, 105],
        [-188, 129],
        [-113, 105],
        [-47, 87],
        [26, 100],
        [112, 129],
        [206, 98],
        [283, 63],
        [395, 101],
        [570, 222],
        [739, 268],
        [895, 240],
        [1300, 357],
        [2000, 840],
        [3000, 1010],
        [6200, 1734],
    ]
)


def river(y):
    return channel(y) + 1.62 * np.sin(0.052 * y) + 0.73 * np.sin(y * 0.116)


def width(y):
    return (
        32
        + 3 * np.cos(0.036 * y)
        + 5 * np.sin(0.016 * y)
        + 7 * np.cos(0.007 * y)
        + 6 * sm(-105, -400, y)
        - 13 * sm(130, 640, y)
    )


def ax(n, lo, hi, r=270):
    return (np.sinh(np.linspace(np.arcsinh(lo / r), np.arcsinh(hi / r), n)) * r).astype("f4")


xs = ax(1632, -5840, 6370, 262)
ys = ax(1488, -1580, 6380, 238)


def ground():
    z = np.load(out / "H.npy")
    lookup = RegularGridInterpolator((ys, xs), z, bounds_error=False, fill_value=None)

    def sample(x, y):
        return lookup((y, x))

    return sample


def baseground():
    H = np.load(here / "valley.npz", allow_pickle=False)["height"].astype("f4") / 32.0
    # Grade the roadbed under the paving before sampling the walking path.
    x, y = xs[None, :], ys[:, None]
    plaza = sm(-85, -78, x) * sm(42, 34, x) * sm(-66, -60, y) * sm(-27, -33, y)
    lane = sm(16, 11, abs(x + 57)) * sm(-68, -58, y) * sm(29, 21, y)
    H = mix(H, 6.6, np.maximum(plaza, lane)).astype("f4")
    np.save(out / "H.npy", H)
    print(H.shape, H.min(), H.max())
    G = ground()
    routeXY = np.array(
        [
            (230, -950),
            (200, -690),
            (105, -559),
            (107, -464),
            (140, -356),
            (198, -263),
            (207, -193),
            (194, -123),
            (171, -71),
            (157, -52),
            (142, -48),
            (110, -48),
            (72, -48),
            (34, -48),
            (0, -48),
            (-40, -48),
            (-53, -45),
            (-57, -35),
            (-57, 3),
            (-57, 57),
            (-58, 92),
            (-47, 126),
            (-28, 149),
            (1, 180),
            (10, 214),
            (0, 267),
            (6, 326),
            (31, 384),
            (55, 450),
            (92, 523),
            (129, 584),
            (161, 673),
            (162, 753),
            (143, 864),
            (165, 935),
            (195, 1037),
            (210, 1138),
            (251, 1200),
            (305, 1289),
            (344, 1408),
            (418, 1517),
        ],
        float,
    )
    L = np.cumsum([0] + list(np.linalg.norm(np.diff(routeXY, axis=0), axis=1)))
    XY = CubicSpline(L, routeXY)(np.linspace(0, L[-1], 4300))
    x, y = XY.T
    z = G(x, y)
    z = np.maximum(z, np.where((x > 30) & (x < 152) & (np.abs(y + 48) < 7), 8.9, 0))
    import scipy.ndimage as ndi

    z = ndi.gaussian_filter1d(z, 2.1)
    np.save(out / "route.npy", np.c_[x, y, z + 1.6])
    print("way", L[-1])


if __name__ == "__main__":
    baseground()
