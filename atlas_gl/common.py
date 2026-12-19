"""Coordinates, smoothed interpolation and shared paths for the two renderers."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

home = Path(__file__).parent.resolve()
repo = home.parent
geo = repo / "cache" / "geo"
fontdir = repo / "assets" / "fonts"
radius = 1536.0


def sky(x):
    return np.clip(x, 0.0, 1.0)


def sm(a, b, x):
    q = sky((x - a) / (b - a))
    return q * q * (3.0 - 2.0 * q)


def mix(a, b, x):
    return a + (b - a) * x


def norm(a):
    return a / np.linalg.norm(a)


def even(p, n=380, sigma=0.0):
    p = np.asarray(p)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=-1) > 0.0001]]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    v = CubicSpline(d / d[-1], p)(np.linspace(0, 1, n))
    if sigma > 0:
        v = gaussian_filter1d(v, sigma, axis=0, mode="nearest")
    v[0] = p[0]
    v[-1] = p[-1]
    return v


sun = norm(np.array([-0.62, 0.62, 0.49]))


def getZ(h, p):
    s = len(h) - 1
    v = ((np.asarray(p) + radius) * s / (2 * radius)).clip(0, s - 0.001)
    i = v.astype(int)
    x, y = i[..., 0], i[..., 1]
    u, v = (v - i)[..., 0], (v - i)[..., 1]
    return mix(mix(h[y, x], h[y, x + 1], u), mix(h[y + 1, x], h[y + 1, x + 1], u), v)
