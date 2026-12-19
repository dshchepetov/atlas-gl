"""Trace a six-metre alignment error against the real tower mesh for the film."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "atlas_gl"))
from glkit import look
from spatial_gl import check_route


@lru_cache(None)
def test_path():
    # The correct bridge centreline runs along y = -48. Shift only the approach.
    with np.load(ROOT / "cache/village/Town.npz", allow_pickle=False) as mesh:
        v, f = mesh["v"], mesh["f"]

    def blocked(endpoint, offset):
        try:
            check_route(
                np.array([[84.0, -48.0 + offset, 10.5], [endpoint, -48.0 + offset, 10.5]]),
                v,
                f,
                True,
            )
        except ValueError as err:
            if "intersects architecture" in str(err):
                return True
            raise
        return False

    if blocked(26.0, 0) or not blocked(26.0, -6):
        raise ValueError("This gate no longer illustrates the same obstruction")
    clear, hit = 84.0, 26.0
    for _ in range(14):
        mid = (clear + hit) / 2
        if blocked(mid, -6):
            hit = mid
        else:
            clear = mid
    keys = np.asarray(
        json.loads((ROOT / "examples/diorama.json").read_text(encoding="utf-8"))["camera"]
    )
    lens = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)
    return hit, lens


def project_test(t):
    x, lens = test_path()
    pose = lens(t)
    vp, _ = look(pose[:3], pose[3:])
    pts = np.array([[84, -54, 10.5, 1.0], [x, -54, 10.5, 1.0]]) @ vp.T
    ndc = pts[:, :2] / pts[:, 3:4]
    return (ndc * [1, -1] + 1) * [960.0, 540.0]


if __name__ == "__main__":
    print("Tower contact at x =", round(test_path()[0], 3), "m")
    print("In frame at", project_test(1.75)[1])
