"""Shared cloth topology and moving contact planes in Atlas units."""

from functools import lru_cache

import humanoid as human
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from stage import circle, norm

ROWS = np.arange(13, 59, 4)
COLS = np.arange(0, 96, 4)
TORSO = len(ROWS) * len(COLS)
# The sleeve has a fixed cap over the shoulder and a soft, hemmed opening.
LANES = 16
DEPTH = np.array([-58, -42, -23, -1, 22, 45, 68, 91, 114, 136, 157], float)
WIDTH = np.array([9, 42, 59, 68, 73, 75, 78, 80, 82, 84, 86], float)
SLEEVE = len(DEPTH) * LANES
DENSE = np.linspace(0, len(DEPTH) - 1, 41)


def ring(depth, width, sides):
    u, v = circle(sides)
    direction = np.stack((u, np.zeros_like(u), v), axis=1)
    return depth[:, None, None] * [0, 1, 0] + width[:, None, None] * direction, direction


COARSE, NORMAL = ring(DEPTH, WIDTH, LANES)
FINE, RADIAL = ring(
    *PchipInterpolator(np.arange(len(DEPTH)), np.stack((DEPTH, WIDTH), axis=1))(DENSE).T, 48
)
# Tangent planes of nested chest ellipses, with ease between body and cloth.
r = human.BODY - human.BODY.mean(axis=1, keepdims=True)
r[:, :, 1] = 0
CHEST = norm(r / np.maximum(np.abs(r).max(axis=1, keepdims=True), 1) ** 2)
EASE = np.interp(np.arange(len(human.BODY)), [0, 13, 28, 47, 60, 67], [4, 6, 9, 13, 9, 5])[
    :, None, None
]
SLACK = np.maximum(3.0, WIDTH - 66.0)


def basis(a, b):
    # Minimal swing away from the neutral, hanging upper arm. A fixed camera
    # vector would flip the cuff at the point where the arm faces the lens.
    y = norm(b - a)
    v = np.cross([0.0, 1.0, 0.0], y)
    x = np.array([1.0, 0.0, 0.0])
    if y[1] < -0.99999:
        x = norm(np.cross(y, [0, 0, 1.0]))
    else:
        x = x + np.cross(v, x) + np.cross(v, np.cross(v, x)) / (1 + y[1])
    return np.column_stack((x, y, np.cross(x, y)))


@lru_cache(maxsize=32)
def rest(rig):
    if rig.build == 1 and rig.top != "cardigan":
        return human.BODY
    body = human.BODY.copy()
    # Leave the neckline pinned and grade the side seam into the armhole.
    width = np.interp(
        np.arange(len(body)),
        [0, 9, 24, 44, 63],
        [1, rig.build, rig.build, rig.build**1.5, rig.build],
    )
    if rig.top == "cardigan":
        # Shape the waist and let the two tails fall outside the belt.
        width *= np.interp(
            np.arange(len(body)), [0, 16, 30, 39, 55, 67], [1, 1, 0.91, 0.92, 1.12, 1.12]
        )
        body[:, :, 1] += np.interp(np.arange(len(body)), [0, 34, 55, 67], [0, 0, 69, 69])[:, None]
        body[:, :, 2] *= np.interp(
            np.arange(len(body)), [0, 24, 44, 55, 67], [1, 1, 1.02, 1.34, 1.36]
        )[:, None]
    body[:, :, 0] *= width[:, None]
    return body


def coarse(p):
    R = p["body_rot"]
    xyz = [rest(p["rig"])[ROWS[:, None], COLS].reshape(-1, 3) @ R.T + p["torso"]]
    normal = [CHEST[ROWS[:, None], COLS].reshape(-1, 3) @ R.T]
    axes = []
    for m in (-1, 1):
        h = p["hands"][m]
        rot = basis(h["a"], h["b"])
        axes.append(rot)
        # Disjoint simulation islands. The shoulder cap overlaps the shirt
        # by design. Keep unrelated vertices out of NeDO's self-contact.
        xyz.append(COARSE.reshape(-1, 3) @ rot.T + h["a"] + [m * 1200, 0, 0])
        normal.append(np.tile(NORMAL @ rot.T, (len(DEPTH), 1)))
    return np.concatenate(xyz), np.concatenate(normal), axes


def clearance():
    return np.r_[np.repeat(EASE[ROWS, 0, 0], len(COLS)), np.tile(np.repeat(SLACK, LANES), 2)]


def outside(delta, normals, ease):
    gap = np.sum(delta * normals, axis=-1, keepdims=True) + ease
    return delta - np.minimum(gap, 0) * normals


def sleeve(h, delta):
    # Interpolate deformation in arm space, then apply the solved upper arm.
    d = 17 * np.tanh(delta / 17)
    d = CubicSpline(
        np.arange(LANES + 1), np.concatenate([d, d[:, :1]], axis=1), axis=1, bc_type="periodic"
    )(np.arange(48) / 3)
    d = CubicSpline(np.arange(len(DEPTH)), d)(DENSE)
    free = np.maximum(3.0, FINE[:, 0, 0] - 66.0)[:, None, None]
    d = outside(d, RADIAL, free)
    surface = FINE + d
    # Cuff binding and inside facing share vertices with the simulated rim.
    end = surface[-1]
    edge = end + [0, 4, 0] - 0.9 * RADIAL
    inside = end + [0, 5, 0] - 3.4 * RADIAL
    facing = end + [0, 3, 0] - 34 * RADIAL
    surface = np.concatenate([surface, [edge, inside, facing]])
    return surface @ basis(h["a"], h["b"]).T + h["a"]
