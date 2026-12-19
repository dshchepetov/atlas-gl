"""Clip route strips before dividing by camera depth and measuring pixel length."""

import numpy as np


def visible_runs(xy, height, progress, vp, canvas, margin=192.0):
    """Yield disjoint pixel polylines, flagging the one with the moving tip.

    The margin keeps ribbon caps, smoothing and wide campaign strokes offscreen.
    An old waypoint behind the eye must never consume the screen sampling budget.
    """
    if len(xy) < 2 or progress <= 0:
        return
    canvas = np.asarray(canvas, dtype=float)
    end = np.clip(progress, 0, 1) * (len(xy) - 1)
    count = int(np.ceil(end)) + 1
    points = np.column_stack((xy[:count], height[:count], np.ones(count)))
    points[-1] += (count - 1 - end) * (points[-2] - points[-1])
    clip = points @ vp.T
    x, y, z, w = clip.T
    sx, sy = 1.0 + 2.0 * margin / canvas
    # Positive half-spaces of the padded OpenGL frustum. Clip in homogeneous
    # coordinates so even a segment with two invisible ends can cross the view.
    planes = np.column_stack((sx * w + x, sx * w - x, sy * w + y, sy * w - y, w + z, w - z))
    a, b = planes[:-1], planes[1:]
    crosses = (a < 0) != (b < 0)
    fraction = np.divide(a, a - b, out=np.zeros_like(a), where=crosses)
    lo = np.max(np.where(a < 0, fraction, 0.0), axis=1)
    hi = np.min(np.where(b < 0, fraction, 1.0), axis=1)
    visible = np.flatnonzero((lo < hi) & ~np.any((a < 0) & (b < 0), axis=1))
    if not len(visible):
        return
    # Split on a hidden vertex too. Connecting two re-entry points can draw a
    # false diagonal across the viewport even when the original path went around it.
    split = np.flatnonzero((np.diff(visible) > 1) | (hi[visible[:-1]] < 1)) + 1
    for run in np.split(visible, split):
        first, last = run[0], run[-1]
        q = clip[first : last + 2].copy()
        q[0] = clip[first] + lo[first] * (clip[first + 1] - clip[first])
        q[-1] = clip[last] + hi[last] * (clip[last + 1] - clip[last])
        pixels = (q[:, :2] / q[:, 3:4] + 1) * (canvas * 0.5)
        yield pixels, bool(last == count - 2 and hi[last] == 1.0)
