"""Spatial preflight. Executed before creating the encoder, for terrain and diorama views."""

import numpy as np
from atlas_spatial import need, validate_detail


def sample_path(p):
    p = np.asarray(p, dtype=float)
    need(
        p.ndim == 2 and p.shape[1] == 3 and 3 <= len(p) <= 100000 and np.isfinite(p).all(),
        "finite XYZ path",
    )
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    need(
        1 < lengths[-1] < 20000 and np.all(np.diff(lengths) > 1e-6),
        "check repeated path samples and units",
    )
    t = np.linspace(0, lengths[-1], max(len(p), int(lengths[-1] * 3) + 1))
    return np.stack([np.interp(t, lengths, v) for v in p.T], axis=1)


def check_route(p, v, f, solid=False):
    """Sample support under the line and intersect every segment with nearby wall triangles."""
    lo, hi = p.min(axis=0) - 4, p.max(axis=0) + 4
    near = []
    for start in range(0, len(f), 100000):
        tri = v[f[start : start + 100000]]
        near.append(tri[((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(axis=1)])
    tri = np.concatenate(near).astype(float)
    support = np.full(len(p), np.inf)
    if not len(tri):
        return support
    low, high = tri.min(1), tri.max(1)
    for start in range(0, len(p), 64):
        points = p[start : start + 65]
        lower, upper = points.min(0), points.max(0)
        mask = ((low[:, :2] <= upper[:2]) & (high[:, :2] >= lower[:2])).all(1)
        if not mask.any():
            continue
        a, b, c = tri[mask].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        n = np.cross(ab, ac)

        def inside(q):
            return (
                (np.einsum("ijk,jk->ij", np.cross(ab, q - a), n) >= -1e-8)
                & (np.einsum("ijk,jk->ij", np.cross(c - b, q - b), n) >= -1e-8)
                & (np.einsum("ijk,jk->ij", np.cross(a - c, q - c), n) >= -1e-8)
            )

        offsets = points[:, None, :] - a
        side = np.einsum("ijk,jk->ij", offsets, n)
        if solid and len(points) > 1:
            cross = (side[:-1] * side[1:] <= 0) & (np.abs(np.diff(side, axis=0)) > 1e-9)
            if cross.any():
                t = side[:-1] / np.where(cross, side[:-1] - side[1:], 1.0)
                q = (
                    points[:-1, None, :]
                    + np.diff(points, axis=0)[:, None, :] * np.where(cross, t, 0.0)[:, :, None]
                )
                need(
                    not (cross & inside(q)).any(),
                    "path intersects architecture; check gate, wall or deck",
                )
        valid = np.abs(n[:, 2]) > 1e-7
        dz = side / np.where(valid, n[:, 2], 1.0)
        q = points[:, None, :] - np.where(valid, dz, 0.0)[:, :, None] * [0.0, 0.0, 1.0]
        gap = np.where(valid & inside(q) & (dz >= -0.04), dz, np.inf).min(1)
        s = support[start : start + len(points)]
        s[:] = np.minimum(s, gap)
    return support


def relation(reason, probe, path, points):
    if reason in ("detour", "grade"):
        need(path is not None, "spatial route missing")
        heights = path[:, 2]
        need(np.ptp(heights) > 0.1, "route shows no slope")
        if reason == "detour":
            need(
                heights.max() > max(heights[0], heights[-1]) + 0.1,
                "detour needs ascent and descent",
            )
    if reason == "inside" and path is not None:
        gate = np.asarray(probe.get("portal", []), float)
        need(
            gate.shape == (2, 3) and np.isfinite(gate).all(), "define the opening as two XYZ jambs"
        )
        edge = gate[1, :2] - gate[0, :2]
        need(np.linalg.norm(edge) > 0.1, "empty portal")
        d = path[:, :2] - gate[0, :2]
        side = d[:, 0] * edge[1] - d[:, 1] * edge[0]
        need(side[0] * side[-1] < 0, "path must change sides of the actual opening")
        i = np.where(side[:-1] * side[1:] <= 0)[0][0]
        q = d[i] + side[i] / (side[i] - side[i + 1]) * (d[i + 1] - d[i])
        need(0 < q @ edge < edge @ edge, "path goes around the gate")
    if reason == "sight":
        need(
            np.allclose(points, points[0]), "use the same sight target before and after the reveal"
        )
    elif path is None:
        need(np.linalg.norm(points[0] - points[-1]) > 0.1, "show distinct anchors")


def observe(spec, motion, draw, points, path=None):
    """Sample the real depth buffer, including occluders and the native aspect."""
    from OpenGL import GL as g

    import __main__ as c

    detail = spec["spatial"]
    validate_detail(detail)
    probe = spec["probe"]
    times = probe["times"]
    need(
        len(times) == 3
        and 0 <= times[0] < times[1] < times[2] <= spec["seconds"] - 1 / spec["fps"]
        and min(np.diff(times)) >= 1 / spec["fps"],
        "give three distinct on-screen frame times",
    )
    points = np.asarray(points, float)
    need(points.shape == (3, 3) and np.isfinite(points).all(), "three world anchors")
    relation(detail["reason"], probe, path, points)
    visible = []
    projected = []

    def project(p):
        clip = c.vp @ np.r_[p, 1.0]
        need(clip[3] > 1 and abs(clip[2]) < clip[3], "witness behind lens")
        screen = (clip[:2] / clip[3] + 1.0) * 0.5
        need(
            np.all((screen > 0.045) & (screen < 0.955)), "reframe the spatial witness at " + str(t)
        )
        pixel = (screen * np.array([c.W, c.H])).astype(int)
        depth = g.glReadPixels(
            int(pixel[0]) - 1, int(pixel[1]) - 1, 3, 3, g.GL_DEPTH_COMPONENT, g.GL_FLOAT
        )
        z = 18000.0 / (18000.0 - 17999.0 * float(np.median(np.asarray(depth))))
        need(z < 17900, "spatial witness points into empty sky")
        return screen, bool(clip[3] <= z + max(0.25, 0.001 * clip[3]))

    span = None
    for i, (t, p) in enumerate(zip(times, points)):
        motion(t)
        draw(t)
        c.scenery.use()
        screen, seen = project(p)
        visible.append(seen)
        projected.append([float(round(x, 4)) for x in screen])
        if i == 1 and detail["reason"] == "scale":
            a, va = project(points[0])
            b, vb = project(points[2])
            span = float(np.linalg.norm((a - b) * c.canvas) / c.canvas[0])
            need(va and vb and span >= 0.12, "show both scale anchors clearly at the middle cue")
    expected = [False, True, True] if detail["reason"] == "sight" else [True] * 3
    need(visible == expected, f"expected visibility {expected}, observed {visible}")
    motion(0)
    return dict(
        decision=detail,
        times=times,
        reason=detail["reason"],
        visibility=visible,
        span=span,
        projected=projected,
        checked=True,
        demo=spec.get("rights") == "demo",
    )
