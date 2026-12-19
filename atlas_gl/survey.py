"""All distances are in metres. Sight tests are geometric, never historical assertions."""

import numpy as np
from atlas_spatial import need
from contracts import project_file
from spatial_gl import check_route


def profile(points):
    p = np.asarray(points, float)
    need(
        p.ndim == 2 and p.shape[1] == 3 and len(p) > 1 and np.isfinite(p).all(),
        "invalid slope samples",
    )
    steps = np.diff(p, axis=0)
    run = np.linalg.norm(steps[:, :2], axis=1)
    need(np.all(run > 1e-7), "zero horizontal distance")
    rise = steps[:, 2]
    grade = rise / run * 100
    return dict(
        samples=len(p),
        run_m=float(run.sum()),
        distance_m=float(np.linalg.norm(steps, axis=1).sum()),
        climb_m=float(rise.clip(min=0).sum()),
        descent_m=float((-rise).clip(min=0).sum()),
        net_pct=float(rise.sum() / run.sum() * 100),
        steepest_pct=float(grade[np.argmax(abs(grade))]),
    )


def terrain(region, world, spec):
    from common import getZ

    rows = {}
    for i, xy in world.items():
        if spec["layers"][i]["kind"] == "route":
            xyz = np.c_[xy * region.width * 1000 / 3072, getZ(region.elevation, xy)]
            rows[str(i)] = profile(xyz)
    return rows


def nearest(start, end, v, f):
    """Two-sided segment/triangle test in bounded memory, excluding the two endpoints."""
    a, b = np.array([start, end], float)
    length = np.linalg.norm(b - a)
    need(length > 0.002 and np.isfinite(length), "empty sight line")
    direction = (b - a) / length
    low, high = np.minimum(a, b), np.maximum(a, b)
    best = None
    for i in range(0, len(f), 65536):
        tri = v[f[i : i + 65536]]
        tri = tri[((tri.min(1) <= high) & (tri.max(1) >= low)).all(1)].astype(float)
        if not len(tri):
            continue
        p, q, r = tri.transpose(1, 0, 2)
        e1, e2 = q - p, r - p
        h = np.cross(direction, e2)

        def dot(x, y):
            return np.sum(x * y, axis=1)

        det = dot(e1, h)
        mask = abs(det) > 1e-10
        inv = 1 / np.where(mask, det, 1)
        s = a - p
        k = np.cross(s, e1)
        u, w, t = dot(s, h) * inv, dot(k, direction) * inv, dot(k, e2) * inv
        hits = t[
            mask
            & (u >= -1e-8)
            & (w >= -1e-8)
            & (u + w <= 1.00000001)
            & (t > 0.001)
            & (t < length - 0.001)
        ]
        if len(hits):
            best = min(float(hits.min()), best if best is not None else length)
    return best


def cast(rays, objects):
    out = [dict(visible=True, distance_m=None, obstacle=None) for _ in rays]
    if not rays:
        return out
    for obj in objects:
        if obj["kind"] in ("mover", "water"):
            continue
        with np.load(project_file(obj["mesh"]), allow_pickle=False) as data:
            verts, faces = data["v"], data["f"]
        for result, ray in zip(out, rays):
            dist = nearest(ray["from"], ray["to"], verts, faces)
            if dist is not None and (result["visible"] or result["distance_m"] > dist):
                result.update(visible=False, distance_m=dist, obstacle=obj.get("part", obj["mesh"]))
    for ray, result in zip(rays, out):
        need(
            ray.get("visible", result["visible"]) is result["visible"],
            "sight claim contradicted by geometry",
        )
    return out


def column(track, group, objects, transport, portal=None):
    """Sample each lane and its outside edges. Clip entries at the start, never stack units."""
    n, files = group["count"], group["files"]
    pitch, gap = group["spacing_m"], group["lane_m"]
    length, width, height = group["size_m"]
    need(
        type(n) is int
        and type(files) is int
        and 1 <= files <= min(n, 128)
        and n <= 40000
        and pitch >= length > 0
        and gap >= width > 0
        and height > 0,
        "formation dimensions or spacing",
    )
    need(
        group["kind"] in {"army": "army", "fleet": "ship", "caravan": "envoy"}
        and {"army": "army", "fleet": "ship", "caravan": "envoy"}[group["kind"]] == transport,
        "wrong period subject",
    )
    need(group.get("source"), "formation scale needs a source")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    span = (files - 1) * gap + width
    if portal is not None:
        need(
            span < np.linalg.norm(np.diff(np.asarray(portal)[:, :2], axis=0)),
            "formation wider than portal",
        )

    def unit(v):
        mag = np.linalg.norm(v, axis=1)[:, None]
        need(np.all(mag > 1e-7), "invalid formation tangent")
        return v / mag

    side = unit(np.cross([0, 0, 1.0], np.gradient(track, axis=0)))
    lanes = np.arange(files) * gap - (files - 1) * gap / 2
    probes = [track + side * (l + edge) for l in lanes for edge in (0, -width / 2, width / 2)]
    support = np.full((len(probes), len(track)), np.inf)
    for obj in objects:
        solid = obj["kind"] in ("structure", "deck")
        sea = transport == "ship" and not group.get("portage")
        if not solid and obj["kind"] != ("water" if sea else "terrain"):
            continue
        with np.load(project_file(obj["mesh"]), allow_pickle=False) as data:
            v, f = data["v"], data["f"]
        for i, path in enumerate(probes):
            dz = check_route(path, v, f, solid)
            if not sea or not solid:
                support[i] = np.minimum(support[i], dz)
    need(np.isfinite(support).all() and support.max() <= 3, "unsupported formation")
    # Height is measured from the supporting surface, not the floating route ribbon.
    for obj in objects:
        if obj["kind"] not in ("structure", "deck"):
            continue
        with np.load(project_file(obj["mesh"]), allow_pickle=False) as data:
            v, f = data["v"], data["f"]
        for i, path in enumerate(probes):
            floor = path.copy()
            floor[:, 2] -= support[i].clip(min=0)
            for z in (0.14 * height, 0.55 * height, height):
                check_route(floor + [0, 0, z], v, f, True)
    centers = np.array(probes)[::3]
    centers[:, :, 2] -= support[::3].clip(min=0)
    lead = group.get("lead_m", 0.0)
    need(0 <= lead < d[-1], "lead off path")
    ids = np.arange(n)

    def poses(progress):
        front = lead + (d[-1] - lead) * progress
        s = front - (ids // files) * pitch
        mask = s >= 0
        along = s[mask]
        lane = ids[mask] % files

        def at(x):
            k = np.searchsorted(d, x, side="right").clip(1, len(d) - 1)
            w = ((x - d[k - 1]) / (d[k] - d[k - 1])).clip(0, 1)
            return centers[lane, k - 1] * (1 - w[:, None]) + centers[lane, k] * w[:, None]

        x = unit(at(along + length / 2) - at(along - length / 2))
        y = unit(np.cross([0, 0, 1.0], x))
        mats = np.tile(np.eye(4), (len(x), 1, 1))
        mats[:, :3, 3] = at(along)
        mats[:, :3, :3] = np.stack([x, y, np.cross(x, y)], axis=2)
        return mats

    report = dict(
        count=n,
        peak=len(poses(1)),
        width_m=float(span),
        length_m=((n - 1) // files) * pitch + length,
        route_m=float(d[-1]),
        max_gap_m=float(support.max()),
        kind=group["kind"],
    )
    return poses, report
