"""Sew the simulated guide panels into the reader's visible clothes.

Sheet units in thorax space for the shirt and in hip space for the trousers.
Keep the guide mesh, skin and Newton modes intact. The draw mesh replaces
the closed limb ends with a set-in sleeve and a shared fork and rise.
"""

import numpy as np
from cat_surface import ramp
from costume_layers import Layers
from dad_motion import INDEX, PIVOT
from dad_sculpt import VEST, M, profile
from runtime import CAT_JOINTS as D
from runtime import require
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt


def strips(ix, keep=None):
    a, b = ix[:-1], ix[1:]
    cells = np.stack((a[:, :-1], a[:, 1:], b[:, 1:], b[:, :-1]), axis=2)
    if keep is not None:
        cells = cells[keep]
    return cells.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def armhole(s):
    # Traverse the cut in sleeve UV order. Four corners are rounded by
    # redistributing the surrounding wool, preserving the neck and V inset.
    u = np.arange(57)
    dr = np.interp(u, [0, 9, 19, 37, 47, 56], [0, -9, -9, 9, 9, 0]).astype(int)
    dc = np.interp(u, [0, 9, 19, 37, 47, 56], [5, 5, -5, -5, 5, 5]).astype(int)
    return 36 + s * dr, 36 + s * (18 + dc)


def yoke():
    row, col = np.mgrid[:49, :73]
    y = 201 + 197 * row / 48.0
    a = (col - 36) * np.pi / 36
    holes = np.zeros_like(y, bool)
    adjust = np.zeros((*y.shape, 2))
    keep = np.ones((48, 72), bool)
    for s in (1, -1):
        radius, angle = armhole(s)
        t = (np.arange(57) - 28) * np.pi / 28
        holes[radius, angle] = True
        center = 36 + s * 18
        keep[27:45, center - 5 : center + 5] = False
        adjust[radius, angle, 0] = 348.5 + 38.5 * s * np.sin(t) - y[radius, angle]
        adjust[radius, angle, 1] = s * (1.46 - 0.633 * np.cos(t)) - a[radius, angle]
    # Harmonic extension smooths the triangle spacing outside the armholes.
    free = ~holes & (row > 19) & (row < 48) & (abs(col - 36) > 8) & (abs(col - 36) < 34)
    for _ in range(90):
        avg = sum(np.roll(adjust, k, axis) for k in (-1, 1) for axis in (0, 1)) * 0.25
        adjust[free] = avg[free]
    y0, a0 = y, a

    def point(y, a):
        rx, rz, d = profile(VEST)(y).transpose(2, 0, 1)
        return np.stack((rx * np.sin(a), y, d + rz * np.cos(a)), axis=2)

    off = point(y + adjust[:, :, 0], a + adjust[:, :, 1]) - point(y0, a0)
    distance = distance_transform_edt(~holes, sampling=(4.1, 6.7))
    return off, distance, keep


def sleeve_grid(s):
    angle = np.linspace(-np.pi, np.pi, 57)
    q = s * np.sin(angle)
    front = np.cos(angle)
    t = np.linspace(0, 1, 29)[:, None]
    u = 1 - t
    # Short inside run under the arm and a long grain across the shoulder.
    # Preserve the original spacing at the fold of the elbow.
    v = (209 + 181 * np.arange(59)[:, None] / 58) / 24.5 + np.zeros((1, 57))
    v[30:] += t**2 * (-0.92 + 1.14 * q + 0.11 * front)
    # Advance the warp around the fuller top of the sleeve.
    h = np.broadcast_to(angle * 4 / np.pi, v.shape).copy()
    h[30:] += 0.36 * t * np.sin(angle)
    uv = np.stack((h, v), axis=2)
    return q, front, np.stack([u**3, 3 * t * u**2, 3 * t**2 * u, t**3], axis=0), uv


def sleeve(points, seam, grid):
    q, f, weights, _ = grid
    a = points[30].copy()
    # Follow the upper arm out of the elbow, then turn the grain into the
    # armhole. Only the free span gathers. The seam follows every wool fold.
    up = a[:, 1].mean() - 321.0
    reach = a[:, 2].mean() - 41.0
    slope = (points[33] - points[27]) / 6.0
    tangent = slope * (5.6 + 3.4 * q)[..., None]
    b = a + tangent
    side = np.sign(a[:, 0].mean())
    c = seam.copy()
    c[:, 0] += side * (27.0 + 21.0 * q - 1.6 * f)
    c[:, 1] += -5.0 * q - 5.0 + 0.29 * up * (0.76 + 0.22 * q) + 5.0 * f
    c[:, 2] += 9.0 + 10.0 * f + 0.28 * reach
    # Underarm allowance is absorbed in a short diagonal compression fold.
    inside = ramp(-q, 0.1, 0.97)
    c[:, 1] -= inside * (8.0 + 0.09 * up)
    b[:, 0] += side * (3.0 + 3.7 * inside)
    b[:, 1] += 2.5 * q
    arc = np.einsum("ftx,fjc->tjc", weights, np.stack((a, b, c, seam)))
    # Fullness over the deltoid and two short bias folds just above the elbow.
    t = np.linspace(0, 1, len(arc))[:, None]
    crown = np.sin(np.pi * t) ** 2 * ramp(q, -0.2, 0.9)
    arc[:, :, 1] += crown * (5.0 - 0.06 * up)
    arc[:, :, 0] += side * 2.7 * crown
    u = t - 0.18 - 0.14 * q
    pinch = (
        1.51 * np.exp(-(((u + 0.066) / 0.065) ** 2))
        - 2.08 * np.exp(-((u / 0.058) ** 2))
        + 0.83 * np.exp(-(((u - 0.099) / 0.068) ** 2))
    )
    pinch *= ramp(t, 0, 0.12) * ramp(f, 0, 0.98)
    arc[:, :, 2] += f * pinch
    arc[:, :, 1] += q * pinch
    points[30:] = arc


def fork(s):
    # A half-pattern starts at the fly, rounds the hip and ends at the
    # centre back. The lower, medial arc joins the opposite leg under the seat.
    # Both halves use the same vertices along the entire U-shaped inseam.
    order = (28 + s * np.arange(-7, 50)) % 56
    u = np.linspace(0.0, np.pi, 43)
    outward = np.sin(u)
    front = np.cos(u)
    # Back, side and knee have different rise. Turn the front into the lap
    # before it runs beneath the waistcoat. Give the seat a flatter underside.
    levels = np.array(
        [
            # row, half width, y at side, front z, rear z, knee crown, front valley
            [20, 98, 197, 119, -45, 3, 23],
            [24, 99, 210, 117, -58, 5, 16],
            [28, 98, 222, 110, -62, 6, 6],
            [32, 95, 231, 96, -63, 7, 8],
            [36, 90, 235, 78, -62, 7, 9],
            [41, 82, 237, 64, -60, 4, 5],
            [47, 74, 238, 52, -56, 0, 3],
        ]
    )
    width, height, fore, rear, crown, valley = np.moveaxis(
        PchipInterpolator(levels[:, 0], levels[:, 1:])(np.arange(20, 48))[:, :, None], 1, 0
    )
    x = width * outward**0.83
    y = height + crown * np.exp(-(((x - 55.0) / 31.0) ** 2)) * ramp(front, 0.2, 0.9)
    z = 0.5 * (fore + rear) + 0.5 * (fore - rear) * np.sign(front) * abs(front) ** 0.74
    z += ramp(front, 0.0, 0.66) * (
        6.0 * np.exp(-(((x - 52.0) / 29.0) ** 2)) - valley * np.exp(-((x / 22.0) ** 2))
    )
    # Curved seam to the underside. The real vertex pair is shared at the fork.
    y -= 14.0 * ramp(29 - np.arange(20, 48)[:, None], 0, 9) * np.exp(-((x / 28.0) ** 2))
    x[:, [0, -1]] = 0.0
    half = np.stack((s * x, y, z), axis=-1)
    center = np.linspace(0, 1, 15)[:, None]
    arc = (1 - center) * half[0, -1] + center * half[0, 0]
    arc[:, 1] -= 4.0 * np.sin(np.pi * center[:, 0]) ** 2
    return order, half, arc


def trousers(leg, pattern, knee):
    order, half, arc = pattern
    # Carry the solved compression at the top of the shin into the lap.
    # The motion fades to zero at the centre seam in pelvis coordinates.
    s = np.sign(half[0, 20, 0])
    crown = leg[20, order[:43]].copy()
    top = half.copy()
    strain = crown[7] - [s * 59.0, 200.0, 114.0]
    fade = ramp(abs(top[:, :, 0]), 0, 36) * (1 - ramp(np.arange(20, 48)[:, None], 20, 37))
    top += fade[..., None] * np.clip(strain, [-6, -4, -4], [6, 4, 4]) * 0.6
    top[:, [0, -1]] = half[:, [0, -1]]
    # Two relaxed diagonal compression creases from the hip to the knee.
    x, y, z = np.moveaxis(half, 2, 0)
    # Transfer the kneecap's lateral excursion to the whole front panel,
    # tapering to the centre seam, flat seat and knit waistband.
    bend = np.exp(-(((abs(x) - 54.0) / 30.0) ** 2) - ((y - 204.0) / 23.0) ** 2) * ramp(z, 41, 98)
    bend *= ramp(abs(x), 0, 29)
    top += bend[..., None] * np.clip(knee - [s * 58.0, 195.0, 76.0], [-6, -2, -4], [6, 2, 4]) * 0.55
    top[:, :, 2] += 1.65 * bend
    # Turned lip of a slanted hip pocket. Form the opening in the cloth.
    edge = y - 216.0 - 0.69 * (abs(x) - 85.0)
    pocket = ramp(abs(x), 69, 86) * ramp(z, 20, 73)
    top[:, :, 2] += pocket * (
        2.5 * np.exp(-(((edge + 2.0) / 2.9) ** 2)) - 2.0 * np.exp(-(((edge - 2.0) / 2.4) ** 2))
    )
    line = y + 0.32 * abs(x) - 245.0
    fold = 1.55 * np.exp(-(((line - 5) / 4.0) ** 2)) - 1.96 * np.exp(-((line / 3.0) ** 2))
    top[:, :, 2] += fold * ramp(abs(x), 10, 52) * ramp(z, 30, 65)
    leg[20:, order[:43]] = top
    leg[20, order[42:]] = arc
    # Blend the curved shin into the common rise with a monotone Hermite
    # patch. A linear cross-fade folds the front of the knee back on itself.
    j = order[:56]
    a, b = leg[10, j], leg[20, j]
    t = np.arange(1, 10)[:, None, None] / 10.0
    delta = b - a
    push = 5.0 * (a - leg[8, j])
    pull = 5.0 * (leg[22, j] - b)
    inside = (np.arange(56) >= 42) | (np.arange(56) == 0)
    pull[inside] = [-s * 18.0, 0.0, 0.0]
    for tangent in (push, pull):
        tangent[:, 1] = np.clip(tangent[:, 1], 0.0, np.maximum(0.0, 1.5 * delta[:, 1]))
    curve = a + t * t * (3 - 2 * t) * delta + t * (1 - t) * ((1 - t) * push - t * pull)
    curve[:, :, 2] += 3.0 * np.sin(np.pi * t[:, :, 0]) ** 2 * ramp(a[:, 2], 94, 117)
    leg[11:20, j] = curve
    leg[:, -1] = leg[:, 0]


class Suit:
    """Fit the shirt, lined vest and continuous trousers to the motion guides."""

    def __init__(self, cast, cues):
        self.cast = cast
        self.offset = {k: cast.first_dad + at for k, (at, _) in cast.fabric.maps.items()}
        self.span = {
            k: slice(self.offset[k], self.offset[k] + v.shape[1])
            for k, (_, v) in cast.fabric.maps.items()
        }
        self.body = np.arange(49 * 73).reshape(49, 73)
        self.sleeves, self.legs, self.holes, self.grids, self.patterns = [], [], [], [], []
        # Resolve the original cloth grids once, including the collar insets.
        # Layers opens the V after the sleeve positions have been resolved.
        from dad_tailor import panels

        for key, start, idx, _ in panels():
            if key == "Vest":
                continue
            indices = start + np.arange(idx.shape[0] * 57).reshape(-1, 57)
            (self.sleeves if key == "Check" else self.legs).append(indices)
        require(len(self.legs) == len(self.sleeves) == 2, "Incomplete clothing guides")
        remove = np.zeros(len(cast.vertices), bool)
        remove[self.span["Vest"]] = remove[self.span["Pants"]] = True
        self.shift, distance, keep = yoke()
        vi = self.body + self.offset["Vest"]
        cast.tc[vi, 0] = distance
        cast.tc[vi, 1] = cast.vertices[vi, 1] / M
        torso = strips(vi, keep)
        shirt = [torso]
        pants = []
        self.edges = []
        for n, s in enumerate((1, -1)):
            sleeve = self.sleeves[n] + self.offset["Check"]
            require(s * cast.vertices[sleeve[0, 0], 0] > 0, "Sleeve side swapped")
            remove[sleeve] = True
            hole = self.body[armhole(s)]
            self.holes.append(hole)
            grid = sleeve_grid(s)
            self.grids.append(grid)
            cast.tc[sleeve] = grid[-1]
            shirt.append(strips(sleeve))
            self.edges.append((sleeve[-1], hole + self.offset["Vest"]))
            leg = self.legs[n] + self.offset["Pants"]
            require(s * cast.vertices[leg[0, 0], 0] > 0, "Trouser side swapped")
            pattern = fork(s)
            self.patterns.append(pattern)
            order, half, _ = pattern
            ids = leg[:, order]
            # One continuous panel. Share both centre seams and the full
            # saddle of the crotch, including the vertices under the seat.
            if n == 0:
                common = ids.copy()
            else:
                ids[20:, [0, 42]] = common[20:, [0, 42]]
                ids[20, 42:] = common[20, 42:]
            ids[:, -1] = ids[:, 0]
            cut = np.append(strips(ids[:21]), strips(ids[20:, :43]), axis=0)
            pants.append(cut if s == 1 else cut[:, ::-1])
            # Continuous wale lines on the common pattern, with room for
            # compression at the knees. Avoid a painted horizontal knee seam.
            low = cast.vertices[leg, :3] / M
            cast.tc[leg, 0] = low[:, :, 0]
            cast.tc[leg, 1] = np.arange(48)[:, None] * 4.0 + 46
            cast.tc[ids[20:, :43], 0] = half[:, :, 0]
            cast.tc[ids[20:, :43], 1] = 126.0 + 4.0 * np.arange(28)[:, None]
            u = ramp(np.arange(10), 0, 10)[:, None]
            # Keep each corduroy wale on one thread through the knee bend.
            cast.tc[ids[10:20, :43], 0] = (1 - u) * low[10, order[:43], 0] + u * half[0, :, 0]
        self.shirt = np.vstack(shirt)
        self.pants = np.vstack(pants)
        faces = cast.faces.reshape(-1, 3)
        cast.faces = np.ascontiguousarray(
            np.vstack((faces[~remove[faces].any(axis=1)], self.shirt, self.pants)).ravel(), "u4"
        )
        # Work in the actor's moving frames, then let the renderer apply the
        # shared imported joint once. The UV bind buffer remains immutable.
        self.rig = cast.dad["reading"]
        self.refs = {}
        for key, ids in (
            ("Vest", self.body),
            ("Check", np.stack(self.sleeves)),
            ("Pants", np.stack(self.legs)),
        ):
            v = cast.vertices[self.span[key]][ids]
            self.refs[key] = (ids, v[..., 6:10].astype(int) - D, v[..., 10:14])
        self.base = {k: cast.vertices[span].copy() for k, span in self.span.items()}
        self.layout = {k: v.copy() for k, v in self.base.items()}
        for k, (ids, _, _) in self.refs.items():
            parent = "Pelvis" if k == "Pants" else "Chest"
            self.layout[k][ids, 6:14] = [D + INDEX[parent], 0, 0, 0, 1, 0, 0, 0]
        self.local = {
            key: np.linalg.inv(self.rig[:, INDEX[key]])[:, None] @ self.rig
            for key in ("Pelvis", "Chest")
        }
        self.layers = Layers(cast, self, torso, distance, cues)
        self.offset["Wool"] = self.layers.offset

    def frame(self, i):
        posed, blocks = {}, {}
        for key, at, delta in self.cast.fabric.changes("reading", i):
            ids, j, w = self.refs[key]
            p = self.base[key][:, :3] + delta
            blocks[key] = self.layout[key].copy()
            blocks[key][:, :3] = p
            m = self.local["Pelvis" if key == "Pants" else "Chest"][i]
            q = p[ids]
            skin = np.zeros_like(q)
            for k in range(4):
                active = w[..., k] > 0
                if not np.any(active):
                    continue
                a = m[j[..., k][active], :3]
                skin[active] += ((a[:, :, :3] @ q[active, :, None])[..., 0] + a[:, :, 3]) * w[
                    ..., k
                ][active, None]
            posed[key] = skin / M
        vest = posed["Vest"]
        vest += self.shift
        blocks["Wool"] = self.layers.fit(i, vest, posed["Check"])
        for k, indices in enumerate(self.holes):
            sleeve(posed["Check"][k], vest.reshape(-1, 3)[indices], self.grids[k])
            j = INDEX[("Knee_L", "Knee_R")[k]]
            knee = self.local["Pelvis"][i, j]
            trousers(
                posed["Pants"][k], self.patterns[k], (knee[:3, :3] @ PIVOT[j] + knee[:3, 3]) / M
            )
        for key, xyz in posed.items():
            blocks[key][self.refs[key][0], :3] = xyz * M
        return blocks


def topology(suit):
    """Weld UV/material splits for the edge audit. No proximity-based joins."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lut = np.arange(len(suit.cast.vertices))
    body = suit.body + suit.offset["Vest"]
    lut[body[:, -1]] = body[:, 0]
    for grid, (arm, seam) in zip(suit.sleeves, suit.edges):
        v = grid + suit.offset["Check"]
        lut[v[:, -1]] = v[:, 0]
        lut[arm] = seam

    def audit(faces, edges):
        used, ids = np.unique(lut[faces], return_inverse=True)
        tri = ids.reshape(-1, 3)
        a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
        adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(used),) * 2).tocsr()
        boundary = (adj - adj.T).nnz // 2
        components = connected_components(adj, directed=False)[0]
        require(
            components == 1 and adj.max() == 1 and boundary == edges and np.all(a != b),
            f"Torn or folded pattern: {components} parts, {boundary} open edges",
        )
        return dict(
            vertices=len(used),
            triangles=len(tri),
            components=int(components),
            opening_edges=int(boundary),
        )

    return dict(
        upper=audit(suit.shirt, 2 * 72 + 2 * 56), trousers=audit(suit.pants, 2 * 56 + 2 * 42)
    )


def inspect_suit(suit, placement):
    """Measure the actual post-skin surfaces, independently of the GLB guide checks."""
    from reading import EDGE, GRIP_Z, HEIGHT, SLOPE, THICK

    report = topology(suit)

    def pivot(m, label):
        k = INDEX[label]
        return (m[:, k] @ np.r_[PIVOT[k], 1.0])[:, :3]

    chest = suit.local["Chest"]
    peak = slide = excursion = 0.0
    for s, side in ((1, "_L"), (-1, "_R")):
        shoulder = pivot(chest, "Upper" + side)
        excursion = max(excursion, float(np.ptp(shoulder, axis=0).max()))
        for v, length in (
            (shoulder - M * np.array([s * 23, 371, 0]), 69.0),
            (pivot(chest, "Elbow" + side) - shoulder, np.hypot(23.0, 70.0)),
            (pivot(chest, "Hand" + side) - pivot(chest, "Elbow" + side), 80.0),
            (pivot(suit.rig, "Knee" + side) - pivot(suit.rig, "Thigh" + side), 76.0),
            (pivot(suit.rig, "Foot" + side) - pivot(suit.rig, "Knee" + side), 85.0),
        ):
            peak = max(peak, float(abs(np.linalg.norm(v, axis=1) - length * M).max()))
        foot = pivot(suit.rig, "Foot" + side)
        slide = max(slide, float(np.linalg.norm(foot - foot[:1], axis=1).max()))
    require(peak < 1.0e-6 and slide < 1.0e-6 and excursion > 0.015, "Drifting limb length or ankle")
    report.update(
        bone_error_mm=1000 * peak, ankle_drift_mm=1000 * slide, shoulder_travel_mm=1000 * excursion
    )
    # In book space bound each board by the planes of its bevelled cover.
    # Require a full separating plane per triangle, including the gutter and
    # a margin for the spine. Record the conservative lower bound in mm.
    book = np.linalg.inv(suit.cast.book) @ placement @ suit.rig[:, INDEX["Pelvis"]]
    ids, tri = np.unique(suit.pants - suit.offset["Pants"], return_inverse=True)
    tri = tri.reshape(-1, 3)
    gap, worst_frame, seam = np.inf, None, 0.0
    # Verify both lining and exterior, with the turned-in edges included.
    layers = suit.layers
    a, b = layers.tri.ravel(), np.roll(layers.tri, -1, axis=1).ravel()
    forward = a * (2 * layers.count) + b
    require(
        len(np.unique(forward)) == len(a)
        and np.array_equal(np.sort(forward), np.sort(b * (2 * layers.count) + a)),
        "Open or reversed vest",
    )
    clearance, thickness = np.inf, np.inf
    for i, transform in enumerate(book):
        blocks = suit.frame(i)
        outside, inside = np.split(blocks["Wool"][:, :3], 2)

        def distance(delta):
            return float(np.sum(delta * layers.radial, axis=1)[layers.used].min())

        clearance = min(clearance, distance(inside - blocks["Vest"][:, :3]))
        thickness = min(thickness, distance(outside - inside))
        for arm, hole in zip(suit.sleeves, suit.holes):
            diff = blocks["Check"][arm[-1], :3] - blocks["Vest"][hole, :3]
            seam = max(seam, float(np.linalg.norm(diff, axis=1).max()))
        require(
            all(np.isfinite(v[:, :3]).all() for v in blocks.values()), f"Bad garment sample {i}"
        )
        pts = blocks["Pants"][ids, :3]
        x, y, z = ((pts @ transform[:3, :3].T + transform[:3, 3]) / M).T

        def lower(d):
            values = d[tri]
            return np.minimum(np.minimum(values[:, 0], values[:, 1]), values[:, 2])

        beyond = np.maximum(lower(y), lower(-y)) - HEIGHT / 2.0 - 1.0
        for side in (-1, 1):
            back = (GRIP_Z + SLOPE * (EDGE - side * x) - THICK - 1.0 - z) / np.hypot(1.0, SLOPE)
            bound = np.maximum.reduce(
                (beyond, lower(side * x) - EDGE - 1.0, lower(-side * x) - 0.5, lower(back))
            ).min()
            if bound < gap:
                gap, worst_frame = float(bound), i
    require(
        gap > 0 and seam < 1.0e-6,
        f"Check book clearance at {worst_frame}: {gap * M * 1000} mm, seam {seam}",
    )
    require(clearance > 0.0008 and thickness > 0.003, "Reversed fabric layers")
    report.update(
        lining_gap_mm=clearance * 1000,
        knit_thickness_mm=thickness * 1000,
        samples=len(book),
        seam_gap_mm=seam * 1000,
        lap_clearance_mm=gap * M * 1000,
        closest_frame=worst_frame,
    )
    return report
