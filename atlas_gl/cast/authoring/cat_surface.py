"""Join the fitted Vuena surfaces before posing. Lengths in this module are millimetres."""

import numpy as np
from cat_sculpt import features, normals, project, resculpt, stroke
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

# Surface number to the first joint in its leg chain.
LEGS = {4: 17, 5: 11, 10: 9, 11: 15}


def ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def soft_min(a, b, width):
    # Local blend. Away from the contact band the original surface is unchanged.
    return np.minimum(a, b) - 0.25 / width * np.maximum(0.0, width - np.abs(a - b)) ** 2


def adjacency(p, t):
    i, j = t.ravel(), np.roll(t, -1, axis=1).ravel()
    return coo_matrix(
        (1.0 / np.bincount(i, minlength=len(p))[i], (i, j)), shape=(len(p),) * 2
    ).tocsr()


def inspect_shell(p, t):
    """Check all topological edges, including orientation, and rule out detached islands."""
    a, b = t.reshape(-1).astype(np.int64), np.roll(t, -1, axis=1).reshape(-1).astype(np.int64)
    key = np.sort(a * len(p) + b)
    if (
        len(np.unique(key)) != len(key)
        or not np.array_equal(key, np.sort(b * len(p) + a))
        or len(p) - len(a) // 2 + len(t) != 2
        or connected_components(adjacency(p, t), directed=False)[0] != 1
    ):
        raise ValueError("Expected one closed, consistently wound skin without handles")
    x, y, z = p[t].transpose(1, 0, 2)
    if (
        np.einsum("ni,ni->", x, np.cross(y, z)) <= 0
        or np.linalg.norm(np.cross(y - x, z - x), axis=1).min() < 1.0e-12
    ):
        raise ValueError("Degenerate or reversed surface")
    return dict(vertices=len(p), triangles=len(t), components=1, boundary_edges=0, euler=2)


class Patch:
    def __init__(self, section):
        _, _, p, t, self.weights = section
        self.points = p.copy()
        self.normal = normals(p, t)
        self.tree = cKDTree(p)

    def evaluate(self, q):
        # Local tangent planes suffice within the narrow band of these rounded,
        # densely sampled surfaces. Blend neighbouring planes to avoid facets.
        dist, idx = self.tree.query(q, k=4, workers=4)
        delta = q[:, None, :] - self.points[idx]
        signs = np.einsum("nki,nki->nk", delta, self.normal[idx])
        falloff = 1.0 / (1.0 + dist**2)
        return (signs * falloff).sum(1) / falloff.sum(1)

    def transfer(self, q):
        dist, idx = self.tree.query(q, k=5, workers=4)
        w = 1.0 / (1.0 + dist**2)
        return np.einsum("nk,nki->ni", w / w.sum(1, keepdims=True), self.weights[idx])


def field(patches, step, paw=None):
    low = np.min([x.points.min(0) for x in patches.values()], axis=0)
    high = np.max([x.points.max(0) for x in patches.values()], axis=0)
    low = np.floor(low / step) * step - 5 * step
    shape = np.ceil((high - low) / step).astype(int) + 6
    level = np.full(shape, 1.0e3, np.float32)
    for k, obj in patches.items():
        margin = 44 if k in LEGS else 30
        first = np.maximum(0, np.floor((obj.points.min(0) - margin - low) / step).astype(int))
        last = np.minimum(shape, np.ceil((obj.points.max(0) + margin - low) / step).astype(int) + 1)
        subset = tuple(slice(a, b) for a, b in zip(first, last))
        xyz = np.indices(last - first, dtype="f4").reshape(3, -1).T
        xyz = (xyz + first) * step + low
        if k in LEGS and paw is not None:
            d, blend = paw(k, xyz)
            level[subset] = soft_min(
                level[subset], d.reshape(tuple(last - first)), blend.reshape(tuple(last - first))
            )
            continue
        d = np.concatenate([obj.evaluate(xyz[i : i + 50000]) for i in range(0, len(xyz), 50000)])
        if k in LEGS:
            # Give the elbow a soft path into the chest. The outer haunch rides
            # over the thigh. Keep the toe geometry unaffected by either union.
            front = k in (5, 10)
            side = -1 if k in (4, 5) else 1
            center = (side * 67, 111, 144) if front else (side * 120, 116, -113)
            radii = [54, 89, 67] if front else [72, 99, 87]
            haunch = (np.linalg.norm((xyz - center) / radii, axis=1) - 1.0) * min(radii)
            d = soft_min(d, haunch, 19.0)
            blend = 33.0 if front else 38.0
        elif k == 6:
            blend = 26.0
        else:
            blend = 12.0
        level[subset] = soft_min(level[subset], d.reshape(tuple(last - first)), blend)
    # Reject enclosed voids before polygonisation.
    filled = ndimage.binary_fill_holes(level < 0.0)
    level[filled & (level >= 0)] = -step
    vertices, t, _, _ = marching_cubes(level, 0.0, spacing=(step,) * 3, allow_degenerate=False)
    p = vertices.astype(float) + low
    t = t.astype(int)
    a, b, c = p[t].transpose(1, 0, 2)
    if np.einsum("ni,ni->", a, np.cross(b, c)) < 0:
        t = t[:, ::-1].copy()
    # Relax the irregular marching-cubes spacing without rounding off the feet.
    adj = adjacency(p, t)
    for gain in (0.57, 0.57, 0.53, 0.52, 0.49, -0.50, 0.50, -0.51):
        p += gain * (adj @ p - p)
    inspect_shell(p, t)
    return p, t, adj


def weights(p, adj, patches, head):
    x, y, z = p.T
    if head:
        # Keep the entire face rigid while softening the pinnae where they meet it.
        w = np.zeros((len(p), 20))
        w[:, 4] = 1.0
        for k, bone in ((13, 7), (1, 8)):
            f = patches[k].transfer(p)[:, bone] * ramp(y, 326, 381) * ramp(abs(x), 41, 89)
            f *= x > 0 if k == 13 else x < 0
            w[:, bone] = f
            w[:, 4] -= f
        return w
    trunk = patches[3].transfer(p)
    w = np.zeros_like(trunk)
    for k, bone in LEGS.items():
        front = k in (5, 10)
        side = -1 if k in (4, 5) else 1
        dx = side * x - (66 if front else 113)
        dz = z - (141 if front else -123)
        r = np.hypot(dx, dz * 0.88)
        influence = (1.0 - ramp(r, 44, 124)) * (1.0 - ramp(y, 38, 161 if front else 172))
        influence *= ramp(side * x, 0, 23)
        ankle = 1.0 - ramp(y, 35, 102)
        w[:, bone] = influence * (1.0 - ankle)
        w[:, bone + 1] = influence * ankle
    plume = patches[6].transfer(p)
    tail = ramp(-z, 177, 280) * ramp(y, 39, 95)
    w[:, 13] = tail * (1.0 - plume[:, 14])
    w[:, 14] = tail * plume[:, 14]
    w += trunk * (1.0 - np.minimum(1.0, w.sum(1, keepdims=True)))
    # Diffuse on the welded surface only. Opposite sides of a fold must not
    # exchange influences just because the vertices are close in space.
    mask = (0.45 + 0.30 * ramp(y, 28, 58))[:, None]
    for _ in range(12):
        w += mask * (adj @ w - w)
    # Preserve a smooth four-influence skin even close to the midline. Hard
    # top-four truncation here can send one triangle with the opposite wrist.
    for k, j in LEGS.items():
        side = -1 if k in (4, 5) else 1
        axis = 1 if k in (5, 10) else -1
        keep = ramp(side * x, 0, 13) * ramp(axis * z, 0, 19)
        amount = w[:, j : j + 2] * (1.0 - keep[:, None])
        w[:, j : j + 2] -= amount
        w[:, 2 if axis > 0 else 1] += amount.sum(1)
    amount = w[:, 3] * (1.0 - ramp(y, 170, 208))
    w[:, 2] += amount
    w[:, 3] -= amount
    w = np.maximum(w, 0)
    return w / w.sum(1, keepdims=True)


def joined(source, head, paw=None):
    keys = (0, 1, 13) if head else (3, 6, 4, 5, 10, 11)
    patches = {k: Patch(source[k]) for k in keys}
    step = 3.8 if head else (4.25 if paw else 5.2)
    p, t, adj = field(patches, step, paw)
    w = weights(p, adj, patches, head)
    return ("Skull", "Cheeks", p, t, w) if head else ("Body", "Coat", p, t, w)


def area(section, mask):
    # Accelerate ray projection and keep the far toes off the near paws.
    name, slot, p, t, w = section
    return name, slot, p, t[np.all(mask[t], axis=1)], w


def character(model, data):
    source = {
        int(tag.split(".")[1]): (tag, slot, p, t, w) for tag, slot, p, t, w in resculpt(model, data)
    }
    body = joined(source, False)
    head = joined(source, True)
    yield body
    yield head
    for name, color, p, t, j in features():
        if name == "InnerEar":
            # The lining ends at the ear fold. Its base disappears into the fur.
            part = area(head, (head[2][:, 1] > 321) & (head[2][:, 0] * (1 if j == 7 else -1) > 35))
            j = project(p, part, 1.1 if color == "Mauve" else 2.2)
        yield name, color, p, t, j
    for k in LEGS:
        cx = (66 if k in (5, 10) else 113) * (-1 if k in (4, 5) else 1)
        front = k in (5, 10)
        x, y, z = body[2].T
        part = area(body, (y < 48) & (x * cx > 0) & ((z > 50) if front else (z < 0)))
        for s in (-1, 1):
            p, t = stroke(
                [(cx + 10 * s, 6), (cx + 10 * s, 15), (cx + 8 * s, 24), (cx + 6 * s, 27)],
                [1.9, 2.7, 1.8, 0.1],
                steps=12,
            )
            yield "Toe", "Liner", p, t, project(p, part, 1.0)
