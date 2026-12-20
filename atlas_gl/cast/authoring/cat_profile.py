"""One continuous cat from the shoulders through the paws to the tip of the tail.

The head, whiskers, corrective face shapes and four foot clocks come from the
fitted GLB. Add the long caudal chain after the scene's other palettes.
"""

import numpy as np
from boris_model import normals
from cat_paws import FEET
from cat_surface import adjacency, inspect_shell, ramp, soft_min
from skimage.measure import marching_cubes

ROOT = np.array([0.0, 0.230, -0.223])
LENGTH = 0.395
COUNT = 15
KNOTS = np.linspace(0, LENGTH, COUNT)
REAR = 0.127
DIGIT = 0.0185


def groom(field, axes, fore):
    """Sculpt little swept clumps into the leg, never into the toes.

    Angles run from the outer edge round towards the camera in front view.
    Keep the ends irregular across opposite legs. The roots lie inside the
    shank, so even the finest tips share its topology and pose weights.
    """
    import math

    x, y, z = axes
    cx, cz = (66, 141) if fore else (127, -123)
    # Base height, azimuth, drop, overhang, root width, sweep along the coat.
    locks = [
        (102, 6, 24, 9.3, 9, -3),
        (84, -3, 15, 5.1, 6, 2),
        (94, 157, 18, 5.1, 7, 3),
        (90, -78, 21, 7.5, 8, 2),
        (99, -115, 18, 6, 7, -4),
    ]
    if not fore:
        locks = [(98, 5, 21, 7.4, 8, -2), (78, -9, 16, 5.2, 6, 2), (82, -61, 18, 6.6, 8, 4)]
    for side in (-1, 1):
        for i, (base, angle, drop, reach, width, sweep) in enumerate(locks):
            base += side * (2 if i % 2 else -3)
            angle += side * (8 if i % 2 else -6)
            if not fore and i == 1 and side < 0:
                continue
            sn, cs = math.sin(math.radians(angle)), math.cos(math.radians(angle))
            domain = tuple(
                slice(*np.searchsorted(axis, [a, b]))
                for axis, a, b in (
                    (x, side * cx - 65, side * cx + 65),
                    (y, base - drop - 6, base + width + 4),
                    (z, cz - 94, cz + 54),
                )
            )
            u = side * x[domain[0]][:, None, None]
            h = y[domain[1]][None, :, None]
            d = z[domain[2]][None, None, :]

            def axis(cy):
                if fore:
                    return (
                        66.0 + 0.022 * (cy - 41.0),
                        141.0 - 0.26 * (cy - 41.0),
                        30.0 + 0.055 * (cy - 41.0),
                    )
                return (
                    127.0 - 0.05 * (cy - 36.0),
                    -120.0 - 0.80 * (cy - 36.0),
                    28.0 + 0.07 * (cy - 36.0),
                )

            x0, z0, r0 = axis(base)
            x1, z1, r1 = axis(base - drop)
            a = cs * (u - x0) + sn * (d - z0) - (r0 - 6.0)
            b = (-sn * (u - x0) + cs * (d - z0)) * 0.74
            c = h - base
            dx = cs * (x1 - x0) + sn * (z1 - z0) + r1 - r0 + reach + 6.0
            dz = 0.74 * (-sn * (x1 - x0) + cs * (z1 - z0) + sweep)
            # Closest point on the sloping shaft, including its rounded tip.
            v = np.clip((a * dx + b * dz - c * drop) / (dx * dx + dz * dz + drop * drop), 0.0, 1.0)
            thickness = (1 - v) * width + 1.6
            blade = np.sqrt((a - v * dx) ** 2 + (b - v * dz) ** 2 + (c + v * drop) ** 2) - thickness
            field[domain] = soft_min(field[domain], blade, 3.8)


def sculpt():
    # Denser sections at the toes keep the valleys and fur silhouette round.
    # Work in millimetres. Mirror the field, never the animated weights.
    axes = (
        np.arange(-198, 199, 2.4, dtype="f4"),
        np.r_[np.arange(-12, 141, 1.8), np.arange(141, 390, 3.6)].astype("f4"),
        np.r_[np.arange(-668, -232, 3.6), np.arange(-230, 230, 2.4)].astype("f4"),
    )
    x, y, z = [a.reshape(s) for a, s in zip(axes, [(-1, 1, 1), (1, -1, 1), (1, 1, -1)])]
    x = abs(x)

    def oval(cx, cy, cz, rx, ry, rz):
        return min(rx, ry, rz) * (
            np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2) - 1.0
        )

    def link(a, b, r, s):
        u, v, w = np.subtract(b, a).astype("f4")
        t = np.clip(
            ((x - a[0]) * u + (y - a[1]) * v + (z - a[2]) * w) / (u * u + v * v + w * w), 0.0, 1.0
        )
        return np.sqrt(
            (x - a[0] - t * u) ** 2 + (y - a[1] - t * v) ** 2 + (z - a[2] - t * w) ** 2
        ) - (r + t * (s - r))

    def foot(cx, cz):
        # Shared instep, then three rounded ends with shallow interdigital
        # valleys only at the toe. Keep the metacarpus continuous.
        pad = oval(cx, 24, cz + 4, 30.5, 23, 30)
        for digit in (-1, 0, 1):
            outer = abs(digit)
            toe = oval(
                cx + 1000 * DIGIT * digit,
                16.9,
                cz + 29 - 4.0 * outer,
                14.0 - outer * 0.6,
                18.3 - outer * 0.5,
                18.4,
            )
            pad = soft_min(pad, toe, 4.6)
        gap = np.exp(-(((abs(x - cx) - 9.8) / 3.7) ** 2)) * ramp(z - cz, 22.0, 35.0)
        pad += gap * 1.6
        return -soft_min(-pad, y - 2.6 * gap, 3.0)

    coat = oval(0, 225, -27, 170, 132, 220)
    coat = soft_min(coat, oval(0, 220, 85, 136, 127, 121), 46)
    bib = oval(76, 190, 126, 60, 78, 59)
    bib = soft_min(bib, link((75, 166, 121), (68, 120, 112), 43, 32), 19)
    bib = soft_min(bib, link((68, 120, 120), (66, 38, 141), 34, 29.3), 16)
    bib = soft_min(bib, foot(66, 141), 18)
    groom(bib, axes, True)
    # A rounded stifle in front of the hip, with the point of the hock
    # behind it. Keep a negative space below the tummy throughout a stride.
    rear = oval(106, 179, -120, 77, 91, 94)
    rear = soft_min(rear, link((113, 146, -95), (124, 80, -156), 52, 30), 18)
    rear = soft_min(rear, link((124, 80, -156), (127, 36, -120), 30, 27), 14)
    rear = soft_min(rear, foot(127, -123), 18)
    groom(rear, axes, False)
    coat = soft_min(soft_min(coat, bib, 23), rear, 24)
    coat = -soft_min(-coat, y, 2.4)
    t = np.clip((-223 - z) / 395, 0, 1)
    radius = 31.0 + 7.0 * np.sin(t * 3.55) - 4.0 * t
    tail = np.sqrt(x * x + (y - 230) ** 2 + (z + 223 + 395 * t) ** 2) - radius
    field = soft_min(coat, tail, 16.0)
    p, t, _, _ = marching_cubes(field, level=0.0, allow_degenerate=False)
    p = np.column_stack([np.interp(u, np.arange(len(axis)), axis) for u, axis in zip(p.T, axes)])
    a, b, c = p[t].transpose(1, 0, 2)
    if np.einsum("ni,ni->", a, np.cross(b, c)) < 0:
        t = t[:, ::-1].copy()
    adj = adjacency(p, t)
    for _ in range(3):
        p += 0.42 * (adj @ p - p)
    p *= 0.001
    return p, t, inspect_shell(p, t)


def skin(p, first):
    # Feathered weights across the shoulder blades. The distal pad is driven
    # exclusively by its own wrist, toe and digit at contact.
    x, y, z = p.T
    u = abs(x)
    r = np.arange(len(p))
    w = np.zeros((len(p), first + COUNT), dtype="f4")
    front = z > 0.0
    k = np.where(front, 10, 16) + 2 * (x < 0)
    distance = np.hypot(u - np.where(front, 0.066, 0.123), z - np.where(front, 0.133, -0.124))
    limb = (1 - ramp(y, 0.108, 0.223)) * (1 - ramp(distance, 0.062, 0.105) * ramp(y, 0.048, 0.083))
    limb *= 1 - ramp(y, 0.043, 0.099) * (1 - ramp(u, 0.009, 0.038) * ramp(abs(z), 0.004, 0.047))
    # A short smoothstep traps a strip of inverted skin when the hock
    # folds under the thigh. Spread this change across the full lower leg
    # with a nearly linear middle and eased ends. Do not mix in the belly
    # along the shin before it has joined the upper leg.
    rear = (1 - ramp(y, 0.132, 0.239)) * ramp(u, 0.015, 0.086) * ramp(-z, 0.0, 0.068)
    limb = np.where(front, limb, rear)
    h = np.clip((y - 0.030) / 0.161, 0.0, 1.0)
    bend = 0.84 * h + 0.16 * ramp(h, 0.0, 1.0)
    wrist = limb * (1 - np.where(front, ramp(y, 0.04, 0.143), bend))
    w[r, k - 1] = limb - wrist
    toe = ramp(z - np.where(front, 0.141, -0.123), 0.009, 0.036) * (1 - ramp(y, 0.023, 0.043))
    ix = np.searchsorted(list(FEET), k)
    digit = np.clip(np.round((u - np.where(front, 0.066, REAR)) / DIGIT) + 1, 0, 2).astype(int)
    w[r, k] = wrist * (1 - toe)
    w[r, 20 + ix] = wrist * toe * 0.66
    w[r, 37 + 3 * ix + digit] = wrist * toe * 0.34
    belly = (
        (1 - ramp(y, 0.108, 0.218))
        * (1 - ramp(abs(z + 0.024), 0.023, 0.128))
        * (1 - ramp(u, 0.071, 0.156))
        * 0.83
    )
    spine = ramp(z, -0.130, 0.092)
    w[:, 24] = (1 - limb) * belly
    w[:, 1] = (1 - limb) * (1 - belly) * (1 - spine)
    w[:, 2] = (1 - limb) * (1 - belly) * spine
    s = np.clip((-z + ROOT[2]) / LENGTH, 0, 1) * (COUNT - 1)
    low = np.minimum(s.astype(int), COUNT - 2)
    plume = ramp(-z, 0.234, 0.275)
    w *= 1 - plume[:, None]
    w[r, first + low] = plume * (1 - (s - low))
    w[r, first + low + 1] = plume * (s - low)
    ids = np.argsort(-w, axis=1)[:, :4]
    value = w[r[:, None], ids]
    return ids, value / value.sum(axis=1, keepdims=True)


def fit(cast, first):
    p, t, report = sculpt()
    ids, w = skin(p, first)
    v = cast.vertices
    keep = (v[:, 17] != 1) & ~((v[:, 17] == 5) & (v[:, 1] < 0.1))
    faces = cast.faces.reshape(-1, 3)
    # All other meshes retain their exact order including fabric delta offsets.
    assert not np.any(keep[faces].any(1) != keep[faces].all(1))
    ix = np.cumsum(keep) - 1 + len(p)
    coat = np.column_stack(
        (p, normals(p, t), ids, w, np.tile([0.536, 0.484, 0.559, 1], (len(p), 1)))
    )
    cast.vertices = np.ascontiguousarray(np.vstack([coat, v[keep]]), "f4")
    cast.tc = np.ascontiguousarray(np.vstack([np.zeros((len(p), 2)), cast.tc[keep]]), "f4")
    cast.first_dad = int(ix[cast.first_dad])
    cast.faces = np.ascontiguousarray(np.r_[t.ravel(), ix[faces[keep[faces].all(1)]].ravel()], "u4")
    return report


def plume(poses, travel, pulse, cuts=()):
    """Integrate lagged angular targets, then enforce exact segment lengths.

    Each knot carries a frame mapping bind -Z to its tangent. Phase travels
    from pelvis to tip. Lag increases distally and resets on discontinuities.
    """
    s = KNOTS / LENGTH
    time = np.arange(len(poses))[:, None] / 60.0
    walk = travel[:, None]
    wave = 4.65 * time - 4.7 * s
    pitch = (-10.0 - 13.0 * np.sin(5.1 * s) + 47.0 * s**3 + 8.0 * s * np.sin(wave * 0.65)) * (
        1.0 - walk
    )
    pitch += walk * (31.0 - 34.0 * np.sin(4.8 * s) + 17.0 * s**3 + 18.0 * np.sin(wave))
    pitch += pulse[:, None] * s**2 * 36.0 + walk * 6.0 * np.cos(wave * 1.6)
    turn = (15.0 + 127.0 * np.sin(1.37 * s) + 13.0 * np.sin(wave * 0.71) * s) * (1 - walk)
    turn += walk * (10.0 + 16.0 * np.sin(wave + 0.98) + 10.0 * s * np.sin(wave * 0.57))
    # Critically damped response of each caudal segment to the spinal drive.
    target = np.radians(np.stack([pitch, turn], axis=-1))
    freq = (24.0 - 12.0 * s)[:, None]
    v = np.zeros_like(target[0])
    q = target[0].copy()
    for i, goal in enumerate(target):
        if i in cuts:
            q, v = goal.copy(), np.zeros_like(v)
        for _ in range(2):
            v += (freq**2 * (goal - q) - 1.83 * freq * v) / 120.0
            q += v / 120.0
        target[i] = q
    pitch, turn = target.transpose(2, 0, 1)
    sn, cs = np.sin(turn), np.cos(turn)
    sy, cy = np.sin(pitch), np.cos(pitch)
    local = np.stack((cs, sn * sy, sn * cy, 0.0 * cs, cy, -sy, -sn, cs * sy, cs * cy), axis=-1)
    base = poses[:, 1]
    # Interpolating two trunk poses can shorten a basis vector. Keep the
    # translation at the animated root, but use a rigid basis for the chain.
    left, _, right = np.linalg.svd(base[:, :3, :3])
    size = np.linalg.norm(poses[0, 0, :3, 0])
    frame = size * (left @ right)[:, None] @ local.reshape(len(base), COUNT, 3, 3)
    tangent = -(frame[:, 1:, :3, 2] + frame[:, :-1, :3, 2]) / 2
    tangent *= size / np.linalg.norm(tangent, axis=2, keepdims=True)
    nodes = np.zeros((len(base), COUNT, 3))
    nodes[:, 1:] = np.cumsum(tangent * np.diff(KNOTS)[None, :, None], axis=1)
    nodes += (base @ np.r_[ROOT, 1.0])[:, None, :3]
    rest = ROOT - KNOTS[:, None] * [0, 0, 1]
    palette = np.tile(np.eye(4), (len(base), COUNT, 1, 1))
    palette[:, :, :3, :3] = frame
    palette[:, :, :3, 3] = nodes - (frame @ rest[:, :, None])[..., 0]
    return palette
