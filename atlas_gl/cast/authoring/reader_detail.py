"""Pinned whiskers and groom guides for the seated performance. All solves in metres."""

from boris_model import Rotation, np
from cat_sculpt import muzzle, unit
from cat_surface import ramp
from dad_motion import INDEX, PIVOT
from dad_sculpt import HEAD, M, face, profile, surface
from reading_set import ROOM
from runtime import CAT_JOINTS as D
from runtime import require
from scipy.interpolate import CubicSpline


def tip_response(world, frequency, limit, gravity, cuts=()):
    """A damped cantilever mode driven by the moving rest tip in world space.

    Advance four times per picture sample. At a teleport use the new rest
    frame on both sides of the acceleration stencil. No camera dependence.
    """
    dt = 1.0 / 240.0
    omega = np.asarray(frequency)[:, None] * 2 * np.pi
    bound = np.asarray(limit)[:, None]
    g = np.array([0.0, -9.81, 0.0]) * np.asarray(gravity)[:, None]
    out = np.empty_like(world)
    for start, stop in zip((0, *cuts), (*cuts, len(world))):
        acc = np.zeros_like(world[start:stop])
        acc[1:-1] = np.diff(world[start:stop], n=2, axis=0) * 3600.0
        x = g / (omega**2)
        vel = np.zeros_like(x)
        for k, a in enumerate(acc):
            for _ in range(4):
                vel += dt * (g - a - omega**2 * x - 1.11 * omega * vel)
                x = x + dt * vel
                ratio = np.minimum(
                    1.0, bound / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-10)
                )
                x *= ratio
                vel *= ratio
            out[start + k] = x
    return out


def whiskers(cast, cuts=()):
    """Three bowed, independently sprung, inextensible vibrissae per cheek."""
    t = np.linspace(0.0, 1.0, 22)
    roots, paths = [], []
    head = cast.boris[:, 4]
    for s in (-1, 1):
        for j in range(3):
            y = -10.0 - 12 * j
            x = 77.0 - 3 * j
            z = muzzle(x, y)
            p = np.array([s * x, 253.0 + y, z - 0.5]) * 0.001
            # The root inherits both the head turn and cheek jiggle.
            cheek = cast.boris[:, 25 + int(s < 0)]
            roots.append(((0.55 * cheek + 0.45 * head) @ np.r_[p, 1.0])[:, :3])
            curve = (
                np.column_stack(
                    (
                        (96.0 - 2.0 * j) * s * t,
                        (17.0 - 19 * j) * t + (10.0 - 1.2 * j) * 4 * t * (1.0 - t),
                        37.0 * t - (47.0 + 5 * j) * t * t,
                    )
                )
                * 0.001
            )
            u = (cast.cat_fan + (1 - j) * (1.8 * cast.warning + 1.5)) * s
            turn = Rotation.from_euler(
                "zy", np.c_[u, -s * (4.0 * cast.warning + 0.38 * cast.cat_fan)], degrees=True
            )
            paths.append(head[:, :3, :3] @ turn.as_matrix() @ curve.T)
    root = np.stack(roots, axis=1)
    target = np.stack(paths, axis=1).transpose(0, 1, 3, 2)
    offsets = tip_response(
        root + target[:, :, -1], [2.65, 3.05, 3.55] * 2, [0.027] * 6, [0.12, 0.15, 0.18] * 2, cuts
    )
    # Bend progressively towards the free end. Project each segment back
    # onto its original length, preserving the cheek attachment exactly.
    edges = np.diff(target, axis=2)
    lengths = np.linalg.norm(edges, axis=3, keepdims=True)
    relaxed = edges + offsets[:, :, None, :] * np.diff(t**1.8)[None, None, :, None]
    solved = np.cumsum(unit(relaxed) * lengths, axis=2)
    chains = np.concatenate((root[:, :, None, :], root[:, :, None, :] + solved), axis=2)
    err = np.abs(np.linalg.norm(np.diff(chains, axis=2), axis=3) - lengths[..., 0])
    lag = np.linalg.norm(solved[:, :, -1] - target[:, :, -1], axis=2)
    return chains.astype("f4"), dict(
        peak_lag_mm=float(lag.max() * 1000),
        peak_segment_error_mm=float(err.max() * 1000),
        root_error_mm=float(abs(chains[:, :, 0] - root).max() * 1000),
    )


def pressure(cast, root, digits):
    """Extend and fan the free digits. Thumb, middle and ring retain the grip."""
    hand = cast.dad["reading"]
    # Convert the absolute prop transforms back to reader space.
    book = np.linalg.inv(root) @ cast.book
    inv = np.linalg.inv(book)
    cast.free_digits = []
    for side, s in (("_L", 1), ("_R", -1)):
        amount = np.broadcast_to(np.asarray(digits.get(side, 0.0), float), (len(book),))
        require(np.isfinite(amount).all(), "Non-finite grip")
        for name, spread in (("Index", 1), ("Little", -1)):
            keys = [INDEX[name + ph + side] for ph in ("", "Mid", "Tip")]
            cast.free_digits.extend(keys)
            base = (inv @ hand[:, keys[0]] @ np.r_[PIVOT[keys[0]], 1.0])[:, :3]
            flex = (10.0 if spread > 0 else 6.0) * amount
            q = Rotation.from_euler(
                "yz", np.c_[s * flex, -s * spread * flex * 0.58], degrees=True
            ).as_matrix()
            adjust = np.tile(np.eye(4), (len(book), 1, 1))
            adjust[:, :3, :3] = q
            adjust[:, :3, 3] = base - (q @ base[:, :, None])[..., 0]
            hand[:, keys] = (book @ adjust @ inv)[:, None] @ hand[:, keys]


def tubes(path, radii, rings=6):
    """Array of round tapered strokes. Transport a common transverse axis."""
    tangents = unit(np.gradient(path, axis=1))
    axes = np.eye(3)[np.argmin(np.max(np.abs(tangents), axis=1), axis=1)]
    a = unit(np.cross(tangents, axes[:, None, :]))
    b = unit(np.cross(tangents, a))
    phi = np.arange(rings) * 2 * np.pi / rings
    radial = (
        a[:, :, None, :] * np.cos(phi)[None, None, :, None]
        + b[:, :, None, :] * np.sin(phi)[None, None, :, None]
    )
    v = path[:, :, None, :] + radial * radii[:, :, None, None]
    ix = np.arange(v.size // 3).reshape(v.shape[:-1])
    i, j = ix[:, :-1], np.roll(ix[:, :-1], -1, axis=2)
    tri = np.stack((i, j, i + rings, j, j + rings, i + rings), axis=-1).reshape(-1, 3)
    return v, tri, radial


def fleece():
    """Raised sheepskin collar following the opening of each slipper."""
    for sign, foot in ((1, "Foot_L"), (-1, "Foot_R")):
        u = np.linspace(-np.pi, np.pi, 128)[None, :]
        v = np.linspace(0, 2 * np.pi, 18)[:, None]
        roll = 4.7 + 0.51 * np.sin(23 * u) + 0.33 * np.cos(31 * u + 2 * v)
        x = sign * 47.0 + (32.7 + roll * np.cos(v)) * np.sin(u)
        y = 33.7 + 6.0 * np.cos(u) + roll * np.sin(v)
        z = 7.0 + (41.0 + roll * np.cos(v)) * np.cos(u)
        p, tri = surface(np.stack([x, y, z], axis=-1))
        yield foot, p * M, tri


def locks():
    """Comb side hair along the skull, break up the hairline, retain three tufts."""
    rng = np.random.default_rng(2160)
    t = np.linspace(0.0, 1.0, 16)[None, :]
    bell = 4.0 * t * (1.0 - t)
    output = []

    def add(key, group, path, radius, tone):
        output.append((key, group, path * M, np.broadcast_to(radius, path.shape[:2]) * M, tone))

    # Three tapered locks over the bald crown. Inner strands carry body,
    # loose outer hairs diverge and catch the light at their tips.
    for j in range(3):
        n = 19
        x = (j - 1) * 12.0
        dx = (-3.0, 4.0, 8.0)[j]
        high = (620.0, 631.0, 621.0)[j]
        curve = CubicSpline(
            [0, 0.31, 0.67, 1.0],
            np.array(
                [
                    [x, 591, 24],
                    [x + dx, 608, 24 - j * 2],
                    [x - 9 + dx, high, 21 - j * 3],
                    [x - 32 + j * 5, high - 7 + j * 3, 11],
                ]
            ),
        )(t)
        spread = rng.normal(size=(n, 1, 3)) * [2.55, 1.7, 1.8]
        strand = (
            curve
            + spread * (0.73 + 0.43 * bell)[..., None]
            + (t * t)[..., None] * rng.normal(size=(n, 1, 3)) * [5.0, 4.0, 2.0]
        )
        width = rng.uniform(0.23, 0.94, (n, 1)) * (0.59 + 0.42 * bell) * (1.0 - 0.95 * t**2)
        add("Head", j, strand, width, rng.uniform(0.65, 1.48, n))
    # Individual chestnut locks swept from temple towards the back.
    for s in (-1, 1):
        n = 405
        a = rng.uniform(0.9, 2.4, (n, 1))
        d = rng.uniform(0.03, 1.0, (n, 1))
        d[:105] = rng.uniform(0.065, 0.95, (105, 1))
        a[:105] = rng.uniform(0.88, 0.975, (105, 1))
        d[105:153] = rng.uniform(0.94, 1.0, (48, 1))
        a = a + rng.uniform(0.35, 0.99, (n, 1)) * t
        d = d + 0.070 * bell - 0.075 * t + rng.normal(0, 0.042, (n, 1)) * t
        d = np.clip(d, 0.016, 1.025)
        high = 521.0 + 36.0 * ramp(a, 0.90, 1.42) + 5 * np.sin(4 * a) + 17 * ramp(a, 1.8, 2.96)
        low = 479.0 - 35.0 * ramp(a, 1.04, 1.48) - 12 * ramp(a, 1.52, 2.64)
        low += 26.0 * ramp(a, 0.97, 1.39) * (1.0 - ramp(a, 1.59, 2.19))
        y = low + (high - low) * d
        theta = a + (
            0.155 - 0.237 * np.maximum(0.0, 4 * d * (1 - d)) ** 0.61 - 0.016 * np.sin(3 * np.pi * d)
        ) * np.exp(-2.0 * (a - 0.9))
        rx, rz, o = np.moveaxis(profile(HEAD)(y), -1, 0)
        pad = 1.65 + np.maximum(0.0, np.sin(np.pi * d)) ** 0.67 * (
            13.5 + 3 * np.cos(5 * theta)
        ) * ramp(a, 0.90, 1.16)
        pad += 0.6 + bell * rng.uniform(0.4, 3.8, (n, 1)) - 0.78 * t
        path = np.stack(
            [s * (rx + pad) * np.sin(theta), y, o + (rz + pad) * np.cos(theta)], axis=-1
        )
        radius = rng.uniform(0.19, 1.10, (n, 1)) * (0.22 + 0.92 * bell) * (1.0 - 0.85 * t**3)
        tone = rng.uniform(0.73, 1.24, n) + 0.15 * np.sin(28 * d[:, 0])
        tone[:24] += 0.35
        add("Head", 3 + int(s > 0), path, radius, tone)
    # Furrows in the moustache follow its own moving bone.
    for s in (-1, 1):
        n = 92
        x = rng.uniform(1.0, 36.0, (n, 1)) + t * rng.uniform(6.0, 19.0, (n, 1))
        y = (
            441.0
            + 32 * np.sqrt(np.maximum(0.01, 1 - (x / 53.0) ** 2))
            - rng.uniform(0.0, 18.0, (n, 1))
            - t * 15.0
        )
        h = 443.0 + 33.0 * np.sqrt(np.maximum(0.001, 1 - (x / 53.0) ** 2))
        low = np.interp(
            x / 53.0, [0, 0.20, 0.41, 0.69, 0.83, 0.94, 1], [443, 435, 440, 431, 431, 435, 443]
        )
        y = np.maximum(low + 1.0, y)
        u = np.clip((y - low) / np.maximum(0.05, h - low), 0.0, 1.0)
        z = (
            face(x, y)
            + 3.6
            + 14 * np.sin(np.pi * u) ** 0.66 * np.maximum(0.0, 1.0 - (x / 53.0) ** 2) ** 0.42
        )
        path = np.stack([s * x, y, z], axis=-1)
        add(
            "Moustache",
            5 + int(s > 0),
            path,
            rng.uniform(0.21, 0.98, (n, 1)) * (0.1 + 0.92 * bell),
            rng.uniform(0.73, 1.28, n),
        )
    return output


class Detail:
    """Precompute free-end motion, then apply offsets at arbitrary frame order."""

    def __init__(self, cast, cuts=()):
        self.chains, self.report = whiskers(cast, cuts)
        m = cast.dad["reading"]
        # Remove the flat whisker strips and the three rigid scalp rods.
        v = cast.vertices
        ids = v[:, 6:10]
        strip = (v[:, 17] == 5) & np.isin(ids, [33, 34]).any(axis=1)
        cast.tc[(v[:, 17] == 5) & np.isin(v[:, 6], [29, 30]), 0] = -3.0
        remove = strip | ((v[:, 17] == 12) & (v[:, 6] == D + INDEX["Tuft"]))
        faces = cast.faces.reshape(-1, 3)
        faces = faces[~remove[faces].any(axis=1)]
        hair = locks()
        self.start = len(v)
        tips = np.array([group[2][:, -1].mean(axis=0) for group in hair])
        bones = m[:, [INDEX[g[0]] for g in hair]]
        targets = (bones @ np.c_[tips, np.ones(len(tips))][None, :, :, None])[..., :3, 0]
        offsets = tip_response(
            targets,
            [3.2, 3.8, 4.4, 6.1, 6.4, 7.0, 7.3],
            [0.026, 0.021, 0.018, 0.006, 0.006, 0.003, 0.003],
            [0.15, 0.18, 0.19, 0.09, 0.09, 0.05, 0.05],
        )
        self.delta = (np.linalg.inv(bones[:, :, :3, :3]) @ offsets[:, :, :, None])[..., 0].astype(
            "f4"
        )
        peak = np.max(np.linalg.norm(offsets, axis=2), axis=0) * 1000
        self.report.update(locks=[len(h[2]) for h in hair], peak_motion_mm=peak.tolist())
        chunks, triangles, tex = [], [faces], [cast.tc]
        first = self.start
        self.spans = []

        def add(p, tri, n, bone, tint, material, uv):
            nonlocal first
            p = p.reshape(-1, 3)
            block = np.zeros((len(p), 18), "f4")
            block[:, :3], block[:, 3:6] = p, n.reshape(-1, 3)
            block[:, 6], block[:, 10] = bone, 1.0
            block[:, 14:17], block[:, 17] = tint, material
            chunks.append(block)
            triangles.append(first + tri)
            tex.append(uv)
            first += len(p)

        step = np.linspace(0.0, 1.0, self.chains.shape[2])[None, :]
        self.radii = (0.00028 + 0.00160 * (1.0 - step**1.6)) * np.array([0.92, 1.0, 0.89] * 2)[
            :, None
        ]
        self.radii[:, -1] = 0.00007
        p, tri, n = tubes(self.chains[0], self.radii, 8)
        self.count = p.size // 3
        add(p, tri, n, ROOM, [0.18, 0.091, 0.119], 5, np.full((self.count, 2), -1.0))
        for key, j, path, radius, tone in hair:
            p, tri, n = tubes(path, radius, 5)
            t = np.broadcast_to(
                np.linspace(0.0, 1.0, p.shape[1])[None, :, None], p.shape[:-1]
            ).reshape(-1)
            rgb = [0.433, 0.222, 0.160] if j < 5 else [0.406, 0.216, 0.142]
            tint = np.repeat(tone, p.shape[1] * p.shape[2])[:, None] * rgb
            self.spans.append(
                (
                    slice(first - self.start, first - self.start + len(t)),
                    (t**1.85).astype("f4")[:, None],
                )
            )
            add(
                p, tri, n, D + INDEX[key], tint, 12 if j < 5 else 13, np.c_[t, np.full(len(t), 2.0)]
            )
        for foot, p, tri in fleece():
            add(
                p,
                tri,
                np.zeros_like(p),
                D + INDEX[foot],
                [0.94, 0.793, 0.589],
                22,
                np.full((len(p), 2), -4.0),
            )
        self.base = np.concatenate(chunks)
        cast.vertices = np.vstack((v, self.base))
        cast.tc = np.ascontiguousarray(np.vstack(tex), "f4")
        cast.faces = np.ascontiguousarray(np.vstack(triangles).ravel(), "u4")
        require(len(cast.tc) == len(cast.vertices), "Detail layout")

    def frame(self, i):
        values = self.base.copy()
        p, _, n = tubes(self.chains[i], self.radii, 8)
        values[: self.count, :3] = p.reshape(-1, 3)
        values[: self.count, 3:6] = n.reshape(-1, 3)
        for (span, w), offset in zip(self.spans, self.delta[i]):
            values[span, :3] += w * offset
        return values
