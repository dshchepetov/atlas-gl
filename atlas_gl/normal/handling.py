"""Parametric grasp, lift, handover and placement of vertical, rounded solids."""

import re
from functools import lru_cache

import hands
import humanoid as human
import numpy as np
from characters import DEFAULT
from network import check, number
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from stage import ROOT, Stage, ease, mix, norm

# Local palm x goes down the prop, y points at the viewer, z points inwards.
BACK = 85.0
SIDE = 37.0
PAD = 1.1


def frame(m):
    return np.array([[0, 0, -m], [1, 0, 0], [0, 1, 0]], float)


def distance(points, w, d, c):
    # Signed horizontal distance to a rounded rectangular grip section.
    p = np.abs(points[..., [0, 2]]) - [w - c, d - c]
    return np.linalg.norm(np.maximum(p, 0), axis=-1) + np.minimum(np.max(p, axis=-1), 0) - c


def shape(w, d, c, i, extra):
    if i == 4:
        return np.array(
            [
                [-22, 36, 6],
                [-50, 35, 7],
                [-65, BACK - d - extra, 35 + c * 0.46],
                [-63, BACK - d - extra, 37 + c * 1.06],
            ],
            float,
        )
    x = (-42, -13, 15, 41)[i]
    a = np.array([0.63, 1.18, (1.68, 1.91, 1.76, 1.46)[i]])
    r = c + extra
    return np.array(
        [
            [x * 0.77, 60, 0],
            [x, 97, 11],
            *zip(
                [x, x - 1, x + (-4, -2, 0, 3)[i]],
                BACK + d - c + r * np.sin(a),
                SIDE + c - r * np.cos(a),
            ),
        ],
        float,
    )


def gap(points, w, d, c):
    local = points @ frame(1).T + [w + SIDE, 0, -BACK]
    return distance(local, w, d, c)


@lru_cache(maxsize=32)
def fit(w, d, c):
    import stage

    # Fit the actual tapered GL mesh, including the caps. This runs once
    # per distinct cross-section, never once per render frame.
    result = []
    for i in range(5):

        def error(extra):
            path = shape(w, d, c, i, extra)
            s = stage.Stage()
            hands.digit(s, path, i, "carry")
            return gap(s.vertices[0][:, :3], w, d, c).min() - PAD

        extra = brentq(error, 5.0, 34.0, xtol=0.001)
        result.append(shape(w, d, c, i, extra))
    return result


def open_hand(closed, u):
    paths = []
    for i, path in enumerate(closed):
        v = np.diff(path, axis=0)
        theta = np.arctan2(v[:, 2], v[:, 1])
        lengths = np.linalg.norm(v[:, 1:], axis=-1)
        if i == 4:
            # Release the opposing thumb toward the far face of the object.
            theta[1:] += u * (np.pi - theta[1:]) * 0.61
        else:
            theta[1:] *= 1 - 0.80 * u
        v[:, 1:] = lengths[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
        paths.append(np.concatenate([path[:1], path[:1] + np.cumsum(v, axis=0)]))
    return paths


def turn(A, B, k):
    return Rotation.from_rotvec(Rotation.from_matrix(B @ A.T).as_rotvec() * k).as_matrix() @ A


def section(w, d, c):
    # Ordered contour in the horizontal plane. Straight sides join round corners.
    v = []
    for i, (a, b) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        angle = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 17)
        v.extend(
            np.column_stack((a * (w - c) + c * np.cos(angle), b * (d - c) + c * np.sin(angle)))
        )
    v = np.asarray(v)
    return v[np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1) > 1.0e-5]


def triangle_distance(point, tri):
    """Minimum distance to the triangle interiors and their boundary segments."""
    best = np.inf
    cross = []
    a, b, c = tri.transpose(1, 0, 2)
    normal = norm(np.cross(b - a, c - a))
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        rel = point - start
        t = (edge * rel).sum(1) / np.maximum(1.0e-12, (edge * edge).sum(1))
        best = min(best, np.linalg.norm(rel - np.clip(t, 0, 1)[:, None] * edge, axis=1).min())
        cross.append((normal * np.cross(edge, rel)).sum(1))
    inside = (np.min(cross, axis=0) >= 0) & (np.linalg.norm(normal, axis=1) > 0.99)
    if inside.any():
        best = min(best, np.abs(((point - a) * normal).sum(1)[inside]).min())
    return best


class Solid:
    def __init__(self, data):
        check(
            isinstance(data, dict)
            and set(data)
            == {"size", "corner", "color", "style"}
            | ({"asset"} if data.get("style") == "mesh" else set()),
            "Specify a rounded solid",
        )
        size = data["size"]
        check(
            isinstance(size, list) and len(size) == 3 and all(number(x) for x in size),
            "Width, height, depth",
        )
        self.w, self.h, self.d = np.array(size) * 0.5
        self.c = data["corner"]
        self.color = data["color"]
        self.style = data["style"]
        check(
            number(self.c)
            and 36 <= self.w <= 74
            and 33 <= self.d <= 61
            and 93 <= self.h <= 185
            and 9 <= self.c <= min(self.w, self.d)
            and isinstance(self.color, str)
            and re.fullmatch("[0-9A-Fa-f]{6}", self.color)
            and self.style in ("flask", "case", "plain", "mesh"),
            "Grip envelope or finish not supported",
        )
        self.dims = self.w, self.d, self.c
        # A round wall lets the wrist come in diagonally. A flat face
        # keeps the grip aligned with the two corners.
        self.yaw = 23.0 if self.w == self.d == self.c else 0.0
        self.paths = fit(*self.dims)
        self.ring = section(*self.dims)
        if self.style == "mesh":
            path = (ROOT / data["asset"]).resolve()
            check(
                path.suffix == ".npz" and path.is_relative_to(ROOT / "output"), "Use a private mesh"
            )
            with np.load(path, allow_pickle=False) as archive:
                v = archive["vertices"].astype(float)
                f = archive["faces"]
                color = archive["rgb"] if "rgb" in archive else self.color
            check(
                v.ndim == 2
                and f.ndim == 2
                and v.shape[1] == f.shape[1] == 3
                and 4 <= len(v) <= 100000
                and 4 <= len(f) <= 160000
                and np.isfinite(v).all()
                and np.issubdtype(f.dtype, np.integer)
                and f.min() >= 0
                and f.max() < len(v)
                and (
                    isinstance(color, str)
                    or (
                        color.shape == v.shape
                        and np.isfinite(color).all()
                        and color.min() >= 0
                        and color.max() <= 1
                    )
                ),
                "Invalid prop mesh",
            )
            check(
                distance(v, *self.dims).max() < 0.01
                and np.abs(v[:, 1]).max() <= self.h + 0.01
                and np.abs(v[f.ravel(), 1].max() - self.h) < 0.1,
                "Mesh exceeds grip envelope or misses table",
            )
            a, b, c = v[f].transpose(1, 0, 2)
            normals = np.zeros_like(v)
            for col in f.T:
                np.add.at(normals, col, np.cross(b - a, c - a))
            self.mesh = v, f.astype(np.uint32), color, norm(normals)

    def check_mesh(self, side, offset):
        if self.style != "mesh":
            return
        v, f, _, _ = self.mesh
        yaw = human.rot(yaw=-side * self.yaw)
        for i, path in enumerate(self.paths):
            s = Stage()
            s.transform(yaw @ [side * (self.w + SIDE), offset, -BACK], yaw @ frame(side))
            hands.digit(s, path, i, "carry")
            points = s.vertices[0][:, :3]
            pad = points[np.argmin(distance(points, *self.dims))]
            check(triangle_distance(pad, v[f]) < 4.0, f"Finger {i} misses actual mesh")

    def draw(self, s):
        if self.style == "mesh":
            v, f, color, normals = self.mesh
            s.mesh(v, f.ravel(), color, 33, normals)
            return
        w, h, d = self.w, self.h, self.d

        def strip(rows, color, group=33):
            r = self.ring
            p = np.array(
                [
                    np.stack([r[:, 0] * scale, np.full(len(r), y), r[:, 1] * scale], axis=1)
                    for y, scale in rows
                ]
            )
            s.surface(p, color, group)

        # Designed end fittings remain within the grip envelope.
        a = h - 12
        strip([(-a, 1), (a, 1)], self.color)
        strip([(a, 1), (h - 6, 0.996), (h - 1, 0.93), (h, 0.78), (h, 0.001)], "24394B")
        strip([(a, 1), (a + 2, 1.003), (a + 4, 0.999)], "EFC170")
        if self.style == "flask":
            strip([(-a, 1), (-a - 3, 0.98), (-a - 5, 0.90), (-h, 0.89), (-h, 0.001)], "1E3240")
            strip([(-a - 0.2, 1), (-a + 4, 1.003)], "F3CA81")
            for x in np.linspace(-w * 0.74, w * 0.74, 13):
                if self.c == w == d:
                    z = np.sqrt(max(0, (d * 0.9) ** 2 - x * x))
                    s.tube([(x, -h + 1, z), (x, -a - 4, z)], 1.35, "6C8689", 33, n=5, sides=8)

            # A baked enamel mountain badge above a line of calibration ticks.
            def decal(x, y, offset):
                dx = np.maximum(abs(x) - w + self.c, 0)
                z = d - self.c + np.sqrt(np.maximum(0, self.c**2 - dx**2))
                return np.stack((x, y, z + offset), axis=2)

            a = np.linspace(0, 2 * np.pi, 57)[None, :]
            r = np.linspace(0.05, 19, 10)[:, None]
            s.surface(
                decal(r * np.cos(a), r * np.sin(a) - 42, 0.3),
                "FFF1C2",
                33,
                closed=False,
                shade=False,
            )
            x = np.tile(np.linspace(-15, 15, 51), (2, 1))
            y = np.stack(
                [np.interp(x[0], [-15, -5, 1, 6, 15], [-36, -52, -43, -49, -36]), np.full(51, -36)]
            )
            s.surface(decal(x, y, 0.6), "245367", 33, closed=False, shade=False)
            for j in range(7):
                x = np.tile(np.linspace(-10, 10 if j % 3 == 0 else 0, 10), (2, 1))
                y = np.full_like(x, -5 + j * 11) + np.array([[0], [2.7]])
                s.surface(decal(x, y, 0.4), "FFF1C2", 33, closed=False, shade=False)
        else:
            strip(
                [(-a, 1), (-h + 5, 0.996), (-h, 0.87), (-h, 0.001)],
                "223451" if self.style == "case" else self.color,
            )
            if self.style == "case":
                strip([(-a, 1), (-a + 3, 1.004)], "F9CA87")
                s.rect(-20, -a + 1, d + 0.5, 40, 28, "20344C", 5, 33)
                s.rect(-16, -a + 2, d + 1, 32, 20, "FFBE65", 4, 33)
                s.rect(-9, -a + 11, d + 2, 18, 4, "AF652E", 2, 33)
                for j, color in enumerate(("F5AD4E", "FBE7AF", "D7634B")):
                    s.rect(-22, -7 + j * 12, d + 1, 44, 7, color, 3, 33)


class Handling:
    def __init__(self, data, duration):
        check(
            isinstance(data, dict) and set(data) == {"object", "table", "path", "grips"},
            "Handling fields",
        )
        self.solid = Solid(data["object"])
        self.table = data["table"]
        check(number(self.table) and 1230 <= self.table <= 1550, "Table height")
        keys = data["path"]
        check(
            isinstance(keys, list)
            and 3 <= len(keys) <= 80
            and all(
                isinstance(k, list) and len(k) == 5 and all(number(x) for x in k) for k in keys
            ),
            "Use [seconds,x,lift,depth,roll] keys",
        )
        self.times = np.array([k[0] for k in keys])
        self.keys = np.array([k[1:] for k in keys], float)
        self.back_edge = float(self.keys[:, 2].min() - self.solid.d - 30)
        check(
            self.times[0] == 0
            and self.times[-1] <= duration
            and np.all(np.diff(self.times) > 0)
            and all(
                50 <= x <= 1030 and 0 <= lift <= 640 and 246 <= z <= 440 and abs(roll) <= 38
                for x, lift, z, roll in self.keys
            ),
            "Unordered or out-of-range object keys",
        )
        self.grips = {}
        check(
            isinstance(data["grips"], list) and 1 <= len(data["grips"]) <= 2,
            "Choose one or two grips",
        )
        for g in data["grips"]:
            check(
                isinstance(g, list)
                and len(g) == 6
                and g[0] in ("left", "right")
                and all(number(v) for v in g[1:]),
                "Use [side,reach,touch,release,clear,offset]",
            )
            side, a, b, c, d, offset = g
            m = -1 if side == "left" else 1
            check(
                m not in self.grips
                and 0 <= a < b < c < d <= duration
                and min(b - a, c - b, d - c) >= 0.22
                and -self.solid.h + 92 <= offset <= self.solid.h - 72,
                "Check grip timing and height",
            )
            self.grips[m] = a, b, c, d, offset
            self.solid.check_mesh(m, offset)
        check(self.grips, "No grip")
        # A moving prop must always have at least one carrier. Test all
        # key and ownership boundaries, including between output frames.
        cuts = sorted(
            set([*self.times, duration, *(v for g in self.grips.values() for v in g[:4])])
        )
        for a, b in zip(cuts, cuts[1:]):
            carriers = [m for m, g in self.grips.items() if g[1] <= (a + b) / 2 <= g[2]]
            if not carriers:
                A, B = self.at(a), self.at(b)
                check(A[1] == A[3] == 0 and np.allclose(A, B), "Object moved without a hand")
            if len(carriers) == 2:
                check(
                    abs(self.grips[1][-1] - self.grips[-1][-1]) >= 137,
                    "Separate the hands vertically",
                )
        # A simultaneous switch with no shared support is an impossible exchange.
        if len(self.grips) == 2:
            a, b = sorted(self.grips.values(), key=lambda g: g[1])
            if a[2] <= b[1] and self.at(a[2])[1] > 0:
                raise ValueError("Overlap both grips before letting go")

    def at(self, t):
        i = np.searchsorted(self.times, t, side="right")
        if i >= len(self.keys):
            return self.keys[-1]
        return mix(self.keys[i - 1], self.keys[i], ease(self.times[i - 1], self.times[i], t))

    def pose(self, p, t, side=None):
        x, lift, z, r = self.at(t)
        obj = self.solid
        R = human.rot(roll=r)
        center = np.array([x, self.table - obj.h - lift, z])
        check(
            lift + obj.h >= abs(R[1, 0]) * obj.w + R[1, 1] * obj.h - 0.01,
            "Prop cuts through tabletop",
        )
        p["item"] = (self, center, R)
        for m, (start, touch, release, clear, offset) in self.grips.items():
            if side and side != m:
                continue
            hand = p["hands"][m]
            # Approach laterally with an open palm. Wrap only once the palm
            # is near the object, and unwind before retreating.
            u = max(0.0, min((t - start) / (touch - start), (clear - t) / (clear - release), 1.0))
            k = ease(0, 0.82, u)
            opening = 1 - ease(0.64, 1, u)
            angle = human.rot(yaw=m * 65 if side else -m * obj.yaw)
            orient = R @ angle
            grip = orient @ frame(m)
            socket = center + orient @ [m * (obj.w + SIDE), offset, -BACK]
            pad = obj.paths[1][-1]
            hand["socket"] = socket + grip @ pad
            hand["attached"] = touch <= t <= release
            hand["wrap"] = k
            if k <= 0:
                continue
            # Free hands travel to or from their own contact point. They
            # should not chase a moving object once the other hand has it.
            if not hand["attached"]:
                ax, al, az, ar = self.at(touch if t < touch else release)
                orient = human.rot(roll=ar) @ angle
                socket = [ax, self.table - obj.h - al, az] + orient @ [
                    m * (obj.w + SIDE),
                    offset,
                    -BACK,
                ]
                grip = orient @ frame(m)
            target = socket + orient @ [m * (76 * opening + 16 * (1 - k)), 0, -13 * opening]
            wrist = mix(hand["w"], target, k)
            basis = turn(hand["basis"], grip, k)
            if side:
                # Sweep around the ribs while raising the hand, clear the back
                # edge of the table, only then let the fingers approach the wall.
                hand["cuff_lift"] = k * 55
                wrist[0] += m * 4 * k * (1 - k) * 50
                wrist[1] = mix(hand["w"][1], target[1], ease(0, 0.84, u)) - 89 * 4 * k * (1 - k)
                wrist[2] = mix(hand["w"][2], target[2], ease(0.18, 0.84, u))
                elbow, basis = hands.partner_arm(hand, wrist, basis, k)
            else:
                wrist[0] += m * 4 * k * (1 - k) * 79
                up = ease(0, 0.70, u)
                forward = ease(0.35, 0.86, u)
                height = min(socket[1] - 26, self.table - 238)
                wrist[1] = mix(mix(hand["w"][1], height, up), target[1], forward)
                wrist[2] = mix(mix(hand["w"][2], 46.0, ease(0, 0.48, u)), target[2], forward)
                axis = norm(hand["w"] - hand["a"])
                pole = hand["b"] - hand["a"]
                pole = norm(pole - axis * (axis @ pole))
                preferred = mix(pole, [m * 0.88, 0.96, -0.94], k)
                elbow = human.elbow(hand["a"], wrist, preferred, *p.get("rig", DEFAULT).arms)
            paths = [mix(a, b, k) for a, b in zip(hand["paths"], open_hand(obj.paths, opening))]
            hand.update(
                w=wrist,
                b=elbow,
                basis=basis,
                paths=paths,
                tip=wrist + basis @ paths[0][-1] - [0, 0, hands.TIP_DEPTH],
            )

    def draw(self, s, center, R):
        y = self.table
        s.transform([0, 0, 530])
        s.rect(-500, y, 173, 2100, 1250, "915038")
        s.rect(-500, y, 174, 2100, 51, "F4B366")
        s.rect(-500, y + 3, 175, 2100, 6, "FFE4A5")
        s.rect(-500, y + 48, 175, 2100, 9, "623531")
        for x in range(-400, 1800, 275):
            s.rect(x, y + 76, 176, 253, 460, "B96B41", 19)
            s.rect(x + 6, y + 82, 177, 241, 436, "A25B39", 17)
            s.rect(x + 81, y + 98, 178, 90, 16, "57312B", 8)
            s.rect(x + 82, y + 98, 179, 87, 9, "E9B56A", 4)
        lift = y - center[1] - self.solid.h
        width = self.solid.w * (1.18 + lift * 0.0008)
        s.disc(center[0] + lift * 0.24, y + 3, 188, width, 7, "B87B47" if lift > 40 else "935431")
        s.transform(center, R)
        self.solid.draw(s)
        s.transform()
