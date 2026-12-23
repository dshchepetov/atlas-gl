"""Turns one map scene into everything the relief renderer needs.

The file format is the one the OpenGL maps use. An optional "look" block chooses the material:
{"look": {"material": "engraving", "paint": {"0": "blue"}, "tilt": 10, "towns": [...]}}
"""

import hashlib
import json
import math
from pathlib import Path

import cv2
import geo
import numpy as np
from geo import ROOT

HOME = Path(__file__).resolve().parent
LOOKS = json.loads((HOME / "looks.json").read_text(encoding="utf-8"))
MATERIALS = [k for k, v in LOOKS.items() if isinstance(v, dict) and "pattern" in v]
WIDTHS = json.loads((HOME / "fonts/widths.json").read_text(encoding="utf-8"))
UNITS = 215.0  # the picture is about this many units wide, whatever the scale of the map
LETTER, PLATE = 1.42, 1.5
LONGEST = 20.04
KINDS = {
    "date",
    "label",
    "realm",
    "city",
    "route",
    "icon",
    "link",
    "measure",
    "evidence",
    "portrait",
}
STYLES = ("gold", "portage", "campaign", "diplomacy", "wall", "street")


def need(ok, why):
    if not ok:
        raise ValueError("Relief: " + why)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def project_file(name):
    path = (ROOT / str(name)).resolve()
    need(path.is_relative_to(ROOT) and path.is_file(), f"file not found in the project: {name}")
    return path


def imread(path, flags):
    return cv2.imdecode(np.fromfile(str(path), "u1"), flags)


def imwrite(path, image):
    ok, data = cv2.imencode(
        Path(path).suffix,
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 4] if str(path).endswith("png") else [],
    )
    need(ok, "cannot encode " + str(path))
    data.tofile(str(path))


def smooth(a, b, t):
    q = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return q * q * (3 - 2 * q)


# camera -----------------------------------------------------------------------------------------


def camera(keys, t):
    """Monotone Hermite through the keys, span in logarithms. web/shot.js holds the same formula."""
    K, i = keys, 0
    while i < len(K) - 2 and t > K[i + 1][0]:
        i += 1
    a, b = K[i], K[min(i + 1, len(K) - 1)]
    if a is b:
        return list(a[1:])
    p, q = K[i - 1] if i else a, K[i + 2] if i + 2 < len(K) else b
    h = b[0] - a[0]
    u = min(1, max(0, (t - a[0]) / h))
    out = []
    for k in range(1, 6):
        g = math.log if k == 3 else (lambda v: v)
        A, B = g(a[k]), g(b[k])
        d = (B - A) / h
        d0 = (A - g(p[k])) / (a[0] - p[0]) if i else 0
        d1 = (g(q[k]) - B) / (q[0] - b[0]) if i + 2 < len(K) else 0
        s0 = 2 * d * d0 / (d + d0) if i and d * d0 > 0 else 0
        s1 = 2 * d * d1 / (d + d1) if d * d1 > 0 else 0
        y = (
            (2 * u**3 - 3 * u * u + 1) * A
            + (u**3 - 2 * u * u + u) * h * s0
            + (3 * u * u - 2 * u**3) * B
            + (u**3 - u * u) * h * s1
        )
        out.append(math.exp(y) if k == 3 else y)
    return out


def sunward(sun):
    """Atlas counts y downwards. The relief needs a lamp that is neither flat on the table nor straight above."""
    if not sun:
        return [-0.60, 0.46, 0.56]
    x, y, z = sun[0], -sun[1], sun[2]
    k = max(math.hypot(x, y), 1e-6)
    z = min(max(z / k, 0.62), 1.05)
    return [round(v, 4) for v in (x / k, y / k, z)]


class Lens:
    def __init__(self, keys, W, H):
        self.keys, self.W, self.H = keys, W, H
        self.ty = math.tan(math.radians(13 if W >= H else 20.5))

    def at(self, t):
        x, y, span, tilt, yaw = camera(self.keys, t)
        el, ya, asp = math.radians(tilt), math.radians(yaw), self.W / self.H
        dist = span / (2 * self.ty * asp)
        target = np.array([x, y, 1.0])
        eye = target + dist * np.array(
            [math.sin(ya) * math.sin(el), -math.cos(ya) * math.sin(el), math.cos(el)]
        )
        f = target - eye
        f /= np.linalg.norm(f)
        r = np.array([math.cos(ya), math.sin(ya), 0.0])
        return eye, f, r, np.cross(r, f), asp, dist, span

    def pixels(self, t, pts):
        """Screen pixels from the top left, and pixels per unit at each point."""
        eye, f, r, u, asp, _, _ = self.at(t)
        d = np.asarray(pts, float) - eye
        w = np.maximum(d @ f, 1e-3)
        return (
            np.stack(
                [
                    (1 + (d @ r) / (w * self.ty * asp)) * self.W / 2,
                    (1 - (d @ u) / (w * self.ty)) * self.H / 2,
                ],
                -1,
            ),
            self.W / (2 * w * self.ty * asp),
        )

    def footprint(self, times):
        out = []
        for t in times:
            eye, f, r, u, asp, dist, _ = self.at(t)
            for sx in (-1.03, 0, 1.03):
                for sy in (-1.03, 0, 1.03):
                    d = f + r * sx * self.ty * asp + u * sy * self.ty
                    reach = 3.4 * dist
                    k = min(eye[2] / -d[2], reach) if d[2] < -1e-3 else reach
                    out.append((eye + d * k)[:2])
        out = np.array(out)
        return out.min(0), out.max(0)


# text -------------------------------------------------------------------------------------------


def text_width(text, spacing=0.06):
    """In cap heights of 0.66 em, as the renderer sets it."""
    return sum(WIDTHS.get(c, 0.55) + spacing for c in text) / 0.70


def role(layer):
    r = layer.get("role")
    if r:
        return r
    t = layer["text"]
    short = len(t) <= 24 and len(t.split()) <= 3 and not any(c.isdigit() for c in t)
    return (
        "region"
        if short and layer.get("font", "title") == "title" and layer["size"] >= 44
        else "caption"
    )


# checks before any work ---------------------------------------------------------------------------


def check(spec):
    need(spec.get("format") in ("16:9", "9:16"), "format 16:9 or 9:16")
    need(
        "world" not in spec and "spatial" not in spec,
        "terrain and diorama scenes belong to `atlas.py render`",
    )
    fps, seconds = spec["fps"], spec["seconds"]
    need(
        fps in (30, 60)
        and 1.5 <= seconds <= LONGEST
        and abs(round(seconds * fps) - seconds * fps) < 0.01,
        "1.5 to 20 s in whole frames at 30 or 60 fps",
    )
    need(spec.get("lang") in ("ru", "en", "de"), "lang ru, en or de")
    need(
        all(spec.get(k) for k in ("era", "source", "focus"))
        and spec.get("rights") in ("verified", "demo"),
        "era, source, focus and rights (verified or demo)",
    )
    keys = np.asarray(spec["camera"], float)
    need(
        keys.ndim == 2
        and keys.shape[1] == 6
        and keys[0, 0] == 0
        and keys[-1, 0] >= seconds - 0.001
        and (np.diff(keys[:, 0]) > 0).all(),
        "camera keys are [t, lon, lat, width km, tilt, yaw], from 0 to the end",
    )
    need(
        (keys[:, 3] > 0).all() and (keys[:, 4] >= 1).all() and (keys[:, 4] <= 68).all(),
        "camera width above zero, tilt 1 to 68 degrees",
    )
    look = spec.get("look", {})
    need(look.get("material", "model") in MATERIALS, "material is one of " + ", ".join(MATERIALS))
    for paint in look.get("paint", {}).values():
        need(paint in LOOKS["paints"], "paint is one of " + ", ".join(LOOKS["paints"]))
    for k, a in spec.get("assets", {}).items():
        need(
            a.get("rights") == "verified" and a.get("source") and a.get("license"),
            "source, licence and rights for " + k,
        )
    marks, slots = [0.0, seconds], []
    for i, e in enumerate(spec["layers"]):
        kind, name = e.get("kind"), f"layer {i} ({e.get('kind')})"
        need(kind in KINDS, name + " is unknown")
        need(
            0 <= e["in"] < e["out"] <= seconds + 0.001 and str(e.get("cue", "")).strip(),
            name + " needs a cue and times inside the shot",
        )
        need(
            "asset" not in e or e["asset"] in spec.get("assets", {}),
            name + " names an unknown asset",
        )
        marks.append(e["in"])
        if kind in ("label", "date", "measure", "city", "icon", "evidence", "portrait"):
            need(("ll" in e) != ("screen" in e), name + " needs either ll or screen")
        if kind in ("label", "date"):
            need(
                e["text"].strip() and e["out"] - e["in"] >= 1.4,
                name + " must be readable for 1.4 s",
            )
            missing = sorted({c for c in e["text"] if c not in WIDTHS})
            need(not missing, name + " has characters the font lacks: " + " ".join(missing))
        if kind == "date":
            need(spec["era"] in e["text"], "the date must name the era")
            if "next_date" in e:
                n = e["next_date"]
                need(
                    n["text"].strip()
                    and n.get("dated_source")
                    and e["in"] + 1.4 <= n["at"] <= e["out"] - 1.4,
                    "the second date needs a source and reading time",
                )
                marks.append(n["at"])
        if kind in ("city", "icon", "evidence", "portrait"):
            need(e.get("asset"), name + " needs artwork")
        if kind == "city":
            need(
                e.get("model", "plate") == "plate",
                name + ": the relief look uses the painted plate, not a mesh",
            )
            if "capture" in e:
                need(
                    e.get("dated_source") and e["in"] < e["capture"] < e["out"],
                    name + " capture needs a dated source",
                )
                marks.append(e["capture"])
            need(
                not (e.get("fire") or e.get("change")) or "capture" in e or e.get("dated_source"),
                name + " change or fire needs a dated source",
            )
        if kind == "realm":
            need(
                e.get("slot") in (0, 1, 2, 3) and e["slot"] not in slots,
                name + ": one state per slot, 0 to 3",
            )
            slots.append(e["slot"])
            need(
                e.get("meaning") in ("control", "claim", "influence", "alliance", "supply")
                and e.get("dated_source")
                and e.get("uncertainty")
                and e.get("rings")
                and all(len(r) >= 3 for r in e["rings"]),
                name + " needs meaning, dated_source, uncertainty and rings",
            )
            if "wipe" in e:
                w = e["wipe"]
                need(
                    len(w) == 5
                    and w[0] in ("enter", "leave")
                    and e["in"] <= w[1] < w[2] <= e["out"] + 0.001
                    and w[3] < w[4],
                    name + " wipe",
                )
        if kind == "route":
            need(
                e.get("style") in STYLES
                and len(e["path"]) >= 2
                and e["in"] < e["land"] <= e["out"] + 0.001,
                name + " needs a style, a path and an arrival time",
            )
            need(
                (e.get("transport") is None) == (e.get("asset") is None)
                and e.get("transport") in (None, "ship", "envoy", "army"),
                name + ": set asset and transport together",
            )
            need(
                e["style"] not in ("wall", "street") or e.get("dated_source"),
                name + " needs a dated source",
            )
            need(
                not e.get("harbour_chain") or len(e["path"]) == 2,
                name + ": a harbour chain has two ends",
            )
            marks.append(e["land"])
            for k in ("break", "release", "sunk", "depart"):
                if k in e:
                    marks.append(e[k])
        if kind == "link":
            need(all(len(e[k]) == 2 for k in ("from", "to")), name + " needs from and to on screen")
    need(
        any(e["kind"] not in ("date", "label") for e in spec["layers"]),
        "a map needs an event besides its date",
    )
    marks += [k[0] for k in spec["camera"][1:-1]]
    need(
        np.diff(sorted(marks)).max() <= 7.01, "no more than 7 s without a new event or camera move"
    )
    for town in look.get("towns", []):
        need(
            town.get("rings") and town.get("dated_source"), "a town needs rings and a dated source"
        )


# picture layers --------------------------------------------------------------------------------------


def noise(shape, cells, seed):
    H, W = shape
    small = (
        np.random.default_rng(seed)
        .standard_normal((max(4, round(cells * H / W)), max(4, cells)))
        .astype("f4")
    )
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def relief_field(rect, D, land, dist, coast, norm, deep, look):
    """Height in units. Land rises from 1.15, the sea floor goes down in steps."""
    U, px, fine = rect.f.U, rect.px, norm["fine"]
    e = np.maximum(D - norm["base"], 0)
    a, b, c = (cv2.GaussianBlur(e, (0, 0), s * px * fine) for s in (0.22, 0.60, 1.7))
    f = (
        np.clip(c + 0.95 * (b - c) + 0.62 * (a - b), 0, None)
        if not look["step"]
        else cv2.GaussianBlur(c, (0, 0), 1.1 * px * fine)
    )
    high = 6.4 * look["relief"] * (f / norm["top"]) ** 0.86
    high = np.where(high > 7, 7 + 2.4 * np.tanh((high - 7) / 2.4), high)
    if look["step"]:
        q = high / look["step"]
        k = np.floor(q)
        high = (k + np.clip((q - k - 0.5) * 9 + 0.5, 0, 1)) * look["step"]
    high = 1.15 + high
    high -= 0.24 * np.exp(-((dist / 0.30) ** 2)) * np.clip(high - 1.15, 0, 1)
    low = np.zeros_like(high)
    if U > 2.4:
        d = np.maximum(-D, 0)
        d[land > 0] = 0
        d = cv2.GaussianBlur(d, (0, 0), 1.37 * px) * np.clip(-coast / 1.1, 0, 1)
        for level in deep:
            low -= 1.05 * np.clip((d - level) / (level * 0.05 + 9 * min(1, U / 10)) + 0.5, 0, 1)
        low -= 0.75
    else:
        for level in (0.6, 3.4, 7.5, 13, 20, 29):
            low -= 0.85 * np.clip((-coast - level) / 0.18 + 0.5, 0, 1)
        low -= 0.5
    low *= look["sea"]
    low -= 0.12
    k = np.clip(coast / 0.09 + 0.5, 0, 1)
    return high * k + low * (1 - k)


def pack(rect, height, coast, dist, realms):
    v = np.clip(np.rint((height + 12) / 24 * 65535), 0, 65535).astype("u2")
    s8 = lambda a, r: np.clip(np.rint(a / r * 127 + 128), 0, 255).astype("u1")
    first = np.dstack(
        [s8(coast, 4), (v & 255).astype("u1"), (v >> 8).astype("u1")]
    )  # B coast, G low, R high
    empty = np.zeros_like(first[..., 0])
    get = lambda i: s8(realms[i], 10) if i in realms else empty
    half = lambda a: cv2.resize(a, (rect.W // 2, rect.H // 2), interpolation=cv2.INTER_AREA)
    second = half(
        np.dstack([get(1), get(0), np.clip(dist / 2 * 255, 0, 255).astype("u1")])
    )  # R river, G realm 0, B realm 1
    third = (
        half(np.dstack([empty, get(3), get(2)])) if 2 in realms or 3 in realms else None
    )  # R realm 2, G realm 3
    return first, second, third


def raise_walls(rect, routes, towns, frame, k=1.0):
    """Walls with towers and the houses of a schematic town: R height, G wall number, B roof."""
    X = np.zeros((rect.H, rect.W, 3), "u1")
    fix = lambda p: np.rint(rect.pix(p) * 16 - 8).astype("i4")
    if towns:
        rng = np.random.default_rng(4)
        inside = rect.blank()
        for town in towns:
            fill = [fix(frame.xy(r)) for r in town["rings"]]
            geo.fill(inside, fill)
        inside = cv2.erode(
            inside, np.ones((3, 3), "u1"), iterations=max(1, round(0.5 * k * rect.px))
        )
        ys, xs = np.where(inside)
        if len(xs):
            lo, hi = (
                np.array([xs.min(), ys.min()]) / rect.px,
                np.array([xs.max(), ys.max()]) / rect.px,
            )
            for y in np.arange(lo[1], hi[1], 2.15 * k):
                for x in np.arange(lo[0], hi[0], 2.5 * k):
                    c = (
                        np.array([x + k * rng.uniform(-0.3, 0.3), y + k * rng.uniform(-0.25, 0.25)])
                        * rect.px
                    )
                    i, j = int(c[1]), int(c[0])
                    if (
                        not (0 <= i < rect.H and 0 <= j < rect.W)
                        or not inside[i, j]
                        or rng.random() < 0.16
                    ):
                        continue
                    box = cv2.boxPoints(
                        (
                            c.tolist(),
                            (
                                k * rng.uniform(1.35, 2.05) * rect.px,
                                k * rng.uniform(1.15, 1.6) * rect.px,
                            ),
                            float(rng.normal(8, 5)),
                        )
                    )
                    q = np.rint(box * 16).astype("i4")
                    cv2.fillPoly(
                        X,
                        [q],
                        (int(rng.integers(1, 5)) * 50, 0, int(rng.integers(60, 118))),
                        cv2.LINE_8,
                        4,
                    )
    for number, (line, double) in enumerate(routes):  # k: 1 for a town that fills the picture
        normal = np.gradient(line, axis=0)
        normal = (
            np.stack([-normal[:, 1], normal[:, 0]], 1)
            / np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]
        )
        for off, thick, body, tower, tall, gap in (
            [(0, 0.62, 150, 1.7, 235, 3.7), (1.9, 0.42, 80, 1.05, 120, 3.7)]
            if double
            else [(0, 0.62, 135, 1.6, 215, 3.9)]
        ):
            w = line + normal * off * k
            thick, tower, gap = thick * k, tower * k, gap * k
            cv2.polylines(
                X,
                [fix(w)],
                False,
                (0, number * 20 + 20, body),
                max(2, round(thick * rect.px)),
                cv2.LINE_8,
                4,
            )
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
            for u in np.arange(gap / 2, d[-1], gap):
                p = np.array([np.interp(u, d, w[:, k]) for k in (0, 1)])
                j = min(max(1, np.searchsorted(d, u)), len(w) - 1)
                a = -math.degrees(math.atan2(*(w[j] - w[j - 1])[::-1]))
                c = rect.pix(p)
                cv2.fillPoly(
                    X,
                    [
                        np.rint(
                            cv2.boxPoints((c.tolist(), (tower * rect.px, tower * 1.1 * rect.px), a))
                            * 16
                        ).astype("i4")
                    ],
                    (0, number * 20 + 20, tall),
                    cv2.LINE_8,
                    4,
                )
    return X


def art(path, limit=1024, sheet=False):
    im = imread(path, cv2.IMREAD_UNCHANGED)
    if (
        sheet and im is not None and (im.ndim == 2 or im.shape[2] == 3)
    ):  # a photograph or a page lies on the map as it is
        im = cv2.cvtColor(
            im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2BGRA
        )
    need(
        im is not None and im.ndim == 3 and im.shape[2] == 4,
        f"{Path(path).name} must be a transparent PNG",
    )
    ys, xs = np.where(im[..., 3] > 24)
    need(len(xs) > 50, f"{Path(path).name} is empty")
    im = im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    k = limit / max(im.shape[:2])
    if k < 1:
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return im, im.shape[0] / im.shape[1]


# where the words go ------------------------------------------------------------------------------------


class Layout:
    """Keeps names, plates and notes apart on the actual frame. Works in pixels of a 1920 wide picture."""

    def __init__(self, lens, ground, seconds):
        self.lens, self.ground, self.seconds = lens, ground, seconds
        self.taken, self.issues, self.moved = [], [], []
        self.s = max(lens.W, lens.H) / 1920

    def times(self, e):
        a, b = e["in"], min(e["out"], self.seconds)
        return [a + (b - a) * q for q in (0.2, 0.55, 0.92)]

    def box(self, pts):
        return np.r_[pts.min(0), pts.max(0)]

    def letters(self, xy, w, h, angle, bend, t):
        c, s = math.cos(angle), math.sin(angle)
        q = np.array(
            [
                (-w / 2, -bend * w / 2),
                (w / 2, -bend * w / 2),
                (w / 2, h * 1.05),
                (-w / 2, h * 1.05),
                (0, h * 1.05),
                (0, 0),
            ]
        )
        p = np.asarray(xy) + np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c], 1)
        z = float(self.ground(np.asarray(xy))) + 1.0
        px, _ = self.lens.pixels(t, np.c_[p, np.full(len(p), z)])
        return self.box(px)

    def plate(self, xy, size, k, t):
        z = float(self.ground(np.asarray(xy)))
        px, scale = self.lens.pixels(t, [[*xy, z]])
        w, h = size * scale[0], size * k * scale[0] * 0.92
        return np.array([px[0, 0] - w / 2, px[0, 1] - h, px[0, 0] + w / 2, px[0, 1] + h * 0.04])

    def cost(self, box, e, t, own):
        area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        W, H, m = self.lens.W, self.lens.H, 26 * self.s
        seen = max(0, min(box[2], W - m) - max(box[0], m)) * max(
            0, min(box[3], H - m) - max(box[1], m)
        )
        c = 1.6 * (1 - seen / area)
        for a, b, at, who, weight in self.taken:
            if who == own or b <= e["in"] + 0.25 or a >= e["out"] - 0.25:
                continue
            o = at(t) + np.array([-14, -14, 14, 14]) * self.s
            c += (
                1.25
                * weight
                * max(0, min(box[2], o[2]) - max(box[0], o[0]))
                * max(0, min(box[3], o[3]) - max(box[1], o[1]))
                / area
            )
        return c

    def take(self, e, at, who):
        self.taken.append((e["in"], e["out"], at, who, 0.4 if e.get("transport") else 1.0))

    def best(self, e, options, own, name):
        """options: (value, penalty, function of time -> box)."""
        T, found = self.times(e), None
        for value, penalty, at in options:
            worst = [self.cost(at(t), e, t, own) for t in T]
            total = penalty + max(worst[0] * 0.5, worst[1], worst[2] * 0.6)
            if found is None or total < found[0] - 1e-6:
                found = (total, value, at, total - penalty)
        self.take(e, found[2], own)
        if found[3] > 0.2:
            self.issues.append(
                f"«{name}» is covered or leaves the frame ({found[3]:.0%}). Move the camera, shorten the text or stage it at another time"
            )
        return found[1]


def compile_scene(path, out=None, *, samples=160, material=None):
    """(description for the browser, receipt, notes). Writes the picture layers into out when given."""
    path = Path(path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if material:
        spec["look"] = {**spec.get("look", {}), "material": material}
    check(spec)
    inputs = {rel(path): digest(path)} if path.is_relative_to(ROOT) else {}
    opts = spec.get("look", {})
    material = opts.get("material", "model")
    look = {**LOOKS[material], **{k: v for k, v in opts.items() if k in LOOKS[material]}}
    seconds, fps = float(spec["seconds"]), spec["fps"]
    W, H = (1920, 1080) if spec["format"] == "16:9" else (1080, 1920)
    keys = np.asarray(spec["camera"], float)
    unit = math.exp(
        np.interp(np.linspace(0, seconds, 40), keys[:, 0], np.log(keys[:, 3])).mean()
    ) / (UNITS * (1 if W > H else 0.75))
    f = geo.Frame(keys[len(keys) // 2, 1:3], unit)
    cam = np.c_[
        keys[:, 0],
        f.xy(keys[:, 1:3]),
        keys[:, 3] / unit,
        np.clip(keys[:, 4] + opts.get("tilt", 0), 1, 68),
        keys[:, 5],
    ]
    cam = [[float(v) for v in k] for k in cam]
    lens = Lens(cam, W, H)
    T = np.linspace(0, seconds, max(9, round(seconds * 4)))

    lo, hi = lens.footprint(T)
    size = (hi - lo) * 1.03 + 2
    long = 4096
    cw, ch = (
        (long, int(math.ceil(long * size[1] / size[0] / 16) * 16))
        if size[0] >= size[1]
        else (int(math.ceil(long * size[0] / size[1] / 16) * 16), long)
    )
    cw, ch = max(cw, 1024), max(ch, 1024)
    w = max(size[0], size[1] * cw / ch)
    wide = geo.Rect(f, *((lo + hi) / 2), w, w * ch / cw, cw, ch)

    spans = np.array([camera(cam, t)[2] for t in T])
    patch = None
    if spans.min() * wide.px < 1150:
        a, b = lens.footprint(T[spans < spans.min() * 1.5])
        a, b = (
            np.maximum(a, wide.c - np.array([wide.w, wide.h]) / 2 + 1),
            np.minimum(b, wide.c + np.array([wide.w, wide.h]) / 2 - 1),
        )
        s = (b - a) * 1.12
        pw = max(s[0], s[1] * 3072 / 2304)
        if 3072 / pw > 1.5 * wide.px:
            patch = geo.Rect(f, *((a + b) / 2), pw, pw * 0.75, 3072, 2304)

    routes = {}
    for i, e in enumerate(spec["layers"]):
        if e["kind"] == "route":
            routes[i] = geo.resample(geo.spline(f.xy(e["path"]), 540, 1.4), 540)
    visited = [f.xy(e["ll"]) for e in spec["layers"] if "ll" in e] + [
        r[k] for r in routes.values() for k in (0, -1)
    ]

    # ground
    fields = {}
    norm = None
    for name, rect in (("wide", wide), ("patch", patch)):
        if rect is None:
            continue
        D = rect.dem()
        land, honest, dist, rivers = geo.surface(rect, spec)
        land = geo.tidy(land, rect, visited)
        if norm is None:
            on = D[land > 0]
            sea = float((land == 0).mean())
            base = (
                0.0 if sea > 0.015 or not on.size else max(0.0, float(np.percentile(on, 1.5)) - 20)
            )
            top = 3000 * (unit / 10) ** 0.5
            if on.size:
                top = max(top, (float(np.percentile(on, 99.6)) - base) / 1.35)
            norm = dict(base=base, top=top, fine=1.0)
        else:
            norm["fine"] = max(0.35, (wide.px / rect.px) ** 0.5)
        coast = cv2.GaussianBlur(rect.sd(land), (0, 0), max(1.2, 0.13 * rect.px * norm["fine"]))
        deep = [q * (unit / 10) ** 0.35 for q in (25, 150, 500, 1100, 1900, 2800, 3700)]
        height = relief_field(rect, D, land, dist, coast, norm, deep, look).astype("f4")
        fields[name] = dict(
            rect=rect,
            land=land,
            coast=coast,
            dist=dist,
            height=height,
            honest=rect.sd(honest),
            rivers=rivers.astype("f4"),
        )
    ground_wide, ground_patch = fields["wide"], fields.get("patch")

    def ground(xy):
        xy = np.asarray(xy, float)
        z = wide.sample(ground_wide["height"], xy)
        if patch is not None:
            q = patch.covers(xy, 1.0)
            z = np.where(q, patch.sample(ground_patch["height"], xy), z)
        return np.maximum(z, 0.0) if look["resin"] else z

    width_km = float(spec.get("width_km", w * unit))
    traces = [
        geo.trace(
            wide,
            patch,
            (ground_wide["honest"], ground_wide["rivers"]),
            (ground_patch["honest"], ground_patch["rivers"]) if patch else None,
            r,
            spec["layers"][i],
            i,
            width_km,
        )
        for i, r in routes.items()
    ]

    # states
    paints = {**{str(i): p for i, p in enumerate(LOOKS["order"])}, **opts.get("paint", {})}
    realms, masks = [], {}
    for e in spec["layers"]:
        if e["kind"] != "realm":
            continue
        slot = e["slot"]
        exact = "document" in e["uncertainty"].lower() or "exact" in e["uncertainty"].lower()
        for name, d in fields.items():
            rect = d["rect"]
            m = rect.blank()
            geo.fill(m, [rect.poly(r) for r in e["rings"]])
            s = cv2.GaussianBlur(rect.sd(m), (0, 0), (0.25 if exact else 0.7) * rect.px)
            amp = 0.12 if exact else 1.15
            yy, xx = np.mgrid[0 : rect.H, 0 : rect.W].astype("f4")
            g = lambda seed: (
                0.7 * noise(s.shape, max(8, int(rect.w / 9)), seed)
                + 0.45 * noise(s.shape, max(8, int(rect.w / 2.6)), seed + 1)
            )
            s = cv2.remap(
                s,
                (xx + amp * rect.px * g(5)).astype("f4"),
                (yy + amp * rect.px * g(9)).astype("f4"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            masks.setdefault(name, {})[slot] = s
        inside = (masks["wide"][slot] > 0) & (ground_wide["coast"] > 0)
        need(inside.any(), f"state in slot {slot} lies outside this map or in the sea")
        ys, xs = np.where(inside)
        spread = e.get("spread", {})
        if spread.get("from"):
            c = f.xy(spread["from"])
        else:
            m = np.array([xs.mean(), ys.mean()])
            n = np.argmin((xs - m[0]) ** 2 + (ys - m[1]) ** 2)
            c = wide.c + np.array(
                [(xs[n] + 0.5) / wide.px - wide.w / 2, wide.h / 2 - (ys[n] + 0.5) / wide.px]
            )
        px = wide.c + np.stack(
            [(xs + 0.5) / wide.px - wide.w / 2, wide.h / 2 - (ys + 0.5) / wide.px], 1
        )
        far = float(np.linalg.norm(px - c, axis=1).max()) + 4
        r = dict(
            slot=slot,
            paint=LOOKS["paints"][paints[str(slot)]],
            dark=paints[str(slot)] in LOOKS["dark_on"],
            at=[float(c[0]), float(c[1])],
            far=far,
            start=e["in"],
            end=e["out"],
            seconds=float(spread.get("seconds", min(1.9, max(0.8, 0.45 * (e["out"] - e["in"]))))),
            meaning=e["meaning"],
            hatch=bool(e.get("hatch")),
        )
        if "wipe" in e:
            kind, a, b, west, east = e["wipe"]
            r["wipe"] = [kind, a, b, float(f.xy([west, f.o[1]])[0]), float(f.xy([east, f.o[1]])[0])]
        realms.append(r)

    # artwork
    images, numbers = [], {}

    def card(key, sheet=False):
        if key not in numbers:
            p = project_file(spec["assets"][key]["path"])
            inputs[rel(p)] = digest(p)
            im, k = art(p, 1024, sheet)
            numbers[key] = (len(images), k)
            images.append(im)
        return numbers[key]

    cloth = lambda name: [
        round(min(1.0, 1.25 * v ** (1 / 2.2)), 3) for v in LOOKS["paints"][name][:3]
    ]
    middle = lambda e: camera(cam, (e["in"] + min(e["out"], seconds)) / 2)[2]
    per_px = lambda e: middle(e) / max(W, H) * (1 if W > H else 1.0)
    plan = Layout(lens, ground, seconds)
    labels, cards, notes, lines, ribbons = [], [], [], [], []
    warnings = []

    # fixed things first
    for i, e in enumerate(spec["layers"]):
        if e["kind"] == "date":
            s = e["size"] * 1.12 * plan.s
            wide_text = (
                max(text_width(q) for q in (e["text"], e.get("next_date", {}).get("text", "")))
                * 0.66
                * s
            )
            x, y = e["screen"][0] * W, (1 - e["screen"][1]) * H
            x = min(max(x, wide_text / 2 + 44 * plan.s), W - wide_text / 2 - 44 * plan.s)
            y = min(max(y, s * 0.8 + 22 * plan.s), H - s * 0.8 - 22 * plan.s)
            box = np.array(
                [x - wide_text / 2 - 0.5 * s, y - 0.8 * s, x + wide_text / 2 + 0.5 * s, y + 0.8 * s]
            )
            plan.take(e, lambda t, b=box: b, i)
            notes.append(
                dict(
                    kind="date",
                    text=e["text"],
                    x=x,
                    y=y,
                    size=s,
                    start=e["in"],
                    end=e["out"],
                    ticks=e.get("period_ticks", 0),
                    **(
                        {"next": e["next_date"]["text"], "turn": e["next_date"]["at"]}
                        if "next_date" in e
                        else {}
                    ),
                )
            )
        elif e["kind"] in ("evidence", "portrait"):
            n, k = card(e["asset"], True)
            s = min(
                e["size"] * plan.s, 0.94 * W, 0.90 * H / k
            )  # size is the width in the frame, as in Atlas GL
            sx, sy = e["screen"] if "screen" in e else (0.8, 0.6)
            box = np.array(
                [sx * W - s / 2, (1 - sy) * H - s * k / 2, sx * W + s / 2, (1 - sy) * H + s * k / 2]
            )
            plan.take(e, lambda t, b=box: b, i)
            notes.append(
                dict(
                    kind=e["kind"],
                    image=n,
                    x=sx * W,
                    y=(1 - sy) * H,
                    size=s,
                    k=k,
                    text=e.get("text", ""),
                    start=e["in"],
                    end=e["out"],
                )
            )

    for i, e in enumerate(spec["layers"]):
        if e["kind"] not in ("city", "icon") or "ll" not in e:
            continue
        n, k = card(e["asset"])
        xy = f.xy(e["ll"])
        off = np.array(e.get("offset", [0, 0]), float) * per_px(e)
        yaw = math.radians(camera(cam, sum(plan.times(e)[1:2]))[4])
        xy = xy + np.array(
            [
                off[0] * math.cos(yaw) - off[1] * math.sin(yaw),
                off[0] * math.sin(yaw) + off[1] * math.cos(yaw),
            ]
        )
        s = (
            e["size"]
            * PLATE
            * per_px(e)
            * (0.86 if e["kind"] == "icon" else 1.0)
            * (1.12 if e.get("focus") else 1.0)
            * min(1.0, k**-0.5 if k > 1 else 1.0)
        )
        cards.append(
            dict(
                kind=e["kind"],
                image=n,
                k=k,
                x=float(xy[0]),
                y=float(xy[1]),
                z=float(ground(xy)),
                size=float(s),
                span=middle(e),
                start=e["in"],
                end=e["out"],
                layer=i,
            )
        )
        plan.take(
            e,
            lambda t, p=xy, q=s, kk=k, m=middle(e): plan.plate(
                p, q * (camera(cam, t)[2] / m) ** 0.35, kk, t
            ),
            i,
        )
        if e["kind"] == "city" and (e.get("change") or "capture" in e or e.get("fire")):
            when = e.get("capture", -1.0)
            if e.get("change") or "capture" in e:
                cards[-1]["flag"] = dict(at=when, before=cloth("blue"), after=cloth("red"))
            if e.get("fire"):
                cards[-1]["fire"] = max(when, e["in"])

    # movement
    walls = []
    for i, r in routes.items():
        e = spec["layers"][i]
        inside = wide.covers(r)
        need(inside.any(), f"route layer {i} lies outside the picture")
        if e["style"] == "wall":
            walls.append((r, e.get("lines", 1) == 2, i, e))
            continue
        q = geo.resample(r, 96)
        z = ground(q)
        length = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        mover = e.get("asset")
        kind = (
            "chain"
            if e.get("harbour_chain")
            else "street"
            if e["style"] == "street"
            else "trail"
            if mover
            else {"front": "front", "boundary": "border", "pressure": "arrow", "axis": "arrow"}.get(
                e.get("represents"),
                {"gold": "lane", "portage": "dots", "campaign": "arrow", "diplomacy": "dash"}[
                    e["style"]
                ],
            )
        )
        side = {"attack": "red", "defence": "blue"}.get(e.get("side"))
        paint = (
            opts.get("routes", {}).get(str(i))
            or side
            or {
                "front": "red",
                "arrow": "red",
                "border": "black",
                "dash": "ivory",
                "street": "ivory",
                "chain": "black",
                "dots": "ivory",
            }.get(kind, "gold" if look["pattern"] < 2 else "red")
        )
        width = (
            {
                "front": 1.05,
                "arrow": 1.15,
                "lane": 1.05,
                "border": 0.42,
                "dash": 0.5,
                "street": 0.55,
                "chain": 0.5,
                "dots": 0.55,
                "trail": 0.5,
            }[kind]
            * (e.get("size", 44) / 44) ** 0.4
            * (0.7 if e.get("minor") else 1)
        )
        ribbons.append(
            dict(
                kind=kind,
                paint=LOOKS["paints"][paint],
                width=float(width),
                length=length,
                points=np.c_[q, z].round(3).tolist(),
                start=e["in"],
                land=e["land"],
                end=e["out"],
                span=middle(e),
                depart=e.get("depart", e["in"]),
                layer=i,
                ready=bool(e.get("established")),
                water=traces[list(routes).index(i)]["surface"] == "water",
                **{
                    k: e[k]
                    for k in ("break", "release", "sunk", "withdraw", "hold_until", "mover_until")
                    if k in e
                },
                split=e.get("split_at", 0.5),
            )
        )
        if mover:
            n, k = card(mover)
            s = e.get("size", 90) * PLATE * per_px(e) * (1.0 if e["transport"] == "ship" else 0.95)
            cards.append(
                dict(
                    kind="mover",
                    image=n,
                    k=k,
                    size=float(s),
                    span=middle(e),
                    start=e["in"],
                    end=e.get("hold_until", e["out"])
                    if not e.get("mover_until")
                    else e["mover_until"],
                    path=len(ribbons) - 1,
                    ship=e["transport"] == "ship",
                    layer=i,
                )
            )

            def at(t, e=e, q=q, z=z, s=s, k=k, m=middle(e)):
                a = travel(e, t) * (len(q) - 1)
                j = min(int(a), len(q) - 2)
                return plan.plate(
                    q[j] + (q[j + 1] - q[j]) * (a - j), s * (camera(cam, t)[2] / m) ** 0.35, k, t
                )

            plan.take(e, at, i)
            for t, what in ((e["land"], "arrival"),):
                b = at(min(t, seconds))
                if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
                    warnings.append(
                        f"route layer {i}: the {e['transport']} is cut by the frame at its {what}"
                    )

    # words
    def ink(points, e):
        """Letters take the tone that reads on most of the ground under them."""
        sea = wide.sample(ground_wide["coast"], points) < 0
        if look["letters"][0] < 0.5:  # paper and engraving: ink everywhere
            slots = {
                r["slot"]: r
                for r in realms
                if r["start"] < e["out"] - 0.3 and r["end"] > e["in"] + 0.3
            }
            deep = [
                (~sea) & (wide.sample(masks["wide"][k], points) > 0.3)
                for k, r in slots.items()
                if not r["dark"]
            ]
            return (
                [0.93, 0.88, 0.76, 0]
                if deep and np.any(deep, 0).mean() > 0.6 and look["pattern"] == 5
                else look["ink"]
            )
        bright = np.zeros(len(points), bool)
        for r in realms:
            if r["start"] < e["out"] - 0.3 and r["end"] > e["in"] + 0.3:
                on = wide.sample(masks["wide"][r["slot"]], points) > 0.3
                bright = np.where(on, r["dark"], bright)
        return look["ink"] if (bright & ~sea).mean() > 0.86 else look["letters"]

    def rough(xy, w, h, angle):
        """A name that climbs over a cliff is hard to read. Level ground or open water costs nothing."""
        c, s = math.cos(angle), math.sin(angle)
        g = np.array([(a * w / 2, b * h) for a in np.linspace(-1, 1, 9) for b in (0.1, 0.9)])
        z = np.maximum(
            ground(
                np.asarray(xy) + np.stack([g[:, 0] * c - g[:, 1] * s, g[:, 0] * s + g[:, 1] * c], 1)
            ),
            0,
        )
        return min(0.24, 0.11 * float(np.quantile(z, 0.97) - np.quantile(z, 0.25)))

    def carve(e, xy, h, angle, bend, sp, name):
        """A name standing on the map. Its foot stands on the high ground under it."""
        rows = name.split("\n")
        tw = max(text_width(q, sp) for q in rows) * h
        c, s = math.cos(angle), math.sin(angle)
        g = np.array(
            [
                (a * tw / 2, b * h)
                for a in np.linspace(-1, 1, 41)
                for b in (0, 0.5, 1, *((1.6, 2.1, 2.6) if len(rows) > 1 else ()))
            ]
        )
        under = np.asarray(xy) + np.stack([g[:, 0] * c - g[:, 1] * s, g[:, 0] * s + g[:, 1] * c], 1)
        z = np.quantile(ground(under), 0.985)
        labels.append(
            dict(
                t=name,
                p=[float(xy[0]), float(xy[1])],
                h=float(h),
                r=float(angle),
                bend=float(bend),
                sp=sp,
                z=float(max(z, 0)),
                low=float(ground(under).min()),
                rise=float(np.clip(0.26 * h, 0.22, 1.05)),
                tone=ink(under, e),
                start=e["in"],
                end=e["out"],
            )
        )

    order = {"territory": 0, "region": 1, "sea": 2, "place": 4}
    words = [
        (3, i, e) for i, e in enumerate(spec["layers"]) if e["kind"] == "city" and e.get("text")
    ]
    words += [
        (order.get(role(e), 5), i, e)
        for i, e in enumerate(spec["layers"])
        if e["kind"] == "label" and role(e) != "caption" and "ll" in e
    ]
    plates = {c["layer"]: c for c in cards if c["kind"] == "city"}
    for rank, i, e in sorted(words, key=lambda q: (q[0], q[1])):
        name = e["text"].upper().replace(" · ", " \u00b7 ")
        for c in name:
            need(c in WIDTHS, f"the font lacks {c!r} in «{e['text']}»")
        yaw = math.radians(camera(cam, plan.times(e)[1])[4])
        options = []
        if e["kind"] == "city":
            c = plates[i]
            h = 38 * LETTER * per_px(e) * (1.15 if e.get("focus") else 1.0) * 0.66
            sp = 0.08
            r = c["size"] / 2
            tw = text_width(name, sp) * h
            for dx, dy, pen in (
                (0, -h * 1.55, 0),
                (r + tw / 2 + h * 0.3, h * 0.1, 0.03),
                (-r - tw / 2 - h * 0.3, h * 0.1, 0.04),
                (r + tw / 2, -h * 1.1, 0.05),
                (-r - tw / 2, -h * 1.1, 0.06),
                (0, r * 1.5 + h * 0.9, 0.10),
                (tw * 0.35, -h * 1.7, 0.05),
                (-tw * 0.35, -h * 1.7, 0.05),
                (r + tw / 2, h * 1.6, 0.09),
                (-r - tw / 2, h * 1.6, 0.10),
            ):
                for scale in (1.0, 0.84):
                    p = np.array(
                        [
                            c["x"] + dx * math.cos(yaw) - dy * math.sin(yaw),
                            c["y"] + dx * math.sin(yaw) + dy * math.cos(yaw),
                        ]
                    )
                    options.append(
                        (
                            (p, h * scale, yaw, 0.0, name),
                            pen + 0.4 * (1 - scale) + rough(p, tw * scale, h * scale, yaw),
                            lambda t, p=p, s=scale: plan.letters(p, tw * s, h * s, yaw, 0, t),
                        )
                    )
        else:
            what = role(e)
            area = what in ("territory", "region", "sea")
            sp = 0.16 if area else 0.07
            h = e["size"] * LETTER * per_px(e) * 0.66 * (1.12 if what == "territory" else 1.0)
            angle = yaw + math.radians(e.get("angle", 0))
            bend = (e.get("curve", 0.065) if area and len(name) > 5 else 0.0) * (
                1 if abs(e.get("angle", 0)) < 40 else 0.6
            )
            base = f.xy(e["ll"])
            forms = [(name, text_width(name, sp), 1.0, 0.0)]
            words_in = name.split(" ")
            if " \u00b7 " in name:
                two = name.split(" \u00b7 ", 1)
                forms = [("\n".join(two), max(text_width(q, sp) for q in two), 2.7, 0.0)]
            elif area and len(words_in) > 1 and len(name) > 13:
                cut = min(
                    range(1, len(words_in)),
                    key=lambda q: abs(len(" ".join(words_in[:q])) - len(" ".join(words_in[q:]))),
                )
                two = [" ".join(words_in[:cut]), " ".join(words_in[cut:])]
                forms.append(("\n".join(two), max(text_width(q, sp) for q in two), 2.7, 0.06))
            most = 0.80 * middle(e)
            steps = (0, 1, -1, 2, -2, 3, -3) if area else (0, 1, -1, 2, -2)
            home = next(
                (
                    r["slot"]
                    for r in realms
                    if area
                    and r["start"] < e["out"] - 0.3
                    and r["end"] > e["in"] + 0.3
                    and wide.sample(masks["wide"][r["slot"]], base) > 0.2
                ),
                None,
            )
            for text, tw, rows, cost in forms:
                fit = min(1.0, most / (tw * h))
                if "\n" not in text and len(forms) > 1 and tw * h > 0.42 * middle(e):
                    cost += 0.16
                for scale in (1.0, 0.86, 0.74):
                    s = scale * fit * h
                    for u in (0, 0.5, -0.5, 1, -1):
                        for v in steps:
                            d = np.array([u * tw * s * 0.42, v * s * 1.15])
                            p = (
                                base
                                + np.array(
                                    [
                                        d[0] * math.cos(yaw) - d[1] * math.sin(yaw),
                                        d[0] * math.sin(yaw) + d[1] * math.cos(yaw),
                                    ]
                                )
                                - np.array([-math.sin(angle), math.cos(angle)]) * s * rows / 2
                            )
                            stray = 0.0
                            if home is not None:
                                g = np.array(
                                    [
                                        (a * tw * s / 2, b * s * rows)
                                        for a in (-1, -0.5, 0, 0.5, 1)
                                        for b in (0, 1)
                                    ]
                                )
                                ca, sa = math.cos(angle), math.sin(angle)
                                at = p + np.stack(
                                    [g[:, 0] * ca - g[:, 1] * sa, g[:, 0] * sa + g[:, 1] * ca], 1
                                )
                                stray = 0.6 * float(
                                    (
                                        (wide.sample(masks["wide"][home], at) < 0)
                                        | (wide.sample(ground_wide["coast"], at) < 0)
                                    ).mean()
                                )
                            options.append(
                                (
                                    (p, s, angle, bend * (0.6 if rows > 1 else 1), text),
                                    cost
                                    + stray
                                    + rough(p, tw * s, s * rows, angle)
                                    + 0.5 * (1 - scale)
                                    + 0.05 * abs(v)
                                    + 0.12 * abs(u),
                                    lambda t, p=p, s=s, w=tw, r=rows: plan.letters(
                                        p, w * s, s * r, angle, bend, t
                                    ),
                                )
                            )
        p, hh, a, b, name = plan.best(e, options, i, e["text"])
        carve(e, p, hh, a, b, sp, name)

    # short notes over the picture
    for i, e in enumerate(spec["layers"]):
        if (
            e["kind"] == "label"
            and (role(e) == "caption" or "screen" in e)
            or e["kind"] == "measure"
        ):
            text = (
                e["text"]
                if e["kind"] == "label"
                else f"{e['value']:,}".replace(
                    ",", "," if spec["lang"] == "en" else "." if spec["lang"] == "de" else "\u00a0"
                )
                + "\u00a0"
                + e["unit"]
            )
            for c in text:
                need(c in WIDTHS, f"the font lacks {c!r} in «{text}»")
            s = e["size"] * (1.3 if e["kind"] == "measure" else 0.92) * plan.s
            tw, th = text_width(text, 0.01) * 0.70 * s + s * 1.0, s * 1.55
            fixed = (
                np.array([e["screen"][0] * W, (1 - e["screen"][1]) * H]) if "screen" in e else None
            )
            xy = None if fixed is not None else f.xy(e["ll"])
            options = []
            for v in (0, 1, -1, 2, -2, 3, -3, 4, -4):
                for u in (0, 0.6, -0.6, 1.2, -1.2):
                    d = np.array([u * tw * 0.6, v * th * 0.8])

                    def at(t, d=d):
                        c = (
                            fixed
                            if fixed is not None
                            else plan.lens.pixels(t, [[*xy, float(ground(xy)) + 1.2]])[0][0]
                        )
                        c = c + d
                        return np.array(
                            [c[0] - tw / 2, c[1] - th / 2, c[0] + tw / 2, c[1] + th / 2]
                        )

                    options.append((d, 0.03 * abs(v) + 0.05 * abs(u), at))
            d = plan.best(e, options, i, text)
            notes.append(
                dict(
                    kind=e["kind"] if e["kind"] == "measure" else "note",
                    text=text,
                    dx=float(d[0]),
                    dy=float(d[1]),
                    size=s,
                    start=e["in"],
                    end=e["out"],
                    value=e.get("value"),
                    unit=e.get("unit"),
                    **(
                        {"x": float(fixed[0]), "y": float(fixed[1])}
                        if fixed is not None
                        else {"at": [float(xy[0]), float(xy[1]), float(ground(xy)) + 1.2]}
                    ),
                )
            )
        elif e["kind"] == "link":
            row = dict(
                a=[e["from"][0] * W, (1 - e["from"][1]) * H],
                b=[e["to"][0] * W, (1 - e["to"][1]) * H],
                start=e["in"],
                end=e["out"],
            )
            for k, name in (
                ("from_ll", "pa"),
                ("to_ll", "pb"),
            ):  # ends that stay on their places while the camera moves
                if k in e:
                    q = f.xy(e[k])
                    row[name] = [float(q[0]), float(q[1]), float(ground(q)) + 0.6]
            lines.append({**row, **({"cut": e["break"]} if "break" in e else {})})

    seen_at = [
        camera(cam, min(seconds, (e["in"] + min(e["out"], seconds)) / 2))[2] for _, _, _, e in walls
    ] or [spans.min()]
    stone = float(np.clip(min(seen_at) / UNITS * opts.get("wall", 1.0), 0.06, 1.4))
    need(
        len(labels) <= 16,
        "at most 16 standing names in one shot. Turn the rest into captions or split the beat",
    )
    need(len(ribbons) <= 24, "at most 24 lines in one shot. Split the beat")
    need(
        sum(1 + ("flag" in c) + ("fire" in c) for c in cards) <= 24,
        "at most 24 pictures in one shot. Split the beat",
    )

    description = dict(
        name=path.stem,
        lang=spec["lang"],
        seconds=seconds,
        fps=fps,
        size=[W, H],
        samples=samples,
        unit_km=unit,
        camera=cam,
        ty=lens.ty,
        look={**{k: v for k, v in look.items() if k != "about"}, "material": material},
        sunward=sunward(spec.get("sun")),
        wide=dict(c=wide.c.tolist(), w=wide.w, h=wide.h, W=wide.W, H=wide.H),
        patch=dict(c=patch.c.tolist(), w=patch.w, h=patch.h, W=patch.W, H=patch.H)
        if patch
        else None,
        realms=realms,
        labels=labels,
        cards=cards,
        ribbons=ribbons,
        notes=notes,
        links=lines,
        walls=[dict(start=e["in"], land=e["land"], end=e["out"]) for _, _, _, e in walls],
        town=bool(opts.get("towns")),
        stone=stone,
        fields=bool(opts.get("fields", unit < 0.25 and look["pattern"] == 0)),
        images=len(images),
    )

    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, d in fields.items():
            parts = pack(d["rect"], d["height"], d["coast"], d["dist"], masks.get(name, {}))
            for letter, image in zip("hmn", parts):
                if image is not None:
                    imwrite(out / f"{name}_{letter}.png", image)
        if walls or opts.get("towns"):
            rect = patch or wide
            imwrite(
                out / "walls.png",
                raise_walls(
                    rect, [(r, d) for r, d, _, _ in walls], opts.get("towns", []), f, stone
                ),
            )
            description["walls_on"] = "patch" if patch else "wide"
        for i, im in enumerate(images):
            imwrite(out / f"art_{i:02}.png", im)
        (out / "scene.json").write_text(
            json.dumps(description, ensure_ascii=False), encoding="utf-8"
        )

    for rect in (wide, patch):
        if rect is not None:
            for t in rect.tiles:
                inputs[rel(t)] = digest(t)
    for topic in ("land", "lakes", "rivers_lake_centerlines"):
        if topic != "rivers_lake_centerlines" or spec.get("rivers", True):
            inputs[rel(geo.GEO / "ne" / f"ne_10m_{topic}.geojson")] = digest(
                geo.GEO / "ne" / f"ne_10m_{topic}.geojson"
            )
    receipt = dict(
        scene=rel(path) if path.is_relative_to(ROOT) else str(path),
        inputs=inputs,
        lang=spec["lang"],
        era=spec["era"],
        focus=spec["focus"],
        events=[e["kind"] for e in spec["layers"]],
        metrics=dict(
            routes=traces,
            unit_km=round(unit, 5),
            zoom=wide.zoom,
            closeup=dict(zoom=patch.zoom, factor=round(patch.px / wide.px, 2)) if patch else {},
            relief_m=round(norm["top"]),
            material=material,
        ),
    )
    bad = [
        f"route layer {r['layer']} crosses the wrong surface near {r['crossing_ll'][:2]} for {r['longest_km']} km"
        for r in traces
        if r["incompatible"]
    ]
    return description, receipt, dict(errors=bad + plan.issues, warnings=warnings)


def travel(e, t):
    a = smooth(e.get("depart", e["in"]), e["land"], t)
    if "withdraw" in e:
        start, end, position = e["withdraw"]
        a *= 1 - (1 - position) * smooth(start, end, t)
    return float(a)
