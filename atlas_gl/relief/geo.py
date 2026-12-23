"""Geography for the relief looks. The same elevation tiles and coastlines as the OpenGL maps."""

import concurrent.futures as cf
import json
import math
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "cache/geo"
KM = 111.195
# Narrow passages that disappear on a continental map. Kept open at a readable width.
STRAITS = {
    "Bosporus": [(28.96, 40.92), (29.0, 41.05), (29.14, 41.3)],
    "Dardanelles": [(26.1, 39.95), (26.4, 40.2), (26.9, 40.5)],
    "Kerch": [(36.5, 44.95), (36.55, 45.25), (36.7, 45.5)],
    "Messina": [(15.6, 37.95), (15.63, 38.2), (15.75, 38.35)],
    "Oresund": [(12.65, 55.3), (12.75, 55.65), (12.65, 56.05), (12.4, 56.3)],
}


def tile_path(z, x, y):
    return GEO / "tiles" / f"{z}_{x}_{y}.png"


def tile(index):
    z, x, y = index
    path = tile_path(z, x, y)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
        with urllib.request.urlopen(url, timeout=40) as data:
            blob = data.read(1024 * 1024)
        if not blob.startswith(b"\x89PNG"):
            raise ValueError(f"Bad elevation tile {index}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(blob)
        os.replace(tmp.name, path)
    a = cv2.imdecode(np.fromfile(str(path), "u1"), cv2.IMREAD_COLOR)
    if a is None or a.shape != (256, 256, 3):
        raise ValueError(f"Bad cached elevation tile {path.name}")
    return a[:, :, 2].astype("f4") * 256 + a[:, :, 1] + a[:, :, 0] / 256.0 - 32768


def spline(points, n=540, sigma=0.0):
    """The cubic curve Atlas GL draws through the same waypoints, without scipy."""
    p = np.asarray(points, float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    x = d / d[-1]
    q = np.linspace(0, 1, n)
    k = len(p)
    if k == 2:
        v = p[0] + (p[1] - p[0]) * q[:, None]
    elif k == 3:
        v = np.stack([np.polyval(np.polyfit(x, p[:, i], 2), q) for i in range(p.shape[1])], 1)
    else:
        h = np.diff(x)
        A = np.zeros((k, k))
        b = np.zeros((k, p.shape[1]))
        s = np.diff(p, axis=0) / h[:, None]
        for i in range(1, k - 1):
            A[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            b[i] = 6 * (s[i] - s[i - 1])
        A[0, :3] = h[1], -(h[0] + h[1]), h[0]
        A[-1, -3:] = h[-1], -(h[-2] + h[-1]), h[-2]
        m = np.linalg.solve(A, b)
        i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, k - 2)
        t, H = (q - x[i])[:, None], h[i][:, None]
        v = (
            p[i]
            + t * (s[i] - H * (2 * m[i] + m[i + 1]) / 6)
            + t * t * m[i] / 2
            + t**3 * (m[i + 1] - m[i]) / (6 * H)
        )
    if sigma > 0:
        r = int(4 * sigma + 0.5)
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        g /= g.sum()
        v = np.stack([np.convolve(np.pad(c, r, mode="edge"), g, "valid") for c in v.T], 1)
    v[0], v[-1] = p[0], p[-1]
    return v


def resample(v, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, d[-1], n), d, c) for c in v.T], 1)


@lru_cache(None)
def features(topic):
    path = GEO / "ne" / f"ne_10m_{topic}.geojson"
    out = []
    for f in json.loads(path.read_text(encoding="utf-8-sig"))["features"]:
        g = f.get("geometry")
        if not g or topic == "lakes" and "reservoir" in str(f.get("properties")).lower():
            continue
        line = "Line" in g["type"]
        for part in g["coordinates"] if g["type"].startswith("Multi") else [g["coordinates"]]:
            rings = (
                [np.asarray(part, float)[:, :2]]
                if line
                else [np.asarray(r, float)[:, :2] for r in part]
            )
            lo, hi = rings[0].min(0), rings[0].max(0)
            out.append((lo, hi, rings, f.get("properties") or {}))
    return out


class Frame:
    """Local equirectangular projection. One unit is U kilometres, x east, y north."""

    def __init__(self, origin, unit_km):
        self.o = np.asarray(origin, float)
        self.U = unit_km
        self.k = np.array([KM * math.cos(math.radians(self.o[1])), KM]) / unit_km

    def xy(self, ll):
        p = np.asarray(ll, float) - self.o
        p[..., 0] = (p[..., 0] + 180) % 360 - 180
        return p * self.k

    def ll(self, xy):
        return np.asarray(xy, float) / self.k + self.o


class Rect:
    """A rectangle of the map with its pixel grid. Row 0 is north."""

    def __init__(self, frame, cx, cy, w, h, W, H):
        self.f, self.c, self.w, self.h, self.W, self.H = frame, np.array([cx, cy]), w, h, W, H
        self.px = W / w
        self.tiles = []

    def pix(self, xy):
        p = np.asarray(xy, float) - self.c
        return np.stack(
            [(p[..., 0] + self.w / 2) * self.px, (self.h / 2 - p[..., 1]) * self.px], -1
        )

    def poly(self, ll, shift=0.0):
        return (
            np.rint(self.pix((np.asarray(ll, float) + [shift, 0] - self.f.o) * self.f.k) * 16 - 8)
            .clip(-(2**28), 2**28)
            .astype("i4")
        )

    def bounds(self):
        d = np.array([self.w, self.h]) / 2
        return (self.c - d) / self.f.k + self.f.o, (self.c + d) / self.f.k + self.f.o

    def dem(self):
        (lo0, la0), (lo1, la1) = self.bounds()
        if la0 < -84.9 or la1 > 84.9 or lo1 - lo0 >= 359:
            raise ValueError("Relief: split this view, it reaches the pole or goes round the world")
        km = self.f.U * self.w / self.W
        z = int(
            np.clip(
                round(math.log2(40075 * math.cos(math.radians(self.f.o[1])) / 256 / (km * 1.25))),
                2,
                14,
            )
        )
        n = 2**z
        u = n * (np.linspace(lo0, lo1, self.W) / 360 + 0.5)
        v = n * (
            0.5 - np.arcsinh(np.tan(np.radians(np.linspace(la1, la0, self.H)))) / (2 * math.pi)
        )
        x0, x1, y0, y1 = int(np.floor(u[0])), int(np.floor(u[-1])), int(v[0]), int(v[-1])
        ids = [(z, x % n, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        with cf.ThreadPoolExecutor(8) as pool:
            data = list(pool.map(tile, ids))
        self.tiles = [tile_path(*i) for i in ids]
        self.zoom = z
        A = (
            np.asarray(data, "f4")
            .reshape(y1 - y0 + 1, x1 - x0 + 1, 256, 256)
            .transpose(0, 2, 1, 3)
            .reshape((y1 - y0 + 1) * 256, -1)
        )
        step = (u[1] - u[0]) * 256
        if step > 1:
            A = cv2.GaussianBlur(A, (0, 0), step * 0.45)
        mx = np.broadcast_to(((u - x0) * 256 - 0.5).astype("f4"), (self.H, self.W))
        my = np.broadcast_to(((v - y0) * 256 - 0.5).astype("f4")[:, None], (self.H, self.W))
        return cv2.remap(A, mx.copy(), my.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def near(self, topic):
        lo, hi = self.bounds()
        for a, b, rings, props in features(topic):
            if a[1] > hi[1] or b[1] < lo[1]:
                continue
            for s in (-360, 0, 360):
                if a[0] + s <= hi[0] and b[0] + s >= lo[0]:
                    yield rings, props, s

    def blank(self, v=0):
        return np.full((self.H, self.W), v, "u1")

    def sd(self, mask):
        """Signed distance in units, positive inside."""
        return (
            cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        ).astype("f4") / self.px

    def sample(self, field, xy):
        p = self.pix(xy) - 0.5
        if not p.size:
            return np.zeros(p.shape[:-1], "f4")
        q = p.reshape(-1, 1, 2).astype("f4")
        return cv2.remap(
            np.asarray(field, "f4"),
            q[..., 0],
            q[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(p.shape[:-1])

    def covers(self, xy, margin=0.0):
        return np.all(
            np.abs(np.asarray(xy) - self.c) < np.array([self.w, self.h]) / 2 - margin, axis=-1
        )


def fill(mask, polys, value=1):
    cv2.fillPoly(mask, polys, int(value), cv2.LINE_8, 4)


def dated_shorelines(mask, rect, spec):
    for area in spec.get("shorelines", []):
        if (
            area.get("surface") not in ("land", "water")
            or not str(area.get("dated_source") or "").strip()
            or not area.get("uncertainty")
            or not area.get("rings")
        ):
            raise ValueError(
                "Relief: a shoreline needs surface land or water, dated_source, uncertainty and rings"
            )
        fill(mask, [rect.poly(r) for r in area["rings"]], area["surface"] == "land")


def surface(rect, spec):
    """(land with lakes cut out, land before rivers, distance to rivers in units, true sea and lakes)."""
    f, px = rect.f, rect.px
    land = rect.blank()
    for rings, _, s in rect.near("land"):
        one = rect.blank() if len(rings) > 1 else land
        fill(one, [rect.poly(r, s) for r in rings])
        if one is not land:
            land |= one
    lakes, ponds = rect.blank(), rect.blank()
    for rings, _, s in rect.near("lakes"):
        q = rect.poly(rings[0], s)
        big = cv2.contourArea(q.astype("f4")) / 256 / px**2 > 5.0
        fill(lakes if big else ponds, [rect.poly(r, s) for r in rings])
    land[lakes > 0] = 0
    dist = np.full((rect.H, rect.W), 99.0, "f4")
    drawn = np.zeros_like(land)
    rank = 10.5 - 2.3 * math.log2(max(f.U, 1.0)) if f.U > 1 else 12
    if spec.get("rivers", True):
        groups = {}
        for rings, props, s in rect.near("rivers_lake_centerlines"):
            r = props.get("scalerank", 9) or 0
            if r <= rank and "canal" not in str(props.get("featurecla", "")).lower():
                groups.setdefault(1.0 if r <= 3 else 0.78 if r <= 6 else 0.58, []).append(
                    rect.poly(rings[0], s)
                )
        for width, lines in groups.items():
            ink = rect.blank(1)
            cv2.polylines(ink, lines, False, 0, 1, cv2.LINE_8, 4)
            cv2.polylines(drawn, lines, False, 1, max(1, round(px * 0.3)), cv2.LINE_8, 4)
            dist = np.minimum(dist, cv2.distanceTransform(ink, cv2.DIST_L2, 5) / px / width)
    terrain = land.copy()
    for obj in spec.get("hydro", []):
        curve = f.xy(obj["path"])
        for layer in spec["layers"]:
            if (
                layer["kind"] == "route"
                and layer.get("style") != "portage"
                and (layer.get("transport") == "ship" or layer.get("water"))
                and layer["path"] in (obj["path"], obj["path"][::-1])
            ):
                curve = spline(curve, 540, 1.4)
        km = obj["width_km"] if "width_km" in obj else obj.get("width", 9) * spec["width_km"] / 3072
        cv2.polylines(
            land,
            [np.rint(rect.pix(curve) * 16 - 8).astype("i4")],
            False,
            0,
            max(1, round(max(km / f.U, 0.5) * px)),
            cv2.LINE_8,
            4,
        )
    dated_shorelines(land, rect, spec)
    dated_shorelines(terrain, rect, spec)
    honest = land.copy()
    for line in STRAITS.values():
        cv2.polylines(
            land, [rect.poly(line)], False, 0, max(1, round(0.62 * px)), cv2.LINE_8, 4
        ) if f.U > 2.5 else None
    pond = np.maximum(0, -rect.sd(ponds)) if ponds.any() else dist
    dist = np.minimum(dist, pond)
    return land, honest, dist, drawn


def tidy(land, rect, keep):
    """Specks of land become noise under a raking light. Named or visited islands stay."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(land)
    small = np.flatnonzero(stats[:, 4] < 1.3 * rect.px**2)
    small = set(small[small > 0].tolist())
    for xy in keep:
        c, r = np.rint(rect.pix(xy)).astype(int)
        if 0 <= r < rect.H and 0 <= c < rect.W:
            small.discard(int(lab[r, c]))
    if small:
        lut = np.ones(n, "u1")
        lut[0] = 0
        lut[list(small)] = 0
        land = lut[lab] * land
    return land


def trace(rect, patch, fields, patch_fields, route, layer, index, width_km):
    """Which surface the drawn curve really crosses. Same rule as Atlas GL's own check."""
    kind, style = layer.get("transport"), layer["style"]
    expected = (
        "land"
        if style == "portage"
        else "water"
        if kind == "ship" or layer.get("water") or layer.get("harbour_chain")
        else "land"
        if kind or style == "campaign"
        else layer.get("surface", "land")
    )
    if (
        expected not in ("land", "water", "connection")
        or layer.get("surface", expected) != expected
    ):
        raise ValueError(f"Relief: route {index} contradicts its surface")
    if expected == "connection" and not (
        layer.get("dated_source") and layer.get("connection_reason") and style == "diplomacy"
    ):
        raise ValueError(
            f"Relief: route {index}, a symbolic link needs dated_source and connection_reason"
        )
    U = rect.f.U
    length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum() * U
    route = resample(route, 1600 if expected == "water" else 540)
    coast, river = rect.sample(fields[0], route) * U, rect.sample(fields[1], route) > 0.5
    tol = np.full(len(route), max(2.25 * width_km / 3072, 1.5 * U / rect.px))
    if patch is not None:
        take = patch.covers(route, 1.0)
        coast[take] = patch.sample(patch_fields[0], route[take]) * U
        river[take] = patch.sample(patch_fields[1], route[take]) > 0.5
        tol[take] *= rect.px / patch.px
    seen = rect.covers(route)  # what never enters the picture has no ground to compare with
    wrong = ((coast if expected == "water" else -coast) > tol) & seen
    margin = min(int(0.03 * len(route)), int(12 * (len(route) - 1) / max(0.001, length)))
    for side in (wrong, wrong[::-1]):
        if side[0]:
            side[: min(margin, int(np.argmax(~side)))] = False
    if expected == "land":
        for a, b in np.flatnonzero(np.diff(np.r_[False, wrong & river, False])).reshape(-1, 2):
            if b - a < 8:
                wrong[a:b] = False
    runs = np.diff(np.where(np.r_[True, ~wrong, True])[0]) - 1
    spans = np.flatnonzero(np.diff(np.r_[False, wrong, False])).reshape(-1, 2)
    fraction = float(wrong.mean())
    return dict(
        layer=index,
        surface=expected,
        samples=len(route),
        wrong_fraction=round(fraction, 5),
        in_picture=round(float(seen.mean()), 3),
        crossing_ll=[rect.f.ll(route[(a + b - 1) // 2]).round(4).tolist() for a, b in spans[:12]],
        longest_km=round(float(runs.max() * length / (len(route) - 1)), 3),
        incompatible=bool(
            expected != "connection"
            and (wrong.any() if expected == "water" else fraction > 0.065 or runs.max() >= 26)
        ),
    )
