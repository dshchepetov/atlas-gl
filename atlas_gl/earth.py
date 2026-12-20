"""Stitched regional DEM and coastlines. Only dated user layers can colour territory."""

import concurrent.futures
import json
import os
import tempfile
import urllib.request
from math import cos, pi, radians

import cv2
import numpy as np
from common import geo, getZ, norm, radius, sm

size = 3072


def pix(p):
    return np.rint((p + radius) * (size - 1) / (2 * radius)).astype("i4")


def tile(index):
    z, x, y = index
    path = geo / "tiles" / f"{z}_{x}_{y}.png"
    if not path.is_file():
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
        with urllib.request.urlopen(url, timeout=40) as data:
            blob = data.read(1024 * 1024)
        if not blob.startswith(b"\x89PNG") or cv2.imdecode(np.frombuffer(blob, "u1"), 1).shape != (
            256,
            256,
            3,
        ):
            raise ValueError(f"Bad elevation tile {index}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(blob)
        os.replace(tmp.name, path)
    a = cv2.imread(str(path))
    if a is None or a.shape != (256, 256, 3):
        raise ValueError(f"Bad cached DEM {path}")
    return a[:, :, 2].astype("f4") * 256 + a[:, :, 1] + a[:, :, 0] / 256.0 - 32768


class Region:
    def __init__(self, description):
        self.file = None
        if description.get("map_data"):
            from contracts import project_file

            self.file = project_file(description["map_data"])
        self.origin = np.array(description["origin"], dtype=float)
        self.width = float(description["width_km"])
        self.scale = (
            np.array([111.195 * cos(radians(self.origin[1])), 111.195]) * 3072.0 / self.width
        )
        self.bounds = np.array(
            [self.origin - radius / self.scale, self.origin + radius / self.scale]
        )
        if (
            not 6 <= self.width <= 16800
            or self.bounds[0, 1] < -84.9
            or self.bounds[1, 1] > 84.9
            or np.ptp(self.bounds[:, 0]) >= 360
        ):
            raise ValueError("Split this shot into regional views within Terrarium coverage")
        self.zoom = int(np.clip(np.round(np.log2(360 * 12 * self.scale[0] / 3072)), 4, 14))

    def xy(self, points):
        p = np.array(points, dtype="f8") - self.origin
        p[..., 0] = (p[..., 0] + 180) % 360 - 180
        return p * self.scale

    def grid(self):
        if self.file:
            self.tiles = [self.file]
            with np.load(self.file, allow_pickle=False) as pack:
                if not np.allclose(pack["origin"], self.origin) or not np.isclose(
                    pack["width_km"], self.width
                ):
                    raise ValueError("Keep the supplied origin/width_km or prepare a matching map.")
                self.mask = pack["land"]
                if self.mask.shape != (size, size):
                    raise ValueError("land raster must be 3072 square")
                return cv2.resize(
                    pack["height"].astype("f4"), (size, size), interpolation=cv2.INTER_CUBIC
                )
        (geo / "tiles").mkdir(exist_ok=True, parents=True)
        n = 2**self.zoom
        a, b = self.bounds
        u = n * (np.linspace(a[0], b[0], size) / 360 + 0.5)
        v = n * (0.5 - np.arcsinh(np.tan(np.deg2rad(np.linspace(a[1], b[1], size)))) / (2 * pi))
        lo, hi = int(np.floor(u.min())), int(np.floor(u.max()))
        lt, bt = int(v.min()), int(v.max())
        ids = [(self.zoom, x % n, y) for y in range(lt, bt + 1) for x in range(lo, hi + 1)]
        self.tiles = [geo / "tiles" / f"{z}_{x}_{y}.png" for z, x, y in ids]
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            collection = list(pool.map(tile, ids))
        data = (
            np.asarray(collection, "f4")
            .reshape(bt - lt + 1, hi - lo + 1, 256, 256)
            .transpose(0, 2, 1, 3)
            .reshape((bt - lt + 1) * 256, -1)
        )
        x, y = np.meshgrid(((u - lo) * 256 - 0.5).astype("f4"), ((v - lt) * 256 - 0.5).astype("f4"))
        return cv2.remap(data, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def geography(self, subject):
        if self.file:
            return
        path = geo / "ne" / ("ne_10m_" + subject + ".geojson")
        for f in json.loads(path.read_text(encoding="utf-8-sig"))["features"]:
            g = f.get("geometry")
            if g is None:
                continue
            if subject == "lakes" and "reservoir" in str(f.get("properties")).lower():
                continue
            for part in g["coordinates"] if g["type"].startswith("Multi") else [g["coordinates"]]:
                exterior = np.asarray(part if "Line" in g["type"] else part[0])[:, :2]
                if (
                    exterior[:, 1].min() > self.bounds[1, 1]
                    or exterior[:, 1].max() < self.bounds[0, 1]
                ):
                    continue
                for shift in (-360, 0, 360):
                    if (
                        exterior[:, 0].min() + shift > self.bounds[1, 0]
                        or exterior[:, 0].max() + shift < self.bounds[0, 0]
                    ):
                        continue

                    def convert(points, shift=shift):
                        return pix(
                            (np.asarray(points)[:, :2] + [shift, 0] - self.origin) * self.scale
                        )

                    yield (
                        convert(part)
                        if "Line" in g["type"]
                        else [convert(points) for points in part]
                    )

    def closeup(self, desc, out):
        # A registered detail field in the same projection. Keep the wide mesh and
        # world coordinates stationary through a zoom, resample DEM and vectors locally.
        if self.file:
            return {}
        lens = min(desc["camera"], key=lambda k: k[3])
        span = lens[3] * size / self.width
        if span >= 740:
            return {}
        factor = min(size / max(2.35 * span, 1), self.width / 6.0)
        if factor <= 1.15:
            return {}
        origin = np.asarray(lens[1:3])
        child = Region(dict(origin=origin, width_km=self.width / factor))
        child.scale = self.scale * factor
        child.bounds = np.array([origin - radius / child.scale, origin + radius / child.scale])
        if np.max(np.abs(child.bounds[:, 1])) > 84.9:
            raise ValueError("Split polar close-up")
        z = child.grid()
        self.tiles.extend(child.tiles)
        land = np.zeros((size, size), "u1")
        for topic in ["land", "lakes"]:
            for rings in child.geography(topic):
                cv2.fillPoly(land, rings, int(topic == "land"))
        terrain = land.copy()
        if desc.get("rivers", True):
            for line in child.geography("rivers_lake_centerlines"):
                cv2.polylines(land, [line], False, 0, 3)
        for obj in desc.get("hydro", []):
            width = obj.get("width_km", obj.get("width", 9) * self.width / size)
            curve = pix(child.xy(obj["path"]))
            cv2.polylines(land, [curve], False, 0, max(1, round(width * size / child.width)))
        self.detail_river = (terrain > land).astype("u1")
        coast = cv2.distanceTransform(land, cv2.DIST_L2, 5) - cv2.distanceTransform(
            1 - land, cv2.DIST_L2, 5
        )
        # A crop made entirely of land or water has no finite nearest boundary.
        coast = cv2.GaussianBlur(np.clip(coast, -500 * factor, 500 * factor), (7, 7), 1.22) / factor
        self.detail_coast = coast
        self.detail_center = self.xy(origin)
        self.detail_factor = factor
        # Independent local normals measured in metres per metre. No change to probe elevations.
        v = cv2.GaussianBlur(z, (5, 5), 0.86)
        slope = np.gradient(v, 1000 * child.width / (size - 1))
        np.save(out / "local.npy", np.stack([z, coast, slope[1], slope[0]], axis=-1).astype("f4"))
        return dict(
            closeup=dict(
                center=self.xy(origin).tolist(),
                factor=factor,
                zoom=child.zoom,
                width_km=child.width,
                texels_across=round(span * factor),
                tiles=len(child.tiles),
            )
        )

    def make(self, desc, out):
        rng = np.random.default_rng(1326)

        def noise(n):
            return cv2.resize(
                rng.standard_normal((n, n), dtype="f4"), (size, size), interpolation=cv2.INTER_CUBIC
            )

        if not self.file and not (geo / "ne" / "ne_10m_land.geojson").exists():
            raise ValueError("For live tiles, first run python atlas.py fetch-vectors")
        Z = self.grid()
        detail = self.closeup(desc, out)
        if "spatial" in desc:
            self.elevation = Z
        field = np.zeros((size, size), "u1")
        for topic in ["land", "lakes"]:
            for rings in self.geography(topic):
                cv2.fillPoly(field, rings, int(topic == "land"))
        if self.file:
            field = self.mask.copy()
        terrain = field.copy()
        flow = np.zeros((size, size, 2), "f4")

        def river(path, w):
            cv2.polylines(field, [path], False, 0, w)
            for a, b in zip(path, path[1:]):
                if (
                    np.any(np.minimum(a, b) > size)
                    or np.any(np.maximum(a, b) < 0)
                    or (a == b).all()
                ):
                    continue
                u, v = norm(b - a)
                cv2.line(flow, tuple(a), tuple(b), (float(u), float(v)), w + 2)

        if desc.get("rivers", True):
            for line in self.geography("rivers_lake_centerlines"):
                river(line, 3)
        for obj in desc.get("hydro", []):
            river(
                pix(self.xy(obj["path"])),
                max(1, round(obj["width_km"] * size / self.width))
                if "width_km" in obj
                else int(obj.get("width", 9)),
            )
        self.river = (terrain > field).astype("u1")
        np.save(out / "current.npy", cv2.GaussianBlur(flow, (11, 11), 1.75))
        C = np.clip(
            cv2.distanceTransform(field, cv2.DIST_L2, 5)
            - cv2.distanceTransform(1 - field, cv2.DIST_L2, 5),
            -500,
            500,
        )
        masks = []
        self.coast = C
        for a in range(
            4 if any(o["kind"] == "realm" and o["slot"] >= 2 for o in desc["layers"]) else 2
        ):
            mask = np.zeros_like(field)
            for obj in desc["layers"]:
                if obj["kind"] == "realm" and obj["slot"] == a:
                    cv2.fillPoly(mask, [pix(self.xy(p)) for p in obj["rings"]], 1)
            mask *= field
            masks.append(
                np.clip(
                    cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                    - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5),
                    -500,
                    500,
                )
            )
        rough = 0.46 * noise(37) + 0.28 * noise(155) + 0.18 * noise(345)
        grit = noise(1480)
        relief = desc.get("relief", min(0.14, 36.0 / max(250.0, float(np.percentile(Z, 98)))))
        # A local vertical datum keeps a high valley in the vegetation band.
        # The unmodified elevation array is retained for route measurements.
        base = float(desc.get("base_m", 0.0))
        H = 1.35 + np.maximum(0.0, (Z - base) * relief - 1.6 + rough * 2.0 + grit * 0.18) * sm(
            0.0, 24.0, C
        )
        H = np.asarray(H * sm(-2, 3.0, C) - 2 * sm(0.0, -2.0, C), "f4")
        np.save(out / "height.npy", H)
        forest = (
            sm(-0.23, 0.52, rough + grit * 0.04)
            * sm(3.0, 16, C)
            * sm(52, 30, H)
            * desc["vegetation"]
        )
        forest *= sm(desc["snow_m"], desc["snow_m"] - 150, Z)
        ao = np.clip((H - cv2.GaussianBlur(H, (0, 0), 6)) * 0.065, -0.25, 0.25)
        np.savez(
            out / "atlas.npz",
            C=cv2.GaussianBlur(C, (5, 5), 0.78),
            shade=0.0,
            forest=forest,
            ao=ao,
            rough=rough,
            grit=grit,
            states=np.stack(masks, axis=2),
        )
        p = rng.uniform(-1535.0, 1535.0, (530000, 2))
        x, y = pix(p).T
        p = p[(rng.random(len(x)) < forest[y, x] ** 1.25) & (C[y, x] > 5)]
        trees = np.c_[p, getZ(H, p), rng.uniform(0.78, 3.46, len(p)), rng.random(len(p))].astype(
            "f4"
        )
        np.save(out / "trees.npy", trees)
        np.savez(out / "paths.npz")
        return dict(
            snowLine=(desc["snow_m"] - base) * relief * 0.524,
            zoom=self.zoom,
            forest=len(trees),
            relief=relief,
            **detail,
        )
