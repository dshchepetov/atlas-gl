"""Editable 2D layers for a new subject. All times local, in seconds."""

import re
from math import isfinite

import numpy as np
from signals import AIR, BONE, NERVE, Route, membrane, rings, stream, wave
from stage import ease, mix, rgb

PALETTES = {"cyan": AIR, "amber": BONE, "violet": NERVE}


def check(ok, text):
    if not ok:
        raise ValueError(text)


def number(v):
    return type(v) in (float, int) and isfinite(v)


def points(data, count=2):
    check(
        isinstance(data, list)
        and count <= len(data) <= 128
        and all(
            isinstance(p, list) and len(p) == 2 and all(number(x) and abs(x) < 10000 for x in p)
            for p in data
        ),
        "Use [x,y] in reference pixels",
    )
    return np.array(data, dtype=float)


def colour(v):
    check(isinstance(v, str) and re.fullmatch("[0-9a-fA-F]{6}", v), "RGB hex required")
    return rgb(v)


def key(frames, t):
    """Piecewise smooth scalar interpolation with exact holds."""
    if t <= frames[0][0]:
        return frames[0][1]
    for (a, start), (b, end) in zip(frames, frames[1:]):
        if t <= b:
            return float(mix(start, end, ease(a, b, t)))
    return frames[-1][1]


class Network:
    def __init__(self, spec, duration):
        self.background = [colour(c) for c in spec["background"]]
        check(len(self.background) == 2, "Two background colours")
        self.layers = []
        ids = set()
        for row in spec["layers"]:
            label, kind = row["id"], row["kind"]
            check(
                isinstance(label, str)
                and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,40}", label)
                and label not in ids,
                "Layer ID",
            )
            ids.add(label)
            check(
                kind in ("paint", "pulse", "wave", "membrane", "stream", "response", "brush"),
                "Unknown layer",
            )
            expected = {"id", "kind", "path", "palette", "keys", "width"}
            expected |= {"color"} if kind == "paint" else set()
            expected |= {"dashed"} if kind == "pulse" else set()
            expected |= {"span"} if kind == "brush" else set()
            expected |= {"count", "seed"} if kind == "stream" else set()
            check(set(row) <= expected, "Unexpected layer keys")
            path = points(row["path"], 1 if kind == "response" else 2)
            if kind in ("wave", "membrane", "response"):
                check(len(path) == (1 if kind == "response" else 2), "Check layer anchors")
            if kind == "wave":
                check(
                    path[1, 0] > path[0, 0] and path[1, 1] == path[0, 1],
                    "Wave uses a horizontal baseline",
                )
            config = points(row.get("keys", [[0, 0], [duration, 1]])).tolist()
            check(
                0 <= config[0][0]
                and config[-1][0] <= duration + 1e-6
                and all(b[0] > a[0] for a, b in zip(config, config[1:])),
                "Unordered layer timing",
            )
            if kind in ("pulse", "stream", "response", "brush"):
                check(all(0 <= v <= 1 for _, v in config), "Use fractional path progress")
            if kind == "brush":
                span = row.get("span", 0.56)
                check(number(span) and 0.04 <= span <= 1, "Brush span must be in [0.04,1]")
            if kind in ("wave", "membrane"):
                check(all(abs(v) <= 1 for _, v in config), "Bend or amplitude outside [-1,1]")
            width = row["width"]
            check(number(width) and 0 < width <= 1080, "Check width")
            check(type(row.get("dashed", False)) == bool, "Boolean dashed flag")
            if kind == "stream":
                check(
                    type(row["count"]) == int
                    and 0 < row["count"] <= 240
                    and type(row["seed"]) == int
                    and row["seed"] >= 0,
                    "Deterministic particle count and seed",
                )
            check(row.get("palette", "cyan") in PALETTES, "Unknown signal palette")
            palette = PALETTES[row.get("palette", "cyan")]
            if kind == "paint":
                palette = colour(row["color"])
            r = None if kind == "response" else Route(path)
            self.layers.append((row, config, path, r, palette))
        check(
            0 < len(self.layers) <= 64 and any(a[0]["kind"] != "paint" for a in self.layers),
            "Missing action",
        )

    def frame(self, t, s=None, overlay=False):
        out = {}
        if s and not overlay:
            s.wash(-400, -400, -1800, 1900, 2800, *self.background)
        for i, (row, keys, p, r, pal) in enumerate(self.layers):
            kind, name, w = row["kind"], row["id"], row["width"]
            z = 800 + i * 36 if overlay else -1300 + i * 36
            k = key(keys, t)
            if kind == "paint":
                if s:
                    s.ribbon(r.xy, z, w, pal)
            elif kind == "brush":
                out[name] = r.brush(s, z, w, pal, k, row.get("span", 0.56))
            elif kind == "pulse":
                out[name] = r.at(k)
                if s:
                    r.draw(s, z, w, pal, end=k, dashed=row.get("dashed", False))
                    r.pulse(s, z + 6, k, w * 1.35, pal)
            elif kind == "membrane":
                line = membrane(*p, k, w, 61)
                out[name] = line[30]
                out[name + ".start"], out[name + ".end"] = line[0], line[-1]
                if s:
                    s.ribbon(line, z, 26, pal[0])
                    s.ribbon(line, z + 1, 17, pal[2])
                    s.ribbon(line, z + 2, 6, pal[3])
            elif kind == "stream":
                out[name] = r.at(k)
                if s:
                    cloud, radius, _ = stream(r, k, row["count"], w, 1, seed=row["seed"])
                    for pt, size in zip(cloud, radius):
                        s.disc(*pt, z, 9 * size, 9 * size, pal[2], n=12)
                    r.pulse(s, z + 5, k, 14, pal)
            elif kind == "wave":
                # The sample is computed by the same tessellator for preflight and rendering.
                out[name] = wave(s, *p[0], z, p[1, 0] - p[0, 0], w, t, pal, scale=k)
            else:
                out[name] = p[0] + [k * w, 0]
                if s:
                    rings(s, p[0], z, t * 0.85, k * w, pal)
                    s.disc(*out[name], z + 1, 7, 7, pal[3], n=24)
        return out
