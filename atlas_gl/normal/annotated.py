"""An original RGB illustration, named landmarks and timed explanatory layers."""

import re
from math import radians

import numpy as np
from illustration import Canvas, radiate, signal
from locations import Setting
from network import check, colour, key, number, points
from signals import Route, membrane, stream
from stage import ease


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,40}", value)


class Illustration:
    def __init__(self, spec, duration):
        check(
            set(spec) == {"kind", "plate", "anchors", "layers"} and isinstance(spec["plate"], str),
            "Specify a plate, named anchors and layers",
        )
        self.art = Setting({"setting": {"plate": spec["plate"]}})
        anchors = spec["anchors"]
        check(
            isinstance(anchors, dict)
            and 1 <= len(anchors) <= 128
            and all(map(identifier, anchors)),
            "Name the landmarks on the source painting",
        )
        xy = points(list(anchors.values()), 1)
        check(np.all((xy >= 0) & (xy < self.art.size)), "Anchor outside painting")
        rows = spec["layers"]
        check(
            isinstance(rows, list) and 1 <= len(rows) <= 32, "Supply one to 32 explanatory layers"
        )
        self.layers = {}
        self.pins = []
        for row in rows:
            check(
                isinstance(row, dict)
                and {"id", "kind", "color", "path", "width", "keys"} <= set(row)
                and identifier(row["id"])
                and row["id"] not in self.layers,
                "Use unique layer IDs",
            )
            kind = row["kind"]
            check(kind in ("signal", "fronts", "membrane", "stream"), "Unknown explanatory layer")
            optional = {
                "signal": {"dashed", "fade"},
                "fronts": {"arc_deg"},
                "membrane": set(),
                "stream": {"count", "seed", "end_color"},
            }[kind]
            check(
                set(row) <= {"id", "kind", "color", "path", "width", "keys"} | optional,
                "Unexpected layer key",
            )
            colour(row["color"])
            check(number(row["width"]) and 0.5 <= row["width"] <= 640, "Width in source pixels")
            keys = points(row["keys"]).tolist()
            check(
                0 <= keys[0][0]
                and keys[-1][0] <= duration
                and all(b[0] > a[0] for a, b in zip(keys, keys[1:]))
                and all((-1 if kind == "membrane" else 0) <= v <= 1 for _, v in keys),
                "Check layer keys",
            )
            path = row["path"]
            check(isinstance(path, list) and len(path) >= 1, "Missing anchor path")
            for pt in path:
                check(
                    isinstance(pt, list) or (isinstance(pt, str) and pt in anchors),
                    "Unknown anchor",
                )
            coords = points([anchors[v] if isinstance(v, str) else v for v in path], 1)
            check(np.all((coords >= 0) & (coords < self.art.size)), "Control point outside art")
            if kind in ("signal", "stream"):
                check(len(coords) >= 2, "Route needs endpoints")
                if kind == "stream":
                    check(
                        type(row.get("count")) is int
                        and 1 <= row["count"] <= 160
                        and type(row.get("seed")) is int
                        and 0 <= row["seed"] < 2**32,
                        "Use a bounded particle count and deterministic seed",
                    )
                    colour(row.get("end_color", row["color"]))
                else:
                    check(
                        row["width"] <= 36 and type(row.get("dashed", False)) is bool,
                        "Check stroke and dashed option",
                    )
                check(all(a[1] <= b[1] for a, b in zip(keys, keys[1:])), "Trace in path order")
                if "fade" in row:
                    fade = row["fade"]
                    check(
                        isinstance(fade, list)
                        and len(fade) == 2
                        and all(map(number, fade))
                        and keys[-1][0] <= fade[0] < fade[1] <= duration,
                        "Fade after arrival",
                    )
                coords = Route(coords)
                check(
                    np.all((coords.xy >= 0) & (coords.xy < self.art.size)), "Curve leaves painting"
                )
            elif kind == "fronts":
                arc = row.get("arc_deg", [-180, 180])
                check(
                    len(coords) == 1
                    and isinstance(arc, list)
                    and len(arc) == 2
                    and all(map(number, arc))
                    and -360 <= arc[0] < arc[1] <= 360
                    and arc[1] - arc[0] <= 360,
                    "Check wave origin and arc",
                )
                self.pins.append(row["id"] + ".origin")
            else:
                check(
                    len(coords) == 2 and np.linalg.norm(coords[0] - coords[1]) > 1,
                    "Pin two distinct ends",
                )
                self.pins.extend(row["id"] + s for s in (".a", ".b"))
            self.layers[row["id"]] = row, keys, coords

    def sample(self, t, stage, center, zoom):
        span = np.array([540, 960]) / zoom
        check(
            np.all(center >= span) and np.all(center + span <= self.art.size),
            "Camera leaves illustration",
        )
        c = Canvas(stage, self.art.path, self.art.size, center, zoom) if stage else None
        tracks = {}
        for name, (row, keys, path) in self.layers.items():
            value, w, tint = key(keys, t), row["width"], row["color"]
            if row["kind"] == "signal":
                tracks[name] = path.at(value)
                if c:
                    level = ease(0, 0.04, value)
                    if "fade" in row:
                        level *= 1 - ease(*row["fade"], t)
                    signal(c, path, value, t, tint, level, w / 6.0, row.get("dashed", False))
            elif row["kind"] == "stream":
                tracks[name] = path.at(value)
                if c:
                    cloud, radii, phases = stream(path, value, row["count"], w, 1, row["seed"])
                    for pt, size, phase in zip(cloud, radii, phases):
                        alpha = ease(0, 0.08, value - phase)
                        if alpha > 0:
                            c.pin(pt, 4.2 * size, tint, alpha)
                            if "end_color" in row:
                                c.pin(
                                    pt,
                                    4.2 * size,
                                    row["end_color"],
                                    alpha * ease(0.24, 0.81, phase),
                                )
                    c.pin(tracks[name], 5.0, tint, ease(0, 0.08, value))
                    if "end_color" in row:
                        c.pin(tracks[name], 5.0, row["end_color"], ease(0.24, 0.81, value))
            elif row["kind"] == "fronts":
                angles = [radians(a) for a in row.get("arc_deg", [-180, 180])]
                tracks[name + ".origin"] = path[0]
                # Track the amplitude envelope, not a phase-wrapped crest.
                tracks[name] = path[0] + [0.0, value * w]
                if c:
                    radiate(c, path[0], t, value, tint, *angles, value * w)
            else:
                line = membrane(*path, value, w, samples=81)
                check(np.all((line >= 0) & (line < self.art.size)), "Membrane leaves artwork")
                tracks[name + ".a"], tracks[name], tracks[name + ".b"] = line[[0, 40, -1]]
                if c:
                    c.glow(
                        line[40],
                        max(50.0, np.linalg.norm(path[1] - path[0]) * 0.65),
                        "122633",
                        0.6,
                        True,
                    )
                    c.ink(path, 2.0, tint, 0.28)
                    c.ink(line, 6.0, tint)
                    for anchor in path:
                        c.pin(anchor, 5.0, tint)
                    c.glow(line[40], 44.0, tint, 0.5 * abs(value))
        return tracks
