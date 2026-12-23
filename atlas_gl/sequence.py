"""One source-backed map shot. All timers are local seconds, all map points lon/lat."""

import hashlib
import json
import math
import tempfile
from math import cos, pi, radians, sin
from pathlib import Path

import lettering as art
import numpy as np
import presentation
from common import even, geo, getZ, home, mix, norm, repo, sm
from contracts import project_file
from earth import Region
from glkit import bind, tex
from OpenGL import GL as g
from PIL import Image
from scipy.interpolate import PchipInterpolator

import __main__ as c

cinema = {}


def require(test, why):
    if not test:
        raise ValueError("Atlas: " + why)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def travel(e, t):
    amount = sm(e.get("depart", e["in"]), e["land"], t)
    if "withdraw" in e:
        start, end, position = e["withdraw"]
        amount *= 1.0 - (1.0 - position) * sm(start, end, t)
    return amount


def route_timing(e):
    if "side" in e:
        require(
            e["style"] == "campaign"
            and e["side"] in ("attack", "defence")
            and e.get("dated_source"),
            "campaign side needs a dated source",
        )
    if "depart" in e or "hold_until" in e:
        require(
            e.get("asset")
            and e.get("dated_source")
            and "mover_until" not in e
            and e["in"]
            <= e.get("depart", e["in"])
            < e["land"]
            <= e.get("hold_until", e["land"])
            <= e["out"],
            "hold a dated actor before departure or after arrival, inside its own cue",
        )
    if e.get("pulse_on_stop"):
        require(
            e.get("dated_source") and e["style"] == "gold" and e["land"] + 0.5 <= e["out"],
            "stop pulse needs a sourced gold route with a held end",
        )
    if e["style"] == "street":
        require(
            e.get("dated_source") and not e.get("asset") and not e.get("water"),
            "street needs a dated land alignment",
        )
    if "withdraw" in e:
        start, end, position = e["withdraw"]
        require(
            e.get("transport") == "army"
            and e.get("asset")
            and e.get("dated_source")
            and e["land"] < start < end <= e.get("hold_until", 0)
            and 0 < position < 1,
            "withdraw a visible army after a hold on a documented approach",
        )


def trace_surface(region, route, e, index):
    # Measure the actual interpolated curve, including bends between waypoints.
    kind = e.get("transport")
    expected = (
        "land"
        if e["style"] == "portage"
        else "water"
        if kind == "ship" or e.get("water") or e.get("harbour_chain")
        else "land"
        if kind or e["style"] == "campaign"
        else e.get("surface", "land")
    )
    require(expected in ("land", "water", "connection"), "unknown route surface")
    if "surface" in e:
        require(expected == e["surface"], "route contradicts transport")
    if expected == "connection":
        require(
            e.get("dated_source") and e.get("connection_reason") and e["style"] == "diplomacy",
            "symbolic link needs evidence; do not use for travel",
        )
    length = np.linalg.norm(np.diff(route, axis=0), axis=-1).sum() * region.width / 3072.0
    # Check between mover positions too. A short crossing through a headland can
    # disappear in an aggregate percentage on a Mediterranean-scale route.
    if expected == "water":
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=-1))]
        count = max(
            len(route),
            min(65537, 1 + int(np.ceil(dist[-1] * 2 * getattr(region, "detail_factor", 1)))),
        )
        route = np.column_stack(
            [np.interp(np.linspace(0, dist[-1], count), dist, x) for x in route.T]
        )
    coast = getZ(region.coast, route)
    river = getZ(region.river, route) > 0.5 if expected == "land" else np.zeros(len(route), bool)
    tolerance = np.full_like(coast, 2.25)
    if hasattr(region, "detail_coast"):
        uv = (route - region.detail_center) * region.detail_factor
        take = np.max(np.abs(uv), axis=1) < 1020
        coast[take] = getZ(region.detail_coast, uv[take])
        if expected == "land":
            river[take] = getZ(region.detail_river, uv[take]) > 0.5
        tolerance[take] /= region.detail_factor
    wrong = (coast if expected == "water" else -coast) > tolerance
    # A quay can be inland. Only excuse the contiguous run from an actual
    # endpoint, never a separate island near the start or end of the voyage.
    margin = min(int(0.03 * len(route)), int(12 * (len(route) - 1) / max(0.001, length)))
    for side in (wrong, wrong[::-1]):
        if side[0]:
            side[: min(margin, int(np.argmax(~side)))] = False
    crossings = int(np.count_nonzero(wrong & river))
    # Retain long travel along a river as an error even for a land route.
    for a, b in np.flatnonzero(np.diff(np.r_[False, wrong & river, False])).reshape(-1, 2):
        if b - a < 8:
            wrong[a:b] = False
    runs = np.diff(np.where(np.r_[True, ~wrong, True])[0]) - 1
    fraction = float(wrong.mean())
    spans = np.flatnonzero(np.diff(np.r_[False, wrong, False])).reshape(-1, 2)
    locations = [
        (region.origin + route[(a + b - 1) // 2] / region.scale).round(4).tolist()
        for a, b in spans[:12]
    ]
    return dict(
        layer=index,
        surface=expected,
        samples=len(route),
        wrong_fraction=round(fraction, 5),
        crossing_ll=locations,
        river_samples=crossings,
        longest_km=round(float(runs.max() * length / (len(route) - 1)), 3),
        incompatible=bool(
            expected != "connection"
            and (wrong.any() if expected == "water" else fraction > 0.065 or runs.max() >= 22)
        ),
    )


def configure(path, out):
    global cinema
    global spec, region, source, files, lens, world, lease, cache, metrics
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    source = project_file(str(path))
    files = {}
    world = {}
    require(spec["format"] in ("9:16", "16:9"), "native aspect required")
    canvas = np.array([1080, 1920]) if spec["format"] == "9:16" else np.array([1920, 1080])
    fps = spec["fps"]
    duration = spec["seconds"]
    count = round(duration * fps)
    require(
        fps in (30, 60) and 1.5 <= duration <= 90 and abs(count - duration * fps) < 0.01,
        "whole frames, 30/60fps",
    )
    require(
        spec["lang"] in ("ru", "en", "de")
        and 0 <= spec["vegetation"] <= 1
        and 0 < spec["clouds"] <= 1.5,
        "explicit language, vegetation and weather",
    )
    require(
        spec.get("era")
        and spec.get("source")
        and spec.get("rights") in ("verified", "demo")
        and spec.get("focus"),
        "era, purpose, dated source and rights required",
    )
    if "spatial" in spec:
        from atlas_spatial import validate_detail

        validate_detail(spec["spatial"])
        require(
            spec["spatial"]["level"] == "terrain" and "probe" in spec and duration <= 90,
            "terrain probe required",
        )
    require(0 <= spec["snow_m"] <= 100000 and 0 < spec.get("relief", 0.1) <= 4, "relief/snow range")
    region = Region(spec)
    opt = spec.get("cinema", {})
    require(isinstance(opt, dict) and set(opt) <= {"flight"}, "only flights are supported on maps")
    cinema = {}
    keys = np.array(spec["camera"], dtype=float)
    require(
        keys[0, 0] == 0
        and keys[-1, 0] >= duration
        and keys.shape[1] == 6
        and np.all(np.diff(keys[:, 0]) > 0),
        "cover duration, increasing [t,lon,lat,width km,tilt,yaw]",
    )
    keys[:, 1:3] = region.xy(keys[:, 1:3])
    keys[:, 3] *= region.scale[1] / 111.195
    require(
        np.max(np.abs(keys[:, 1:3])) < 1536
        and np.min(keys[:, 3]) >= 70
        and np.max(keys[:, 3]) < 3072
        and np.all((keys[:, 4] >= 1) & (keys[:, 4] <= 61)),
        "camera outside focal range",
    )
    lens = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)
    for t in np.linspace(0, duration, max(8, round(duration * 6))):
        x, y, w, pitch, yaw = lens(t)
        ratio = canvas[1] / canvas[0]
        d = math.tan(radians(26.5)) * min(1.0, 1.0 / ratio)
        for rx in [-1, 1]:
            for ry in [-1, 1]:
                z = cos(radians(pitch)) - ry * d * ratio * sin(radians(pitch))
                require(z > 0.04, "camera reaches horizon")
                step = w / 2 * np.array([rx * cos(radians(pitch)), ry * ratio]) / z
                a = radians(yaw)
                point = np.array([x, y]) + np.array([[cos(a), -sin(a)], [sin(a), cos(a)]]) @ step
                require(np.max(np.abs(point)) < 1525, "widen width_km to include far corners")

    def include(name):
        p = project_file(name)
        files[p.relative_to(repo).as_posix()] = digest(p)

    include(str(path))
    for k, item in spec.get("assets", {}).items():
        require(
            item["rights"] == "verified" and item["source"] and item.get("license"),
            "art provenance " + k,
        )
        include(item["path"])
    times = [0.0, duration]
    for i, e in enumerate(spec["layers"]):
        kind = e["kind"]
        if kind in ("label", "date", "measure", "portrait", "city", "evidence", "icon"):
            require(("ll" in e) != ("screen" in e), "choose one position")
            if "ll" in e:
                require(np.max(np.abs(region.xy(e["ll"]))) < 1536, "location outside terrain")
        if kind in ("city", "portrait", "icon", "evidence"):
            require(e.get("asset"), "missing art")
        if kind == "date":
            require(e.get("text", "").strip() and spec["era"] in e["text"], "show era in date")
            if "period_ticks" in e:
                require(
                    type(e["period_ticks"]) is int
                    and 2 <= e["period_ticks"] <= 12
                    and e.get("dated_source")
                    and "next_date" not in e,
                    "show a single sourced time range above the scale",
                )
            if "next_date" in e:
                nxt = e["next_date"]
                require(
                    nxt["text"].strip()
                    and nxt.get("dated_source")
                    and e["in"] + 1.4 <= nxt["at"] <= e["out"] - 1.4,
                    "dated transition needs evidence and reading time",
                )
                times.append(nxt["at"])
        if kind == "route":
            if e.get("harbour_chain"):
                require(
                    len(e["path"]) == 2 and not e.get("asset") and e.get("dated_source"),
                    "harbour chain requires two anchor points and a dated source",
                )
            if "break" in e:
                require(
                    not e.get("harbour_chain")
                    and not e.get("asset")
                    and (e["style"] in ("gold", "diplomacy") or route_mode(e) == 4)
                    and e.get("dated_source")
                    and e["land"] <= e["break"] <= e["out"] - 0.8
                    and 0.12 < e.get("split_at", 0.5) < 0.88,
                    "break a completed, dated static lane inside its course",
                )
                times.append(e["break"])
            if e.get("front"):
                require(
                    e["style"] == "campaign" and e.get("dated_source"), "dated campaign required"
                )
            if "mover_until" in e:
                require(
                    e.get("asset") and e["in"] < e["mover_until"] <= e["land"], "invalid mover exit"
                )
            require(
                (e.get("transport") is None) == (e.get("asset") is None),
                "set both asset and transport",
            )
            require(np.max(np.abs(region.xy(e["path"]))) < 1536, "route outside terrain")
        require(
            kind
            in (
                "realm",
                "label",
                "city",
                "route",
                "portrait",
                "evidence",
                "link",
                "icon",
                "measure",
                "date",
            ),
            "unsupported event " + kind,
        )
        require(
            0 <= e["in"] < e["out"] <= duration and e["cue"].strip(),
            "out-of-range or unmotivated layer",
        )
        require("asset" not in e or e["asset"] in spec.get("assets", {}), "unknown art")
        if kind in ("label", "date", "measure", "portrait", "city", "evidence"):
            require(e["out"] - e["in"] >= 1.4 and e.get("size", 44) >= 32, "reading time or size")
        times.append(e["in"])
        if kind == "route":
            require(
                e["style"] in ("gold", "portage", "campaign", "diplomacy", "wall", "street")
                and e["in"] < e["land"] <= e["out"],
                "route landing",
            )
            route_timing(e)
            if e["style"] == "wall":
                require(
                    e.get("dated_source")
                    and not e.get("asset")
                    and not e.get("water")
                    and not e.get("harbour_chain"),
                    "a fortification needs its own sourced alignment on land",
                )
            require(
                len(e["path"]) >= 2 and e.get("transport") in (None, "ship", "envoy", "army"),
                "route geometry / mover",
            )
            require(np.max(np.ptp(region.xy(e["path"]), axis=0)) > 0.01, "route endpoints coincide")
            route = even(region.xy(e["path"]), 540, 1.4)
            distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
            world[i] = np.array(
                [np.interp(np.linspace(0, distance[-1], 540), distance, x) for x in route.T]
            ).T
            times.append(e["land"])
        if kind == "realm":
            require(
                e["slot"] in (0, 1, 2, 3)
                and e.get("meaning") in ("control", "claim", "influence", "alliance", "supply")
                and e["dated_source"]
                and e.get("rings")
                and e.get("uncertainty"),
                "dated historical state required",
            )
            if "wipe" in e:
                w = e["wipe"]
                require(
                    len(w) == 5
                    and w[0] in ("enter", "leave")
                    and e["in"] <= w[1] < w[2] <= e["out"]
                    and -180 <= w[3] < w[4] <= 180
                    and e["meaning"] != "supply",
                    "use [enter or leave, start, end, west longitude, east longitude] on a dated realm",
                )
            if "hatch" in e:
                require(
                    isinstance(e["hatch"], bool) and e["meaning"] != "supply",
                    "hatching requires a political state",
                )
            if e["meaning"] == "supply":
                require(
                    e["out"] - e["in"] >= 1.4 and all(len(r) >= 3 for r in e["rings"]),
                    "keep each sourced supply area visible for at least 1.4 seconds",
                )
        if kind == "city":
            if e.get("model") == "mesh":
                include(e["mesh"])
            if e.get("fire") or e.get("change"):
                require("capture" in e, "require dated event for a fire or change")
            if e.get("focus") or "capture" in e:
                require("ll" in e, "focus city needs geographic coordinates")
            if e.get("capture") is not None:
                require(
                    e.get("dated_source") and e["in"] < e["capture"] < e["out"],
                    "capture needs dated evidence",
                )
                times.append(e["capture"])
        if "screen" in e:
            require(
                len(e["screen"]) == 2 and all(0.035 <= v <= 0.965 for v in e["screen"]),
                "screen anchor at unsafe edge",
            )
        if kind == "link":
            require(
                all(len(e[k]) == 2 and all(0 <= v <= 1 for v in e[k]) for k in ("from", "to")),
                "bad link",
            )
            if "break" in e:
                require(e["in"] < e["break"] <= e["out"] - 0.6, "show the split before cutting")
        if kind == "portrait" and "event" in e:
            if e["event"] == "inherit":
                require(e.get("emblem") in spec.get("assets", {}), "missing crest")
            require(
                e["event"] in ("shatter", "abdicate", "inherit", "captive")
                and e["in"] < e["at"] < e["out"],
                "medallion cue",
            )
            times.append(e["at"])

    slots = [e["slot"] for e in spec["layers"] if e["kind"] == "realm"]
    require(len(slots) == len(set(slots)), "one geographic state per slot, group its rings")

    require(
        any(
            e["kind"]
            in ("realm", "route", "evidence", "measure", "link", "city", "portrait", "icon")
            for e in spec["layers"]
        ),
        "date without event",
    )

    direction = np.array(spec["sun"], float)
    require(
        direction[2] > 0 and np.linalg.norm(direction[:2]) > 0.01,
        "sun needs a direction above horizon",
    )
    lease = tempfile.TemporaryDirectory(prefix="earth-", dir=repo / "cache")
    cache = Path(lease.name)
    metrics = region.make(spec, cache)
    if "flight" in opt:
        from direction import verify_flight

        cinema["flight"] = verify_flight(spec, files)
    if "spatial" in spec:
        from survey import terrain

        cinema["terrain"] = terrain(region, world, spec)
    metrics["routes"] = [
        trace_surface(region, points, spec["layers"][i], i) for i, points in world.items()
    ]
    if metrics.get("closeup") or world:
        print("Atlas lens and route checks", json.dumps(metrics, ensure_ascii=True), flush=True)
    if spec.get("route_preflight") and not c.args.frame:
        require(
            not any(r["incompatible"] for r in metrics["routes"]), "route crosses the wrong surface"
        )
    for tile in region.tiles:
        include(str(tile))
    for topic in ("land", "lakes", "rivers_lake_centerlines"):
        if not spec.get("map_data") and (
            topic != "rivers_lake_centerlines" or spec.get("rivers", True)
        ):
            include(str(geo / "ne" / ("ne_10m_" + topic + ".geojson")))
    return cache, canvas, fps, count, metrics["snowLine"], spec["clouds"], norm(direction)


def observe_terrain():
    global proof
    from spatial_gl import observe

    probe = spec["probe"]
    coords = region.xy(probe["points"])
    require(
        coords.shape == (3, 2) and np.max(np.abs(coords)) < 1536, "three terrain lon/lat anchors"
    )
    points = np.c_[coords, np.maximum(0.1, getZ(c.hmap, coords)) + 1.5]
    track = None
    if spec["spatial"]["reason"] in ("grade", "detour"):
        i = probe["route_layer"]
        require(
            isinstance(i, int) and i in world and spec["layers"][i]["kind"] == "route",
            "identify a route layer",
        )
        # Verify the original DEM before art direction, relief exaggeration or sea shading.
        xy = world[i]
        track = np.c_[xy, getZ(region.elevation, xy)]
        require(np.ptp(track[:, 2]) > 2.0, "no meaningful grade in the source DEM")
        require(
            np.max(np.min(np.linalg.norm(coords[:, None] - xy, axis=2), axis=1)) < 10,
            "anchors must track the route",
        )
    proof = observe(spec, c.motion, c.scene, points, track)
    proof["dem"] = files[region.tiles[0].relative_to(repo).as_posix()]
    proof["tile_count"] = len(region.tiles)
    if track is not None:
        proof["relief_m"] = float(np.ptp(track[:, 2]))


def receipt():
    return dict(
        scene=source.relative_to(repo).as_posix(),
        inputs=files,
        metrics=metrics,
        **({"cinema": cinema} if cinema else {}),
        lang=spec["lang"],
        **({"spatial": proof} if "spatial" in spec else {}),
        focus=spec["focus"],
        events=[e["kind"] for e in spec["layers"]],
        era=spec["era"],
        code={
            p.name: digest(p)
            for p in home.iterdir()
            if p.suffix in (".glsl", ".py")
            and ("spatial" in spec or not p.name.startswith(("world", "spatial_gl")))
        },
        surfaces=digest(home / "materials/sources.json"),
    )


def camera(t):
    return lens(t)


def assets():
    for k, a in spec.get("assets", {}).items():
        with Image.open(project_file(a["path"])) as im:
            pixels = np.ascontiguousarray(np.array(im.convert("RGBA"))[::-1])
        art.register(k, pixels, a.get("base") == "integrated")
        art.imgs[k] = tex(pixels.shape[1], pixels.shape[0], g.GL_RGBA8, pixels, g.GL_RGBA, mip=True)
        art.imgs["ar_" + k] = pixels.shape[0] / pixels.shape[1]
    if art.imgs:
        bind(6, next(iter(art.imgs.values())))
    validate_focus()


def validate_focus():
    # Project actual lens and terrain, including portrait framing. Routes may enter at the edge,
    # but their arrival and the important change must remain visible.
    for i, e in enumerate(spec["layers"]):
        if e["kind"] not in ("city", "portrait", "evidence", "icon", "route"):
            continue
        point = None
        if e["kind"] == "route":
            moment = e["land"]
            point = world[i][-1]
        else:
            moment = e.get("at", e.get("capture", (e["in"] + e["out"]) / 2))
        c.motion(moment)
        anchor = (
            pos(e)
            if point is None
            else c.project(point, 0.0 if e.get("transport") == "ship" and not overland(e) else None)
        )
        margin = min(64.0, float(e.get("size", 48)) * 0.25)
        require(
            np.min(anchor) > margin and np.min(c.canvas - anchor) > margin,
            f"stage {e['kind']} inside frame at {moment:.2f}s",
        )
    c.motion(0)


def pos(e):
    q = np.array(e["screen"]) * c.canvas if "screen" in e else c.project(region.xy(e["ll"]))
    return q + np.asarray(e.get("offset", [0.0, 0.0]))


def overland(layer):
    return layer.get("style") == "portage"


def params(t):
    boat, head = [-5000.0, -5000.0], [1.0, 0.0]
    regions = [0.0, 0.0]
    fire = after = 0.0
    capital = [-4000.0, -4000.0]
    for i, e in enumerate(spec["layers"]):
        if not e["in"] <= t < e["out"]:
            continue
        if e["kind"] == "realm" and e["slot"] < 2:
            regions[e["slot"]] = opacity(e, t)
        if e["kind"] == "city" and ("capture" in e or e.get("focus")):
            capital = region.xy(e["ll"])
            if "capture" in e:
                fire = (
                    sm(e["capture"], e["capture"] + 0.47, t) * opacity(e, t)
                    if e.get("fire")
                    else 0.0
                )
                if e.get("change"):
                    after = sm(e["capture"], e["capture"] + 1.86, t)
        if e.get("transport") == "ship" and not overland(e) and t < e["land"]:
            progress = travel(e, t)
            boat = c.at(world[i], progress)
            head = norm(
                c.at(world[i], min(1, progress + 0.03)) - c.at(world[i], max(0, progress - 0.03))
            )
    return boat, head, *regions, after, fire, 0.0, capital


def supply_masks():
    flags = [0.0] * 4
    for e in spec["layers"]:
        if e["kind"] == "realm" and e["meaning"] == "supply":
            flags[e["slot"]] = 1.0
    return flags


def realm_marks(layers, t, projection):
    """Anchor a shared wipe to the historical ground, independent of the camera."""
    hatch = [0.0] * 4
    axis = [0.0] * 4
    sign = [0.0] * 4
    for obj in layers:
        if obj["kind"] != "realm":
            continue
        i = obj["slot"]
        hatch[i] = float(obj.get("hatch", False))
        if "wipe" in obj:
            mode, a, b, west, east = obj["wipe"]
            q = sm(a, b, t)
            axis[i] = projection.xy([west + (east - west) * q, 0])[0]
            sign[i] = 1.0 if mode == "enter" else -1.0
    return hatch, axis, sign


def extra_realms(t):
    values = [0.0, 0.0]
    for e in spec["layers"]:
        if e["kind"] == "realm" and e["slot"] >= 2 and e["in"] <= t < e["out"]:
            values[e["slot"] - 2] = opacity(e, t)
    return values


def opacity(e, t):
    if e.get("cut"):
        return float(e["in"] <= t < e["out"])
    return (1 if e["in"] == 0 else sm(e["in"], e["in"] + 0.31, t)) * (
        1 if e["out"] == spec["seconds"] else sm(e["out"], e["out"] - 0.28, t)
    )


def text_bounds(text, q, w, h):
    half = np.array([max(0.0, w) * 0.5, max(0.0, h) * 0.5])
    lo, hi = q - half, q + half
    if not c.args.frame:
        require(
            np.min(lo) >= 10 and np.min(c.canvas - hi) >= 10,
            f"{c.timer:.2f}s cropped label: {text}",
        )
        for first, left, right in labels:
            require(
                not np.all(np.minimum(right, hi) - np.maximum(left, lo) > 2),
                f"{c.timer:.2f}s overlapping labels: {text} / {first}",
            )
    labels.append((text, lo, hi))


labels = []


def attention(t):
    # Keep simultaneous actors lit together. The mask never covers type or artwork.
    selected = []
    for i, e in enumerate(spec["layers"]):
        if not presentation.emphasis(e) or not e["in"] <= t < e["out"]:
            continue
        power = sm(e["in"], e["in"] + 0.45, t) * sm(e["out"], e["out"] - 0.44, t)
        if power < 0.01:
            continue
        if e["kind"] == "route":
            progress = sm(e["in"], e["land"], t)
            if "break" in e:
                # Lead the eye to the interruption itself, not the far end of the line.
                progress = mix(
                    progress, e.get("split_at", 0.5), sm(e["break"] - 0.38, e["break"], t)
                )
            point = c.at(world[i], progress)
            q = c.project(point, 0.0 if e.get("transport") == "ship" and not overland(e) else None)
        else:
            q = pos(e)
        if not np.all((q >= 0) & (q <= c.canvas)):
            continue
        selected.append((q, power))
        if power > 0.45:
            metrics.setdefault("presentation", {}).setdefault("focus", {})[str(i)] = True
    if selected:
        points, weights = zip(*selected)
        center = np.average(points, axis=0, weights=weights)
        radius = (
            min(c.canvas)
            + max(np.linalg.norm(p - center) * min(1, w * 2) for p, w in selected) * 1.6
        )
        art.draw(
            14,
            center,
            2 * c.canvas[0],
            2 * c.canvas[1],
            0.43 * max(weights),
            col=(0.012, 0.03, 0.048),
            amt=radius,
        )


def route_mode(e):
    # An army travels, a front marks a position. Older scenes only set front.
    if (
        e["style"] == "campaign"
        and not e.get("asset")
        and (e.get("front") or e.get("represents") in ("front", "boundary"))
    ):
        return 4
    if e["style"] == "street" and e.get("minor"):
        return 8
    if e["style"] == "diplomacy" and e.get("surface") == "connection" and e.get("union"):
        return 0
    return {"gold": 0, "portage": 1, "campaign": 2, "diplomacy": 3, "wall": 5, "street": 7}[
        e["style"]
    ]


def decorate(t):
    labels.clear()
    attention(t)
    # Keep painter order within each pass. All tracks go under movers, sites and captions.
    movers = []
    for i, e in sorted(enumerate(spec["layers"]), key=lambda pair: pair[1]["kind"] != "route"):
        if e["kind"] != "route" and movers:
            for args in movers:
                art.mover(*args)
            movers.clear()
        op = opacity(e, t)
        if op <= 0.003:
            continue
        k = e["kind"]
        size = e.get("size", 48)
        key = e.get("asset")
        if k == "realm":
            continue
        if k == "route":
            progress = travel(e, t)
            mode = route_mode(e)
            if mode == 5 and e.get("lines") == 2:
                mode = 6
            is_boat = e.get("transport") == "ship"
            if e.get("harbour_chain"):
                a, b = c.project(world[i][[0, -1]], 0.0)
                dx, dy = b - a
                art.draw(
                    12,
                    (a + b) * 0.5,
                    math.hypot(dx, dy) * 1.20,
                    size,
                    op,
                    amt=progress,
                    rot=math.atan2(dy, dx),
                )
                continue
            if "break" in e and t > e["break"]:
                split = sm(e["break"], e["break"] + 0.68, t)
                pivot = e.get("split_at", 0.5)
                flat = e.get("water", False)
                art.trail(world[i], pivot - 0.105 * split, op, mode, flat=flat)
                art.trail(world[i][::-1], 1.0 - pivot - 0.105 * split, op, mode, flat=flat)
                if mode == 4 and split > 0.95 and op > 0.45:
                    metrics.setdefault("presentation", {}).setdefault("openings", {})[str(i)] = (
                        pivot
                    )
                continue
            contact = None
            if key:
                exit_at = e.get("hold_until", e.get("mover_until", e["land"]))
                visibility = sm(exit_at + 0.4, exit_at, t)
                a = visibility * op
                q = c.project(
                    c.at(world[i], progress), 0.0 if is_boat and not overland(e) else None
                )
                anchor = q + np.asarray(e.get("offset", [0.0, 0.0]))
                if visibility > 0:
                    contact = mix(q, art.contact_point(key, anchor, size, is_boat), visibility)
                if is_boat and e.get("escort"):
                    for lag in (0.09, 0.18):
                        if progress > lag:
                            pos2 = c.project(c.at(world[i], progress - lag), 0.0)
                            movers.append(
                                (key, pos2, 0.72 * size, a * sm(lag, lag + 0.06, progress), True)
                            )
                movers.append((key, anchor, size, a, is_boat, e.get("contrast", False)))
            # Keep completed lines through a match cut. A besieger's red
            # position uses the same segment union as the defensive front.
            draw_mode = 9 if mode == 4 and e.get("side") == "attack" else mode
            end = art.trail(
                world[i],
                1.0 if mode in (7, 8) or (mode == 4 and e.get("established")) else progress,
                op,
                draw_mode,
                flat=(is_boat or e.get("water", False)) and not overland(e),
                contact=contact,
                stop=e["land"] if e.get("pulse_on_stop") else None,
                defence=e.get("side") == "defence",
            )
            if mode == 4 and end is not None and op > 0.45:
                metrics.setdefault("presentation", {}).setdefault("fronts", {})[str(i)] = "line"
            if e.get("pulse_on_stop") and end is not None and 0 <= t - e["land"] < 0.5:
                # Light the actual street corner once. Do not cover it with a map marker.
                pulse = sin(pi * (t - e["land"]) * 2)
                art.halo(end, 214, 164, op * 0.86 * pulse, (1.0, 0.51, 0.115))
            if key and visibility > 0.99 and op > 0.5 and end is not None:
                # The actual submitted line endpoint must land in the opaque sprite.
                center, angle = art.mover_pose(anchor, size, is_boat)
                ux, uy = end - center
                uv = (
                    (ux * cos(angle) + uy * sin(angle)) / size + 0.5,
                    (uy * cos(angle) - ux * sin(angle)) / size + 0.5,
                )
                alpha = art.hulls[key]
                x, y = [int(u * n) for u, n in zip(uv, alpha.shape[::-1])]
                hit = 0 <= x < alpha.shape[1] and 0 <= y < alpha.shape[0] and alpha[y, x] >= 160
                log = metrics.setdefault("contact", {}).setdefault(
                    str(i), dict(samples=0, misses=0)
                )
                log["samples"] += 1
                log["misses"] += int(not hit)
                require(hit, f"trail detached from actor {key} at {t:.3f}")
            continue
        if k == "link":
            a, b = np.array(e["from"]) * c.canvas, np.array(e["to"]) * c.canvas
            q = sm(e["in"], e["in"] + 0.53, t)
            split = sm(e["break"], e["break"] + 0.6, t) if "break" in e else 0.0
            for j in range(24):
                if j / 24 <= q and abs(j - 11.5) >= split * 12:
                    art.draw(8, mix(a, b, (j + 0.5) / 24), 11, 9, op, col=art.gold, rot=0.8)
            continue
        p = pos(e)
        if k == "city":
            fire = sm(e["capture"], e["capture"] + 0.54, t) if e.get("fire") else 0.0
            choice = e.get("model", "plate")
            art.citadel(
                key,
                p,
                size,
                op,
                fire,
                e.get("text"),
                model=e["mesh"] if choice == "mesh" else choice == "timber",
            )
        elif k == "portrait":
            d = sm(e.get("at", 1e6), e.get("at", 1e6) + 0.82, t)
            if e.get("event") == "abdicate":
                p[1] -= d * d * size * 2
                op *= 1.0 - d
            art.person(
                key,
                p,
                size,
                op,
                e.get("text", ""),
                e.get("role", ""),
                d if e.get("event") == "shatter" else 0,
            )
            if e.get("event") == "inherit":
                art.draw(
                    0,
                    p + [0, (0.58 + 0.9 * (1 - d)) * size],
                    0.65 * size,
                    0.38 * size,
                    op * d,
                    art.imgs[e["emblem"]],
                )
            if e.get("event") == "captive":
                for j in range(-2, 3):
                    art.draw(
                        11,
                        p + [0.16 * size * j, (1 - d) * size],
                        0.043 * size,
                        0.8 * size,
                        d * op,
                        col=(0.13, 0.14, 0.15),
                    )
        elif k in ("icon", "evidence"):
            if k == "evidence" and e.get("isolate"):
                art.draw(11, c.canvas * 0.5, *c.canvas, op, col=(0.046, 0.058, 0.081))
            art.draw(0, p, size, size * art.imgs["ar_" + key], op, art.imgs[key])
        elif k == "measure":
            count = round(e["value"] * sm(e["in"], e["out"] - 0.82, t))
            art.label(f"{count} {e['unit']}", p, size, op, "small", art.gold)
        else:
            nxt = e.get("next_date")
            text = nxt["text"] if k == "date" and nxt and t >= nxt["at"] else e["text"]
            if presentation.region_label(e):
                bend, rot = presentation.bend(e), presentation.tilt(e)
                art.label(
                    text,
                    p,
                    size,
                    op,
                    e.get("font", "title"),
                    art.milk,
                    spacing=size * 0.055,
                    rot=rot,
                    bend=bend,
                )
                if op > 0.72:
                    metrics.setdefault("presentation", {}).setdefault("arcs", {})[str(i)] = [
                        bend,
                        rot,
                    ]
            else:
                art.label(
                    text,
                    p,
                    size,
                    op,
                    "small" if k == "date" else e.get("font", "title"),
                    art.gold if k == "date" else art.milk,
                )
                if k == "date" and "period_ticks" in e:
                    # Keep both endpoints readable for the entire cue, even on a short overview.
                    n = e["period_ticks"]
                    f = min(1.0, (t - e["in"]) / (e["out"] - e["in"] - 0.3))
                    width = size * 4.4
                    x, y = p - [width / 2, size * 0.83]
                    art.rule((x + width / 2, y), width, op * 0.42)
                    for j in range(n + 1):
                        art.rule(
                            (x + j * width / n, y), 12, op * (1 if j <= f * n else 0.5), pi * 0.5
                        )
                    if f > 0:
                        art.rule((x + width * f * 0.5, y), width * f, op)
