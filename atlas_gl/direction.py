"""Resolve immutable site revisions and match three separate lenses to one destination."""

import hashlib
import json

import numpy as np
from atlas_spatial import check_world, need, validate_detail
from contracts import ROOT, project_file
from spatial_gl import sample_path

LIBRARY = ROOT / "assets/atlas_sites"


def read(path):
    return json.loads(project_file(path).read_text(encoding="utf-8-sig"))


def revision(path):
    return hashlib.sha256(project_file(path).read_bytes()).hexdigest()


def find(query, year=None):
    key = query.casefold().strip()
    need(key, "empty search")
    for path in [ROOT / "examples/village/site.json", *sorted(LIBRARY.glob("*/site.json"))]:
        m = read(path)
        if not any(key in s.casefold() for s in [m["site"], *m.get("aliases", [])]):
            continue
        if year is not None:
            if "snapshots" in m:
                if year not in m["snapshots"]:
                    continue
            elif "years" not in m or not m["years"][0] <= year <= m["years"][1]:
                continue
        yield dict(
            site=m["site"],
            era=m["era"],
            precision=m["precision"],
            rights=m["rights"],
            path=path.relative_to(ROOT).as_posix(),
            source=m["source"],
            revision=revision(path),
        )


def resolve(spec):
    detail = spec["spatial"]
    validate_detail(detail)
    need(detail["level"] == "diorama", "select a diorama")
    path = project_file(spec.get("world", LIBRARY / detail["site"] / "site.json"))
    name = path.relative_to(ROOT).as_posix()
    m = read(path)
    check_world(m, dict(spec, world=name), spec["rights"] == "demo")
    return name, revision(path), m


def verify_flight(spec, files):
    flight = spec["cinema"]["flight"]
    site = project_file(flight["site"])
    m = read(site)
    level = 2 if "world" in spec else int("spatial" in spec)
    digest = revision(site)
    need(
        flight["index"] == level
        and m["anchor"] == flight["anchor"]
        and m["rights"] == spec["rights"]
        and m["era"] == spec["era"]
        and digest == flight["revision"]
        and (level != 2 or project_file(spec["world"]) == site)
        and ("spatial" not in spec or spec["spatial"]["site"] == m["site"]),
        "flight destination changed",
    )
    files[site.relative_to(ROOT).as_posix()] = digest
    return flight


def zoom(spec, start, end, yaw0, yaw1, target):
    need(1.5 <= spec["seconds"] <= 90 and start > end > 0, "flight span")
    portrait = spec["format"] == "9:16"
    if spec.get("map_data"):
        # Bundled tiles have a fixed footprint. Leave their georeferencing untouched.
        start = min(start, spec["width_km"] * (0.26 if portrait else 0.45))
        end = min(end, start * 0.24)
    else:
        spec["origin"] = target
        spec["width_km"] = max(6.0, start * (2.85 if portrait else 1.7))
    need(end / spec["width_km"] >= 70 / 3072, "split zoom into more authored scales")

    def center(u):
        # A cropped elevation grid may be narrower than the approach. Track its
        # three authored witnesses, then settle on the shared destination.
        probe = spec.get("probe")
        if not (spec.get("map_data") and probe):
            return target
        t = u * spec["seconds"]
        pts = np.asarray([*probe["points"], target], float)
        return [np.interp(t, [*probe["times"], spec["seconds"]], axis) for axis in pts.T]

    spec["camera"] = [
        [
            spec["seconds"] * u,
            *center(u),
            start * (end / start) ** u,
            (9 + 14 * u if portrait else 15 + 19 * u),
            yaw0 + (yaw1 - yaw0) * u,
        ]
        for u in np.linspace(0, 1, 13)
    ]


def fly(shots):
    """Match the map bearing to the first ground tangent. A shot boundary is an explicit cut."""
    wide, relief, street = shots
    need(
        "spatial" not in wide
        and "world" not in wide
        and relief["spatial"]["level"] == "terrain"
        and street["spatial"]["level"] == "diorama"
        and relief["spatial"]["site"] == street["spatial"]["site"],
        "expected O, T, D at one site",
    )
    need(
        all(
            all(row[k] == street[k] for k in ("format", "lang", "rights", "era", "fps"))
            for row in shots
        ),
        "keep era, rights and native timing in the same edition",
    )
    path, revision, m = resolve(street)
    street["world"] = path
    target = m["anchor"]
    need(
        len(target) == 2
        and -180 <= target[0] <= 180
        and abs(target[1]) < 80
        and m.get("anchor_source"),
        "site anchor",
    )
    route = next((e for e in street["layers"] if e["kind"] == "route"), None)
    need(route, "street flight needs a 3D route")
    track = sample_path(np.load(project_file(route["path3d"]), allow_pickle=False))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
    a, b = m["approach_m"]
    need(0 <= a < b <= run[-1] and b - a >= 15, "choose a traversable camera segment")

    def at(x):
        return np.array([np.interp(x, run, v) for v in track.T])

    x, y, _ = at(a + 6) - at(a)
    yaw = float(np.degrees(np.arctan2(-x, y)))
    native = street["format"] == "9:16"
    zoom(wide, 2800, 185, 0, yaw * 0.28, target)
    zoom(relief, 75, 5.3, yaw * 0.28, yaw, target)
    keys = []
    for u in np.linspace(0, 1, 41):
        s = a + (b - a) * u
        eye = at(s)
        facing = at(s + 5) - at(s - 5)
        facing[2] = 0
        need(np.linalg.norm(facing) > 1e-6, "street flight needs a horizontal direction")
        facing /= np.linalg.norm(facing)
        # Separate approach and street elevations keep the lens clear of the lintel.
        eye[2] += m.get("eye_m", 2.5) + (45 if native else 37) * max(0.0, 1 - u / 0.63) ** 2
        aim = at(s + min(33.0, 0.21 * (b - a)))
        aim[2] += m.get("aim_m", 1.65)
        if np.linalg.norm(aim[:2] - eye[:2]) < 5:
            aim = eye + facing * 12
        keys.append([u * street["seconds"], *eye, *aim])
    street["camera"] = keys
    for i, scene in enumerate(shots):
        need(scene.get("source") and 1.5 <= scene["seconds"] <= 90, "one sourced beat per scale")
        scene.setdefault("cinema", {})["flight"] = dict(
            index=i, site=path, revision=revision, anchor=target, bearing=yaw
        )
    return shots


def compile_scenes(paths, folder):
    """Write new specs without altering inputs or replacing a previous cut."""
    rows = [read(p.resolve()) for p in paths]
    output = folder.resolve()
    need(output.is_relative_to(ROOT / "output"), "use a new folder under output/")
    names = ["wide", "terrain", "street"] if len(rows) == 3 else ["bound"]
    if len(rows) == 3:
        fly(rows)
    else:
        scene = rows[0]
        scene["world"], digest, _ = resolve(scene)
        scene.setdefault("cinema", {})["revision"] = digest
    payloads = [json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False) + "\n" for r in rows]
    output.mkdir(parents=True, exist_ok=False)
    for name, payload in zip(names, payloads):
        dest = output / (name + ".json")
        dest.write_text(payload, encoding="utf-8")
        print(dest.relative_to(ROOT))
