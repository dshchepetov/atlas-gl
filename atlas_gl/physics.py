"""Fixed-step SI scenes. Only the driver changes between the two runs."""

import json
import tempfile
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from atlas_spatial import need as require
from contracts import ROOT

VERSION = "0.2.1"
KINDS = ("cascade", "spill")


def engine():
    try:
        require(version("physika") == VERSION, "use physika==0.2.1 for impact scenes")
        import physika
        from physika.scene import Writer, solve
    except (ImportError, PackageNotFoundError) as exc:
        raise RuntimeError(
            "Impact scenes need an optional dependency: python -m pip install physika==0.2.1"
        ) from exc
    return physika, Writer, solve


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def model(spec, fps, miss=False):
    """Rebuild the same rigid scene for the impact and its offset control."""
    pk, _, _ = engine()
    s = pk.Scene(fps=fps, substeps=12, iterations=24)
    shift = np.asarray(spec["miss_offset"], float)
    require(
        shift.shape == (3,) and np.isfinite(shift).all() and np.linalg.norm(shift) > 0.001,
        "supply a genuine miss offset in metres",
    )
    require(
        spec["kind"] in KINDS and 2 <= len(spec["bodies"]) <= 512,
        "unsupported effect or body count",
    )
    lookup = {}
    for row in spec["bodies"]:
        args = dict(row)
        name = args.pop("name")
        driver = name == spec["driver"]
        require(
            "fracture" not in args and "track" not in args,
            "use separate rigid bodies and a dynamic driver",
        )
        require(not driver or not (args.get("static")), "invalid driver")
        require(("box" in args) != ("sphere" in args), "use one measured collider per body")
        if "box" in args:
            create, shape = s.box, args.pop("box")
        else:
            create, shape = s.sphere, args.pop("sphere")
        if driver and miss:
            args["position"] = np.asarray(args["position"], float) + shift
        if "material" in args:
            args["material"] = pk.Material(**args["material"])
        lookup[name] = create(name, shape, **args)
    require(
        spec["driver"] in lookup and len(lookup) == len(spec["bodies"]),
        "missing driver or duplicate body",
    )
    require(
        sum(not b.static and b.name != spec["driver"] for b in s.bodies) >= 2,
        "use the single-prop path for one receiver",
    )
    for link in spec.get("joints", []):
        attrs = dict(link)
        s.joint(attrs.pop("name"), lookup[attrs.pop("a")], lookup[attrs.pop("b")], **attrs)
    return s


def _run(s, frames, dest):
    _, Writer, solve = engine()

    def sample(track, f, parent):
        identity = (0, 0, 0, 1)
        return track[f], identity, (1, 1, 1), 1, (0, 0, 0), identity, (1, 1, 1)

    bodies = sorted(s.bodies, key=lambda b: b.name)
    joints = sorted(s.joints, key=lambda j: j.name)
    writer = Writer(s._registry, bodies, bodies, joints, s.intent(), 1, frames)
    writer.world(1, s.gravity, 1, s.stepping)
    for i, body in enumerate(bodies):
        writer.emit(body, i)
    for i, joint in enumerate(joints):
        writer.joint(joint, i, joint.kind, *joint.ends, joint.anchor, joint.settings)
    src = dest.with_suffix(".input.vsim")
    writer.write(src, sample)
    take = solve(src, dest, 4, None)
    ids = {name: key for key, (name, _, _) in take.meshes()}
    names = [b.name for b in bodies if not b.static]
    data = np.array(
        [
            [np.concatenate(p[ids[name]]) for name in names]
            for p in (take.poses(k) for k in take.ticks())
        ],
        dtype="<f4",
    )
    require(data.shape == (frames, len(names), 7) and np.isfinite(data).all(), "incomplete solve")
    return names, data


def changed(a, b):
    # 1 mm or 2 degrees, treating q and -q as the same orientation.
    return (np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) > 0.001) | (
        np.abs((a[..., 3:] * b[..., 3:]).sum(axis=-1)) < np.cos(np.deg2rad(1))
    )


def compute(spec, fps, scale):
    n = spec["frames"]
    require(
        type(n) is int and 2 <= n <= 2100 and type(spec["start"]) is int, "invalid frame window"
    )
    with tempfile.TemporaryDirectory(dir=ROOT / "cache") as tmp:
        names, hit = _run(model(spec, fps), n, Path(tmp) / "hit.vsim")
        other, miss = _run(model(spec, fps, True), n, Path(tmp) / "miss.vsim")
    require(
        names == other and spec["witness"] in names and spec["witness"] != spec["driver"],
        "name a receiving body as the witness",
    )
    i = names.index(spec["witness"])
    require(not changed(miss[:, i], miss[0, i]).any(), "witness moves in negative control")
    delta = changed(hit, miss)
    affected = [
        name for name, moved in zip(names, delta.any(axis=0)) if moved and name != spec["driver"]
    ]
    require(
        len(affected) >= 2 and spec["witness"] in affected, "no coupled response or missed witness"
    )
    first = int(np.flatnonzero(delta[:, i])[0])
    require(first > 0, "start before contact")
    if spec["kind"] == "cascade":
        require(
            any(np.flatnonzero(delta[:, names.index(name)])[0] > first for name in affected),
            "cascade needs a later receiver",
        )
    if spec["kind"] == "spill":
        payload, clearance = spec["escape"]
        require(
            payload in affected and payload != spec["witness"] and clearance > 0,
            "name escaping cargo",
        )
        j = names.index(payload)

        def distance(path):
            return np.linalg.norm(path[:, j, :3] - path[:, i, :3], axis=1)

        require(
            distance(miss).max() < clearance < distance(hit).max(),
            "no verified escape from container",
        )
    report = dict(
        solver="Physika",
        version=VERSION,
        id=spec["id"],
        kind=spec["kind"],
        fps=fps,
        scale=scale,
        objects=names,
        response=spec["start"] + first,
        affected=len(affected),
        spec=sha256(encode(spec).encode()).hexdigest(),
        hit=sha256(hit.tobytes()).hexdigest(),
        miss=sha256(miss.tobytes()).hexdigest(),
    )
    return report, hit
