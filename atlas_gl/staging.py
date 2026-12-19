"""A dated scene selects real mesh sets. Physical consequences use the pinned, replayed solver."""

import numpy as np
from atlas_spatial import need
from common import sm
from contracts import project_file
from scipy.spatial.transform import Rotation
from survey import cast, column


def impact(effect, fps, duration):
    from physics import compute

    sim = effect["solve"]
    need(
        effect.get("source") and effect.get("control") and effect.get("payoff"),
        "supply the physical change and negative control",
    )
    need(
        sim["kind"] in ("cascade", "spill")
        and 0 <= sim["start"]
        and sim["start"] + sim["frames"] <= round(duration * fps),
        "use measured rigid pieces in the shot window",
    )
    need(not any("track" in body for body in sim["bodies"]), "use a visible dynamic driver")
    proof, data = compute(sim, fps, 1.0)
    replay, again = compute(sim, fps, 1.0)
    need(replay == proof and np.array_equal(data, again), "Physika replay mismatch")
    names = proof["objects"]
    need(set(names) == set(effect["parts"]), "bind every dynamic body to a mesh")
    indices = {}
    for i, name in enumerate(names):
        indices.setdefault(effect["parts"][name], []).append(i)
    proof["replayed"] = True

    def poses(t):
        k = float(np.clip(t * fps - sim["start"], 0, len(data) - 1))
        a, b = data[int(k)], data[int(np.ceil(k))]
        f = k - int(k)
        p = a[:, :3] * (1 - f) + b[:, :3] * f
        # The nearest quaternion hemisphere avoids a long spin across equivalent q and -q.
        q = a[:, 3:] * (1 - f) + b[:, 3:] * np.where(
            (a[:, 3:] * b[:, 3:]).sum(1, keepdims=True) < 0, -f, f
        )
        matrices = np.tile(np.eye(4), (len(p), 1, 1))
        matrices[:, :3, :3] = Rotation.from_quat(q).as_matrix()
        matrices[:, :3, 3] = p
        return {key: matrices[idx] for key, idx in indices.items()}

    return poses, proof


def epochs(records, spec, parts):
    need(len(records) >= 2 and records[0]["at"] == 0, "start with an established state")
    times = [s["at"] for s in records]
    need(
        min(np.diff([*times, spec["seconds"]])) >= 1.4
        and all(abs(t * spec["fps"] - round(t * spec["fps"])) < 1e-5 for t in times),
        "hold each dated state on whole frames",
    )
    need(
        all(
            b["order"] > a["order"] and set(b["show"]) != set(a["show"])
            for a, b in zip(records, records[1:])
        ),
        "require chronological, visibly different states",
    )
    for row, end in zip(records, times[1:] + [spec["seconds"]]):
        need(
            row["source"] and row["date"] and set(row["show"]) <= parts,
            "unsourced state or missing mesh",
        )
        need(
            any(
                e["kind"] == "date"
                and e["in"] == row["at"]
                and e["out"] == end
                and row["date"] in e["text"]
                for e in spec["layers"]
            ),
            "each state needs its matching dated caption",
        )

    def select(t):
        frame_time = round(t * spec["fps"]) / spec["fps"]
        return records[max(0, int(np.searchsorted(times, frame_time, side="right")) - 1)]["show"]

    return select


class Stage:
    def __init__(self, scene, result):
        self.scene = scene
        self.spec = spec = scene.spec
        self.options = opt = spec.get("cinema", {})
        objects = scene.manifest["objects"] + scene.manifest.get("variants", [])
        need(
            all("part" not in o for o in scene.manifest["objects"])
            and all(
                o.get("part")
                and o["kind"] in ("structure", "terrain", "trees", "deck")
                and o.get("source")
                and o.get("license")
                for o in scene.manifest.get("variants", [])
            ),
            "use sourced variants separate from permanent geometry",
        )
        self.static = [o for o in objects if not o.get("part")]
        self.parts = {o["part"]: o for o in objects if o.get("part")}
        need(
            len(self.parts) + len(self.static) == len(objects)
            and all(o["kind"] != "mover" for o in self.parts.values()),
            "unique named state meshes, mover on base",
        )
        need(
            {"structure", "terrain"} <= {o["kind"] for o in self.static},
            "retain permanent ground and landmarks",
        )
        self.state = lambda t: []
        self.simulate = lambda t: {}
        self.time = None
        self.matrices = {}
        self.dynamic = set()
        records = opt.get("epochs", [])
        if records:
            if "snapshots" in scene.manifest:
                need(
                    [r["order"] for r in records] == scene.manifest["snapshots"]
                    and all(str(r["order"]) == r["date"] for r in records),
                    "use the documented survey dates",
                )
            self.state = epochs(records, spec, self.parts.keys())
            result["epochs"] = records
            self.dynamic.update(p for s in records for p in s["show"])
        if "impact" in opt:
            effect = opt["impact"]
            need(not (records or scene.route or "group" in opt), "isolate the physical consequence")
            self.simulate, result["impact"] = impact(effect, spec["fps"], spec["seconds"])
            self.dynamic.update(effect["parts"].values())
            for body in effect["solve"]["bodies"]:
                if not body.get("static"):
                    part = self.parts[effect["parts"][body["name"]]]
                    with np.load(project_file(part["mesh"]), allow_pickle=False) as mesh:
                        v = mesh["v"]
                    extent = body["box"] if "box" in body else 2 * body["sphere"]
                    need(
                        np.allclose(np.ptp(v, axis=0), extent, rtol=0.025, atol=0.002)
                        and np.allclose(v.max(0) + v.min(0), 0, atol=0.01),
                        "mesh and collider must agree",
                    )
        need(self.dynamic <= self.parts.keys(), "unknown stage mesh")
        self.group = None
        if scene.route:
            need(not records, "split changing ground and travel across cuts")
            if "group" in opt:
                group = opt["group"]
                need(
                    bool(group.get("portage")) == (scene.route["style"] == "portage"),
                    "land/water mismatch",
                )
                self.group, result["group"] = column(
                    scene.path3,
                    group,
                    self.static,
                    scene.route.get("transport"),
                    spec["probe"].get("portal"),
                )
                mover = next(
                    o
                    for o in self.static
                    if o["kind"] == "mover" and o["transport"] == scene.route["transport"]
                )
                with np.load(project_file(mover["mesh"]), allow_pickle=False) as mesh:
                    verts = mesh["v"]
                need(
                    np.all(np.ptp(verts, axis=0) <= np.array(group["size_m"]) + 0.002)
                    and abs(float(verts[:, 2].min())) < 0.02,
                    "check mover footprint and pivot",
                )
        else:
            need("group" not in opt, "formation requires a supported path")
        for ray in opt.get("rays", []):
            need("impact" not in opt and not self.group, "cast against static architecture only")
            t = ray.get("at", 0)
            need(0 <= t < spec["seconds"], "invalid survey time")
            targets = self.static + [self.parts[k] for k in self.state(t)]
            result.setdefault("rays", []).extend(cast([ray], targets))
        scene.manifest = dict(scene.manifest, objects=self.static)
        if "flight" in opt:
            # The route can be clear while the camera clips a bridge, tree or lintel.
            from spatial_gl import check_route

            samples = round(spec["fps"] * spec["seconds"]) * 3 + 1
            eyes = scene.lens(np.linspace(0, spec["seconds"], samples))[:, :3]
            for obj in self.static:
                if obj["kind"] not in ("structure", "terrain", "deck", "trees"):
                    continue
                with np.load(project_file(obj["mesh"]), allow_pickle=False) as data:
                    check_route(eyes, data["v"], data["f"], True)
            result["flight_clearance_samples"] = samples

    def at(self, t):
        if self.time != t:
            self.time = t
            self.matrices = self.simulate(t)
            for key in self.state(t):
                self.matrices[key] = np.eye(4)[None]
            r = self.scene.route
            if self.group and r["in"] <= t < r["out"]:
                self.matrices[None] = self.group(sm(r["in"], r["land"], t))
        return self.matrices
