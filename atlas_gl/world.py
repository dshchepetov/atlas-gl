"""Close-range, metre-scale Atlas GL pass. Static site geometry is shared across lenses."""

import json
import sys

import glkit as gl
import lettering as art
import numpy as np
import sequence
import surface
from atlas_spatial import check_world, need, validate_detail
from common import norm, repo, sm, sun
from contracts import project_file
from glkit import Target, attr, bind, glbuf, matrix, tex, u
from OpenGL import GL as g
from PIL import Image
from scipy.interpolate import PchipInterpolator
from spatial_gl import check_route, observe, sample_path

import __main__ as c


def include(name):
    f = project_file(str(name))
    files[f.relative_to(repo).as_posix()] = sequence.digest(f)
    return f


def configure(path, out):
    global stage, cinema
    global spec, files, manifest, lens, source, route, path3, canvas, sun, metrics, demo
    files = {}
    source = include(path)
    spec = json.loads(source.read_text(encoding="utf-8-sig"))
    sequence.spec = spec
    validate_detail(spec["spatial"])
    demo = spec.get("rights") == "demo"
    need(
        spec["spatial"]["level"] == "diorama"
        and spec.get("source")
        and spec.get("era")
        and spec.get("focus")
        and spec["lang"] in ("en", "de", "ru"),
        "missing site brief",
    )
    need(demo or spec["rights"] == "verified", "rights hold")
    need(spec["format"] in ("16:9", "9:16"), "native format required")
    canvas = np.array([1920, 1080] if spec["format"] == "16:9" else [1080, 1920])
    fps, dt = spec["fps"], spec["seconds"]
    need(
        fps in (30, 60) and 1.5 <= dt <= 90 and abs(round(dt * fps) - dt * fps) < 0.01,
        "shot length or cadence",
    )
    manifest = json.loads(include(spec["world"]).read_text(encoding="utf-8-sig"))
    check_world(manifest, spec, demo)
    if not demo:
        include(manifest["registry"])
    for obj in manifest["objects"] + manifest.get("variants", []):
        for key in ("mesh", "texture"):
            include(obj[key])
    keys = np.asarray(spec["camera"], float)
    need(
        keys.ndim == 2
        and keys.shape[1] == 7
        and len(keys) >= 2
        and keys[0, 0] == 0
        and keys[-1, 0] == dt
        and np.all(np.diff(keys[:, 0]) > 0)
        and np.isfinite(keys).all()
        and np.ptp(keys[:, 1:], axis=0).max() > 1,
        "camera keys [time,eye XYZ,target XYZ]",
    )
    lens = PchipInterpolator(keys[:, 0], keys[:, 1:], axis=0)
    direction = np.array(spec["sun"], float)
    need(
        direction[2] > 0 and np.linalg.norm(direction[:2]) > 0.01 and 0 < spec["clouds"] <= 1.5,
        "lighting",
    )
    sun = norm(direction)
    route = path3 = None
    for layer in spec["layers"]:
        kind = layer["kind"]
        need(
            kind in ("world", "route", "date", "label", "measure")
            and layer["cue"].strip()
            and 0 <= layer["in"] < layer["out"] <= dt,
            "invalid world layer",
        )
        if kind == "world":
            need(layer["in"] == 0 and layer["out"] == dt, "world must span shot")
        elif kind == "route":
            need(
                route is None
                and layer["in"] < layer["land"] <= layer["out"]
                and layer.get("style") in ("gold", "portage", "campaign", "diplomacy")
                and not layer.get("asset"),
                "one continuous 3D route",
            )
            route = layer
            path3 = sample_path(np.load(include(layer["path3d"]), allow_pickle=False))
            need(layer.get("transport") in (None, "ship", "envoy", "army"), "unsupported subject")
        else:
            need(
                layer["out"] - layer["in"] >= 1.4
                and layer["size"] >= (40 if canvas[0] == 1080 else 32)
                and "screen" in layer
                and len(layer["screen"]) == 2
                and np.all((np.array(layer["screen"]) > 0) & (np.array(layer["screen"]) < 1)),
                "check type and screen anchor",
            )
            if kind == "date":
                need(spec["era"] in layer["text"], "date must show era")
    kinds = [e["kind"] for e in spec["layers"]]
    need(kinds.count("world") == 1, "one world layer required")
    mover = route.get("transport") if route else None
    if mover:
        need(
            sum(
                obj.get("transport") == mover and obj["kind"] == "mover"
                for obj in manifest["objects"]
            )
            == 1,
            "a transport requires one period mover mesh",
        )
    if spec["spatial"]["reason"] in ("grade", "detour"):
        need(path3 is not None, "missing spatial path")
    metrics = {}
    from direction import verify_flight
    from staging import Stage

    opt = spec.get("cinema", {})
    need(
        isinstance(opt, dict)
        and set(opt) <= {"revision", "flight", "group", "epochs", "rays", "impact"},
        "unknown cinema option",
    )
    revision = files[project_file(spec["world"]).relative_to(repo).as_posix()]
    need(opt.get("revision", revision) == revision, "site changed since binding")
    cinema = {"revision": revision}
    if "flight" in opt:
        cinema["flight"] = verify_flight(spec, files)
    stage = Stage(sys.modules[__name__], cinema)
    return None, canvas, fps, round(fps * dt), 0.0, spec["clouds"], sun


class Mesh:
    def __init__(self, obj):
        global support
        self.kind = obj["kind"]
        with np.load(project_file(obj["mesh"]), allow_pickle=False) as data:
            v, uv, f = data["v"].astype("f4"), data["uv"].astype("f4"), data["f"]
            need(
                v.ndim == 2
                and v.shape[1] == 3
                and uv.shape == (len(v), 2)
                and f.ndim == 2
                and f.shape[1] == 3
                and f.dtype.kind in "iu"
                and f.min() >= 0
                and f.max() < len(v)
                and np.isfinite(v).all()
                and np.isfinite(uv).all(),
                "invalid indexed triangles",
            )
            f = f.astype("u4")
            self.count = f.size
            normal = np.zeros_like(v)
            if bool(data["smooth"]):
                a, b, h = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
                n = np.cross(b - a, h - a)
                for k in range(3):
                    normal[:, k] = sum(
                        np.bincount(f[:, j], weights=n[:, k], minlength=len(v)) for j in range(3)
                    )
                normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-7)
        if path3 is not None and self.kind in ("terrain", "structure", "deck", "water"):
            gap = check_route(path3, v, f, self.kind in ("structure", "deck"))
            if self.kind != "water" or route.get("transport") == "ship":
                support = np.minimum(support, gap)
        self.vao = g.glGenVertexArrays(1)
        g.glBindVertexArray(self.vao)
        self.vbo = glbuf(np.hstack([v, uv, normal]))
        attr(0, 3, 8, 0)
        attr(1, 2, 8, 3)
        attr(2, 3, 8, 5)
        self.index = glbuf(f, g.GL_ELEMENT_ARRAY_BUFFER)
        with Image.open(project_file(obj["texture"])) as im:
            rgb = np.ascontiguousarray(np.array(im.convert("RGB"))[::-1])
        self.tx = tex(rgb.shape[1], rgb.shape[0], g.GL_SRGB8, rgb, g.GL_RGB, mip=True)

    def draw(self, prog=None, t=0):
        g.glBindVertexArray(self.vao)
        if prog:
            bind(0, self.tx)
            u(prog, "object", {"terrain": 0, "trees": 2, "water": 3}.get(self.kind, 1))
            mat = np.eye(4)
            if self.kind == "mover":
                progress = sm(route["in"], route["land"], t)
                mat[:3, 3] = c.at(path3, progress)
                mat[2, 3] -= c.at(support, progress)
                x = norm(
                    c.at(path3, min(1, progress + 0.002)) - c.at(path3, max(0, progress - 0.002))
                )
                y = norm(np.cross([0, 0, 1.0], x))
                mat[:3, :3] = np.stack([x, y, np.cross(x, y)], axis=1)
            matrix(prog, "model", mat)
        g.glDrawElements(g.GL_TRIANGLES, self.count, g.GL_UNSIGNED_INT, None)


def motion(t):
    c.timer = t
    pose = lens(t)
    c.eye = pose[:3]
    c.focus = float(np.linalg.norm(pose[:3] - pose[3:]))
    need(c.focus > 2 and np.linalg.norm(pose[:2] - pose[3:5]) > 0.01, "invalid world camera")
    c.vp, (c.F, c.R, c.T) = gl.look(c.eye, pose[3:])


def init():
    global animate
    global objs, solid, shadow, light, mirror, top, prog, post, trail, vao, buffer, support, proof
    support = np.full(len(path3), np.inf) if path3 is not None else None
    objs = [
        Mesh(o)
        for o in manifest["objects"]
        if o["kind"] != "mover"
        or (route and route.get("transport") and o.get("transport") == route["transport"])
    ]
    solid = [o for o in objs if o.kind not in ("water", "mover")]
    objs.sort(key=lambda o: o.kind == "water")
    prog = c.load("world_ground")
    post = c.load("world_air")
    depth = c.load("world_depth")
    heights = c.load("world_top")
    mirror = Target(c.W // 2, c.H // 2)
    if path3 is not None:
        support = np.maximum(0.0, support)
        need(
            float(support.max()) <= 3.0,
            f"path not supported by land or deck, worst gap {support.max():.2f} m",
        )
        trail = c.load("world_path")
        vao = g.glGenVertexArrays(1)
        g.glBindVertexArray(vao)
        # A guard row at each end lets the vertex shader draw both caps in
        # the same strip, without blending an extra sprite over the trail.
        global tangents
        tangents = np.gradient(path3, axis=0)
        v = np.repeat(np.pad(np.c_[path3, tangents], ((1, 1), (0, 0)), mode="edge"), 2, axis=0)
        buffer = glbuf(v.astype("f4"))
        attr(0, 3, 6, 0)
        attr(1, 3, 6, 3)
    surface.materials()
    top = Target(3072, 3072)
    top.clear()
    g.glEnable(g.GL_DEPTH_TEST)
    g.glUseProgram(heights)
    for obj in solid:
        obj.draw()
    bind(0, top.tex)
    bind(1, top.tex)
    surface.radiance(sun)
    shadow = []
    light = []
    for i, (size, extent) in enumerate([(8192, 1275.0), (6144, 6480.0)]):
        target = Target(size, size, True, False)
        shadow.append(target)
        vp, _ = gl.look(sun * 8400.0, np.zeros(3), extent)
        light.append(vp)
        target.clear()
        g.glUseProgram(depth)
        matrix(depth, "vp", vp)
        for obj in solid:
            obj.draw()
        bind(i + 1, target.depth)
    art.init_art()
    import batch

    animate = batch.prepare(sys.modules[__name__], stage)
    points = spec["probe"]["points"]
    proof = observe(spec, motion, draw, points, path3)
    proof.update(
        triangles=sum(o.count // 3 for o in objs),
        structures=sum(o.count // 3 for o in objs if o.kind == "structure"),
        manifest=files[project_file(spec["world"]).relative_to(repo).as_posix()],
        path_samples=0 if path3 is None else len(path3),
    )
    if path3 is not None:
        proof["max_gap_m"] = float(support.max())
        from survey import profile

        ground = path3.copy()
        ground[:, 2] -= support
        cinema["profile"] = profile(ground)


def draw(t):
    """Reflect the landscape, draw opaque geometry, then depth-test the ribbon."""
    motion(t)
    if animate:
        animate(t)
    g.glDisable(g.GL_BLEND)
    g.glEnable(g.GL_DEPTH_TEST)
    g.glUseProgram(prog)
    matrix(prog, "light", light[0])
    matrix(prog, "farLight", light[1])
    u(prog, "sun", *sun)
    u(prog, "size", c.W, c.H)
    g.glClearColor(0.386, 0.524, 0.696, 1.0)
    if any(o.kind == "water" for o in objs):
        g.glEnable(g.GL_CLIP_DISTANCE0)
        mirror.clear()
        matrix(prog, "vp", c.vp @ np.diag([1.0, 1.0, -1.0, 1.0]))
        u(prog, "eye", *(c.eye * [1, 1, -1]))
        u(prog, "mirror", 1)
        bind(3, 0)
        for obj in solid:
            obj.draw(prog)
        g.glDisable(g.GL_CLIP_DISTANCE0)
    c.scenery.clear()
    matrix(prog, "vp", c.vp)
    u(prog, "eye", *c.eye)
    u(prog, "mirror", 0)
    bind(3, mirror.tex)
    for obj in objs:
        if obj.kind != "mover" or route["in"] <= t < route["out"]:
            obj.draw(prog, t)
    g.glClearColor(0, 0, 0, 0)
    if route and not stage.group and route["in"] <= t < route["out"]:
        g.glEnable(g.GL_BLEND)
        g.glBlendFunc(g.GL_SRC_ALPHA, g.GL_ONE_MINUS_SRC_ALPHA)
        g.glDepthMask(False)
        g.glUseProgram(trail)
        matrix(trail, "vp", c.vp)
        u(trail, "canvas", *canvas)
        p = sm(route["in"], route["land"], t)
        last = int(np.ceil(p * (len(path3) - 1)))
        u(trail, "lastRow", last)
        u(trail, "tip", *c.at(path3, p))
        u(trail, "tipTangent", *c.at(tangents, p))
        u(trail, "opacity", sequence.opacity(route, t) * sm(0.0, 0.13, t - route["in"]))
        g.glBindVertexArray(vao)
        g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, 2 * (last + 3))
        g.glDepthMask(True)
        g.glDisable(g.GL_BLEND)
    g.glDisable(g.GL_DEPTH_TEST)


def scene(t):
    draw(t)
    c.frame.use()
    g.glBindVertexArray(c.screenquad)
    g.glUseProgram(post)
    bind(4, c.scenery.tex)
    bind(5, c.scenery.depth)
    for name, value in [
        ("forward", c.F),
        ("right", c.R),
        ("up", c.T),
        ("eye", c.eye),
        ("sun", sun),
        ("canvas", canvas),
    ]:
        u(post, name, *value)
    u(post, "focus", c.focus)
    u(post, "t", t)
    u(post, "cover", spec["clouds"])
    g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
    g.glEnable(g.GL_BLEND)
    g.glBlendFunc(g.GL_SRC_ALPHA, g.GL_ONE_MINUS_SRC_ALPHA)
    sequence.labels.clear()
    for e in spec["layers"]:
        kind = e["kind"]
        if kind in ("world", "route"):
            continue
        pos = np.asarray(e["screen"]) * canvas
        s = (
            e["text"]
            if kind != "measure"
            else f"{round(e['value'] * sm(e['in'], e['out'] - 0.82, t))} {e['unit']}"
        )
        art.label(
            s,
            pos,
            e["size"],
            sequence.opacity(e, t),
            "small" if kind != "label" else e.get("font", "title"),
            art.milk if kind == "label" else art.gold,
        )
    g.glDisable(g.GL_BLEND)


text_bounds = sequence.text_bounds


def receipt():
    sequence.spec, sequence.source, sequence.files, sequence.metrics = spec, source, files, metrics
    sequence.proof = proof
    return dict(sequence.receipt(), cinema=cinema)
