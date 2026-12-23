"""One render per process. Compose the camera, GL passes, shutter samples and encoder."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import time
from math import cos, radians, sin
from pathlib import Path

import cv2
import glfw
import glkit as gl
import lettering
import numpy as np
import surface
from common import getZ, home, mix, repo
from glkit import Target, attr, bind, glbuf, matrix, u
from OpenGL import GL as g
from OpenGL.GL.shaders import compileProgram, compileShader

parser = argparse.ArgumentParser()
parser.add_argument("--scene", required=True, type=Path)
parser.add_argument(
    "--draft",
    action="store_true",
    help="Render at native size with one exposure instead of 2x supersampling",
)
parser.add_argument("--frame", type=float, nargs="+")
parser.add_argument("--name", default="Still")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.scene = args.scene.resolve()
out = args.out.resolve()
if (
    not out.is_relative_to(repo / "output")
    or Path(args.name).name != args.name
    or not args.name
    or ":" in args.name
):
    raise ValueError("choose a directory within output/ and a file stem")
out.mkdir(parents=True, exist_ok=True)
from contracts import project_file

(repo / "cache").mkdir(exist_ok=True)
world_mode = "world" in json.loads(project_file(str(args.scene)).read_text(encoding="utf-8-sig"))
if world_mode:
    import world as shot
else:
    import sequence as shot
data, canvas, fps, count, snowLine, cover, sun = shot.configure(args.scene.resolve(), out)
if args.frame and any(t < 0 or t >= count / fps for t in args.frame):
    raise ValueError("Frame time must fall inside the shot")
gl.canvas = canvas
gl.aspect = canvas[0] / canvas[1]
gl.d *= min(1.0, gl.aspect)
supersample = 1 if args.draft else 2
W, H = map(int, canvas * supersample)
gl.W = W
gl.H = H


def load(n):
    src = (home / (n + ".glsl")).read_text(encoding="utf-8-sig")
    return compileProgram(
        compileShader("#version 450 core\n#define VERTEX\n" + src, g.GL_VERTEX_SHADER),
        compileShader("#version 450 core\n" + src, g.GL_FRAGMENT_SHADER),
    )


if not world_mode:
    hmap = np.load(data / "height.npy") * 0.524
    with np.load(data / "paths.npz") as paths:
        route = dict(paths)


def at(path, p):
    k = np.clip((len(path) - 1) * p, 0, len(path) - 1.00001)
    i = int(k)
    return mix(path[i], path[i + 1], k - i)


def motion(t):
    global vp, eye, F, R, T, focus, screen, timer, light
    timer = t
    x, y, span, pitch, yaw = shot.camera(t)
    pitch = radians(pitch)
    yaw = radians(yaw)
    center = np.array([x, y, 9.0])
    if "spatial" in shot.spec:
        center[2] = max(0.1, float(getZ(hmap, center[:2]))) + 1.5
    focus = span / (2 * gl.d)
    eye = center + focus * np.array([sin(yaw) * sin(pitch), -cos(yaw) * sin(pitch), cos(pitch)])
    vp, (F, R, T) = gl.look(eye, center)
    light, _ = gl.look(sun * 6330.0, np.zeros(3), 3628.0)


def project(p, z=None):
    q = np.array(p)
    if q.shape[-1] == 2:
        q = np.dstack(
            [
                q[..., 0],
                q[..., 1],
                np.maximum(0, getZ(hmap, q)) if z is None else np.zeros(q.shape[:-1]) + z,
            ]
        ).reshape(q.shape[:-1] + (3,))
    return gl.project(q.reshape(-1, 3), vp).reshape(q.shape[:-1] + (2,))


def textureF(i, data):
    a = g.glGenTextures(1)
    bind(i, a)
    n = data.shape[-1]
    g.glTexImage2D(
        g.GL_TEXTURE_2D,
        0,
        g.GL_RGBA16F if n == 4 else g.GL_RG16F,
        data.shape[1],
        data.shape[0],
        0,
        g.GL_RGBA if n == 4 else g.GL_RG,
        g.GL_FLOAT,
        np.ascontiguousarray(data, dtype="f4"),
    )
    for k in (g.GL_TEXTURE_MAG_FILTER, g.GL_TEXTURE_MIN_FILTER):
        g.glTexParameteri(g.GL_TEXTURE_2D, k, g.GL_LINEAR)
    return a


def init():
    global props, indices, mapid, mesh, treevao, tris, verts, inst, cnt
    global shadow, skyfx, scenery, screenquad, frame
    global window, nverts
    window = gl.setup()
    global exposure, shutter
    frame = Target(W, H, False, True, g.GL_RGBA8)
    exposure = Target(W, H, False)
    shutter = load("shutter")
    scenery = Target(W, H)
    shadow = Target(6144, 6144, True, False)
    screenquad = g.glGenVertexArrays(1)
    if world_mode:
        shot.init()
        return
    props = load("grove")
    mapid = load("map")
    skyfx = load("sky")
    A = np.load(data / "atlas.npz")
    textureF(0, np.stack([hmap, A["C"], np.zeros_like(hmap), A["forest"]], axis=-1))
    textureF(1, np.stack([A[k] for k in ("ao", "rough", "grit", "grit")], axis=-1))
    textureF(2, A["states"])
    if (data / "local.npy").is_file():
        textureF(12, np.load(data / "local.npy"))
    A.close()
    mesh = g.glGenVertexArrays(1)
    g.glBindVertexArray(mesh)
    n = 1792
    k = np.arange(n * n, dtype="i4").reshape(n, n)[:-1, :-1].ravel()
    ind = np.c_[k, k + 1, k + n + 1, k, k + n + 1, k + n]
    indices = glbuf(ind, g.GL_ELEMENT_ARRAY_BUFFER)
    tris = ind.size
    trees = np.load(data / "trees.npy")
    shape, trees = surface.trees(hmap, trees)
    nverts = len(shape)
    treevao = g.glGenVertexArrays(1)
    g.glBindVertexArray(treevao)
    verts = glbuf(np.array(shape, "f4"))
    attr(0, 3, 3, 0)
    inst = glbuf(trees)
    attr(1, 3, 5, 0)
    attr(2, 2, 5, 3)
    for i in [1, 2]:
        g.glVertexAttribDivisor(i, 1)
    cnt = len(trees)
    surface.materials()
    surface.radiance(sun)
    textureF(11, surface.currents(data, route))
    motion(0)
    shadow.clear()
    g.glEnable(g.GL_DEPTH_TEST)
    g.glUseProgram(props)
    u(props, "focus", focus)
    g.glUseProgram(props)
    matrix(props, "vp", light)
    g.glDrawArraysInstanced(g.GL_TRIANGLES, 0, len(shape), cnt)
    bind(3, shadow.depth)
    lettering.init_art()
    shot.assets()


def scene(t, overlays=True):
    if world_mode:
        return shot.scene(t)
    motion(t)
    scenery.clear()
    g.glEnable(g.GL_DEPTH_TEST)
    a, direction, zone, north, after, fire, dark, origin = shot.params(t)
    for prog in [mapid, props]:
        g.glUseProgram(prog)
        matrix(prog, "vp", vp)
        matrix(prog, "light", light)
        u(prog, "time", t)
        u(prog, "eye", *eye)
        u(prog, "sun", *sun)
        u(prog, "focus", focus)
        u(prog, "region", zone)
        u(prog, "advance", north)
        u(prog, "after", after)
        u(prog, "fight", fire)
        if not world_mode:
            local = shot.metrics.get("closeup")
            if local:
                u(prog, "patchCenter", *local["center"])
                u(prog, "patchScale", local["factor"])
            u(prog, "extraRealms", *shot.extra_realms(t))
            u(prog, "supplyMasks", *shot.supply_masks())
            if prog == mapid:
                hatch, axis, sign = shot.realm_marks(shot.spec["layers"], t, shot.region)
                u(prog, "hatchMasks", *hatch)
                u(prog, "wipeAt", *axis)
                u(prog, "wipeSign", *sign)
        u(prog, "capital", *origin)
        u(prog, "snowLine", snowLine)
        u(prog, "boat", *a)
        u(prog, "heading", *direction)
        u(prog, "highlight", zone)
        g.glBindVertexArray(mesh if prog == mapid else treevao)
        if prog == mapid:
            g.glDrawElements(g.GL_TRIANGLES, tris, g.GL_UNSIGNED_INT, None)
        else:
            g.glDrawArraysInstanced(g.GL_TRIANGLES, 0, nverts, cnt)
    g.glDisable(g.GL_DEPTH_TEST)
    frame.use()
    g.glBindVertexArray(screenquad)
    g.glUseProgram(skyfx)
    bind(4, scenery.tex)
    bind(5, scenery.depth)
    u(skyfx, "time", t)
    u(skyfx, "focus", focus)
    u(skyfx, "eye", *eye)
    u(skyfx, "forward", *F)
    u(skyfx, "right", *R)
    u(skyfx, "up", *T)
    u(skyfx, "canvas", *canvas)
    u(skyfx, "dark", dark)
    u(skyfx, "sun", *sun)
    u(skyfx, "cover", cover)
    g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
    if not overlays:
        return
    decorate(t)


def decorate(t):
    g.glEnable(g.GL_BLEND)
    g.glBlendFunc(g.GL_SRC_ALPHA, g.GL_ONE_MINUS_SRC_ALPHA)
    shot.decorate(t)
    g.glDisable(g.GL_BLEND)


def photograph(t):
    """Integrate motion in linear light and keep overlay lettering sharp."""
    exposure.clear()
    split = not world_mode
    dt = 1 / 190.0
    if split:
        # Three subexposures, but never let rapid pans or zooms produce three distinct coastlines.
        a, b = (
            np.asarray(shot.camera(max(0.0, t - dt))),
            np.asarray(shot.camera(min(t + dt, (count - 1) / fps))),
        )
        drift = np.linalg.norm(a[:3] - b[:3]) / min(a[2], b[2]) + np.linalg.norm(
            np.radians(a[3:] - b[3:])
        )
        dt /= max(1.0, drift * max(canvas) / 1.8)
    for off, w in [(0.0, 1.0)] if args.draft else [(-dt, 0.306), (0.0, 0.388), (dt, 0.306)]:
        tt = max(0.0, t + off)
        tt = min(tt, (count - 1) / fps)
        scene(tt, overlays=not split)
        exposure.use()
        g.glEnable(g.GL_BLEND)
        g.glBlendFunc(g.GL_ONE, g.GL_ONE)
        g.glUseProgram(shutter)
        bind(10, frame.tex)
        u(shutter, "gain", w)
        u(shutter, "inverse", 0.0)
        g.glBindVertexArray(screenquad)
        g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
        g.glDisable(g.GL_BLEND)
    frame.use()
    bind(10, exposure.tex)
    u(shutter, "gain", 1.0)
    u(shutter, "inverse", 1.0)
    g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
    if split:
        # Draw routes, plates and lettering once at the same timestamp and camera pose.
        motion(t)
        decorate(t)
    return g.glReadPixels(0, 0, W, H, g.GL_RGB, g.GL_UNSIGNED_BYTE)


def main():
    start = time.perf_counter()
    cv2.setNumThreads(5)
    init()
    if not world_mode and "spatial" in shot.spec:
        shot.observe_terrain()
    g.glFinish()
    initialized = time.perf_counter() - start
    print("ready", initialized, flush=True)
    if not args.frame:
        dest = out / (args.name + ".mp4")
        if dest.exists():
            raise FileExistsError(dest)
        tmp = dest.with_name(dest.stem + f".{os.getpid()}.partial.mp4")
        audio = ["-an"]
        ff = sp.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-r",
                str(fps),
                "-i",
                "-",
                *audio,
                "-vf",
                f"vflip,scale={W // supersample}:{H // supersample}:flags=lanczos:out_color_matrix=bt709,format=yuv420p",
                "-vcodec",
                "libx264",
                "-preset",
                "fast",
                "-threads",
                "10",
                "-crf",
                "14",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=sp.PIPE,
        )
    for i in args.frame or range(count):
        try:
            raw = photograph(i if args.frame else i / fps)
        except BaseException:
            if not args.frame:
                ff.stdin.close()
                ff.wait()
                tmp.unlink(missing_ok=True)
            raise
        if args.frame:
            pixels = np.frombuffer(raw, "u1").reshape(H, W, 3)[::-1, :, ::-1]
            if supersample == 2:
                pixels = cv2.resize(pixels, tuple(map(int, canvas)), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(out / (args.name + f"-{i:g}.png")), pixels):
                raise OSError("Unable to write PNG")
        else:
            ff.stdin.write(raw)
        if not args.frame and i % 90 == 0:
            print(i, time.perf_counter() - start, flush=True)
    if not args.frame:
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("encode failed")
        total = time.perf_counter() - start
        info = dict(
            render_seconds=total,
            initialization=initialized,
            gpu=g.glGetString(g.GL_RENDERER).decode(),
            engine="atlas_gl",
            version=1,
            resolution=canvas.tolist(),
            render_resolution=[W, H],
            samples=1 if args.draft else 3,
            gi_rays=32,
            frames=count,
            fps=fps,
            sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
            draft=args.draft,
        )
        if args.scene:
            info.update(shot.receipt())

        metadata = json.dumps(info, indent=2, allow_nan=False)
        tmp.rename(dest)
        dest.with_suffix(".atlas.json").write_text(metadata)
    print("done", time.perf_counter() - start)
    glfw.terminate()


if __name__ == "__main__":
    main()
