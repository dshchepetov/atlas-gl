"""GPU-side production resources. Four texture units plus depth and lighting."""

import hashlib
import json
from math import cos, pi, sin

import cv2
import numpy as np
from common import getZ, home, norm
from glkit import bind, tex, u
from OpenGL import GL as g
from OpenGL.GL.shaders import compileProgram, compileShader


def materials():
    folder = home / "materials"
    files = json.loads((folder / "sources.json").read_text())
    for item in files:
        p = folder / item["file"]
        if item["license"] != "CC0" or hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Unverified surface {p.name}")
    layers = []
    for name in ("grass_path_2", "rock_face_03", "snow_02"):

        def read(k, rgb=True):
            z = cv2.imread(str(folder / f"{name}_{k}_1k.jpg"), int(rgb))[::-1]
            return z[:, :, ::-1] if rgb else z

        layers.extend(
            [
                np.dstack([read("diff"), read("rough", False)]),
                np.dstack([read("nor_gl"), read("disp", False)]),
            ]
        )

    def volume(unit, a, fmt, channels):
        mode = g.GL_TEXTURE_2D_ARRAY if unit == 7 else g.GL_TEXTURE_3D
        g.glActiveTexture(g.GL_TEXTURE0 + unit)
        g.glBindTexture(mode, g.glGenTextures(1))
        g.glTexImage3D(
            mode,
            0,
            fmt,
            *a.shape[:3][::-1],
            0,
            channels,
            g.GL_UNSIGNED_BYTE,
            np.ascontiguousarray(a),
        )
        g.glGenerateMipmap(mode)
        g.glTexParameteri(mode, g.GL_TEXTURE_MIN_FILTER, g.GL_LINEAR_MIPMAP_LINEAR)
        g.glTexParameteri(mode, g.GL_TEXTURE_MAG_FILTER, g.GL_LINEAR)

    volume(7, np.array(layers), g.GL_RGBA8, g.GL_RGBA)
    from scipy.ndimage import zoom

    rng = np.random.default_rng(1337)
    a = np.full((128,) * 3, 127.0, "f4")
    for n, gain in [(4, 40), (8, 25), (16, 14), (32, 8), (64, 5), (128, 3)]:
        a += gain * zoom(
            rng.standard_normal((n,) * 3, dtype="f4"),
            128 / n,
            order=1,
            grid_mode=True,
            mode="grid-wrap",
        )
    volume(8, np.uint8(a.clip(0, 255)), g.GL_R8, g.GL_RED)


def radiance(sun):
    compute = compileProgram(
        compileShader(
            "#version 450 core\n" + (home / "irradiance.glsl").read_text(), g.GL_COMPUTE_SHADER
        )
    )
    g.glUseProgram(compute)
    u(compute, "sun", *sun)
    tx = tex(3072, 3072)
    g.glBindImageTexture(0, tx, 0, False, 0, g.GL_WRITE_ONLY, g.GL_RGBA16F)
    g.glDispatchCompute(384, 384, 1)
    g.glMemoryBarrier(g.GL_TEXTURE_FETCH_BARRIER_BIT)
    bind(9, tx)
    g.glGenerateMipmap(g.GL_TEXTURE_2D)
    g.glTexParameteri(g.GL_TEXTURE_2D, g.GL_TEXTURE_MIN_FILTER, g.GL_LINEAR_MIPMAP_LINEAR)


def trees(hmap, positions):
    # Four jagged skirts around a trunk. Root height comes from the visible surface.
    positions = positions.copy()
    positions[:, 2] = getZ(hmap, positions[:, :2]) - 0.21 * positions[:, 3]
    shape = []
    for j in range(4):
        for i in range(9):

            def end(k):
                a = k * 2 * pi / 9 + j * 0.63
                radius = (0.59 - 0.105 * j) * (1 + 0.19 * sin(4 * a))
                return [cos(a) * radius, sin(a) * radius, 0.14 + 0.43 * j + 0.15 * cos(3 * a)]

            shape.extend([end(i), end(i + 1), [0.022 * j, -0.017 * j, 1.31 + 0.35 * j]])
    for i in range(4):

        def q(k, z):
            return [0.095 * cos(k * pi / 2), 0.095 * sin(k * pi / 2), z]

        shape.extend(
            [q(i, -0.18), q(i + 1, -0.18), q(i, 0.86), q(i, 0.86), q(i + 1, -0.18), q(i + 1, 0.86)]
        )
    return np.asarray(shape, "f4"), positions


def currents(data, route):
    if (data / "current.npy").exists():
        return np.load(data / "current.npy")
    flow = np.zeros((3072, 3072, 2), "f4")
    for key, sign in [("ship", -1), ("east", -1), ("south", 1)]:
        path = route[key]
        for a, b in zip(path, path[1:]):
            if np.linalg.norm(b - a) < 1e-5:
                continue
            u, v = norm(b - a) * sign
            cv2.line(
                flow,
                tuple(np.rint(a + 1536).astype(int)),
                tuple(np.rint(b + 1536).astype(int)),
                (u, v),
                16,
            )
    return cv2.GaussianBlur(flow, (17, 17), 2.6)
