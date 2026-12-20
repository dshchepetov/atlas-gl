"""Short coats for Atlas skinned meshes. Fixed follicle positions in bind space."""

from pathlib import Path

import glkit as gl
import numpy as np
from kit import smooth
from OpenGL import GL as g
from OpenGL.GL.shaders import compileProgram, compileShader


def ramp(x, lo, hi):
    return smooth(lo, hi, x)


HERE = Path(__file__).resolve().parent
SEED = 315029
DENSITY = 294000  # roots per square metre in the rest pose


def comb(p, head):
    """Growth in model axes. The GPU projects it onto the deformed tangent."""
    x, y, z = p.T * 1000
    side = np.tanh(x / 32.0)
    back = ramp(y, 96.0, 238.0)
    chest = ramp(z, 76.0, 168.0)
    # Hind legs, rib cage, bib, shoulders and tail.
    flow = np.column_stack(
        (
            0.25 * side * (0.4 + back),
            -0.95 + 0.52 * back - 0.46 * chest,
            -0.11 - 0.94 * back + 0.72 * chest,
        )
    )
    tail = ramp(-z, 209.0, 266.0)
    flow += tail[:, None] * (np.array([0.0, -0.08, -1.0]) - flow)
    # Part the hair above the nose and fan it towards the cheekbones.
    brows = ramp(y, 212.0, 305.0)
    face = np.column_stack(
        (0.93 * side, -0.58 + 1.6 * brows, -0.38 - 0.63 * ramp(abs(x), 62.0, 138.0))
    )
    ear = ramp(y, 337.0, 394.0)
    face += ear[:, None] * (
        np.column_stack((side * 0.21, np.ones_like(x), -0.08 * side)) - face
    )
    flow[head] = face[head]
    # Gentle changes of direction across neighbouring locks, fixed to skin.
    flow[:, 0] += 0.11 * np.sin(z * 0.068 + y * 0.112) + 0.061 * np.cos(
        x * 0.17 - y * 0.094
    )
    flow[:, 1] += 0.14 * np.sin(z * 0.108 + x * 0.07) + 0.055 * np.cos(y * 0.18)
    flow[:, 2] += 0.13 * np.sin(x * 0.13 + y * 0.084)
    return flow / np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 0.001)


def groom(vertices, faces):
    """Area-weighted sampling with fixed barycentrics and region masks.

    Keep the contact band, eyebrows, lid strokes, whiskers and ear lining
    exposed. Growth is sparse and short around the mouth and toe grooves.
    """
    v = vertices
    face = v[:, 17] == 3
    coat = (v[:, 17] == 1) | face
    guides = np.column_stack((comb(v[:, :3], face), coat)).astype("f4")
    triangles = faces.reshape(-1, 3)

    triangles = triangles[coat[triangles].all(1)]
    p = v[:, :3].astype(float)
    a, b, c = p[triangles].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    rng = np.random.default_rng(SEED)
    # Stratify by surface area, then randomize drawing order once.
    count = int(area.sum() * DENSITY)
    loc = (np.arange(count) + rng.random(count)) * area.sum() / count
    tri = triangles[np.searchsorted(np.cumsum(area), loc)]
    rng.shuffle(tri)
    u, vv = rng.random((2, count))
    s = np.sqrt(u)
    bary = np.column_stack((1 - s, s * (1 - vv), s * vv))
    pos = np.einsum("ni,nij->nj", bary, p[tri])
    x, y, z = pos.T * 1000.0
    head = face[tri[:, 0]]
    tail = (~head) & (z < -235.0)
    leg = (~head) & (y < 125.0)
    # Match the body silhouette with a close undercoat and longer guard
    # hairs at the cheeks, ruff, flanks and the trailing end of the tail.
    outside = ramp(abs(x), 58.0, 138.0)
    cheek = outside * (1 - ramp(y, 239.0, 302.0))
    side = ramp(abs(x), 78.0, 148.0)
    ear = ramp(y, 341.0, 379.0)
    length = (
        13.0 + 6.0 * side + 7.0 * ramp(z, 82.0, 167.0) * (1 - ramp(y, 170.0, 268.0))
    )
    length = np.where(tail, 18.0 + 5.0 * ramp(-z, 323.0, 592.0), length)
    length = np.where(leg, 3.6 + 9.0 * ramp(y, 24.0, 116.0), length)
    length = np.where(head, 6.7 + 6.2 * outside + 8.7 * cheek + 3.1 * ear, length)
    length *= 0.65 + 0.71 * rng.random(count)
    # No dark or sparkling strands over graphic features.
    # Short velvet up to the edge of the eyes. Graphic ink is protected
    # per fragment, so there is no need to shave a patch around the eyes.
    muzzle = (
        ramp(z, 222.0, 275.0)
        * (1 - ramp(abs(x), 21.0, 117.0))
        * (1 - ramp(y, 270.0, 338.0))
    )
    mask = np.where(head, 1.0 - 0.36 * muzzle, ramp(y, 6.0, 47.0))
    mask[head] *= 1.0 - 0.41 * ramp(y[head], 344.0, 376.0) * ramp(z[head], 145.0, 173.0)
    mask[~head & (y < 9.0)] = 0.0
    length *= 0.53 + 0.47 * mask
    # Neighbouring fibres share a broad light/dark lock, overlaid with
    # independent guard hairs. No time-based random values.
    clump = 0.28 * np.sin(0.29 * x + 0.11 * y - 0.024 * z) + 0.20 * np.cos(
        0.42 * x - 0.12 * y + 0.092 * z
    )
    clump += 0.23 * np.sin(0.24 * z - 0.075 * x + 0.13 * y) + 0.12 * np.cos(
        0.53 * y + 0.17 * x
    )
    tone = np.clip(0.46 * rng.normal(size=count) + 0.36 * clump, -1.0, 1.0)
    sweep = (
        0.16 * rng.normal(size=count)
        + 0.40 * clump
        + 0.13 * np.sin(x * 0.087 + y * 0.061 - z * 0.117)
    )
    width = (0.34 + 0.64 * rng.random(count) ** 2) * (
        0.73 + 0.27 * ramp(length, 5.0, 16.0)
    )
    guard = rng.random(count) < 0.076
    width[guard] *= 0.69
    length[guard] *= 1.20
    lift = (0.14 + 0.22 * rng.random(count) + 0.20 * guard) * (
        0.74 + 0.26 * ramp(length, 6, 16)
    )
    lift[leg] *= ramp(y[leg], 10.0, 47.0)
    length[leg] = np.minimum(length[leg], 0.65 * y[leg])
    packed = np.column_stack(
        (
            tri,
            np.where(head, 3.0, 1.0),
            bary,
            length * 0.001,
            width * 0.001,
            tone,
            sweep,
            lift,
            mask,
            clump,
            guard,
            rng.random(count),
        )
    )
    strands = np.ascontiguousarray(packed[mask > 0.01], "f4")
    return guides, strands


class Coat:
    def __init__(self, data, triangles, program, tints):
        self.tints = tints
        guides, hairs = groom(data, triangles)
        self.count = len(hairs)
        self.n = len(guides)

        def read(file):
            return (HERE / file).read_text(encoding="utf-8")

        self.prepare = compileProgram(
            compileShader(read("fur.comp"), g.GL_COMPUTE_SHADER), validate=False
        )
        self.program = program(read("fur.vert"), read("fur.frag"))
        self.buffers = g.glGenBuffers(5)
        for buf, values in zip(
            self.buffers,
            [
                data,
                np.zeros((self.n, 4), "f4"),
                guides,
                hairs,
                np.zeros((self.n, 8), "f4"),
            ],
        ):
            g.glBindBuffer(g.GL_SHADER_STORAGE_BUFFER, buf)
            g.glBufferData(
                g.GL_SHADER_STORAGE_BUFFER, values.nbytes, values, g.GL_STATIC_DRAW
            )
        print("Coat", self.count, "roots")

    def draw(self, vp, world, scale, scene, bones):
        for slot, buf in zip((3, 4, 7, 8, 9), self.buffers):
            g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER, slot, buf)
        g.glUseProgram(self.prepare)
        g.glUniformMatrix4fv(
            g.glGetUniformLocation(self.prepare, "joints"),
            len(bones),
            True,
            np.ascontiguousarray(bones, "f4"),
        )
        g.glDispatchCompute((self.n + 127) // 128, 1, 1)
        g.glMemoryBarrier(g.GL_SHADER_STORAGE_BARRIER_BIT)
        f = self.program
        g.glUseProgram(f)
        gl.matrix(f, "view", vp @ world)
        axis = world[:3, :3]
        size = np.linalg.norm(axis[:, 0])
        gl.u(f, "eye", *(axis.T @ np.array([0.0, 0.115, 1.0]) / size))
        gl.u(f, "right", *(axis[0] / size))
        gl.u(f, "pixels", scene.h * scale * size * 0.5)
        for name, c in zip(("body", "head"), self.tints):
            gl.u(f, name, *np.power(c, 1.0 / 2.2))
        gl.u(f, "floorY", 0.0)
        gl.bind(0, scene.tex)
        gl.bind(1, scene.depth)
        g.glEnable(g.GL_BLEND)
        g.glBlendFunc(g.GL_SRC_ALPHA, g.GL_ONE_MINUS_SRC_ALPHA)
        g.glDrawArraysInstanced(g.GL_TRIANGLE_STRIP, 0, 7, self.count)
        g.glDisable(g.GL_BLEND)
