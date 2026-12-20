"""Camera-locked painting and luminous vector ink on Atlas GL's portrait stage."""

from math import pi, sin

import numpy as np
from network import check
from PIL import Image
from stage import Renderer, g, gl, norm, program, rgb, triangles


class Canvas:
    """Source pixels, y down. Bind the painting and all strokes to a single lens."""

    def __init__(self, stage, path, size, center, zoom):
        self.path, self.size = path, size
        self.batches = []
        extent = np.array([540, 960]) / zoom
        check(np.all(center >= extent) and np.all(center + extent <= size), "Lens outside painting")
        stage.camera(center, zoom)
        stage.canvas = self

    def mesh(self, xy, uv, tint, strength, brush):
        data = np.empty((*xy.shape[:2], 9), np.float32)
        data[:, :, :2] = xy
        data[:, :, 2:4] = uv
        data[:, :, 4:7] = rgb(tint)
        data[:, :, 7] = strength
        data[:, :, 8] = brush
        self.batches.append(data.reshape(-1, 9)[triangles(*xy.shape[:2], False)])

    def glow(self, at, radius, tint, alpha, shade=False):
        if alpha <= 0.001:
            return
        st = np.array([[[-1, -1], [1, -1]], [[-1, 1], [1, 1]]], float)
        self.mesh(at + st * radius, st, tint, alpha, 2 if shade else 1)

    def pin(self, at, r, tint, alpha=1.0):
        if r <= 0 or alpha <= 0.001:
            return
        st = np.array([[[-1, -1], [1, -1]], [[-1, 1], [1, 1]]], float)
        self.mesh(at + st * 4 * r, st * 4, tint, alpha, 0)

    def ink(self, xy, width, tint, alpha=1.0, caps=True):
        if len(xy) < 2 or np.max(alpha) < 0.001:
            return
        p = np.asarray(xy, float)
        normal = norm(np.gradient(p, axis=0))[:, ::-1] * [1, -1]
        radii = np.broadcast_to(np.asarray(width, float), (len(p),)) * 0.5
        a = np.broadcast_to(np.asarray(alpha, float), (len(p),))
        shift = normal * (radii * 4)[:, None]
        self.mesh(np.stack((p - shift, p + shift), axis=1), [[-4, 0], [4, 0]], tint, a[:, None], 0)
        if caps:
            for i in [0, -1]:
                self.pin(p[i], radii[i], tint, a[i])


def bead(c, p, r, tint, a):
    c.glow(p, r * 5, tint, a * 0.6)
    c.pin(p, r, tint, a)


def signal(c, route, q, t, tint, level, weight=1.0, dashed=False):
    if level < 0.002 or q <= 0:
        return
    u = np.linspace(0, q, max(12, int(q * route.length * 0.6)))
    p = route.at(u)
    unit = norm(np.gradient(p, axis=0))[:, ::-1] * [1, -1]
    d = u * route.length
    # The envelope and pulse both use arc length. Branches remain distinct on a phone.
    flank = np.maximum(0, np.sin(u * pi / max(0.001, q))) ** 0.62
    envelope = (0.5 + 0.5 * np.cos((d / 115 - t * 2.7) * 2 * pi)) ** 3
    strength = (0.60 + 0.35 * envelope) * level
    if dashed:
        strength *= 0.28 + 0.72 * (0.5 + 0.5 * np.cos(d / 29 * 2 * pi)) ** 0.65
    c.ink(p, weight * (5.8 + 3.1 * envelope), tint, strength)
    for m in (-1, 1):
        gap = flank * (7 + 5 * envelope) * weight
        c.ink(
            p + unit * (gap * m)[:, None],
            1.7 * weight,
            tint,
            level * flank * (0.46 + 0.47 * envelope),
            False,
        )
    # Tapered travelling crest with a soft round head.
    tail = np.clip(1 - (d[-1] - d) / 128, 0, 1)
    c.ink(p, (1 + 6 * tail) * weight, tint, tail**2 * level)
    bead(c, p[-1], weight * 8.6, tint, level)


def radiate(c, origin, t, level, tint, lo, hi, radius, speed=1.2):
    if level < 0.002:
        return
    u = np.linspace(0, 1, 72)
    direction = np.c_[np.cos(lo + (hi - lo) * u), np.sin(lo + (hi - lo) * u)]
    for k in range(3):
        q = (t * speed + k / 3) % 1.0
        a = level * sin(q * pi) ** 1.4
        c.ink(
            origin + radius * (0.18 + 0.82 * q) * direction,
            5.5 * np.sin(u * pi) ** 0.65,
            tint,
            a,
            False,
        )


class PaintedRenderer(Renderer):
    """Reuse the normal stage for actors and native geometry. Never warp a painting."""

    def __init__(self, width=1080):
        super().__init__(width)
        self.paint = program("illustration.glsl")
        self.fields = {}
        self.sheets = {}
        self.paper = g.glGenVertexArrays(1)
        self.overlay = g.glGenVertexArrays(1)
        g.glBindVertexArray(self.overlay)
        g.glBindBuffer(g.GL_ARRAY_BUFFER, self.buf)
        for i, (n, offset) in enumerate(((2, 0), (2, 2), (3, 4), (1, 7), (1, 8))):
            gl.attr(i, n, 9, offset)

    def texture(self, canvas):
        if canvas.path not in self.sheets:
            with Image.open(canvas.path) as im:
                check(im.size == tuple(canvas.size) and im.mode == "RGB", "Recheck source pixels")
                pixels = im.tobytes()
            self.sheets[canvas.path] = gl.tex(*canvas.size, g.GL_RGB8, pixels, g.GL_RGB, mip=True)
        return self.sheets[canvas.path]

    def background(self, stage):
        if not hasattr(stage, "plate"):
            return
        plate, center, zoom = stage.plate
        g.glDisable(g.GL_DEPTH_TEST)
        g.glDisable(g.GL_BLEND)
        # The full-screen triangle uses gl_VertexID and no vertex buffer.
        g.glBindVertexArray(self.paper)
        g.glUseProgram(self.paint)
        gl.bind(0, self.texture(plate))
        gl.u(self.paint, "camera", *center, zoom)
        gl.u(self.paint, "size", *plate.size)
        gl.u(self.paint, "painting", 2.0)
        g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
        g.glBindVertexArray(self.vao)

    def draw(self, stage):
        if hasattr(stage, "field"):
            # Parameterized laboratory fields use the same AA and viewport as the illustration.
            name, uniforms = stage.field
            check(name in ("refraction", "ripples"), "Unknown field")
            if name not in self.fields:
                self.fields[name] = program(name + ".glsl")
            shader = self.fields[name]
            self.world.clear()
            g.glDisable(g.GL_DEPTH_TEST)
            g.glDisable(g.GL_BLEND)
            g.glBindVertexArray(self.paper)
            g.glUseProgram(shader)
            gl.u(shader, "camera", *stage.view, stage.zoom)
            for label, values in uniforms.items():
                gl.u(shader, label, *values)
            g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
            return self.resolve()
        if not hasattr(stage, "canvas"):
            g.glBindVertexArray(self.vao)
            return super().draw(stage)
        c = stage.canvas
        self.world.clear()
        g.glDisable(g.GL_DEPTH_TEST)
        g.glDisable(g.GL_BLEND)
        # The full-screen triangle uses gl_VertexID and no vertex buffer.
        g.glBindVertexArray(self.paper)
        g.glUseProgram(self.paint)
        gl.bind(0, self.texture(c))
        gl.u(self.paint, "camera", *stage.view, stage.zoom)
        gl.u(self.paint, "size", *c.size)
        gl.u(self.paint, "painting", 1.0)
        g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
        if c.batches:
            g.glBindVertexArray(self.overlay)
            vertices = np.concatenate(c.batches)
            g.glBindBuffer(g.GL_ARRAY_BUFFER, self.buf)
            g.glBufferData(g.GL_ARRAY_BUFFER, vertices.nbytes, vertices, g.GL_STREAM_DRAW)
            gl.u(self.paint, "painting", 0.0)
            g.glEnable(g.GL_BLEND)
            g.glBlendFunc(g.GL_ONE, g.GL_ONE_MINUS_SRC_ALPHA)
            g.glDrawArrays(g.GL_TRIANGLES, 0, len(vertices))
            g.glDisable(g.GL_BLEND)
        return self.resolve()

    def resolve(self):
        g.glBindFramebuffer(g.GL_READ_FRAMEBUFFER, self.world.id)
        g.glBindFramebuffer(g.GL_DRAW_FRAMEBUFFER, self.result.id)
        g.glBlitFramebuffer(
            0,
            0,
            self.world.w,
            self.world.h,
            0,
            0,
            self.w,
            self.h,
            g.GL_COLOR_BUFFER_BIT,
            g.GL_LINEAR,
        )
        self.result.use()
        return g.glReadPixels(0, 0, self.w, self.h, g.GL_RGB, g.GL_UNSIGNED_BYTE)
