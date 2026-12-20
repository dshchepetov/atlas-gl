"""Atlas GL portrait stage. Author in 1080 x 1920 pixels, y down, +z toward lens."""

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import glkit as gl
from glkit import Target, g, glfw
from OpenGL.GL.shaders import compileProgram, compileShader
from scipy.interpolate import CubicSpline, PchipInterpolator


def ease(a, b, t):
    u = min(1.0, max(0.0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def mix(a, b, t):
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def norm(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


@lru_cache(None)
def rgb(code):
    return np.array(tuple(bytes.fromhex(code)), dtype=float) / 255.0


def color(c):
    return rgb(c) if isinstance(c, str) else np.asarray(c)


def curve(points, n=48):
    a = np.asarray(points, dtype=float)
    if len(a) == 2:
        return np.linspace(*a, n)
    return CubicSpline(np.linspace(0, 1, len(a)), a, bc_type="natural")(np.linspace(0, 1, n))


@lru_cache(None)
def circle(n):
    a = np.arange(n) * math.tau / n
    return np.cos(a), np.sin(a)


@lru_cache(None)
def triangles(rings, sides, closed):
    i = np.arange((rings - 1) * sides).reshape(-1, sides)
    j = np.roll(i, -1, axis=1)
    if not closed:
        i, j = i[:, :-1], j[:, :-1]
    return np.stack((i, j, j + sides, i, j + sides, i + sides), axis=-1).ravel().astype("uint32")


class Stage:
    """One indexed batch for 3D surfaces, path ribbons and painted backgrounds."""

    def __init__(self):
        self.vertices, self.faces, self.count = [], [], 0
        self.rotation, self.center = np.eye(3), np.zeros(3)
        self.view = np.array([540.0, 960.0])
        self.zoom = 1.0
        self.flash = 0.0

    def camera(self, center, zoom):
        self.view, self.zoom = np.asarray(center), zoom

    def transform(self, center=(0, 0, 0), rotation=np.eye(3)):
        self.center, self.rotation = np.array(center), rotation

    def world(self, point):
        return np.asarray(point) @ self.rotation.T + self.center

    def mesh(self, points, faces, c, group=0, normals=None):
        p = self.world(points.reshape(-1, 3))
        data = np.empty((len(p), 10), np.float32)
        data[:, :3] = p
        data[:, 3:6] = 0 if normals is None else normals.reshape(-1, 3) @ self.rotation.T
        data[:, 6:9] = color(c).reshape(-1, 3)
        data[:, 9] = group
        self.vertices.append(data)
        self.faces.append(faces + self.count)
        self.count += len(p)

    def surface(self, points, c, group=0, closed=True, shade=True):
        normals = None
        if shade:
            across = (
                (np.roll(points, -1, 1) - np.roll(points, 1, 1))
                if closed
                else np.gradient(points, axis=1)
            )
            normals = norm(np.cross(np.gradient(points, axis=0), across))
        self.mesh(points, triangles(*points.shape[:2], closed), c, group, normals)

    def ball(self, xyz, radius, c, group=0, n=28, rotation=None):
        x, y = circle(n)
        lat = np.linspace(-1.568, 1.568, n // 2 + 1)[:, None]
        co = np.cos(lat)
        unit = np.stack((co * x, np.sin(lat) * np.ones_like(x), co * y), axis=-1)
        p = unit * radius
        normals = norm(unit / np.asarray(radius))
        if rotation is not None:
            p, normals = p @ rotation.T, normals @ rotation.T
        self.mesh(p + xyz, triangles(*p.shape[:2], True), c, group, normals)

    def tube(self, points, radii, c, group=0, depth=1.0, n=28, sides=16, seed=(0, 0, 1), caps=True):
        line = curve(points, n)
        t = norm(np.gradient(line, axis=0))
        # Parallel transport avoids a sudden twist as the wrist passes the camera axis.
        direction = np.asarray(seed)
        if abs(np.dot(t[0], direction)) > 0.96:
            direction = np.eye(3)[np.argmin(np.abs(t[0]))]
        u = np.empty_like(t)
        u[0] = norm(np.cross(t[0], direction))
        for i in range(1, len(t)):
            b = t[i - 1] + t[i]
            u[i] = u[i - 1] - b * (2 * np.dot(u[i - 1], b) / max(1e-8, np.dot(b, b)))
        v = np.cross(t, u)
        x, y = circle(sides)
        if np.isscalar(radii):
            r = float(radii)
        else:
            r = PchipInterpolator(np.linspace(0, 1, len(radii)), radii)(np.linspace(0, 1, n))[
                :, None, None
            ]
        p = line[:, None] + r * (
            u[:, None] * x[None, :, None] + v[:, None] * y[None, :, None] * depth
        )
        if caps:
            # Hemispheres in the transported end frames. Close even a sleeve seen along its axis.
            a = np.linspace(0.001, math.pi / 2, 7)[:-1, None, None]
            ends = []
            for i, sign in ((0, -1), (-1, 1)):
                rad = r if np.isscalar(r) else r[i]
                ends.append(line[i] + np.sin(a) * (p[i] - line[i]) + sign * np.cos(a) * t[i] * rad)
            p = np.concatenate((ends[0], p, ends[1][::-1]))
        self.surface(p, c, group)

    def fill(self, contour, z, c, group=0, center=None):
        """Convex or star-shaped polygon. Use ribbons for arbitrary bends."""
        xy = np.asarray(contour)
        pivot = xy.mean(axis=0) if center is None else center
        p = np.column_stack((np.vstack((pivot, xy)), np.full(len(xy) + 1, z)))
        i = np.arange(1, len(xy) + 1, dtype="uint32")
        self.mesh(p, np.stack((0 * i, i, np.roll(i, -1)), axis=1).ravel(), c, group)

    def disc(self, x, y, z, rx, ry, c, group=0, n=48):
        u, v = circle(n)
        self.fill(np.column_stack((x + u * rx, y + v * ry)), z, c, group)

    def rect(self, x, y, z, w, h, c, r=0, group=0):
        r = min(r, w * 0.5, h * 0.5)
        if not r:
            poly = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        else:
            a = np.linspace(0, np.pi / 2, 9)
            poly = np.concatenate(
                [
                    np.column_stack(
                        (cx + r * np.cos(a + i * np.pi / 2), cy + r * np.sin(a + i * np.pi / 2))
                    )
                    for i, (cx, cy) in enumerate(
                        [
                            (x + w - r, y + h - r),
                            (x + r, y + h - r),
                            (x + r, y + r),
                            (x + w - r, y + r),
                        ]
                    )
                ]
            )
        self.fill(poly, z, c, group)

    def ribbon(self, xy, z, width, c, group=0, rounded=True):
        p = np.asarray(xy, dtype=float)
        t = norm(np.gradient(p, axis=0))
        right = t[:, ::-1] * [1, -1]
        r = np.broadcast_to(np.asarray(width), (len(p),))[:, None] * 0.5
        points = np.empty((len(p), 2, 3))
        points[:, 0, :2], points[:, 1, :2] = p + r * right, p - r * right
        points[:, :, 2] = z
        self.surface(points, c, group, closed=False, shade=False)
        if rounded:
            for i in (0, -1):
                radius = float(r[i, 0])
                if radius > 0.05:
                    self.disc(*p[i], z, radius, radius, c, group, n=32)

    def stroke(self, xy, z, width, c, group=0, n=48):
        path = curve(xy, n)
        if not np.isscalar(width):
            width = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(width)), width)
        self.ribbon(path, z, width, c, group)

    def wash(self, x, y, z, w, h, top, bottom):
        p = np.array([[[x, y, z], [x + w, y, z]], [[x, y + h, z], [x + w, y + h, z]]])
        self.surface(
            p, np.repeat([color(top), color(bottom)], 2, axis=0), closed=False, shade=False
        )


def program(name):
    src = (HERE / name).read_text(encoding="utf-8")
    return compileProgram(
        compileShader("#version 450 core\n#define VERTEX\n" + src, g.GL_VERTEX_SHADER),
        compileShader("#version 450 core\n" + src, g.GL_FRAGMENT_SHADER),
    )


class Renderer:
    def __init__(self, width=1080, aa=2):
        self.w, self.h = w, h = width, width * 16 // 9
        gl.W, gl.H = w * aa, h * aa
        self.win = gl.setup()
        self.world = Target(gl.W, gl.H)
        self.result = Target(w, h, False, True, g.GL_RGBA8)
        self.scene, self.post = program("paint.glsl"), program("ink.glsl")
        self.vao = g.glGenVertexArrays(1)
        g.glBindVertexArray(self.vao)
        self.buf, self.index = g.glGenBuffers(2)
        g.glBindBuffer(g.GL_ARRAY_BUFFER, self.buf)
        for i, (n, offset) in enumerate(((3, 0), (3, 3), (3, 6), (1, 9))):
            gl.attr(i, n, 10, offset)
        g.glBindBuffer(g.GL_ELEMENT_ARRAY_BUFFER, self.index)

    def background(self, stage):
        if hasattr(stage, "plate"):
            raise ValueError("Use the painted renderer for a scene plate")

    def draw(self, stage):
        vertices = np.concatenate(stage.vertices)
        indices = np.concatenate(stage.faces).astype("uint32", copy=False)
        self.world.clear()
        self.background(stage)
        g.glEnable(g.GL_DEPTH_TEST)
        g.glDepthFunc(g.GL_LEQUAL)
        g.glUseProgram(self.scene)
        gl.u(self.scene, "camera", *stage.view, stage.zoom)
        softness = ease(0.73, 1.58, stage.zoom) if getattr(stage, "portrait", False) else 0.0
        gl.u(self.scene, "softness", softness)
        g.glBufferData(g.GL_ARRAY_BUFFER, vertices.nbytes, vertices, g.GL_STREAM_DRAW)
        g.glBufferData(g.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, g.GL_STREAM_DRAW)
        g.glDrawElements(g.GL_TRIANGLES, indices.size, g.GL_UNSIGNED_INT, None)
        self.result.use()
        g.glDisable(g.GL_DEPTH_TEST)
        g.glUseProgram(self.post)
        gl.bind(0, self.world.tex)
        gl.bind(1, self.world.depth)
        gl.u(self.post, "viewport", self.w, self.h)
        gl.u(self.post, "flash", stage.flash)
        gl.u(self.post, "softness", softness)
        g.glDrawArrays(g.GL_TRIANGLES, 0, 3)
        return g.glReadPixels(0, 0, self.w, self.h, g.GL_RGB, g.GL_UNSIGNED_BYTE)

    def close(self):
        glfw.destroy_window(self.win)
        glfw.terminate()
