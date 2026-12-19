"""An original timber stronghold, scene-scale model on a turned bronze and slate die."""

from math import cos, pi, sin
from random import Random

import numpy as np
from common import norm
from glkit import Target, attr, bind, glbuf, look, matrix, u
from OpenGL import GL as g

import __main__ as c


def fort():
    mesh = []
    rng = Random(115)

    def face(points, col):
        a, b, d = points[:3]
        n = norm(np.cross(np.subtract(b, a), np.subtract(d, a)))
        for i in range(2, len(points)):
            for p in (a, points[i - 1], points[i]):
                mesh.append([*p, *n, *col])

    def ring(x, y, r, z, sides, phase):
        return [
            (x + cos(phase + i * 2 * pi / sides) * r, y + sin(phase + i * 2 * pi / sides) * r, z)
            for i in range(sides)
        ]

    def frustum(x, y, r, s, z, h, col, n=48, phase=0.0):
        top = ring(x, y, s, z + h, n, phase)
        low = ring(x, y, r, z, n, phase)
        for i in range(n):
            face((low[i - 1], low[i], top[i], top[i - 1]), col)
        face(top, col)

    gold = (0.91, 0.612, 0.234)
    wood = np.array([0.56, 0.325, 0.172])
    black = (0.092, 0.075, 0.062)
    rock = (0.28, 0.25, 0.19)
    for r, s, z, h, col in [
        (1.0, 1.0, -0.08, 0.05, black),
        (1.0, 0.992, -0.033, 0.02, gold),
        (0.979, 0.966, -0.013, 0.079, black),
        (0.994, 0.987, 0.049, 0.03, gold),
        (0.977, 0.963, 0.079, 0.03, rock),
        (0.948, 0.916, 0.105, 0.02, (0.465, 0.413, 0.225)),
    ]:
        frustum(0, 0, r, s, z, h, col, 128)

    def block(x, y, z, w, l, h, col, angle=0.0, roof=0.0):
        def p(a, b, k):
            return x + cos(angle) * a - sin(angle) * b, y + sin(angle) * a + cos(angle) * b, z + k

        def deck(k):
            return [p(a * w, b * l, k) for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]

        a, b = deck(0), deck(h)
        for i in range(4):
            face([a[i - 1], a[i], b[i], b[i - 1]], col)
        face(b, col)
        if roof:
            color = rng.choice(
                [
                    (0.39, 0.17, 0.073),
                    (0.784, 0.42, 0.196),
                    (0.43, 0.328, 0.229),
                    (0.713, 0.536, 0.309),
                    (0.283, 0.211, 0.125),
                ]
            )
            w *= 1.23
            l *= 1.24
            e = deck(h)
            t = p(0, l, h + roof)
            v = p(0, -l, h + roof)
            face([e[0], e[1], v], wood)
            face([e[2], e[3], t], wood)
            face([e[1], e[2], t, v], color)
            face([e[3], e[0], v, t], color)
            for i in (-0.43, 0.43):
                x0, y0, z0 = p(i * w, -l * 0.834, h * 0.46)
                block(x0, y0, z0, 0.012, 0.008, 0.024, (1.5, 0.87, 0.327), angle)

    def tower(x, y, r, h, heading=0.0, flag=False):
        for i in range(10):
            frustum(
                x,
                y,
                r,
                r * 0.936,
                0.126 + i * h * 0.1,
                h * 0.102,
                wood * (1.0 + 0.23 * cos(i * 3)),
                8,
                heading,
            )
        z = 0.126 + h
        frustum(x, y, r * 1.22, r * 1.15, z, 0.026, gold, 8, heading)
        frustum(x, y, r, r, z + 0.026, 0.062, black, 8, heading)
        for a, b, d in ring(x, y, r, z + 0.026, 8, heading):
            frustum(a, b, 0.009, 0.009, d, 0.075, wood, 5)
        frustum(x, y, r * 1.35, 0.014, z + 0.083, r * 1.57, (0.42, 0.19, 0.075), 8, heading)
        cap = z + 0.08 + r * 1.57
        frustum(x, y, 0.017, 0.007, cap, 0.05, gold, 6)
        if flag:
            frustum(x, y, 0.006, 0.003, cap, 0.198, wood, 5)
            face(
                [
                    (x, y, cap + 0.117),
                    (x + 0.18, y + 0.012, cap + 0.116),
                    (x + 0.11, y + 0.02, cap + 0.156),
                    (x + 0.18, y + 0.025, cap + 0.2),
                    (x, y, cap + 0.2),
                ],
                (0.93, 0.12, 0.028),
            )

    for j in range(161):
        a = 2 * pi * j / 161
        if sin(a) < -0.99:
            continue
        z = 0.177 + 0.026 * (j % 3 == 0)
        x, y = 0.868 * cos(a), 0.868 * sin(a)
        frustum(x, y, 0.022, 0.021, 0.12, z, wood * rng.uniform(0.77, 1.3), 6)
        frustum(x, y, 0.022, 0.002, 0.12 + z, 0.04, (0.79, 0.511, 0.285), 6)
    for j in range(10):
        a = j * 2 * pi / 10
        tower(0.829 * cos(a), 0.829 * sin(a), 0.085, 0.249 + 0.056 * (sin(a) > 0.05), a)
    for x in (-0.159, 0.159):
        tower(x, -0.814, 0.093, 0.316)
    block(0, -0.846, 0.125, 0.11, 0.041, 0.201, (0.067, 0.046, 0.026))
    block(0, -0.838, 0.314, 0.161, 0.075, 0.126, wood * 1.22, 0, 0.108)
    for n, r in [(17, 0.65), (10, 0.427)]:
        for i in range(n):
            a = 2 * pi * (i + 0.1) / n
            if abs(cos(a)) < 0.235 and sin(a) < 0:
                continue
            block(
                r * cos(a),
                r * sin(a),
                0.124,
                0.069,
                0.094,
                rng.uniform(0.166, 0.318),
                wood * rng.uniform(0.9, 1.65),
                a + pi * 0.5,
                0.116,
            )
    block(0.0, 0.13, 0.12, 0.244, 0.157, 0.335, wood * 1.35, 0.0, 0.175)
    tower(-0.17, 0.085, 0.138, 0.552, 0.25, True)
    tower(0.138, 0.21, 0.122, 0.439, 0.25)
    return np.array(mesh, "f4")


selected = None


def init(model=True):
    global obj, texture, depth, prog, count, light
    prog = c.load("town")
    texture = Target(1024, 1024, True)
    depth = Target(2048, 2048, True, False)
    obj = g.glGenVertexArrays(1)
    g.glBindVertexArray(obj)
    if isinstance(model, str):
        from contracts import project_file

        vertices = np.load(project_file(model), allow_pickle=False)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 9
            or len(vertices) % 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Expected triangle soup xyz normal rgb")
        vertices = np.ascontiguousarray(vertices, dtype="f4")
    else:
        vertices = fort()
    count = len(vertices)
    glbuf(vertices)
    for i in range(3):
        attr(i, 3, 9, i * 3)
    light, _ = look(c.sun * 5.0, np.array([0.0, 0.0, 0.32]), 2.8)
    depth.clear()
    g.glEnable(g.GL_DEPTH_TEST)
    g.glUseProgram(prog)
    matrix(prog, "vp", light)
    matrix(prog, "sunVP", light)
    g.glDrawArrays(g.GL_TRIANGLES, 0, count)
    g.glDisable(g.GL_DEPTH_TEST)
    bind(12, depth.depth)
    c.frame.use()
    global selected
    selected = model


def model(heat, which=True):
    if selected != which:
        init(which)
    g.glDisable(g.GL_BLEND)
    g.glEnable(g.GL_DEPTH_TEST)
    texture.clear()
    g.glUseProgram(prog)
    g.glBindVertexArray(obj)
    # Tilt follows the main lens, keeping the front gate in view.
    lookdir = norm(c.eye - np.array([*c.shot.camera(c.timer)[:2], 9.0]))
    lookdir = norm(lookdir + np.array([-0.27, -0.82, 0.0]))
    view, _ = look(lookdir * 6.0 + [0, 0, 0.25], np.array([0.0, 0.0, 0.25]), 2.15)
    matrix(prog, "vp", view)
    u(prog, "sun", *c.sun)
    u(prog, "view", *lookdir)
    u(prog, "fire", heat)
    u(prog, "time", c.timer)
    g.glDrawArrays(g.GL_TRIANGLES, 0, count)
    g.glDisable(g.GL_DEPTH_TEST)
    g.glEnable(g.GL_BLEND)
    c.frame.use()
    return texture.tex
