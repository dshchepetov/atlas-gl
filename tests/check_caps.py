"""GPU regression check for bridge-level shots. Run with python tests/check_caps.py."""

import sys
from pathlib import Path

import glfw
import numpy as np
from OpenGL import GL as g
from OpenGL.GL.shaders import compileProgram, compileShader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "atlas_gl"))
from glkit import Target, attr, glbuf, matrix, setup, u


def check(shader):
    src = shader.read_text(encoding="utf-8-sig")
    program = compileProgram(
        compileShader("#version 450 core\n#define VERTEX\n" + src, g.GL_VERTEX_SHADER),
        compileShader("#version 450 core\n" + src, g.GL_FRAGMENT_SHADER),
    )
    vao = g.glGenVertexArrays(1)
    g.glBindVertexArray(vao)
    g.glUseProgram(program)
    g.glClearColor(0, 0, 0, 0)
    g.glEnable(g.GL_DEPTH_TEST)
    u(program, "opacity", 1.0)
    for w, h in [(256, 160), (160, 256)]:
        u(program, "canvas", w, h)
        matrix(program, "vp", np.diag([2 / w, 2 / h, 1, 1]))
        for scale in [1, 2]:
            target = Target(w * scale, h * scale)
            for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                tangent = np.array([dx, dy, 0.0])
                points = np.array([-56 * tangent, -24 * tangent, 8 * tangent])
                geometry = np.c_[points, np.repeat([32 * tangent], 3, axis=0)]
                v = np.repeat(np.pad(geometry, ((1, 1), (0, 0)), mode="edge"), 2, axis=0)
                buf = glbuf(v.astype("f4"))
                attr(0, 3, 6, 0)
                attr(1, 3, 6, 3)
                for distance in [0, 8]:
                    # A moving tip between two samples and the final settled endpoint.
                    u(program, "lastRow", 2)
                    u(program, "tip", *(distance * tangent))
                    u(program, "tipTangent", *(32 * tangent))
                    target.clear()
                    g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, len(v))
                    raw = g.glReadPixels(0, 0, w * scale, h * scale, g.GL_RGBA, g.GL_FLOAT)
                    alpha = np.asarray(raw).reshape(h * scale, w * scale, 4)[:, :, 3]

                    def sample(along, side):
                        x = (w / 2 + dx * (distance + along) - dy * side) * scale
                        y = (h / 2 + dy * (distance + along) + dx * side) * scale
                        return float(alpha[int(y), int(x)])

                    assert sample(2, 0) > 0.8, "flat cut at the tip"
                    assert sample(3, 0) > sample(3, 8), "square end"
                    assert sample(8, 0) > sample(13, 0) > sample(21, 0), "abrupt glow"
                    assert sample(22, 0) < 0.001, "glow leaks past the guard row"
                    assert sample(-distance - 57, 0) > 0.6, "flat cut at the start"
                g.glDeleteBuffers(1, [buf])
    print("Round ends passed in both orientations, four directions and both quality modes.")


if __name__ == "__main__":
    setup()
    try:
        check(ROOT / "atlas_gl/world_path.glsl")
    finally:
        glfw.terminate()
