"""OpenGL primitives and camera math. All drawing uses a hidden GLFW window."""

import ctypes
import math
from math import radians

import glfw
import numpy as np
from common import norm
from OpenGL import GL as g

W, H = 1920, 1080
canvas = np.array([W, H])
aspect = 16.0 / 9
d = math.tan(radians(26.5))


def u(p, k, *a):
    i = g.glGetUniformLocation(p, k)
    if i >= 0:
        getattr(g, "glUniform" + str(len(a)) + "f")(i, *map(float, a))


def matrix(p, k, m):
    i = g.glGetUniformLocation(p, k)
    if i >= 0:
        g.glUniformMatrix4fv(i, 1, True, np.ascontiguousarray(m, "f4"))


def bind(i, tx):
    g.glActiveTexture(g.GL_TEXTURE0 + i)
    g.glBindTexture(g.GL_TEXTURE_2D, tx)


def tex(w, h, fmt=g.GL_RGBA16F, data=None, mode=g.GL_RGBA, linear=True, mip=False):
    a = g.glGenTextures(1)
    bind(14, a)
    g.glTexImage2D(
        g.GL_TEXTURE_2D,
        0,
        fmt,
        w,
        h,
        0,
        mode,
        g.GL_FLOAT if mode == g.GL_DEPTH_COMPONENT else g.GL_UNSIGNED_BYTE,
        data,
    )
    f = g.GL_LINEAR if linear else g.GL_NEAREST
    g.glTexParameteri(g.GL_TEXTURE_2D, g.GL_TEXTURE_MAG_FILTER, f)
    g.glTexParameteri(
        g.GL_TEXTURE_2D, g.GL_TEXTURE_MIN_FILTER, g.GL_LINEAR_MIPMAP_LINEAR if mip else f
    )
    for k in (g.GL_TEXTURE_WRAP_S, g.GL_TEXTURE_WRAP_T):
        g.glTexParameteri(g.GL_TEXTURE_2D, k, g.GL_CLAMP_TO_EDGE)
    if mip:
        g.glGenerateMipmap(g.GL_TEXTURE_2D)
        if glfw.extension_supported("GL_EXT_texture_filter_anisotropic"):
            g.glTexParameterf(g.GL_TEXTURE_2D, 0x84FE, min(8.0, float(g.glGetFloatv(0x84FF))))
    return a


class Target:
    def __init__(self, w, h, depth=True, color=True, fmt=g.GL_RGBA16F):
        self.w, self.h = w, h
        self.id = g.glGenFramebuffers(1)
        self.use()
        if color:
            self.tex = tex(w, h, fmt)
            g.glFramebufferTexture2D(
                g.GL_FRAMEBUFFER, g.GL_COLOR_ATTACHMENT0, g.GL_TEXTURE_2D, self.tex, 0
            )
        else:
            g.glDrawBuffer(g.GL_NONE)
            g.glReadBuffer(g.GL_NONE)
        if depth:
            self.depth = tex(
                w, h, g.GL_DEPTH_COMPONENT32F, mode=g.GL_DEPTH_COMPONENT, linear=not color
            )
            if not color:
                g.glTexParameteri(
                    g.GL_TEXTURE_2D, g.GL_TEXTURE_COMPARE_MODE, g.GL_COMPARE_REF_TO_TEXTURE
                )
                g.glTexParameteri(g.GL_TEXTURE_2D, g.GL_TEXTURE_COMPARE_FUNC, g.GL_LEQUAL)
            g.glFramebufferTexture2D(
                g.GL_FRAMEBUFFER, g.GL_DEPTH_ATTACHMENT, g.GL_TEXTURE_2D, self.depth, 0
            )
        assert g.glCheckFramebufferStatus(g.GL_FRAMEBUFFER) == g.GL_FRAMEBUFFER_COMPLETE

    def use(self):
        g.glBindFramebuffer(g.GL_FRAMEBUFFER, self.id)
        g.glViewport(0, 0, self.w, self.h)

    def clear(self):
        self.use()
        g.glClear(g.GL_DEPTH_BUFFER_BIT | g.GL_COLOR_BUFFER_BIT)


def look(eye, target, ortho=0):
    F = norm(target - eye)
    R = norm(np.cross(F, [0, 0, 1.0]))
    T = np.cross(R, F)
    rot = np.stack([R, T, -F])
    view = np.eye(4)
    view[:3, :3] = rot
    view[:3, 3] = -rot @ eye
    n, f = 1.0, 18000.0
    if ortho:
        pr = np.diag([2 / ortho, 2 / ortho, -2 / (f - n), 1.0])
        pr[2, 3] = -(f + n) / (f - n)
    else:
        pr = np.array(
            [
                [1 / d, 0, 0, 0],
                [0, aspect / d, 0, 0],
                [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
                [0, 0, -1.0, 0.0],
            ]
        )
    return pr @ view, (F, R * d, T * d / aspect)


def glbuf(a, target=g.GL_ARRAY_BUFFER):
    buf = g.glGenBuffers(1)
    g.glBindBuffer(target, buf)
    g.glBufferData(target, a.nbytes, np.ascontiguousarray(a), g.GL_STATIC_DRAW)
    return buf


def attr(i, size, stride, delta):
    g.glEnableVertexAttribArray(i)
    g.glVertexAttribPointer(i, size, g.GL_FLOAT, False, stride * 4, ctypes.c_void_p(delta * 4))


def setup():
    if not glfw.init():
        raise RuntimeError("No GLFW")
    glfw.window_hint(glfw.VISIBLE, 0)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 5)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(64, 64, "Atlas GL", None, None)
    if not win:
        raise RuntimeError(
            "Cannot create an OpenGL 4.5 context. Check the display and graphics driver."
        )
    glfw.make_context_current(win)
    card = g.glGetString(g.GL_RENDERER).decode()
    print(card, W, H, flush=True)
    if not g.glGetString(g.GL_VERSION):
        raise RuntimeError("OpenGL 4.5 core context required")
    g.glPixelStorei(g.GL_PACK_ALIGNMENT, 1)
    g.glPixelStorei(g.GL_UNPACK_ALIGNMENT, 1)
    return win


def project(points, vp):
    clip = np.column_stack([points, np.ones(len(points))]) @ vp.T
    return (clip[:, :2] / np.maximum(0.01, clip[:, 3, None]) + 1.0) * canvas * 0.5
