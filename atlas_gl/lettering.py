"""Rasterize labels and route ribbons at the final viewport scale."""

import math
from functools import lru_cache
from math import cos, pi, sin

import cv2
import numpy as np
from common import fontdir, getZ, mix, sm
from glkit import Target, attr, bind, glbuf, tex, u
from OpenGL import GL as g
from PIL import Image, ImageChops, ImageDraw, ImageFont
from route_clip import visible_runs
from scipy.ndimage import gaussian_filter1d

import __main__ as c

milk = (1.0, 0.962, 0.839)
gold = (1.0, 0.808, 0.437)
white = (1.0, 1.0, 1.0)
black = (0.018, 0.021, 0.022)
red = (1.0, 0.375, 0.195)
imgs = {}
footprints = {}
hulls = {}


def register(key, pixels, integrated=False):
    # Textures arrive with row zero at the bottom. Ignore transparent padding and faint shadows.
    solid = pixels[:, :, 3] >= 160
    hulls[key] = pixels[:, :, 3].copy()
    h, w = solid.shape
    rows = np.flatnonzero(solid.sum(axis=1) >= max(1, 0.03 * w))
    if not len(rows):
        return
    lo, hi = rows[0], rows[-1]
    y = int(lo + (hi - lo) * 0.15)
    ys, xs = np.where(solid[lo : y + 1])
    if not len(xs):
        return
    # Use an actual opaque point in the lower hull, including on asymmetric sprites.
    j = np.argmin((xs - np.median(xs)) ** 2 + (ys + lo - y) ** 2)
    footprints[key] = (
        integrated,
        (lo + 0.5) / h,
        np.array([(xs[j] + 0.5) / w - 0.5, (ys[j] + lo + 0.5) / h - 0.5]),
    )


def init_art():
    global pict, pen, imgs, stroke, buffer
    pict = c.load("overlay")
    pen = c.load("path")
    stroke = g.glGenVertexArrays(1)
    g.glBindVertexArray(stroke)
    buffer = glbuf(np.zeros((5500, 4), "f4"))
    attr(0, 4, 4, 0)
    bind(6, tex(2, 2, g.GL_RGBA8, np.zeros((2, 2, 4), "u1")))


def xy(p, x, y):
    return np.array(p) + np.array([x, y])


def draw(mode, p, w, h, op=1.0, tx=None, col=white, amt=0.0, rot=0.0, phase=0.0):
    if op < 0.002 or w <= 0.01 or h <= 0.01:
        return
    g.glUseProgram(pict)
    u(pict, "canvas", *c.canvas)
    g.glBindVertexArray(c.screenquad)
    if tx is not None:
        bind(6, tx)
    u(pict, "box", *p, w, h)
    u(pict, "mode", mode)
    u(pict, "value", amt)
    u(pict, "tilt", rot)
    u(pict, "phase", phase)
    u(pict, "tint", *col)
    u(pict, "opacity", op)
    u(pict, "time", c.timer)
    g.glDrawArraysInstanced(g.GL_TRIANGLES, 0, 6, 16 if mode == 4 and amt > 0.0 else 1)


def halo(p, w, h, a, col=black):
    draw(5, p, w, h, a, col=col)


@lru_cache(64)
def _face(family, subset):
    return ImageFont.truetype(str(fontdir / (family + "-" + subset + ".woff2")), 48)


@lru_cache(2048)
def _subset(family, ch):
    # Cyrillic punctuation, diacritics and historic names cross WOFF2 subset boundaries.
    primary = "cyrillic" if 1024 <= ord(ch) < 1328 else "latin"
    for subset in dict.fromkeys((primary, "latin", "cyrillic", "latin-ext", "cyrillic-ext")):
        if not (fontdir / (family + "-" + subset + ".woff2")).is_file():
            continue
        face = _face(family, subset)
        mask = face.getmask(ch)
        if (mask.getbbox() or ch in " \u00a0\u202f") and bytes(mask) != bytes(
            face.getmask(chr(0x10FFFF))
        ):
            return subset
    raise ValueError(
        f"Atlas: no glyph U+{ord(ch):04X} in {family}. Use a character the bundled fonts have."
    )


def arc_ink(txt, fonts, family, size, spacing, bend):
    # Each glyph stays rigid on a shared baseline. Bend is signed rise / advance.
    faces = [fonts[_subset(family, ch)] for ch in txt]
    widths = [f.getlength(ch) for ch, f in zip(txt, faces)]
    length = sum(widths) + spacing * 3 * (len(txt) - 1)
    if length <= 0 or length > 4920 or not 0 < abs(bend) <= 0.14:
        raise ValueError(f"Invalid region title or curvature: {txt}")
    pad = 6 * size
    image = Image.new("L", (int(length) + 2 * pad, 2 * pad + int(abs(bend) * length) + 2))
    left = 0.0
    for ch, f, w in zip(txt, faces, widths):
        t = (left + w / 2) / length - 0.5
        # PIL's screen y is downward, a positive bend arches up.
        y = pad + length * (4 * bend * t * t + max(0.0, -bend))
        if not ch.isspace():
            stamp = Image.new("L", (2 * pad, 2 * pad))
            ImageDraw.Draw(stamp).text(
                (pad - w / 2, pad),
                ch,
                font=f,
                anchor="ls",
                fill=255,
                stroke_width=1 if size < 70 else 2,
            )
            stamp = stamp.rotate(
                -math.degrees(math.atan(8 * bend * t)), resample=Image.Resampling.BICUBIC
            )
            x0, y0 = round(left + w / 2), round(y) - pad
            tile = (x0, y0, x0 + 2 * pad, y0 + 2 * pad)
            image.paste(ImageChops.lighter(image.crop(tile), stamp), tile)
        left += w + 3 * spacing
    return image


@lru_cache(None)
def labeltex(txt, size, kind, spacing, bend=0.0):
    family = {
        "title": "CormorantGaramond-700-normal",
        "italic": "CormorantGaramond-600-italic",
        "small": "Oswald-500-normal",
        "serif": "PTSerif-700-normal",
    }[kind]
    fonts = {
        subset: ImageFont.truetype(str(fontdir / (family + "-" + subset + ".woff2")), size * 3)
        for subset in {_subset(family, ch) for ch in txt}
    }
    im = Image.new("L", (5200, 740))
    d = ImageDraw.Draw(im)
    x = 145
    for ch in txt:
        f = fonts[_subset(family, ch)]
        d.text((x, 434), ch, fill=255, font=f, anchor="ls", stroke_width=(1 if size < 70 else 2))
        x += f.getlength(ch) + spacing * 3.0
    if x > im.width - 95 or size > 135:
        raise ValueError(f"Shorten title or reduce type size: {txt}")
    if bend:
        im = arc_ink(txt, fonts, family, size, spacing, bend)
    a, b, w, h = im.getbbox()
    buf = np.array(im.crop((a - 91, b - 78, w + 91, h + 78)))
    shadow = np.minimum(
        255,
        1.52 * cv2.GaussianBlur(buf, (0, 0), 5.0).astype("f4")
        + 4.4 * cv2.GaussianBlur(buf, (0, 0), 21.0).astype("f4"),
    ).astype("u1")
    v = np.ascontiguousarray(np.stack((buf, shadow), axis=-1)[::-1])
    return (
        tex(v.shape[1], v.shape[0], g.GL_RG8, v, g.GL_RG, mip=True),
        v.shape[1] / 3,
        v.shape[0] / 3,
    )


def label(
    txt,
    p,
    size,
    op=1.0,
    kind="title",
    col=milk,
    spacing=0.0,
    rot=0.0,
    align=0,
    shade=0.47,
    scale=1.0,
    bend=0.0,
):
    if op < 0.003:
        return
    tx, w, h = labeltex(txt, size, kind, spacing, bend)
    w *= scale
    h *= scale
    q = xy(p, align * (w * 0.5 - 29), 0)
    if op > 0.72:
        bw, bh = w - 60 * scale, h - 52 * scale
        co, si = abs(cos(rot)), abs(sin(rot))
        c.shot.text_bounds(txt, q, bw * co + bh * si, bh * co + bw * si)
    if shade > 0.0:
        halo(q, w * 1.63, h * 2.15, shade * op)
    draw(2, q, w, h, op, tx, col, rot=rot)


def fade(a, b, fi=0.37, fo=0.38):
    return float(sm(a, a + fi, c.timer) * sm(b, b - fo, c.timer))


def spot(p, op, diam=1.0):
    draw(9, p, 118 * diam, 118 * diam, op * 0.86, col=(1.0, 0.54, 0.133))
    draw(9, p, 49 * diam, 49 * diam, op, col=milk, rot=0.24)


def rule(p, w, op, angle=0.0):
    draw(6, p, w, 3.8, op, col=gold, rot=angle)


@lru_cache(maxsize=1)
def _front_resources(w, h):
    return c.load("front"), Target(w, h, depth=False, fmt=g.GL_R8)


def _front(p, op, attacking=False):
    # Each instance covers one finite segment, with round caps at both ends.
    # The mask uses the native multisample canvas. Never sample it while drawing to it.
    segments = np.ascontiguousarray(np.column_stack((p[:-1], p[1:])), dtype="f4")
    program, mask = _front_resources(c.frame.w, c.frame.h)
    g.glUseProgram(program)
    u(program, "canvas", *c.canvas)
    u(program, "alpha", op)
    u(program, "attacking", float(attacking))
    g.glBindVertexArray(stroke)
    g.glBindBuffer(g.GL_ARRAY_BUFFER, buffer)
    g.glBufferSubData(g.GL_ARRAY_BUFFER, 0, segments.nbytes, segments)
    g.glVertexAttribDivisor(0, 1)
    try:
        mask.use()
        bind(13, 0)
        u(program, "composite", 0.0)
        g.glClearBufferfv(g.GL_COLOR, 0, np.zeros(4, "f4"))
        g.glBlendEquation(g.GL_MAX)
        g.glDrawArraysInstanced(g.GL_TRIANGLE_STRIP, 0, 4, len(segments))
    finally:
        g.glBlendEquation(g.GL_FUNC_ADD)
        g.glVertexAttribDivisor(0, 0)
        c.frame.use()
    bind(13, mask.tex)
    u(program, "composite", 1.0)
    g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, 4)


def trail(
    path,
    amount,
    op=1.0,
    style=0,
    gap=0,
    start=0,
    flat=False,
    contact=None,
    stop=None,
    defence=False,
):
    if op < 0.002 or amount < 0.002:
        return
    height = (
        np.zeros(len(path)) if flat else gaussian_filter1d(np.maximum(getZ(c.hmap, path), 1.6), 13)
    )
    endpoint = None
    for pts, tip in visible_runs(path, height, amount, c.vp, c.canvas):
        end = _stroke(
            pts, op, style, gap if tip else 0, start, contact if tip else None, stop, defence
        )
        if tip:
            endpoint = end
    return endpoint


def _stroke(pts, op, style, gap, start, contact, stop=None, defence=False):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=-1))]
    h = s[-1] - gap
    if h < start + 1:
        return
    ds = np.linspace(start, h, min(2500, round((h - start) * 0.91) + 5))
    p = np.stack([np.interp(ds, s, v) for v in pts.T], axis=1)
    if len(p) > 12:
        smooth = gaussian_filter1d(p, 2.4, axis=0, mode="nearest")
        p = mix(p, smooth, sm(0.0, 7.0, np.minimum(ds - start, h - ds))[:, None])
    if contact is not None:
        delta = contact - p[-1]
        p += delta * sm(h - max(64.0, 3.0 * np.linalg.norm(delta)), h, ds)[:, None]
    end = p[-1]
    if style in (4, 9):
        _front(p, op, style == 9)
        return end
    if style in (0, 1, 3, 5, 6, 7, 8):
        # Include both caps in the strip. The shader measures distance to a finite stroke.
        u0, u1 = p[1] - p[0], p[-1] - p[-2]
        p = np.vstack(
            [
                p[0] - 22 * u0 / max(1e-6, np.linalg.norm(u0)),
                p,
                p[-1] + 22 * u1 / max(1e-6, np.linalg.norm(u1)),
            ]
        )
        ds = np.r_[start - 22.0, ds, h + 22.0]
    n = np.gradient(p, axis=0)
    n = n[:, ::-1] * [1, -1] / np.maximum(0.00001, np.linalg.norm(n, axis=1)[:, None])
    width = 48.0 if style == 2 else 27.0 if style == 6 else 19.0
    if style == 2:
        n[-min(38, len(n)) :] = n[-min(38, len(n))]
    ink = np.empty((len(p), 2, 4), "f4")
    ink[:, :, :2] = p[:, None, :] + n[:, None, :] * np.array([[[-width], [width]]])
    ink[:, :, 2] = np.array([-width, width])
    ink[:, :, 3] = (ds - start)[:, None]
    g.glUseProgram(pen)
    u(pen, "canvas", *c.canvas)
    g.glBindVertexArray(stroke)
    u(pen, "defence", float(defence))
    u(pen, "style", style)
    u(pen, "alpha", op)
    u(pen, "time", min(c.timer, stop) if stop is not None else c.timer)
    u(pen, "head", h - start)
    g.glBindBuffer(g.GL_ARRAY_BUFFER, buffer)
    g.glBufferSubData(g.GL_ARRAY_BUFFER, 0, ink.nbytes, ink)
    g.glDrawArrays(g.GL_TRIANGLE_STRIP, 0, len(p) * 2)
    return end


def date(s, sub, op):
    if op < 0.002:
        return
    halo((201, 1001), 1210, 458, 0.77 * op)
    x = 87.0
    rule((x + 44, 1008), 93.0, op)
    draw(8, (x, 1008), 9, 9, op, col=gold, rot=0.785)
    label(s, (x + 109, 1008), 38, op, "small", gold, 1.7, align=1, shade=0.16)
    if sub:
        label(sub, (x, 940), 51, op, "title", milk, 0.36, align=1, shade=0.4)


def citadel(key, p, size, op, capt=0, labeltext=None, place="under", model=None):
    if op <= 0:
        return
    t = c.timer
    s = size * (0.855 + 0.145 * sm(0.0, 1.0, op))
    color = mix(np.array(gold), np.array(red), capt)
    halo(xy(p, 0.076 * s, -0.053 * s), s * 2.34, s * 0.75, 0.85 * op)
    halo(xy(p, 0.02 * s, 0.07 * s), s * 2.08, s * 1.61, 0.62 * op)
    # Keep one silhouette throughout a move. Camera scale never selects a different city.
    integrated, lo, _ = footprints.get(key, (False, 0.274, None))
    if not model and not integrated:
        draw(3, p, s * 1.04, s * 0.245, op, col=color)
    if capt:
        halo(xy(p, 0, s * 0.14), s * 1.95, s * 1.51, capt * op * 0.82, (1.0, 0.348, 0.035))
    if model:
        import citadel as city

        draw(0, xy(p, 0, s * 0.119), s * 1.09, s * 1.09, op, city.model(capt, model))
    else:
        pos = xy(
            p,
            0,
            s * (0.5 - lo - (0.105 if integrated else 0.016))
            if key in footprints
            else s * (0.184 if key in ["K", "N"] else 0.226),
        )
        draw(10, xy(pos, 0.015 * s, -0.035 * s), s, s, 0.80 * op, imgs[key], black, amt=4.0)
        draw(0, pos, s, s, op, imgs[key], (1.055, 1.04, 0.98), phase=capt)
    if capt:
        for k, (dx, dy, w) in enumerate(
            [(-0.145, 0.24, 0.62), (0.074, 0.21, 0.69), (-0.025, 0.4, 0.77)]
        ):
            draw(7, xy(p, dx * s, (dy + 0.48 * w) * s), s * w * 0.86, s * w, capt * op, phase=k)
        for i in range(35):
            f = (t * (0.68 + 0.17 * cos(i)) + i * 0.61803) % 1.0
            z = 0.27 + 0.86 * f
            x = 0.202 * sin(i * 125.0) - 0.186 * f + 0.042 * cos(0.61 * i + f * 10.0)
            draw(
                9,
                xy(p, x * s, z * s),
                7 + 3 * sin(i),
                12.0,
                op * capt * sin(pi * f),
                col=(1.0, 0.64, 0.18),
            )
    if labeltext and place == "under":
        label(
            labeltext,
            xy(p, 0, -(0.265 if model else 0.213) * s - 29),
            64 if key == "P" else 54,
            op,
            spacing=1.2,
        )


def person(key, p, size, op, name="", role="", death=0.0):
    if op <= 0.003:
        return
    scale = 0.925 + 0.075 * sm(0.0, 1.0, op)
    pos = xy(p, 0.0, (1.0 - op) * -15.0)
    a = op * (1.0 - sm(0.34, 0.91, death))
    halo(xy(pos, 4, -8), size * 2.32, size * 2.12, a * 0.78)
    draw(4, pos, size * scale, size * scale, a, imgs[key], amt=death)
    if name:
        z = xy(pos, 0, -size * 0.5 - 41)
        a *= sm(0.44, 0.07, death)
        label(name, z, 62, a, spacing=0.4)
        if role:
            label(role, xy(z, 0, -54), 35, a, "small", gold, 1.0)
    if death > 0.0:
        for i in range(57):
            r = size * (0.31 + death * (0.42 + 0.52 * abs(cos(i))))
            xy1 = xy(pos, cos(i * 2.39) * r, sin(i * 2.39) * r - 0.51 * size * death**2)
            draw(9, xy1, 13.0, 18.0, op * (1.0 - death), col=gold)


def mover_pose(p, s, boat):
    t = c.timer
    return xy(p, 0, s * 0.39 + (2 * sin(4 * t) if boat else 2.2 * sin(15 * t))), (
        0.033 * sin(2.56 * t) if boat else 0.018 * sin(9.0 * t)
    )


def contact_point(key, p, s, boat):
    center, r = mover_pose(p, s, boat)
    x, y = footprints[key][2] * s
    return xy(center, x * cos(r) - y * sin(r), x * sin(r) + y * cos(r))


def mover(key, p, s, alpha, boat=None, contrast=False):
    if alpha < 0.003:
        return
    anchor = xy(p, 0, s * 0.39)
    if key == "ship" if boat is None else boat:
        draw(1, xy(p, 0, -s * 0.235), s, s * 0.78, alpha * 0.85, imgs[key])
        halo(xy(p, 0, -s * 0.035), s * 1.7, 0.29 * s, alpha * 0.69)
        center, r = mover_pose(p, s, True)
        draw(0, center, s, s, alpha, imgs[key], rot=r)
    else:
        halo(xy(p, 0, 0), s * 1.8, s * 0.44, 0.95 * alpha)
        if contrast:
            halo(anchor, s * 2.1, s * 1.12, 0.88 * alpha)
        else:
            halo(anchor, s * 2.35, s * 2.4, 0.51 * alpha, (0.95, 0.705, 0.337))
        draw(10, xy(anchor, 5, -12), s, s, 0.66 * alpha, imgs[key], black, amt=4.0)
        center, r = mover_pose(p, s, False)
        draw(0, center, s, s, alpha, imgs[key], col=(1.21, 1.16, 1.04), rot=r)
