"""Fitted layers on the common shirt surface. All offsets are in model units."""

import garment
import humanoid as human
import numpy as np
from characters import DEFAULT
from stage import mix, norm, rgb


def sleeve(s, h):
    rig = h.get("rig", DEFAULT)
    a, b, w = h["a"], h["b"], h["w"]
    if rig.top == "tee":
        return human.arm(s, a, b, w, h.get("sleeve"), rig)
    w = w - norm(w - b) * h.get("cuff_lift", 0.0)
    u = norm(b - a)
    v = norm(w - b)
    cloth = h.get("sleeve")
    if cloth is None:
        cloth = garment.sleeve(h, np.zeros_like(garment.COARSE))
    fit = 0.85 if rig.top == "cardigan" else 1.0
    cloth = cloth[:-3]
    axis = a + np.einsum("ijk,k->ij", cloth - a, u)[..., None] * u
    s.surface(axis + (cloth - axis) * fit, rig.fabric, 10)
    # The upper and lower halves overlap inside the sleeve, even at full flexion.
    s.tube(
        [
            a + u * 99,
            a + u * 156,
            b - u * 45,
            b,
            b + v * 46,
            mix(b + v * 46, w - v * 85, 0.5),
            w - v * 85,
            w - v * 48,
        ],
        np.array([67, 84, 81, 78, 79, 80, 74, 60]) * fit,
        rig.fabric,
        10,
        sides=36,
    )
    s.tube(
        [w - v * 66, w - v * 57, w - v * 23, w - v * 11],
        np.array([56, 64, 61, 51]) * fit,
        rig.rib,
        11,
        sides=36,
    )
    s.tube(
        [w - v * 57, w - v * 33, w - v * 19],
        np.array([64, 65, 61]) * fit,
        rig.fabric,
        11,
        caps=False,
        sides=36,
    )
    s.tube([w - v * 41, w - v * 15, h["w"] + v * 4], [42, 40, 34], rig.skin, 12)
    across = norm(np.cross(v, [0, 0, 1.0]))
    front = np.cross(across, v) * fit
    across *= fit
    for i in (-1, 1):
        c = b + v * (29 + i * 24)
        s.tube(
            [
                c + front * 55 - across * 52 - v * 12 * i,
                c + front * 79,
                c + front * 65 + across * 40 + v * 9 * i,
            ],
            [0.4, 3.8, 0.4],
            rig.rib,
            10,
            n=16,
        )


def top(s, p):
    rig = p.get("rig", DEFAULT)
    body = p.get("shirt", garment.rest(rig))
    if rig.top == "tee":
        return human.torso(s, body, rig)
    shade = np.clip((-human.NECK[:, :, 1] - 39) / 42, 0, 1)[:, :, None]
    s.surface(human.NECK, rgb(rig.skin) - shade * [0.09, 0.185, 0.146], 9)
    s.surface(human.RIB, "FFF4DD", 10)
    s.surface(body, rig.fabric, 10)

    def panel(first, last, width, tint):
        rows = np.arange(first, last)
        span = np.interp(rows, *zip(*width))
        fraction = 24 + span[:, None] * np.linspace(-1, 1, 29)
        ix = fraction.astype(int)
        f = (fraction - ix)[..., None]
        patch = (1 - f) * body[rows[:, None], ix] + f * body[rows[:, None], ix + 1] + [0, 0, 5]
        s.surface(patch, tint, 10, closed=False)
        return patch

    if rig.top == "hoodie":
        s.tube(body[52, :49] + [0, 0, 2], 4, rig.rib, 10, n=58)
        s.ball((0, -29, -157), (217, 108, 136), rig.rib, 10, 48)
        s.ball((0, -46, -147), (209, 100, 131), rig.fabric, 10, 48)
        pocket = panel(34, 52, [(34, 7), (39, 8), (46, 13), (52, 13)], rig.fabric)
        s.tube(pocket[0] + [0, 0, 2], [1, 4, 3, 1], rig.rib, 10)
        for m in (-1, 1):
            fold = np.array(
                [(166, -76, -48), (156, -74, 37), (110, -23, 106), (55, 37, 146), (0, 69, 154)]
            ) * [m, 1, 1]
            s.tube(fold, [46, 65, 59, 41, 12], rig.fabric, 11, sides=32)
            s.tube(
                fold
                + np.array(
                    [[0, 15, 37], [16 * m, 26, 54], [18 * m, 26, 51], [6 * m, 19, 37], [0, 9, 10]]
                ),
                [0.5, 6, 6, 4, 0.5],
                rig.rib,
                11,
            )
            x = 49 * m
            s.ball((x, 49, 185), (12, 13, 6), "55403B", 11)
            cord = [
                (x, 49, 188),
                (x - m * 5, 115, 187),
                (x - 6, 173, 181),
                (x - 4, 212 + 13 * m, 175),
            ]
            s.tube(cord, 6, "544039", 11)
            s.tube(np.array(cord) + [0, 0, 4], 3, "E0CBB0", 11)
            s.ball(cord[-1], (8, 14, 8), "674F43", 11)
            s.tube(pocket[:15, 0 if m > 0 else -1] + [0, 0, 2], [2, 5, 4, 1], rig.rib, 10)
    else:
        opening = [(0, 20), (9, 10), (22, 8), (33, 7), (42, 8), (53, 9), (59, 9)]
        blouse = panel(0, 42, opening, "FFF7E9")
        jeans = panel(41, 61, opening, rig.pants)
        inset = np.concatenate([blouse[:-1], jeans])
        s.tube(jeans[0] + [0, 0, 2], [1, 6, 6, 1], "39242B", 10)
        s.tube(jeans[4] + [0, 0, 2], [1, 3, 3, 1], "181F32", 10)
        s.ball(jeans[2, 14] + [0, 0, 2], (8, 8, 4), "AD7955", 11, n=18)
        s.tube(jeans[4:16, 14] + [0, 0, 2], [2, 3, 1], "171B2A", 10)
        for i in (0, -1):
            edge = inset[:, i] + [0, 0, 3]
            s.tube(edge, 11, rig.rib, 11, n=64)
            s.tube(edge + [0, 0, 5], 7, "F2B351", 11, n=64)
        s.tube(blouse[39] + [0, 0, 3], [1, 4, 4, 1], "D7B89F", 10)
        for m in (-1, 1):
            col = 24 + m * np.arange(10, 19)
            s.tube(body[np.arange(41, 32, -1), col] + [0, 0, 2], [1, 5, 4, 1], rig.rib, 10)
