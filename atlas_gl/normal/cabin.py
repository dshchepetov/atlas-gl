"""A window seat with a moving cloud layer outside the fixed aircraft."""

import numpy as np
from stage import rgb


def wall(s, x):
    # The wall is one annular mesh, leaving the view through the window open.
    a = np.linspace(0, 2 * np.pi, 161)[:-1]
    u, v = np.cos(a), np.sin(a)
    rounded = lambda t: np.sign(t) * np.abs(t) ** 0.68

    def rim(w, h, z):
        return np.c_[x + w * rounded(u), 630 + h * rounded(v), np.full(len(a), z)]

    rims = [
        (222, 357, "465766"),
        (230, 366, "D0DADF"),
        (243, 384, "929EAA"),
        (279, 422, "B8C6D0"),
        (292, 436, "FFF8E8"),
        (300, 445, "D3C9C0"),
        (308, 452, "F4EDDD"),
        (3650, 3850, "DDC5A7"),
    ]
    for j, (inner, outer) in enumerate(zip(rims, rims[1:])):
        z = -1550 + j
        color = rgb(inner[2])
        paint = np.clip(color + v[:, None] * (0.095 if j in (2, 3) else -0.037), 0, 1)
        s.surface(
            np.stack([rim(*inner[:2], z), rim(*outer[:2], z)]),
            np.stack([paint, paint]),
            shade=False,
        )
    s.rect(x - 71, 250, -1528, 142, 24, "A89F97", 12)
    s.rect(x - 68, 252, -1527, 136, 14, "FFF0D5", 7)
    for k in (-1, 1):
        a = x + 349 * k
        s.stroke([(a - 8 * k, -160), (a, 580), (a - 15 * k, 1198)], -1510, 7, "C4C1BA")
        s.stroke([(a - 14 * k, -160), (a - 6 * k, 580), (a - 21 * k, 1198)], -1509, 5, "FFFAE8")


def window(s, t, x):
    s.wash(-2500, -1900, -1910, 5400, 5200, "8395CA", "FFF7D8")
    s.wash(x - 420, 140, -1900, 840, 970, "448BC3", "F6F5E7")
    for i in range(13):
        px = x + (i * 179 - t * (32 + 14 * (i % 3))) % 1050 - 525
        y = 505 + (i * 87) % 464
        for j, k in enumerate([0.55, 1, 0.75, 0.41]):
            s.disc(px + 64 * (j - 1), y - 19 * k, -1860 + 2 * i, 82 * k, 54 * k, "F7F9F4")
            s.disc(px + 64 * (j - 1), y + 9, -1859 + 2 * i, 84 * k, 28 * k, "E2EFF3")
    # The leading edge and its upturned winglet stay fixed in the cabin.
    s.fill(
        [(x - 320, 796), (x + 96, 627), (x + 148, 635), (x - 142, 849), (x - 320, 874)],
        -1750,
        "8196AC",
    )
    s.fill(
        [(x - 320, 786), (x + 96, 617), (x + 148, 624), (x - 142, 826), (x - 320, 863)],
        -1749,
        "F1F4F2",
    )
    s.fill([(x + 72, 632), (x + 146, 546), (x + 165, 544), (x + 148, 630)], -1748, "C95238")
    s.fill([(x + 121, 588), (x + 145, 560), (x + 162, 558), (x + 156, 581)], -1747, "FEC966")
    s.stroke([(x - 256, 809), (x - 151, 753), (x + 120, 629)], -1745, 4, "AFBEC2")
    s.fill([(x - 212, 386), (x - 51, 225), (x - 115, 424), (x - 241, 667)], -1710, "AAD5EA")
    wall(s, x)
    s.rect(-2200, 1207, -1320, 4800, 1680, "B7BEC1", 46)
    s.rect(-2200, 1221, -1319, 4800, 73, "9FAEB8")
    s.rect(-2200, 1300, -1318, 4800, 20, "E6E4D9")


def seat(s, x):
    for w, h, y, z, c in [
        (422, 1770, 241, -910, "233953"),
        (404, 1740, 256, -900, "3C536F"),
        (360, 1600, 294, -895, "527493"),
        (329, 846, 803, -893, "3E6383"),
        (353, 615, 441, -877, "2A415E"),
        (344, 574, 425, -872, "547794"),
    ]:
        s.rect(x - w, y, z, 2 * w, h, c, 124)
    for m in (-1, 1):
        s.stroke(
            [(x + 309 * m, 940), (x + 322 * m, 658), (x + 299 * m, 510), (x + 227 * m, 462)],
            -870,
            [3, 7, 5, 2],
            "7299AD",
        )
    s.rect(x - 245, 265, -849, 490, 390, "E0DBCD", 49)
    s.rect(x - 242, 264, -848, 484, 367, "FFF8ED", 46)
    s.rect(x - 679, 1498, -740, 1290, 700, "314D6E", 130)
    for m in [-1, 1]:
        s.rect(x + 440 * m - 74, 1355, 358, 148, 745, "354761", 44)
        s.rect(x + 440 * m - 85, 1324, 360, 170, 96, "1D344E", 43)
        s.rect(x + 440 * m - 82, 1321, 362, 164, 76, "829DAC", 35)
    s.stroke([(x - 365, 1510), (x, 1570), (x + 365, 1510)], 246, 81, "273B58")
    s.stroke([(x - 368, 1493), (x, 1553), (x + 368, 1493)], 247, 6, "456283")
    s.rect(x - 72, 1518, 248, 148, 102, "273448", 14)
    s.rect(x - 66, 1524, 249, 136, 84, "B8C6CC", 12)
    s.rect(x - 46, 1530, 250, 90, 66, "EDF2EE", 8)
    s.rect(x + 17, 1535, 251, 13, 56, "8399A9", 5)
