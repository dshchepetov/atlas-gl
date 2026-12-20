"""Late afternoon in Sam's apartment. A second set with room for a full-body performance."""

from math import cos, pi, sin

import numpy as np
from stage import curve


def plant(s, x, y, z, scale):
    for i, (dx, h, bend) in enumerate(
        [
            (-212, 297, -61),
            (176, 425, 65),
            (-90, 597, -33),
            (103, 662, 47),
            (-236, 508, -52),
            (230, 294, 39),
            (28, 485, 28),
        ]
    ):
        p = curve(
            [
                (x, y),
                (x + dx * 0.17 * scale, y - h * 0.51 * scale),
                (x + dx * 0.56 * scale, y - h * 0.88 * scale),
                (x + dx * scale, y - h * scale),
            ],
            48,
        )
        s.ribbon(p, z + i * 4, 7 * scale, "38605A")
        leaf = p[17:]
        u = np.linspace(0, pi, len(leaf))
        right = leaf + np.c_[bend * np.sin(u) ** 0.78, 24 * np.sin(u)] * scale
        left = leaf - np.c_[bend * np.sin(u) ** 0.66, 17 * np.sin(u)] * scale
        for k, rim in enumerate([left, right]):
            pts = np.stack((leaf, rim), axis=1)
            pts = np.dstack((pts, np.full(pts.shape[:2], z + 1 + i * 4)))
            s.surface(
                pts,
                ("40786A", "76A077", "285F5A", "548B6A")[(i % 2) * 2 + k],
                closed=False,
                shade=False,
            )
        s.ribbon(leaf, z + 2 + i * 4, 3 * scale, "93B57B")
    s.fill(
        [
            (x - 126 * scale, y),
            (x + 126 * scale, y),
            (x + 98 * scale, y + 220 * scale),
            (x - 98 * scale, y + 220 * scale),
        ],
        z + 45,
        "B3573B",
    )
    s.fill(
        [
            (x - 110 * scale, y),
            (x + 71 * scale, y),
            (x + 55 * scale, y + 220 * scale),
            (x - 86 * scale, y + 220 * scale),
        ],
        z + 46,
        "D97951",
    )
    s.rect(x - 136 * scale, y - 15 * scale, z + 48, 272 * scale, 50 * scale, "F19965", 14 * scale)
    s.rect(x - 112 * scale, y + 46 * scale, z + 49, 219 * scale, 12 * scale, "9D4839", 4)


def draw(s, t, clock=(1021, 200), planter=1493):
    s.wash(-1900, -1800, -1840, 4700, 5500, "FFDDAB", "FFEFCC")
    s.rect(-1800, 1890, -1780, 4700, 260, "CF8863")
    s.rect(-1800, 1903, -1779, 4700, 230, "FFDCAC")
    s.wash(-1800, 2104, -1775, 4700, 2100, "C87C54", "ECAC69")
    for j in range(13):
        x = -1960 + j * 399
        s.stroke([(x, 2104), (x + (x - 540) * 1.3, 3990)], -1774, 6, "B8734F")
    for y in (2215, 2365, 2588, 2893, 3380):
        s.rect(-1800, y, -1773, 4700, 7, "B87350")
    s.fill([(-780, 2104), (150, 2104), (1430, 3200), (30, 3200)], -1770, "F3B776")
    s.fill([(-650, 675), (33, 600), (767, 2103), (212, 2103)], -1769, "FFEFC7")
    # Two tall panes, layered rooftops and a sunlit sill.
    s.rect(-978, 41, -1700, 1264, 1600, "BD825F", 21)
    s.rect(-986, 25, -1690, 1255, 1590, "FFFAE5", 18)
    s.wash(-940, 70, -1680, 1165, 1486, "76BFC7", "FFF0CE")
    for x, y, r in [(-524, 302, 90), (-160, 523, 123), (100, 377, 65), (-144, 1040, 111)]:
        for i, k in enumerate([0.57, 1, 0.65]):
            s.disc(x + (i - 1) * r * 0.77, y - k * r * 0.29, -1678, r * k, r * k * 0.49, "FFF5D9")
    for i in range(11):
        x = -938 + i * 106
        y = 1154 + sin(i * 1.6) * 119
        s.rect(x, y, -1672, 103, 1580 - y, "8DB4AF")
        s.rect(x + 27, y - 64, -1671, 20, 81, "689994")
        for j in range(3):
            s.rect(x + 15 + j * 26, y + 32, -1670, 13, 39, "FFE1A8")
        s.fill(
            [(x - 7, y + 6), (x + 33, y - 46), (x + 73, y - 46), (x + 110, y + 6)], -1669, "4C8080"
        )
    for x in (-520, 78):
        s.rect(x, 60, -1660, 31, 1518, "FFF8E2")
    s.rect(-940, 757, -1659, 1171, 37, "FFF8E2")
    s.rect(-1000, 1570, -1657, 1300, 69, "B1744B", 9)
    s.rect(-1000, 1563, -1656, 1300, 34, "FFF4D1", 7)
    plant(s, 121, 1440, -1530, 0.56)
    # Built-in shelves, a record player, ceramics and worn book spines.
    s.rect(829, 432, -1460, 1281, 1680, "815044", 18)
    s.rect(854, 455, -1459, 1230, 1614, "613E37", 12)
    for y in (476, 976, 1481, 2029):
        s.rect(835, y, -1457, 1260, 47, "A36545", 8)
        s.rect(836, y, -1456, 1258, 12, "E49962", 5)
    for i in range(20):
        x = 867 + i * 57
        h = 227 + int(96 * (1 + sin(7.7 * i)))
        col = ("627E77", "DD9862", "BE5239", "E5BA77", "4B7079", "93ABA0")[i % 6]
        s.rect(x, 976 - h, -1450, 55, h, col, 5)
        for k in (22, 37, h - 31):
            s.rect(x + 2, 976 - h + k, -1449, 51, 7, "F2CF94", 3)
    s.rect(889, 1173, -1440, 758, 305, "D7925E", 32)
    s.rect(907, 1193, -1439, 715, 263, "8D543D", 24)
    s.rect(930, 1224, -1438, 390, 202, "4D3B35", 13)
    for i in range(10):
        s.rect(942, 1236 + i * 19, -1437, 367, 7, "CC935F", 3)
    s.disc(1426, 1320, -1431, 86, 86, "583A34")
    s.disc(1426, 1320, -1430, 67, 67, "F3BD80")
    for i in range(2):
        s.rect(875 + i * 475, 1612, -1430, 454, 416, "C1855C", 11)
        s.rect(990 + i * 475, 1658, -1428, 217, 54, "633C32", 18)
    # Clock, brass bezel and a tiny second hand.
    cx, cy = clock
    for j, (r, c) in enumerate(
        [(192, "B87551"), (182, "844130"), (170, "FED28A"), (151, "FFF6D6")]
    ):
        s.disc(cx, cy, -1400 + j, r, r, c)
    for i in range(12):
        a = i * pi / 6
        s.disc(cx + sin(a) * 125, cy + cos(a) * 125, -1390, 6, 6, "975239")
    for j, a in enumerate((-0.9, 1.14, (t + 22) * pi / 30)):
        radius = (85, 110, 130)[j]
        s.stroke(
            [(cx, cy), (cx + sin(a) * radius, cy - cos(a) * radius)],
            -1389 + j,
            (15, 9, 4)[j],
            "673E35" if j < 2 else "D94E35",
        )
    s.disc(cx, cy, -1380, 12, 12, "B04636")
    plant(s, planter, 299, -1380, 0.6)
    for i, (r, c) in enumerate(
        [(1, "9A543E"), (0.97, "54807C"), (0.88, "FAD299"), (0.85, "497372"), (0.76, "588782")]
    ):
        s.disc(540, 2370, -1100 + i, r * 990, r * 297, c, n=116)
    for i in range(42):
        a = pi * i / 21
        x, y = 540 + 804 * sin(a), 2370 + 240 * cos(a)
        s.fill([(x - 25, y), (x, y - 9), (x + 25, y), (x, y + 9)], -1090, "82A899")
