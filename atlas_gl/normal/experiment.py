"""A stylized surface oscillation, independent of location and cast."""

from math import exp, sin

import numpy as np
from locations import Setting
from network import check, number


class Slosh:
    def __init__(self, data):
        check(
            isinstance(data, dict)
            and set(data) == {"kind", "base", "start"}
            and data["kind"] == "slosh",
            "Specify a slosh layer with base [x,y] and impulse time",
        )
        xy = data["base"]
        check(
            isinstance(xy, list)
            and len(xy) == 2
            and all(number(v) for v in xy)
            and number(data["start"])
            and 0 <= data["start"] <= 60,
            "Check cup coordinates and time",
        )
        self.base = np.array(xy, dtype=float)
        self.start = data["start"]

    def sample(self, s, t):
        tilt = surface(t, self.start)
        if s:
            s.transform([self.base[0], self.base[1] - 1383, 0])
            tray(s, tilt)
            s.transform()
        return {
            "cup.base": self.base,
            "water.left": self.base + [-92 + 0.08 * tilt, -178 + tilt],
            "water.right": self.base + [92 + 0.08 * tilt, -178 - tilt],
        }


class Shot:
    """A cut to the demonstration only. No off-camera actor in the trace."""

    def __init__(self, row, duration, channel):
        from acting import Track

        check(
            set(row)
            <= {
                "id",
                "scene",
                "frames",
                "cue",
                "source",
                "check",
                "offset",
                "camera",
                "setting",
                "experiment",
                "seat_x",
                "hold",
            },
            "Unexpected experiment field",
        )
        self.setting = Setting(row, channel)
        self.layer = Slosh(row.get("experiment"))
        self.seat = row.get("seat_x")
        if self.setting.kind == "cabin":
            check(
                number(self.seat) and -500 <= self.seat <= 1580,
                "Set the position of the cabin seat",
            )
        self.camera = Track("camera", row.get("camera", "medium"), duration)

    def sample(self, t, shot_time, s):
        self.setting.frame(
            s, t, self.camera(shot_time), seated=self.seat is not None, seat_x=self.seat
        )
        return self.layer.sample(s, t), [("plant", "cup.base", None)]


def surface(t, start):
    # A damped first slosh mode after a short lateral disturbance.
    u = max(0.0, t - start)
    return 32 * exp(-1.56 * u) * sin(11.1 * u)


def tray(s, tilt):
    cx = 0
    s.rect(cx - 272, 1385, 672, 716, 128, "465E73", 40)
    s.rect(cx - 277, 1374, 676, 722, 117, "B2BDC0", 36)
    s.rect(cx - 277, 1362, 677, 722, 91, "E9E8DD", 34)
    s.stroke([(cx - 236, 1438), (cx - 85, 1440), (cx + 411, 1437)], 678, 5, "FFF8EA")
    s.disc(cx, 1384, 682, 151, 15, "A0ACAC")
    s.disc(cx, 1382, 683, 108, 11, "657E88")
    for w, top, end, z, col in [(108, 1120, 1383, 686, "294960"), (102, 1126, 1376, 687, "D9F3F4")]:
        s.fill([(cx - w, top), (cx + w, top), (cx + w * 0.77, end), (cx - w * 0.77, end)], z, col)
        s.disc(cx, top, z, w, 15, col)
    s.disc(cx, 1121, 689, 99, 10, "A7CCD7")
    # Clip the moving surface to the two tapered sides of the cup.
    for z, col, dy in [(690, "277DA6", 0), (691, "68CADA", 7)]:
        s.fill(
            [
                (cx - 92 + 0.08 * tilt, 1202 + dy + tilt),
                (cx + 92 + 0.08 * tilt, 1202 + dy - tilt),
                (cx + 73, 1370),
                (cx - 73, 1370),
            ],
            z,
            col,
        )
    a = np.linspace(-1, 1, 65)
    x = cx + 92 * a + 0.08 * tilt
    y = 1205 - a * tilt
    lip = 9 * np.sqrt(1 - a * a)
    s.surface(
        np.array([np.c_[x, y + lip * d, 692 + a * 0] for d in (-1, 1)]),
        "AFF0EF",
        0,
        closed=False,
        shade=False,
    )
    s.ribbon(np.c_[x, y + lip], 693, 3, "D3FCF8")
    s.ribbon(np.c_[x, y - lip], 693, 2, "4EA5C0")
    s.stroke([(cx - 76, 1150), (cx - 64, 1231), (cx - 53, 1322)], 694, [9, 15, 7], "F8FFFF")
    s.stroke([(cx + 76, 1157), (cx + 69, 1235), (cx + 62, 1306)], 694, [2, 6, 2], "AFF0EF")
    s.stroke([(cx - 91, 1117), (cx - 37, 1112), (cx + 38, 1111)], 695, [2, 6, 1], "FFFFFF")
