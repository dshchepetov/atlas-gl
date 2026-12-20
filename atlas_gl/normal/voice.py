"""A qualitative, unscaled illustration of two sound paths. See examples/voice.json."""

from math import pi

import numpy as np
from signals import AIR, BONE, PAPER, Route, rings, wave
from stage import curve, ease, mix, rgb

air = Route(
    [
        (762, 1008),
        (921, 934),
        (942, 643),
        (824, 392),
        (597, 267),
        (307, 301),
        (107, 518),
        (86, 777),
        (156, 886),
        (303, 899),
        (389, 869),
        (480, 861),
    ]
)
bone = Route([(522, 1274), (556, 1151), (540, 1020), (476, 936), (480, 861)])
throat = Route([(522, 1274), (526, 1141), (596, 1018), (680, 993), (762, 1008)])
micline = Route([(762, 1008), (936, 980), (1155, 980), (1260, 1008)])
EAR = np.array([480, 861])


def backdrop(s):
    s.wash(-800, -850, -1600, 3400, 4000, "102737", "154757")
    # Soft coloured paper, concentric print around the subject.
    for i in range(24):
        r = 1090 - i * 35
        s.disc(468, 924, -1540 + i, r, r * 1.08, mix(rgb("133746"), rgb("245968"), i / 24), n=112)
    for i in range(4):
        for j in range(6):
            s.disc(54 + 23 * i, 301 + j * 23, -1210, 3, 3, "5A8790", n=8)
            s.disc(960 + 23 * i, 1263 + j * 23, -1210, 3, 3, "427885", n=8)


def profile(s):
    # A neutral sagittal drawing. An outline and the cut surface share the same coordinates.
    s.fill(
        [
            (356, 960),
            (531, 955),
            (591, 1254),
            (609, 1366),
            (860, 1486),
            (1031, 2050),
            (-160, 2050),
            (-57, 1498),
            (289, 1336),
        ],
        -910,
        "452C2C",
    )
    s.fill(
        [
            (362, 945),
            (523, 941),
            (581, 1254),
            (599, 1375),
            (847, 1493),
            (1015, 2060),
            (-143, 2060),
            (-40, 1507),
            (299, 1346),
        ],
        -909,
        "F5B181",
    )
    s.fill([(361, 985), (564, 1127), (583, 1300), (323, 1214)], -907, "CF7655")
    s.fill(
        [
            (284, 1329),
            (428, 1411),
            (614, 1364),
            (880, 1490),
            (1190, 2600),
            (-297, 2600),
            (-80, 1488),
        ],
        -892,
        "376F74",
    )
    s.stroke([(-88, 1489), (271, 1333), (438, 1411), (615, 1369), (873, 1489)], -890, 22, "224854")
    s.stroke([(287, 1335), (424, 1436), (619, 1371)], -889, 10, "72A7A2")
    s.stroke([(880, 1490), (981, 1865), (1149, 2570)], -888, [4, 25, 120], "234E60")
    contour = curve(
        [
            (302, 1098),
            (209, 943),
            (167, 760),
            (195, 574),
            (312, 450),
            (515, 393),
            (678, 463),
            (742, 579),
            (733, 747),
            (754, 823),
            (813, 896),
            (802, 922),
            (751, 938),
            (777, 978),
            (762, 997),
            (721, 1004),
            (708, 1017),
            (762, 1020),
            (772, 1044),
            (747, 1073),
            (745, 1130),
            (713, 1176),
            (586, 1177),
            (493, 1148),
            (413, 1127),
            (302, 1098),
        ],
        280,
    )
    # Horizontal slices preserve the concave contour at the lips.
    mid = int(np.argmin(contour[:, 1]))
    bottom = int(np.argmax(contour[:, 1]))
    left = np.vstack((contour[mid::-1], contour[: bottom - 1 : -1]))
    right = contour[mid : bottom + 1]
    y = np.linspace(left[0, 1], left[-1, 1], 400)
    pp = np.zeros((len(y), 2, 3))
    for k, line in enumerate((left, right)):
        pp[:, k, 0] = np.interp(y, line[:, 1], line[:, 0])
    pp[:, :, 1] = y[:, None]
    pp[:, :, 2] = -800
    s.surface(pp, "FBC798", closed=False, shade=False)
    s.ribbon(contour, -798, 11, "472A27")
    s.stroke(
        [(316, 1085), (217, 930), (180, 746), (212, 582), (325, 465), (515, 403)],
        -790,
        [8, 36, 26, 19, 10, 1],
        "DC885E",
    )
    s.stroke(
        [(456, 409), (560, 411), (679, 475), (731, 589), (724, 723)],
        -789,
        [2, 23, 21, 11, 1],
        "FFE7B8",
    )
    s.stroke([(703, 865), (746, 910), (768, 910)], -770, [1, 7, 3], "AF6843")
    s.stroke([(643, 692), (681, 679), (721, 699)], -769, [4, 19, 6], "613A30")
    s.stroke([(645, 756), (683, 776), (715, 763)], -769, [3, 10, 5], "50312A")
    s.stroke([(710, 992), (747, 978), (770, 976)], -760, [2, 19, 3], "C7775D")
    s.stroke([(767, 1031), (745, 1043), (714, 1038)], -760, [2, 22, 1], "C7775D")
    # Ivory temporal bone, external canal, middle-ear cavity, cochlea.
    s.stroke(
        [(303, 955), (240, 796), (271, 607), (401, 501), (575, 517), (653, 600)],
        -756,
        [12, 56, 63, 59, 48, 3],
        "BD7356",
    )
    s.stroke(
        [(303, 955), (240, 796), (271, 607), (401, 501), (575, 517), (653, 600)],
        -752,
        [6, 42, 49, 45, 34, 2],
        "FFE8BD",
    )
    s.fill(
        curve(
            [
                (333, 847),
                (360, 724),
                (468, 686),
                (554, 724),
                (584, 817),
                (559, 939),
                (465, 985),
                (358, 947),
                (333, 847),
            ],
            84,
        ),
        -750,
        "E59167",
    )
    for i in range(6):
        s.stroke([(369 + i * 23, 740 - 7 * i), (394 + i * 23, 770 - 7 * i)], -747, 5, "F7B783", n=6)
    s.stroke(
        [(505, 1265), (489, 1127), (573, 979), (691, 984), (762, 1007)],
        -742,
        [74, 83, 73, 53, 19],
        "AB5446",
    )
    s.stroke(
        [(512, 1268), (495, 1124), (576, 991), (685, 991), (763, 1009)],
        -740,
        [50, 54, 46, 37, 11],
        "562F39",
    )
    s.stroke([(577, 1022), (645, 998), (712, 1011)], -739, [11, 35, 1], "DC7867")
    s.disc(316, 850, -731, 78, 112, "A75540")
    s.disc(316, 847, -730, 70, 102, "F6B180")
    s.stroke(
        [(279, 875), (281, 797), (336, 790), (345, 828), (315, 852), (328, 878)],
        -722,
        [3, 20, 17, 14, 12, 1],
        "B86650",
    )
    s.stroke([(302, 898), (379, 870), (436, 870), (479, 861)], -720, [50, 61, 72, 48], "593842")
    s.disc(302, 898, -718, 25, 25, "593842")
    s.stroke([(401, 842), (410, 893)], -715, 12, PAPER)
    s.stroke([(408, 869), (423, 843), (440, 851), (452, 863)], -714, 8, "FFD391")
    s.disc(480, 861, -700, 64, 68, "633940")
    s.disc(480, 861, -699, 54, 58, "FFF1BD")
    a = np.linspace(-0.9, 10.15, 128)
    r = np.linspace(45, 4, len(a))
    s.ribbon(EAR + np.c_[r * np.cos(a), r * np.sin(a)], -698, 10, "A55E36")


def microphone(s, intensity):
    s.rect(1363, 1118, -430, 35, 207, "162636", 14)
    s.rect(1371, 1118, -429, 12, 192, "79928E", 4)
    s.rect(1260, 1297, -428, 241, 50, "0F202B", 24)
    s.rect(1266, 1297, -426, 229, 32, "6E8887", 16)
    s.stroke(
        [(1227, 990), (1242, 1127), (1370, 1192), (1518, 1130), (1530, 990)], -405, 34, "0C2232"
    )
    s.stroke(
        [(1227, 990), (1242, 1127), (1370, 1192), (1518, 1130), (1530, 990)], -400, 16, "AAC7C5"
    )
    s.rect(1250, 747, -390, 260, 404, "122433", 117)
    s.rect(1260, 758, -389, 240, 383, "75ADAF", 110)
    s.rect(1260, 758, -388, 213, 376, "E2E9D1", 106)
    s.rect(1281, 784, -387, 169, 223, "3B5660", 79)
    for i in range(6):
        s.rect(1294, 815 + i * 29, -385, 143, 12, "9CB9AF", 6)
    s.disc(1367, 1077, -369, 31, 31, "334655")
    s.disc(1367, 1077, -368, 18, 18, mix(rgb("477684"), rgb(AIR[2]), intensity))


def layout(name, t):
    """Use one unprojected frame for the cut from the inner ear to the microphone."""
    to_mic = name == "record"
    a = ease(0.03, 1.56, t) if to_mic else 0.0
    flow = ease(0.64, 3.54, t) if not to_mic else 1.0
    skeleton = ease(0.64, 3.54, t) if not to_mic else 1.0
    catch = ease(0.48, 2.1, t) if to_mic else 0
    # Open on the voice source. Widen only as the travelling front needs more room.
    macro = 0 if to_mic else 1.0 - ease(-0.13, 1.66, t)
    return dict(
        pan=a,
        blue=flow,
        gold=skeleton,
        catch=catch,
        center=mix([516 + macro * 79, 912 + macro * 145], [849, 862], a),
        zoom=1.0 - a * 0.329 + macro * 0.49,
    )


def points(name, t):
    if name == "compare":
        return {
            "air": wave(None, 175, 655, 0, 730, 116, t, AIR),
            "bone": wave(None, 175, 895, 0, 730, 116, t, BONE, 2.4),
        }
    p = layout(name, t)
    vibration = 12 + 14 * (0.5 + 0.5 * np.cos((t + 4.7 if name == "record" else t) * 1.44 * 2 * pi))
    folds = {
        "fold_left": np.array([522 - vibration, 1252]),
        "fold_right": np.array([522 + vibration, 1252]),
    }
    if name == "record":
        return {
            **folds,
            "front": micline.at(p["catch"]),
            "diaphragm": np.array([1367, 1077]),
            "playback": wave(None, 1040, 7, 0, 460, 116, t, AIR, scale=ease(2.07, 2.52, t)),
        }
    return {
        **folds,
        "air": air.at(p["blue"]),
        "bone": bone.at(p["gold"]),
        "larynx": throat.at(ease(0, 0.64, t)),
        "receptor": EAR,
    }


def draw(s, name, t):
    backdrop(s)
    if name == "compare":
        for i, y in enumerate((655, 1255)):
            wave(s, 175, y, -25, 730, 116, t, AIR)
            rings(s, np.array([86, y]), -20, t * 0.66, 51, AIR, (-0.84, 0.84), 2)
        wave(s, 175, 895, -20, 730, 116, t, BONE, 2.4)
        return
    p = layout(name, t)
    s.camera(p["center"], p["zoom"])
    profile(s)
    b = p["blue"]
    g = p["gold"]
    record = name == "record"
    throat.draw(s, -620, 19, BONE, end=1 if record else ease(0, 0.64, t))
    # Show the vibration locally before splitting into the two transmission paths.
    phase = (t + 4.7 if record else t) * 1.44
    marks = points(name, t)
    for k in ("fold_left", "fold_right"):
        s.disc(*marks[k], -604, 10, 26, "FFDA83")
    rings(s, np.array([522, 1252]), -601, phase, 90, BONE, count=2)
    if not record and t < 0.81:
        throat.pulse(s, -600, ease(0, 0.64, t), 29 * (1 - ease(0.57, 0.81, t)), BONE)
    if t > 0.5 or record:
        air.draw(s, -570, 19, AIR, end=b)
        bone.draw(s, -542, 22, BONE, end=g, dashed=True)
        if b > 0:
            enter = ease(0, 0.018, b)
            air.pulse(s, -512, b, 24 * enter, AIR)
            bone.pulse(s, -502, g, 21 * enter, BONE)
            rings(
                s,
                np.array([765, 1007]),
                -493,
                (t + 4.7 if record else t) * 0.83,
                92,
                AIR,
                (-0.72, 0.69),
                opacity=enter,
            )
        if b > 0.98:
            rings(
                s,
                EAR,
                -452,
                (t + 4.7 if record else t) * 0.77,
                88,
                BONE if g > 0.94 else AIR,
                opacity=ease(0.98, 1, b),
            )
    if record:
        capture = p["catch"]
        microphone(s, capture)
        micline.draw(s, -301, 17, AIR, end=capture)
        micline.pulse(s, -285, capture, 23 * ease(0.24, 0.57, t), AIR)
        if capture > 0.98:
            rings(
                s, np.array([1367, 1077]), -270, t * 0.92, 53, AIR, opacity=ease(0.98, 1, capture)
            )
        if t >= 1.55:
            # Compare two paths over the head with the one above the microphone.
            a = ease(1.55, 2.12, t)
            b = ease(2.07, 2.52, t)
            if a > 0:
                s.stroke([(824, -100), (824, 197)], -263, [2 * a, 6 * a, 2 * a], "51808B")
                s.stroke([(1040, 145), (1500, 145)], -259, 6 * a, "53818A")
            wave(s, 229, 7, -260, 491, 116, t, AIR, scale=a, ink=a)
            wave(s, 229, 145, -256, 491, 83, t, BONE, 2.4, scale=a, ink=a)
            wave(s, 1040, 7, -250, 460, 116, t, AIR, scale=b, ink=b)
            # The comparison slot stays empty. No amber energy ever reaches the mic.
            if 3.35 < t < 4.4:
                rings(s, np.array([1260, 145]), -200, ease(3.35, 4.4, t), 67, BONE, count=1)
