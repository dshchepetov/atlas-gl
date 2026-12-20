"""Shared human skeleton, garment topology, face and legacy seated study."""

from math import pi, sin

import expression
import numpy as np
import portrait
from characters import DEFAULT
from network import check, key, points
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from stage import circle, curve, ease, mix, norm, rgb

SKIN, PEACH = "FFCB99", "FFB582"
SHIRT, COLLAR = "548581", "335956"


def rot(yaw=0, pitch=0, roll=0):
    return Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True).as_matrix()


def elbow(shoulder, wrist, pole, upper, lower):
    """Two-bone IK. Reject unreachable targets instead of stretching the arm."""
    delta = wrist - shoulder
    length = np.linalg.norm(delta)
    if not abs(upper - lower) < length < upper + lower:
        raise ValueError(f"Wrist beyond reach ({length:.1f})")
    axis = delta / length
    bend = norm(pole - axis * np.dot(axis, pole))
    along = (upper**2 - lower**2 + length**2) / (2 * length)
    return shoulder + axis * along + bend * np.sqrt(max(0, upper**2 - along**2))


def room(s):
    s.wash(-660, -650, -1700, 2400, 3500, "F1BC87", "FBE7C6")
    # Interior, low afternoon light, a window, prints, foliage and a shaded lamp.
    s.fill([(-550, 0), (50, 0), (970, 1820), (130, 1820)], -1680, "FFE7B8")
    s.fill([(90, 0), (185, 0), (1100, 1820), (1005, 1820)], -1680, "FFE6B7")
    for x, y, w, h in [(-120, 95, 388, 488), (340, -210, 410, 470)]:
        s.rect(x + 10, y + 16, -1600, w, h, "D29A6A", 7)
        s.rect(x, y, -1595, w, h, "8A543B", 6)
        s.rect(x + 13, y + 13, -1590, w - 26, h - 26, "FFF4DC")
        s.rect(x + 37, y + 37, -1587, w - 74, h - 74, "AEC7BD")
        s.disc(x + w * 0.59, y + h * 0.38, -1580, 72, 72, "FFE5AA")
        for i, col in enumerate(("648F8E", "426A70")):
            s.fill(
                [
                    (x + 37, y + h - 37),
                    (x + 37, y + h * 0.61 + i * 75),
                    (x + w * 0.48, y + h * 0.45 + i * 100),
                    (x + w - 37, y + h * 0.64 + i * 52),
                    (x + w - 37, y + h - 37),
                ],
                -1578 + i,
                col,
            )
    s.rect(975, 485, -1390, 22, 650, "93533B", 9)
    s.rect(979, 485, -1389, 6, 650, "F6CE91", 3)
    s.fill([(861, 292), (1098, 292), (1165, 597), (795, 597)], -1370, "AE7048")
    s.fill([(866, 300), (1093, 300), (1156, 591), (804, 591)], -1360, "FFEDAF")
    s.fill([(871, 303), (915, 303), (883, 590), (808, 590)], -1359, "FFD887")
    s.disc(981, 595, -1350, 184, 30, "9C593A")
    s.disc(981, 595, -1349, 176, 24, "FFF6D6")
    s.stroke([(1059, 604), (1059, 673)], -1330, 5, "955638")
    s.disc(1059, 685, -1329, 10, 15, "A86442")
    for i, (dx, dy) in enumerate(
        [(93, 810), (236, 661), (166, 479), (54, 620), (-40, 517), (238, 831)]
    ):
        p = [(90, 1060), (62 + dx * 0.38, 785 + dy * 0.06), (dx, dy)]
        s.stroke(p, -1210 + i * 4, [8, 6, 2], "43625B")
        v = curve(p, 40)[19:]
        s.ribbon(
            v,
            -1209 + i * 4,
            np.sin(np.linspace(0, pi, len(v))) ** 0.68 * 78,
            ("537B64", "6A9673", "3E7569")[i % 3],
        )
        s.ribbon(v, -1208 + i * 4, 3, "A1B579")
    s.rect(-160, 952, -1000, 1480, 1230, "8C4B39", 182)
    s.rect(-159, 962, -995, 1470, 1230, "C67552", 182)
    for x in (-373, 345, 1063):
        s.rect(x, 988, -940, 718, 970, "A35C47", 115)
        s.rect(x + 6, 987, -930, 705, 950, "E69966", 115)
        s.stroke(
            [(x + 33, 1435), (x + 33, 1094), (x + 83, 1023), (x + 348, 1013), (x + 637, 1021)],
            -920,
            5,
            "F9BF8C",
        )
    s.rect(-250, 1480, -820, 623, 517, "98533F", 85, 0)
    s.rect(-250, 1490, -810, 619, 504, "F5C788", 84)
    for i in range(7):
        s.stroke(
            [(-140, 1510 + i * 70), (60, 1570 + i * 70), (320, 1490 + i * 70)], -790, 12, "E4AA6B"
        )


def lathe(s, profile, c, group, n=48):
    # y, horizontal radius, depth radius, centre depth
    a = np.array(profile)
    y = (a[0, 0] + a[-1, 0]) * 0.5 - (a[-1, 0] - a[0, 0]) * 0.5 * np.cos(np.linspace(0, pi, n))
    w, h, z = PchipInterpolator(a[:, 0], a[:, 1:])(y).T
    u, v = circle(64)
    pts = np.stack((w[:, None] * u, y[:, None] + 0 * v, z[:, None] + h[:, None] * v), axis=2)
    s.surface(pts, c, group)


def face(s, pose):
    rig = pose.get("rig", DEFAULT)
    s.portrait = True
    portrait.draw(s, rig, pose)
    expression.draw(s, pose)


def performance(t, acting=None):
    """Local seconds from 'Plug both ears'. Ear contacts continue through the cut."""
    import hands

    rise = ease(0.18, 0.99, t)
    hum = ease(1.47, 1.74, t)
    surprise = ease(3.12, 3.54, t) - 0.62 * ease(4.09, 4.96, t)
    blink = ease(0.89, 1.15, t) - ease(2.84, 3.17, t) + ease(4.8, 4.89, t) - ease(4.92, 5.04, t)
    breath = sin(t * 2.9)
    nod = 0.8 * hum * sin(t * 34) + 6 * breath + 11 * blink - 16 * surprise
    head = np.array([540 + 12 * sin(1.58 * t), 656 + nod, 5])
    rotation = rot(
        -10 + rise * 12 + sin(2 * t) * 4,
        -7 + rise * 8 + 3 * surprise,
        -5 + 4 * rise + sin(1.6 * t) * 3.2,
    )
    pose = dict(
        rig=DEFAULT,
        head=head,
        rotation=rotation,
        blink=blink,
        smile=0.2 + 0.8 * hum,
        gaze=(0.46 * sin(2 * t) * rise, 0.49 * (1 - rise) - 0.32 * surprise),
        brow=0.18 * rise + surprise,
        surprise=surprise,
        body_y=1025 + 7 * breath - 10 * rise - 9 * surprise,
        arms=[],
    )
    if acting:
        limits = {
            "blink": (0, 1),
            "smile": (0, 1),
            "brow": (-0.4, 1.3),
            "surprise": (0, 1),
            "gaze_x": (-0.55, 0.55),
            "gaze_y": (-0.7, 0.7),
            "yaw": (-12, 12),
            "roll": (-9, 9),
            "pitch": (-8, 8),
        }
        check(set(acting) <= limits.keys(), "Unrecognised acting control")
        for control, keys in acting.items():
            lo, hi = limits[control]
            pts = points(keys)
            check(
                pts[0, 0] >= 0
                and np.all(np.diff(pts[:, 0]) > 0)
                and np.all((pts[:, 1] >= lo) & (pts[:, 1] <= hi)),
                "Invalid keys for " + control,
            )
        params = {k: key(v, t) for k, v in acting.items()}
        for k in ("blink", "smile", "brow", "surprise"):
            pose[k] = params.get(k, pose[k])
        pose["gaze"] = tuple(
            params.get("gaze_" + axis, val) for axis, val in zip("xy", pose["gaze"])
        )
        if any(k in params for k in ("yaw", "pitch", "roll")):
            rotation = rot(params.get("yaw", 0), params.get("pitch", 0), params.get("roll", 0))
            pose["rotation"] = rotation
    pose["hands"] = {}
    for m in (-1, 1):
        up = ease(0.12 + (0.08 if m == 1 else 0), 0.99 + (0.05 if m == 1 else 0), t)
        ear = (
            rotation @ np.array([m * 213, 28, 36 + 9 * np.sqrt(1 - (8 / 26) ** 2 - (3 / 40) ** 2)])
            + head
        )
        tip = mix([540 + 135 * m, 1275 + 25 * m, 213], ear + [0, 0, 17], up)
        tip += np.array([m * 132, -24, 145]) * sin(pi * up)
        axis = norm(np.array([-m * (0.76 - 0.38 * up), -0.65 - 0.35 * up, -0.30]))
        across = norm(np.array([-m * axis[1], m * axis[0], 0]))
        basis = np.column_stack([across, axis, m * np.cross(axis, across)])
        paths = hands.fingers(hands.GRIP["index"], None)
        wrist = tip - [0, 0, 17 - hands.TIP_DEPTH] - basis @ paths[0][-1]
        shoulder = np.array([540 + DEFAULT.shoulder * m, pose["body_y"] + 24, -32])
        mid = elbow(shoulder, wrist, np.array([m * 0.85, 1, -0.28]), *DEFAULT.arms)
        pose["arms"].append((m, shoulder, mid, wrist, tip, ear, axis))
        pose["hands"][m] = dict(
            rig=DEFAULT, a=shoulder, b=mid, w=wrist, basis=basis, paths=paths, prop=None
        )
    return pose


def landmarks(pose):
    h, R = pose["head"], pose["rotation"]
    tracks = {"nose": h + R @ portrait.nose(DEFAULT), "chin": h + R @ portrait.chin(DEFAULT)}
    for m, a, b, w, f, e, axis in pose["arms"]:
        eye = h + R @ expression.eye(pose, m)[3]
        brow = h + R @ expression.brow(pose, m)[1]
        hand = pose["hands"][m]
        base = w + hand["basis"] @ hand["paths"][0][1]
        tracks.update(
            {
                str(m) + k: v
                for k, v in dict(
                    eye=eye,
                    brow=brow,
                    ear=e,
                    tip=f - [0, 0, 17],
                    shoulder=a,
                    elbow=b,
                    wrist=w,
                    index_base=base,
                ).items()
            }
        )
    return {k: v[:2] for k, v in tracks.items()}


def garment():
    # Cross sections share the actual neckline. The front scoops down onto
    # the chest while the back rises behind the neck. No solid shirt cap.
    u, v = circle(96)
    front = np.maximum(v, 0)

    def ring(w, y, d, z=0, dip=0):
        return np.stack(
            (w * u, y + dip * front**1.62 + np.minimum(v, 0) * max(0, dip) * 0.16, z + d * v),
            axis=1,
        )

    def loft(rows, n):
        return PchipInterpolator(np.arange(len(rows)), rows)(np.linspace(0, len(rows) - 1, n))

    edge = ring(83, -53, 93, 15, 59)
    neck = loft(
        [
            ring(69, -190, 69),
            ring(66, -97, 69),
            ring(70, -68, 74, 4, 50),
            ring(76, -60, 83, 9, 55),
            edge,
        ],
        36,
    )
    rib = loft(
        [edge, ring(88, -54, 98, 16, 61), ring(95, -51, 103, 17, 63), ring(98, -47, 104, 17, 63)],
        12,
    )
    body = loft(
        [
            rib[-1],
            ring(142, -29, 124, 10, 61),
            ring(183, 0, 141, 3, 56),
            ring(196, 115, 148, 1, 36),
            ring(188, 285, 150, 4, 5),
            ring(199, 420, 155, 8, 9),
            ring(208, 520, 162, 9, 16),
            ring(211, 552, 165, 11, 19),
            ring(208, 563, 163, 11, 19),
            ring(1, 582, 1, 15),
        ],
        68,
    )
    return neck, rib, body


NECK, RIB, BODY = garment()
FOLDS = {
    m: np.array([(m * 182, 342, 59), (m * 157, 362, 99), (m * 108, 381, 138)]) for m in (-1, 1)
}
FOLD_INDICES = {
    m: np.linalg.norm(BODY.reshape(-1, 1, 3) - pts, axis=2).argmin(0) for m, pts in FOLDS.items()
}


def torso(s, body=BODY, rig=DEFAULT):
    shade = np.clip((-NECK[:, :, 1] - 39) / 42, 0, 1)[:, :, None]
    s.surface(NECK, rgb(rig.skin) - shade * [0.09, 0.185, 0.146], 9)
    s.surface(RIB, rig.rib, 10)
    s.surface(body, rig.fabric, 10)
    # A thin raised binding catches the light on the front and at the hem.
    s.tube(RIB[-2, :49, :] + [0, 2, 1], 2.1, "78A39A", 10, n=64, sides=10)
    s.tube(body[-10, :49, :] + [0, 0, 1], 2.3, "386562", 10, n=64, sides=10)
    for m in (-1, 1):
        ix = FOLD_INDICES[m]
        shift = body.reshape(-1, 3)[ix] - BODY.reshape(-1, 3)[ix]
        s.tube(FOLDS[m] + shift, [1, 5, 0.3], "436F6D", 10)


def lap(s, rig=DEFAULT):
    tint = rig.pants if rig != DEFAULT else "483E43"
    s.ball((0, 665, 105), (332, 202, 230), "40383B" if rig == DEFAULT else rig.pants, 11)
    for m in (-1, 1):
        s.tube(
            [(137 * m, 628, 70), (182 * m, 675, 308), (195 * m, 800, 412), (195 * m, 1210, 426)],
            [178, 179, 156, 135],
            tint,
            21 + m,
        )
        s.ball((m * 186, 679, 337), (179, 181, 173), tint, 21 + m)


def arm(s, a, b, w, sleeve=None, rig=DEFAULT):
    u, v = norm(a - b), norm(w - b)
    s.tube(
        [
            a - u * 75,
            mix(a, b, 0.5),
            b + u * 54,
            b + (u + v) * 9,
            b + v * 52,
            mix(b, w, 0.66),
            w - v * 42,
            w,
        ],
        [64, 60, 54, 54, 56, 48, 39, 34],
        rig.skin,
        12,
        n=48,
        sides=30,
    )
    s.ball(b, (51, 51, 51), rig.skin, 12)
    if sleeve is not None:
        s.surface(sleeve[:-3], rig.fabric, 10)
        s.surface(sleeve[-4:-2], rig.rib, 10)
        s.surface(sleeve[-3:], "294643", 10)
        return
    s.tube(
        [a + u * 58, a + u * 42, a + u * 16, a - u * 21, a - u * 87, a - u * 157],
        [8, 42, 61, 72, 79, 87],
        rig.fabric,
        10,
        caps=False,
        sides=40,
    )
    s.tube([a - u * 155, a - u * 159, a - u * 162], [87, 87, 84], rig.rib, 10, caps=False, sides=40)
    s.tube(
        [a - u * 162, a - u * 163, a - u * 164], [84, 79, 46], "294643", 10, caps=False, sides=40
    )


def draw(s, pose):
    room(s)
    s.transform([540, pose["body_y"], -75])
    torso(s)
    lap(s)
    s.transform(pose["head"], pose["rotation"])
    face(s, pose)
    s.transform()
    import hands

    for hand in pose["hands"].values():
        hands.draw(s, hand)
