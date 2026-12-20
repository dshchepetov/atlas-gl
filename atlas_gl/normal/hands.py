"""Mirrorable wrist targets in chest space and articulated digits. Left means screen left."""

from math import cos, radians, sin

import expression
import humanoid as human
import numpy as np
import portrait
from characters import DEFAULT
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from stage import circle, norm

# Curl by finger (index to pinky), splay, thumb extension, pinch.
GRIP = {
    "open": (0, 0, 0.03, 0.08, 1, 0.95, 0),
    "flat": (0, 0, 0, 0, 0.08, 0.56, 0),
    "loose": (0.13, 0.18, 0.23, 0.29, 0.12, 0.63, 0),
    "fist": (1, 1, 1, 1, 0, 0, 0),
    "index": (0, 0.97, 1, 1, 0, 0.25, 0),
    "two": (0, 0.03, 1, 1, 1.3, 0, 0),
    "three": (0, 0, 0, 1, 0.8, 0, 0),
    "four": (0, 0, 0, 0, 0.75, 0, 0),
    "thumb": (1, 1, 1, 1, 0.08, 1.5, 0),
    "palm": (0.21, 0.17, 0.22, 0.33, 0.72, 0.84, 0),
    "pinch": (0.64, 0.81, 0.9, 1, 0.17, 0.18, 1),
    "ok": (0.64, 0, 0, 0.15, 0.75, 0.19, 1),
    "claw": (0.46, 0.36, 0.45, 0.52, 1.13, 0.91, 0),
    "phone": (0.61, 0.67, 0.67, 0.72, 0.05, 0.41, 0),
    "mug": (0.84, 0.9, 0.9, 0.92, 0.07, 0.29, 0),
    "shaka": (1, 1, 1, 0, 0.81, 1.47, 0),
}
# x outwards, y down, depth towards camera, degrees out from vertical, hand shape
GESTURES = {
    "rest": (267, 528, 45, 181, "loose"),
    "swing": (265, 482, 139, 177, "loose"),
    "lap": (202, 348, 369, 195, "loose"),
    "hip": (215, 436, 158, 198, "loose"),
    "relax": (262, 503, 120, 186, "loose"),
    "chest": (145, 136, 196, -68, "flat"),
    "belly": (136, 353, 283, -81, "palm"),
    "heart": (105, 98, 260, -53, "flat"),
    "cross": (-17, 201, 294, -88, "loose"),
    "guard": (164, 28, 292, -14, "fist"),
    "fist": (308, 35, 220, -13, "fist"),
    "cheer": (345, -343, 175, 8, "fist"),
    "stop": (307, 9, 297, 7, "flat"),
    "wave": (346, -155, 132, 9, "open"),
    "high_five": (346, -269, 168, 2, "open"),
    "shrug": (334, 72, 178, 62, "palm"),
    "offer": (262, 149, 275, 68, "palm"),
    "explain": (299, 35, 205, 36, "palm"),
    "what": (305, 131, 229, 27, "open"),
    "recoil": (265, 41, 302, 17, "open"),
    "reach": (442, 150, 266, 72, "open"),
    "grab": (415, 107, 285, 59, "claw"),
    "one": (303, -50, 182, 0, "index"),
    "two": (309, -44, 172, 3, "two"),
    "three": (309, -44, 172, 3, "three"),
    "four": (309, -44, 172, 3, "four"),
    "five": (302, -44, 172, 3, "open"),
    "point_up": (302, -179, 119, 12, "index"),
    "point_out": (324, 71, 216, 76, "index"),
    "point_down": (325, 307, 216, 158, "index"),
    "point_in": (169, 90, 286, -84, "index"),
    "point_across": (23, 122, 282, -83, "index"),
    "point_phone": (-42, 2, 306, -67, "index"),
    "thumbs_up": (273, 44, 260, 76, "thumb"),
    "thumbs_down": (297, 110, 257, -91, "thumb"),
    "okay": (285, -45, 248, 14, "ok"),
    "tiny": (286, -57, 230, 8, "pinch"),
    "call_me": (298, -91, 162, -15, "shaka"),
    "listen": (281, -158, 96, -11, "palm"),
    "hide": (110, -175, 285, -11, "flat"),
    "gasp": (99, -77, 300, -30, "palm"),
    "hush": (47, -28, 290, 0, "index"),
    "ponder": (96, -7, 238, -24, "index"),
    "wipe": (165, -315, 287, -72, "flat"),
    "hold": (209, 171, 316, -13, "loose"),
    "read": (165, 43, 362, -7, "phone"),
    "show": (305, 14, 244, 10, "phone"),
    "selfie": (310, -155, 350, -6, "phone"),
    "check": (101, 106, 328, -6, "phone"),
    "lower": (182, 137, 231, -12, "phone"),
    "sip": (219, -105, 310, -6, "mug"),
    "carry": (279, 100, 219, 1, "mug"),
    "toast": (333, -63, 216, 7, "mug"),
    "ear": (245, -132, 126, -10, "index"),
    "temple": (235, -204, 178, -18, "index"),
    "nose": (91, -97, 272, -16, "index"),
    "chin": (128, 29, 235, -24, "index"),
}
CONTACTS = {
    "ear": (213, 28, 44.5),
    "temple": (172, -51, 98),
    "nose": (0, 66, 221),
    "chin": (32, 215, 145),
}
PROPS = {"phone": ("read", "show", "lower", "selfie", "check"), "mug": ("sip", "carry", "toast")}
TIP_DEPTH = 11.0
# Contact on the raised thenar pad of the palm surface below.
PALM_PAD = np.array([-23.4, 48.8, 34.9])
HANDLE = [
    (-73, 11, 52),
    (-9, 9, 52),
    (18, 16, 52),
    (26, 44, 52),
    (26, 87, 52),
    (26, 126, 52),
    (16, 147, 52),
    (-14, 152, 52),
    (-74, 149, 52),
]
RAIL = 12.0
CASE_CENTER = (0, 143, 47)
CASE_HALF = (68, 122, 11)
# Local pad centres at contact, in the same frame as the case and bow.
PAD = {"phone": (83, 112, 70), "mug": (55, 121, 52)}

# Thumb toward the lens at 90 degrees, back of hand toward the lens at 180.
# Turning the pointing direction across the chest also turns the forearm.
# Twists live on the keys, so a change of heading never swaps finger order.
TURN = {
    "rest": 133,
    "swing": 124,
    "relax": 136,
    "lap": 153,
    "hip": 154,
    "chest": 166,
    "heart": 162,
    "belly": 163,
    "cross": 150,
    "point_across": 139,
    "point_in": 141,
    "point_phone": 143,
    "ponder": 122,
    "gasp": 145,
    "hide": 167,
    "wipe": 162,
    "hush": 118,
    "chin": 118,
    "nose": 121,
    "temple": 109,
    "ear": 102,
    "listen": 69,
    "point_out": -5,
    "point_down": 114,
    "thumbs_up": 10,
    "offer": -39,
    "explain": -21,
    "shrug": -32,
    "what": -21,
}
# The pole is a preferred elbow direction in chest space. A free elbow
# falls behind the wrist, a hand in the lap comes forward over the thigh.
POLES = {
    "rest": (0.85, 0, -1),
    "swing": (0.51, 0, -1),
    "relax": (0.53, 0, -1),
    "hip": (0.81, 0.26, -0.77),
    "lap": (0.54, 0.51, -1),
    "wave": (0.08, 1, 0.28),
    "one": (0.4, 1, -0.25),
    "two": (0.4, 1, -0.25),
    "three": (0.4, 1, -0.25),
    "four": (0.4, 1, -0.25),
    "five": (0.4, 1, -0.25),
}


def preset(value):
    x, y, z, theta, grip = GESTURES[value] if isinstance(value, str) else value
    name = value if isinstance(value, str) else None
    a = radians(theta)
    turn = TURN.get(name, 135.0 if cos(a) < -0.3 or sin(a) < -0.72 and grip != "thumb" else 0.0)
    pole = POLES.get(name, (0.85 - 0.85 * sin(a), 1 + 0.36 * cos(a), -0.38))
    pitch = {"lap": 32, "hip": 11, "rest": 6, "relax": 14, "swing": 18}.get(name, 0.0)
    return np.array(
        [
            x,
            y,
            z,
            theta,
            *GRIP[grip],
            *[float(name == k) for k in CONTACTS],
            pitch,
            *pole,
            turn,
            float(name == "sip"),
        ]
    )


def basis(m, theta):
    a = radians(theta)
    return np.array([[m * cos(a), m * sin(a), 0], [sin(a), -cos(a), 0], [0, 0, 1]])


def fingers(q, prop):
    curls, splay, thumb, pinch = q[:4], *q[4:7]
    result = []
    # The knuckles fan out from the wrist. The ring and little fingers
    # close progressively toward the scaphoid instead of bending in parallel.
    for i, (x, y, total) in enumerate(
        [(-40, 108, 90), (-12, 114, 97), (15, 107, 88), (39, 95, 71)]
    ):
        path = [[x * 0.77, 64, 2], [x, y, 2 - abs(x) * 0.08]]
        for j, size in enumerate((0.47, 0.31, 0.22)):
            angle = curls[i] * (0.97, 2.25, 3.04)[j] + (0.01, 0.06, 0.105)[j]
            spread = (i - 1.42) * (0.046 + 0.143 * splay) * (1 - curls[i])
            curl_in = (i - 1.35) * curls[i] * 0.062
            path.append(
                path[-1]
                + total
                * size
                * norm(
                    np.array(
                        [sin(spread) * cos(angle) - curl_in, cos(spread) * cos(angle), sin(angle)]
                    )
                )
            )
        if prop == "phone":
            # Stagger the pads over the rounded case. Preserve the measured grip.
            row = 3 - i
            path = [
                [29, 52 + 19 * row, 0],
                [69, 49 + 28 * row, 15],
                [87.6, 51 + 29 * row, 39],
                [83, 56 + 28 * row, 70],
                [(34, 29, 37, 48)[i], (148, 115, 81, 50)[i], 77],
            ]
        if prop == "mug":
            # Hook four fingers around the outside of the bow, toward the cup.
            h = 121 - 27 * i
            path = [
                [22, 56 + 14 * (2 - i), -3],
                [51, h, 21],
                [55 if i == 0 else 54, h, 52],
                [35, h - 1, 80],
                [(-5, -10, -6, 0)[i], h - 3, 81],
            ]
        result.append(np.array(path, float))
    # Broad base, saddle, middle knuckle and terminal pad. Fold across
    # the curled fingers without an extra hinge at the base.
    base = np.array([[-22, 25, 11], [-47, 52, 29], [-39, 79, 63], [-5, 91, 86]])
    wide = np.array([[-22, 26, 6], [-51, 50, 12], [-76, 82, 13], [-91, 118, 5]])
    th = base + (wide - base) * min(thumb, 1.0)
    th += np.clip((thumb - 1) * 2, 0, 1) * np.array(
        [[0, 0, 0], [-6, -7, 4], [-15, -20, 3], [-19, -29, -3]]
    )
    th[2] += np.array([5, -6, 5]) * pinch
    th[-1] += (result[0][-1] - [18, 6, 9] - th[-1]) * pinch
    if prop == "phone":
        th = np.array([[-21, 38, 4], [-68, 76, 9], [-88, 138, 33], [-85, 188, 43]])
    if prop == "mug":
        th = np.array([[-22, 36, 8], [-26, 96, 8], [-21, 154, 13], [-2, 185, 48]])
    result.append(th)
    return result


def solve(p, m, q, prop):
    k = p["torso"]
    R = p["body_rot"]
    contact = q[11 : 11 + len(CONTACTS)]
    hang = np.clip((q[1] - 380) / 116, 0, 1)
    b = R @ basis(m, q[3]) @ human.rot(yaw=q[-2], pitch=q[-6])
    rig = p.get("rig", DEFAULT)
    face = rig.face_frame(p["rotation"])
    shoulder = k + R @ [rig.shoulder * m, 24 - p["shrug"], 43]

    # A hanging wrist rides up with the shoulder during a shrug.
    def reach(x, y, z):
        # Keys are authored in the neutral rig. Scale about the shoulder.
        delta = np.array([m * (x - DEFAULT.shoulder), y - 24, z + 32])
        return k + R @ ([m * rig.shoulder, 24, 43] + delta * (sum(rig.arms) / sum(DEFAULT.arms)))

    w = reach(*q[:3]) - R[:, 1] * p["shrug"] * hang
    paths = fingers(q[4:], prop)
    anchors = {name: p["head"] + face @ [x * m, y, z] for name, (x, y, z) in CONTACTS.items()}
    anchors["nose"] = p["head"] + face @ portrait.nose(rig)
    anchors["chin"] = p["head"] + face @ (
        portrait.chin(rig, p.get("jaw", 0) * p.get("life", 1.0)) * [m, 1, 1]
    )
    # Blend the solved endpoint of a contact with the other key's wrist.
    # Re-solving the partially curled hand here would keep a departing
    # finger on the face too long, then fling it down in the last frames.
    for weight, (name, anchor) in zip(contact, anchors.items()):
        if weight:
            x, y, z, theta, grip = GESTURES[name]
            pinned = R @ basis(m, theta) @ human.rot(yaw=TURN[name])
            target = anchor + [0, 0, TIP_DEPTH] - pinned @ fingers(GRIP[grip], None)[0][-1]
            w += weight * (target - reach(x, y, z))
    lips = p["head"] + face @ expression.lip_point(p)
    rim = np.array([-143, 170, -60])
    if q[-1]:
        x, y, z, theta, _ = GESTURES["sip"]
        w += q[-1] * (lips - R @ basis(m, theta) @ rim - reach(x, y, z))
    # Let the elbow lead a pointing gesture. Then distribute residual
    # wrist bend over the palm while preserving IK contacts and prop sockets.
    pole = R @ (q[-5:-2] * [m, 1, 1])
    mid = human.elbow(shoulder, w, pole, *rig.arms)
    if not prop:
        fore = norm(w - mid)
        axis = np.cross(b[:, 1], fore)
        angle = np.arctan2(np.linalg.norm(axis), fore @ b[:, 1])
        correction = max(0.0, angle - radians(47 - 25 * hang)) * (1 - sum(contact))
        b = Rotation.from_rotvec(norm(axis) * correction).as_matrix() @ b
    return dict(
        rig=rig,
        a=shoulder,
        b=mid,
        w=w,
        basis=b,
        paths=paths,
        prop=prop,
        anchors=anchors,
        tip=w + b @ paths[0][-1] - [0, 0, TIP_DEPTH],
        contact=contact,
        lips=lips,
        rim=w + b @ rim,
        sip=q[-1],
    )


def partner_arm(arm, w, B, k):
    """Bias the elbow away from the contact, preserving pronation and palm lock."""
    a = arm["a"]
    # Choose the point on the elbow circle which keeps the forearm in line
    # with the palm. A downward bias keeps the two elbows clear of each other.
    m = -np.sign(np.linalg.det(B))
    pole = (
        (1 - k) * norm(arm["b"] - a)
        + k * ([0, 0.95, 0.12] - B[:, 1] * 0.5)
        + [m * 4 * k * (1 - k) * 0.9, 0, 0]
    )
    mid = human.elbow(a, w, pole, *arm["rig"].arms)
    fore = norm(w - mid)
    cross = np.cross(B[:, 1], fore)
    bend = np.arctan2(np.linalg.norm(cross), fore @ B[:, 1])
    # The free hand follows the forearm until the grip becomes rigid.
    correct = max(0.0, bend - radians(47)) * (1 - k**4)
    B = Rotation.from_rotvec(norm(cross) * correct).as_matrix() @ B
    return mid, B


def touch(p, t, event):
    """Retarget an index or palm pad to a shared world-space contact."""
    from handling import turn
    from stage import ease, mix

    a, b, c, d = event["times"]
    if not a < t < d:
        return
    m = event["side"]
    arm = p["hands"][m]
    k = ease(a, b, t) * (1 - ease(c, d, t))
    palm = event["kind"] == "high_five"
    if palm:
        goal = human.rot(roll=5 * m) @ np.array([[0, 0, m], [0, -1, 0], [-1, 0, 0]], float)
        path = fingers(GRIP["open"], None)
        pad = np.array([0, 0, -TIP_DEPTH])
        target = event["point"] - goal @ PALM_PAD
    else:
        goal = human.rot(yaw=-m * 26, roll=-m * 14) @ basis(m, 90)
        path = fingers(GRIP["index"], None)
        pad = np.array([m * 15.4 * 0.77, 0, 0])
        target = event["point"] - pad - goal @ path[0][-1]
    w = mix(arm["w"], target, k) + [0, 0, 4 * k * (1 - k) * 96]
    rotation = ease(0, 0.84, k) if palm else k
    if palm:
        arm["cuff_lift"] = k * 83
        w[0] -= m * 4 * k * (1 - k) * 115
    B = turn(arm["basis"], goal, rotation)
    paths = [mix(x, y, rotation) for x, y in zip(arm["paths"], path)]
    mid, B = partner_arm(arm, w, B, k)
    arm.update(
        w=w, b=mid, basis=B, paths=paths, tip=w + B @ paths[0][-1] + mix([0, 0, -TIP_DEPTH], pad, k)
    )


def draw_prop(s, prop):
    if prop == "phone":
        s.rect(-68, 21, 36, 136, 244, "252430", 20, 34)
        s.rect(-67, 24, 52, 134, 242, "7A8C96", 20, 34)
        s.rect(-63, 26, 58, 126, 238, "374D5C", 17, 34)
        s.rect(-56, 187, 60, 67, 68, "21313E", 18, 34)
        for x, y in [(-38, 236), (-7, 208)]:
            s.disc(x, y, 62, 15, 15, "728898")
            s.disc(x, y, 63, 12, 12, "14212D")
            s.disc(x + 3, y + 3, 64, 5, 5, "526C80")
            s.disc(x + 6, y + 5, 65, 2, 2, "FAFEFE")
        s.disc(-10, 238, 66, 7, 7, "FFD8A8")
        s.stroke([(-54, 178), (-54, 99), (-54, 49), (-47, 39)], 61, [1, 3, 3, 1], "88A3B4")
    elif prop == "mug":
        s.tube(HANDLE, RAIL, "FFB234", 34, n=65)
        s.ball((-143, 73, 30), (91, 95, 85), "F99232", 34, 44)
        s.tube(
            [(-143, 54, 30), (-143, 121, 30), (-143, 171, 30)],
            [91, 94, 95],
            "FFAA32",
            34,
            caps=False,
        )
        s.ball((-143, 170, 30), (96, 17, 95), "FFDA85", 34, 44)
        s.ball((-143, 174, 30), (85, 15, 85), "7C381E", 34, 44)
        s.tube(
            [(-230, 83, 60), (-202, 74, 102), (-141, 71, 122), (-85, 74, 105), (-58, 83, 63)],
            6,
            "FFF0CA",
            34,
        )


def palm(s, h):
    # The heel grows out of the forearm, then spreads into an asymmetric
    # metacarpal arch. The little-finger edge falls away before the index.
    y = np.linspace(-27, 121, 42)
    guide = np.array(
        [
            [-27, 24, 22, 0],
            [0, 34, 30, 0],
            [22, 40, 29, -1],
            [48, 51, 29, 0],
            [75, 56, 26, 1],
            [96, 55, 22, 2],
            [112, 44, 15, 2],
            [121, 17, 6, -6],
        ]
    )
    w, d, offset = PchipInterpolator(guide[:, 0], guide[:, 1:])(y).T
    u, v = circle(40)

    def power(x, n):
        return np.sign(x) * np.abs(x) ** n

    x = w[:, None] * power(u, 0.83) + offset[:, None]
    z = d[:, None] * power(v, 0.86)
    height = y[:, None] - np.clip(y[:, None] / 100, 0, 1) ** 4 * (4 * u + 7 * u * u)
    pad = np.exp(-(((x + 30) / 25) ** 2) - ((height - 48) / 31) ** 2)
    z += 9.0 * pad * np.maximum(v, 0)
    x -= 5.0 * pad
    p = np.stack((x, height, z), axis=-1)
    fore = h["basis"].T @ norm(h["w"] - h["b"])
    # Bend through the wrist instead of adding a joint ball.
    p += np.minimum(y, 0)[:, None, None] * (fore - [0, 1, 0])
    s.surface(p, h.get("rig", DEFAULT).skin, 12)
    if not h["prop"] and not h.get("wrap"):
        s.tube(
            [(-30, 79, 26), (-12, 87, 28), (15, 85, 27), (35, 77, 22)],
            [0.2, 1.8, 1.4, 0.15],
            "D9906B",
            -1,
            n=15,
        )
        s.tube(
            [(-4, 28, 30), (-5, 47, 33), (-11, 61, 34), (-25, 72, 30)],
            [0.25, 1.9, 1.65, 0.18],
            "DB906C",
            -1,
            n=15,
        )


def digit(s, path, i, prop, skin=human.SKIN):
    # Gradual taper, wider knuckles and a round terminal pad.
    r = (15.4, 15.6, 14.9, 13.2, 19.5)[i]
    if i == 4:
        profile = [1.1, 1.19, 1.05, 0.87, 0.87, 0.79, 0.78]
    else:
        profile = [1.05, 1.11, 1.06, 1, 0.95, 0.98, 0.84, 0.86, 0.77]
    if prop and i < 4:
        r *= 1.05 if prop == "phone" else 0.95
    s.tube(path, r * np.array(profile), skin, 14 + i, n=32, sides=24, depth=0.94)
    # A short crease at the inner joint on extended fingers.
    axis = norm(path[-1] - path[-2])
    if not prop and i < 4 and axis[1] > 0.8:
        d = path[2] + [0, -2, r * 0.91]
        s.tube([d + [-7, 1, -1.5], d, d + [6, 1, -1.5]], [0.17, 1.2, 0.17], "DD9370", -1, n=10)
        # Nail lies flush on the dorsal surface, only visible from behind.
        tangent = norm(np.cross(axis, [1.0, 0.0, 0.0]))
        normal = norm(np.cross(tangent, axis))
        s.ball(
            path[-1] + tangent * (r * 0.69) - axis * (r * 0.08),
            [r * 0.51, r * 0.62, r * 0.129],
            "FFD3A7",
            -1,
            18,
            np.column_stack([normal, axis, tangent]),
        )


def draw(s, arm):
    w = arm["w"]
    from wardrobe import sleeve

    sleeve(s, arm)
    s.transform(w, arm["basis"])
    palm(s, arm)
    for i, path in enumerate(arm["paths"]):
        digit(
            s,
            path,
            i,
            arm["prop"] or ("carry" if arm.get("wrap") else None),
            arm.get("rig", DEFAULT).skin,
        )
    draw_prop(s, arm["prop"])
    s.transform()
