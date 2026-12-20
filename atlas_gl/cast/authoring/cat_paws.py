"""Feline limb profiles, flexing metacarpals and soft-tissue skin weights."""

import numpy as np
from cat_sculpt import PIVOTS, features, project, resculpt, stroke
from cat_surface import LEGS, adjacency, area, joined, ramp, soft_min

FEET = {10: 20, 12: 21, 16: 22, 18: 23}
# Parent joint index and bind location in glTF coordinates, millimetres.
EXTRA = [
    (f"Toes_{name}", ankle, (PIVOTS[ankle][0], 20, PIVOTS[ankle][2] + 30))
    for name, ankle in zip(("Front_L", "Front_R", "Back_L", "Back_R"), FEET)
]
EXTRA += [
    ("Belly", 1, (0, 112, -25)),
    ("Cheek_L", 4, (113, 221, 202)),
    ("Cheek_R", 4, (-113, 221, 202)),
    ("Brow_L", 4, (21, 300, 272)),
    ("Brow_R", 4, (-21, 300, 272)),
    ("Lip_L", 4, (0, 217, 277)),
    ("Lip_R", 4, (0, 217, 277)),
    ("Pupil_L", 19, (47, 268, 277)),
    ("Pupil_R", 19, (-47, 268, 277)),
    ("Whiskers_L", 4, (90, 233, 260)),
    ("Whiskers_R", 4, (-90, 233, 260)),
    ("Lid_L", 4, (50, 271, 275)),
    ("Lid_R", 4, (-50, 271, 275)),
]
COUNT = 20 + len(EXTRA)


def sculpt(k, q):
    # The upper arm and wrist are one curved taper. The foot projects beyond
    # the wrist. The three broad digit groups have a common plantar cushion.
    front = k in (5, 10)
    sign = -1 if k in (4, 5) else 1
    x, y, z = q.T
    x = sign * x - (66.0 if front else 113.0 + 27.0 * (1 - ramp(y, 42, 134)))
    z = z - (141.0 if front else -123.0)

    def bulb(cx, cy, cz, rx, ry, rz, power=2):
        return min(rx, ry, rz) * (
            (
                abs((x - cx) / rx) ** power
                + abs((y - cy) / ry) ** power
                + abs((z - cz) / rz) ** power
            )
            ** (1.0 / power)
            - 1.0
        )

    if front:
        upper = bulb(4, 114, 10, 49, 81, 61)
        radius = 30.0 + 14.0 * ramp(y, 42, 106)
        reach = 6.0 + 7.0 * ramp(y, 44, 90)
        axis = 6.0 * ramp(y, 41, 97)
    else:
        upper = bulb(11, 119, -4, 76, 93, 86)
        radius = 32.0 + 17.0 * ramp(y, 48, 104)
        reach = -7.0 + 9.0 * ramp(y, 46, 103)
        axis = 12.0 * ramp(y, 34, 96)
    lower = (
        np.sqrt((x - axis) ** 2 + ((z - reach) * 0.88) ** 2 + (y - np.clip(y, 46.0, 117.0)) ** 2)
        - radius
    )
    leg = soft_min(upper, lower, 18.0)
    sole = bulb(0, 21, 23, 42, 20, 51, 2.4)
    for i in (-1, 0, 1):
        tip = bulb(26 * i, 19, 55 - 6 * abs(i), 17.8, 18.0, 26.5, 2.22)
        sole = soft_min(sole, tip, 5.6)
    # A shallow groove continues down from the toes across the instep.
    sole += 3.2 * np.exp(-(((abs(x) - 13.0) / 3.6) ** 2)) * ramp(z, 41, 66) * ramp(y, 9, 21)
    limb = soft_min(leg, sole, 16.0)
    blend = (7.0 + 18.0 * ramp(y, 43, 123)) if front else (10.0 + 20.0 * ramp(y, 41, 130))
    return limb, blend


def expanded(w):
    return np.pad(w, ((0, 0), (0, COUNT - w.shape[1])))


def skin_body(body):
    name, slot, p, t, original = body
    x, y, z = p.T
    w = expanded(original)
    # Reserve room for toes and abdominal motion in a four-influence skin.
    # Transfer the far trunk joint continuously before the leg weights rise.
    front = ramp(z, -9, 24) * (1 - ramp(y, 125, 190))
    rear = ramp(-z, -9, 15) * (1 - ramp(y, 125, 190))
    delta = front * w[:, 1] - rear * w[:, 2]
    w[:, 2] += delta
    w[:, 1] -= delta
    # Split the local trunk weights. The auxiliary abdominal bone follows
    # both the rib cage and pelvis and adds the sampled inertial displacement.
    belly = np.exp(-(((z + 31) / 121) ** 4)) * ramp(y, 2, 47) * (1 - ramp(y, 123, 246))
    belly *= 1.0 - ramp(np.abs(x), 114, 198) * 0.55
    body_weight = w[:, 1] + w[:, 2]
    strength = belly * ramp(body_weight, 0.48, 0.96) * 0.9
    strength *= ramp(y, 31, 59) + (1.0 - ramp(y, 31, 59)) * (1 - ramp(abs(x), 41, 103))
    w[:, 24] = strength * body_weight
    w[:, 1:3] *= 1.0 - strength[:, None]
    for ankle, toe in FEET.items():
        cx, _, cz = PIVOTS[ankle]
        forward = z - cz
        if ankle >= 16:
            cx += np.sign(cx) * 27
        dx = np.abs(x - cx)
        # Keep all load-bearing digits on their own foot, even near the
        # underside of the belly. Fade the ankle influence into the shank.
        region = (1 - ramp(dx, 42, 77)) * ramp(forward, -51, -20) * (1 - ramp(forward, 75, 120))
        region *= (1 - ramp(y, 18, 53)) * ramp(np.abs(x), 10, 25)
        w *= 1.0 - region[:, None]
        w[:, ankle] += region
        roll = ramp(forward, 17, 60) * (1.0 - ramp(y, 30, 44)) * (1 - ramp(dx, 46, 74))
        roll *= 1 - ramp(forward, 73, 107)
        w[:, toe] = roll * w[:, ankle]
        w[:, ankle] *= 1.0 - roll
    adj = adjacency(p, t)
    for _ in range(5):
        w += 0.61 * (adj @ w - w)
    return name, slot, p, t, w


def skin_head(head):
    name, slot, p, t, weights = head
    w = expanded(weights)
    x, y, z = p.T
    for s, j in ((1, 25), (-1, 26)):
        cheek = (
            ramp(s * x, 30, 125) * ramp(z, 93, 164) * ramp(y, 144, 191) * (1 - ramp(y, 226, 265))
        )
        w[:, j] = 0.94 * cheek * w[:, 4]
        w[:, 4] -= w[:, j]
    return name, slot, p, t, w


def toes(body, k):
    # Cast along a diagonal into the top and the front at once. Transport
    # the ink and the interpolated skin influences through the toe roll.
    ankle = LEGS[k] + 1
    cx, _, cz = PIVOTS[ankle]
    x, y, z = body[2].T
    if ankle >= 16:
        cx += np.sign(cx) * 27
    foot = area(body, (y < 43) & (abs(x - cx) < 55) & (z - cz > 28))
    a = np.radians(42.0)
    cs, sn = np.cos(a), np.sin(a)
    basis = np.array([[1.0, 0.0, 0.0], [0.0, cs, -sn], [0.0, sn, cs]])
    origin = np.array([cx, 19, 55 + cz])
    _, slot, p, t, w = foot
    front = ("paws", slot, (p - origin) @ basis.T, t, w)
    for s in (-1, 1):
        line, tri = stroke(
            [(s * 13.4, -16.0), (s * 13.6, -7.0), (s * 12.0, 1.0), (s * 8.6, 9.0)],
            [1.5, 2.7, 2.5, 0.15],
            steps=20,
        )
        skin = project(line, front, 0.95)
        yield "Toe", "Liner", line @ basis + origin, tri, skin


def character(model, data):
    source = {
        int(tag.split(".")[1]): (tag, slot, p, t, w) for tag, slot, p, t, w in resculpt(model, data)
    }
    body = skin_body(joined(source, False, sculpt))
    head = skin_head(joined(source, True))
    yield body
    yield head
    pairs = {"Brow": 27, "Lip": 29, "Look": 31, "Catchlight": 31, "Whisker": 33, "Lid": 35}
    for name, color, p, t, j in features():
        if name == "InnerEar":
            part = area(head, (head[2][:, 1] > 321) & (head[2][:, 0] * (1 if j == 7 else -1) > 35))
            j = project(p, part, 1.1 if color == "Mauve" else 2.2)
        elif name in pairs:
            bone = pairs[name] + int(p[:, 0].mean() < 0)
            if name == "Whisker":
                # Follow the cheek at the root and fan out at the tips.
                s = 1 if bone == 33 else -1
                w = np.zeros((len(p), COUNT))
                w[:, bone] = ramp(s * p[:, 0], 84, 137)
                w[:, bone - 8] = (1 - w[:, bone]) * 0.58
                w[:, 4] = (1 - w[:, bone]) * 0.42
                j = w
            else:
                j = bone
        yield name, color, p, t, j
    for k in LEGS:
        yield from toes(body, k)
