"""All drawing and measurement is sampled from one performance in world space."""

import experiment
import expression
import groom
import hands
import humanoid as human
import locations
import numpy as np
import portrait
import wardrobe
from acting import Track
from characters import DEFAULT
from dynamics.ball import Roll
from network import Network, check, number
from stage import norm


def shoe_frame(rig, m):
    yaw = (33 if m > 0 else 12) if rig.footwear != "socks" else 16
    return human.rot(yaw=m * yaw) @ np.diag([m, 1, 1])


def leg(s, m, thigh, knee, ankle, rig=DEFAULT):
    pants = rig.pants
    width = rig.build
    taper = rig.taper
    u, v = norm(thigh - knee), norm(ankle - knee)
    # Seat the thigh inside the waistband before it follows the lifted knee.
    s.tube(
        [
            thigh + [0, 91, -6],
            thigh - u * 186,
            knee + u * 52,
            knee,
            knee + v * 58,
            ankle - v * 151,
            ankle - v * 46,
        ],
        np.array([85, 114, 92, 94, 93, 85, 68])
        * width
        * np.interp([0, 0.17, 0.58, 0.64, 0.78, 0.9, 1], [0, 1], [1, taper]),
        pants,
        20,
        sides=32,
    )
    s.tube(
        [ankle - v * 99, ankle - v * 56, ankle - v * 41],
        np.array([72, 75, 69]) * width * taper,
        "352D34",
        20,
        caps=False,
    )
    s.tube(
        [ankle - v * 65, ankle, ankle + v * 36],
        53 * taper,
        {"socks": "95847D", "flats": rig.skin}.get(rig.footwear, "FFF1D1"),
        23,
    )
    fold = np.array([[55 * m, -27, 64], [27 * m, -8, 95], [4 * m, 0, 96]])
    s.tube(knee + fold * width * (0.36 + 0.64 * taper), [2, 5, 1], "302935", 20)
    s.transform(ankle, shoe_frame(rig, m))
    if rig.footwear != "sneakers":
        socks = rig.footwear == "socks"
        s.ball((29, 90, 54), (99, 28, 149), "70564B" if socks else "EDD4AD", 24, 36)
        s.ball((16, 56, 52), (99, 57, 145), "A18F85" if socks else "865138", 24, 36)
        if not socks:
            s.ball((16, 23, 43), (72, 29, 77), rig.skin, 24)
            s.ball((38, 57, 153), (73, 36, 49), "F5E2C2", 24)
        s.transform()
        return
    s.ball((31, 87, 54), (117, 31, 158), "4F2823", 24, 40)
    s.ball((31, 75, 54), (116, 33, 157), "FFECC2", 24, 40)
    s.ball((26, 38, 53), (103, 64, 138), "724338", 24, 40)
    s.ball((59, 52, 124), (79, 42, 79), "FFECC2", 24, 36)
    for i in range(3):
        x, y, z = 4 + 9 * i, -6 + 14 * i, 157 + i * 15
        s.tube(
            [(x - 45, y + 17, z - 9), (x, y, z + 4), (x + 40, y + 2, z - 11)], 6, "FFF4DC", 24, n=14
        )
    s.transform()


def draw(s, t, p, background=True, props=True):
    rig = p.get("rig", DEFAULT)
    if background:
        locations.Setting({}).frame(s, t, (*s.view, s.zoom))
    if p["seated"]:
        s.transform(p["hip"] - [0, 540, 0])
        human.lap(s, rig)
    else:
        if not hasattr(s, "plate"):
            s.disc(p["hip"][0], 2410, -995, 364, 63, "406764")
        s.transform(p["hip"])
        # A continuous trouser front beneath the hem, with pocket entries.
        human.lathe(
            s,
            [
                (-36, 179, 103, 0),
                (27, 203, 139, 3),
                (105, 213, 147, 12),
                (164, 165, 111, 12),
                (188, 68, 67, 13),
                (192, 2, 2, 13),
            ],
            rig.pants,
            20,
        )
        s.tube(
            [(9, 25, 142), (9, 83, 164), (7, 129, 160), (-5, 148, 150)],
            [2, 3.8, 3, 1],
            "332B30",
            20,
        )
        for side in (-1, 1):
            s.tube(
                [
                    (side * 123, 25, 121),
                    (side * 137, 58, 128),
                    (side * 164, 79, 115),
                    (side * 199, 88, 84),
                ],
                [1, 3.7, 4, 1],
                "332B30",
                20,
            )
        s.transform()
        for m, limb in p["legs"].items():
            x, y, z = limb[2]
            if not hasattr(s, "plate"):
                s.disc(x + 31 * m, 2415, -982, 142, 38, "314E4E")
            leg(s, m, *limb, rig)
    s.transform(p["torso"], p["body_rot"])
    wardrobe.top(s, p)
    s.transform(p["head"], rig.face_frame(p["rotation"]))
    human.face(s, p)
    s.transform()
    for arm in p["hands"].values():
        hands.draw(s, arm)
    if props and "item" in p:
        item, center, R = p["item"]
        item.draw(s, center, R)


def viewfinder(s, t, shutter):
    s.transform(
        [*(s.view - np.array([540, 960]) / s.zoom), 0], np.diag([1 / s.zoom, 1 / s.zoom, 1])
    )
    if t < shutter:
        angle = np.linspace(-np.pi / 2, 2 * np.pi * t / shutter - np.pi / 2, 140)
        for i in (-1, 1):
            for j in (-1, 1):
                x, y = 540 + i * 433, 801 + j * 550
                for z, w, col in [(1500, 13, "3E2D27"), (1501, 8, "FFF6DF")]:
                    s.ribbon([(x - i * 84, y), (x, y)], z, w, col)
                    s.ribbon([(x, y), (x, y - j * 84)], z, w, col)
        for z, r, c in [(1502, 102, "392A2B"), (1503, 89, "FFF6E6"), (1504, 72, "C74433")]:
            s.disc(540, 1670, z, r, r, c, n=96)
        if t > 0:
            s.ribbon(np.c_[540 + 95 * np.cos(angle), 1670 + 95 * np.sin(angle)], 1505, 16, "FFBF37")
    else:
        s.flash = 0.94 * np.exp(-(t - shutter) * 21)
        for x in (0, 1046):
            s.rect(x, 0, 1500, 34, 1920, "FFF3D7")
        for y in (0, 1886):
            s.rect(0, y, 1500, 1080, 34, "FFF3D7")
    s.transform()


def marks(p):
    rig = p.get("rig", DEFAULT)
    h, R = p["head"], rig.face_frame(p["rotation"])
    guides = groom.groom(rig.hair).guides
    out = {
        "head": h,
        "nose": h + R @ portrait.nose(rig),
        "hip": p["hip"],
        "lip": h + R @ expression.lip_point(p, lower=True),
        "curl": h + R @ (guides[1, -1] + p["hair"][1, -1]),
        "quiff": h + R @ (guides[0, -1] + p["hair"][0, -1]),
    }
    attached = []
    if "item" in p:
        item, center, Q = p["item"]
        out["item"] = center
        out["item.top"] = center - Q[:, 1] * item.solid.h
        out["item.base"] = center + Q[:, 1] * item.solid.h
    for m, arm in p["hands"].items():
        side = "L." if m < 0 else "R."
        q = dict(
            brow=h + R @ expression.brow(p, m)[1],
            elbow=arm["b"],
            wrist=arm["w"],
            shoulder=arm["a"],
            tip=arm["tip"],
            palm=arm["w"] + arm["basis"] @ hands.PALM_PAD,
            **arm["anchors"],
        )
        q.update({k: h + R @ point for k, point in expression.eye_marks(p, m).items()})
        for i, k in enumerate(("index", "middle", "ring", "pinky", "thumb")):
            q[k] = arm["w"] + arm["basis"] @ arm["paths"][i][-1]
        if "socket" in arm:
            q["socket"] = arm["socket"]
            if arm["attached"]:
                attached.append(("grip", side + "middle", side + "socket"))
        for k, v in zip(hands.CONTACTS, arm["contact"]):
            if v > 0.999999:
                attached.append(("joint", side + "tip", side + k))
        if arm["prop"]:
            # Meet the middle finger pad on the case, or the inside of the index curl
            # on the raised end of the handle. Recompute the other track from the prop.
            mug = arm["prop"] == "mug"
            pad = arm["paths"][0][2] if mug else arm["paths"][1][3]
            q["grip"] = arm["w"] + arm["basis"] @ pad
            q["object"] = arm["w"] + arm["basis"] @ (
                [-143, 73, 30] if arm["prop"] == "mug" else [0, 143, 58]
            )
            offset = np.array(hands.PAD[arm["prop"]]) - ([-143, 73, 30] if mug else [0, 143, 58])
            q["handle"] = q["object"] + arm["basis"] @ offset
            attached.append(("grip", side + "grip", side + "handle"))
            if mug:
                q.update(lips=arm["lips"], rim=arm["rim"])
                if arm["sip"] > 0.999999:
                    attached.append(("joint", side + "rim", side + "lips"))
        if m in p["legs"]:
            thigh, knee, ankle = p["legs"][m]
            q.update(thigh=thigh, knee=knee, sole=ankle + shoe_frame(rig, m) @ [31, 118, 54])
            if abs(ankle[1] - 2315) < 1e-5:
                attached.append(("plant", side + "sole", None))
        out.update({side + k: v for k, v in q.items()})
    return {k: v[:2] for k, v in out.items()}, attached


class Shot:
    def __init__(self, row, takes, duration, fps=None, channel="studio"):
        self.setting = locations.Setting(row, channel)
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
                "take",
                "camera",
                "setting",
                "experiment",
                "no_contact_reason",
                "hold",
                "shutter",
                "strokes",
                "ball",
            },
            "Unexpected actor shot field",
        )
        check(isinstance(row.get("take"), str) and row["take"] in takes, "Unknown performance")
        self.take = takes[row["take"]]
        check(not self.take.binding, "Use the bound ensemble")
        check(
            row.get("offset", 0) + duration <= self.take.duration + 1e-6, "Cut exceeds performance"
        )
        self.camera = Track(
            "camera", row.get("camera", "medium" if self.take.seated else "full"), duration
        )
        self.experiment = experiment.Slosh(row["experiment"]) if "experiment" in row else None
        if self.experiment:
            check(
                not self.take.handling and not {"ball", "shutter"} & row.keys(),
                "Keep the experiment tray clear of other props",
            )
        self.overlay = None
        if "strokes" in row:
            layers = row["strokes"]
            check(
                isinstance(layers, list)
                and 1 <= len(layers) <= 16
                and all(isinstance(k, dict) and k.get("kind") == "brush" for k in layers),
                "Use up to 16 brush strokes",
            )
            self.overlay = Network(dict(layers=layers, background=["000000", "000000"]), duration)
        self.shutter = row.get("shutter")
        self.ball = None
        if "ball" in row:
            check(self.shutter is None and not row.get("offset"), "Use the whole ball trajectory")
            self.ball = Roll(row["ball"], row["frames"], fps)
        if self.shutter is not None:
            check(self.take.handling is None, "Use a separate shot for the shutter")
            check(
                number(self.shutter)
                and 0 < self.shutter < duration
                and sum(tr.prop == "phone" for tr in self.take.tracks.values()) == 1,
                "Selfie requires one phone and an in-shot shutter time",
            )

    def sample(self, t, shot_time, s):
        elapsed = shot_time
        if self.shutter and shot_time > self.shutter:
            t -= shot_time - self.shutter
            shot_time = self.shutter
        pose = self.take.pose(t)
        if self.shutter:
            # Re-stage the holding arm along the lens axis in the reverse angle.
            # Keep the whole wrist, hand and phone beyond the frame, including on the trace.
            x, y, z = self.camera(shot_time)
            for m, arm in pose["hands"].items():
                if arm["prop"] == "phone":
                    a = arm["a"]
                    w = a + [m * 443, 161, 219]
                    check(
                        (w[0] - x) * m - 101 > 540 / z, "Tighten selfie framing to clear the phone"
                    )
                    arm["w"] = w
                    arm["basis"] = hands.basis(m, 0)
                    arm["b"] = human.elbow(a, w, np.array([m * 0.25, 0.9, 0.16]), *pose["rig"].arms)
                    arm["tip"] = w + arm["basis"] @ arm["paths"][0][-1] - [0, 0, hands.TIP_DEPTH]
        self.setting.frame(
            s, t, self.camera(shot_time), seated=self.take.seated, seat_x=self.take.origin
        )
        if s:
            draw(s, t, pose, background=False)
            if self.shutter:
                viewfinder(s, elapsed, self.shutter)
        out, links = marks(pose)
        if self.experiment:
            out.update(self.experiment.sample(s, t))
            links.append(("plant", "cup.base", None))
        if self.ball:
            out.update(self.ball.sample(shot_time, pose, s))
        if self.overlay:
            out.update(
                {"ink." + k: v for k, v in self.overlay.frame(shot_time, s, overlay=True).items()}
            )
        return out, links


def contacts(history, times):
    result = []
    for kind, point, target in sorted(set().union(*history)):
        start = None
        for i, row in enumerate([*history, []]):
            if (kind, point, target) in row:
                if start is None:
                    start = i
            elif start is not None:
                if i - start >= 2:
                    rule = dict(
                        kind=kind, point=point, **{"from": times[start], "to": times[i - 1]}
                    )
                    if target:
                        rule["target"] = target
                    result.append(rule)
                start = None
    return result
