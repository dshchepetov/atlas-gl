"""Named, seekable performances. Time is local to the performance, even across a cut."""

import hashlib
import json
from bisect import bisect_right
from math import pi, sin

import beats
import expression
import garment
import groom
import handling
import hands
import humanoid as human
import numpy as np
import performance
from characters import profile
from network import check, number
from scipy.interpolate import CubicSpline
from stage import ROOT, ease, mix


def uses_lower_face(data):
    tracks = beats.expand(data.get("beats", []), data.get("tracks", {}))
    for arm in ("left", "right"):
        keys = tracks.get(arm, [])
        for value in [keys] if isinstance(keys, str) else [k[1] for k in keys]:
            if value in ("chin", "sip"):
                return True
    return False


def signature(data, binding=None, *, legacy=False):
    raw = {k: v for k, v in data.items() if k != "dynamics"}
    rig = profile(data.get("character", "sam"))
    raw["_profile"] = vars(rig)
    if not legacy:
        raw["_performance_revision"] = 2
        if uses_lower_face(data):
            raw["_lower_face_revision"] = 2
    if binding:
        raw["_constraints"] = binding
        raw["_partner_ik"] = 3
    return hashlib.sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Motion:
    """Consume only a completed bake. No physics library in the renderer."""

    def __init__(self, data, binding=None):
        path = (ROOT / data["dynamics"]).resolve()
        check(
            path.is_relative_to(ROOT / "output") and path.suffix == ".npz", "Private bake required"
        )
        with np.load(path, allow_pickle=False) as archive:
            current = signature(data, binding)
            accepted = {current}
            old = "life" not in data and "auto_blink" not in data and not uses_lower_face(data)
            if old:
                accepted.add(signature(data, binding, legacy=True))
            if old and not binding and "character" not in data:
                legacy = {k: v for k, v in data.items() if k != "dynamics"}
                accepted.add(
                    hashlib.sha256(
                        json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                )
            check(str(archive["take_sha"]) in accepted, "Rebake changed performance")
            self.legacy_timing = str(archive["take_sha"]) != current
            self.fps = int(archive["fps"])
            self.poles = archive["poles"]
            n = round(data["seconds"] * self.fps) + 1
            check(
                self.fps in (30, 60)
                and self.poles.shape == (n, 2, 3)
                and np.isfinite(self.poles).all(),
                "Invalid elbow bake",
            )
            self.fabric = None
            self.sleeves = None
            if "cloth" in archive:
                c = archive["cloth"]
                rows = archive["rows"]
                check(
                    np.array_equal(rows, np.arange(13, 59, 4))
                    and c.shape == (n, len(rows), 24, 3)
                    and np.isfinite(c).all()
                    and np.abs(c).max() < 350.0,
                    "Invalid fabric grid",
                )
                self.fabric = c, rows
                if "sleeves" in archive:
                    v = archive["sleeves"]
                    check(
                        v.shape == (n, 2, len(garment.DEPTH), garment.LANES, 3)
                        and np.isfinite(v).all()
                        and np.abs(v).max() < 100,
                        "Invalid sleeve simulation",
                    )
                    self.sleeves = v

    def apply(self, p, t):
        sample = np.clip(t * self.fps, 0, len(self.poles) - 1)
        i = int(sample)
        j = min(len(self.poles) - 1, i + 1)
        poles = mix(self.poles[i], self.poles[j], sample - i)
        for pole, h in zip(poles, p["hands"].values()):
            # Reproject the smoothed elbow onto the exact two-bone circle.
            h["b"] = human.elbow(h["a"], h["w"], pole, *p["rig"].arms)
        if self.fabric is None:
            return
        data, rows = self.fabric
        d = mix(data[i], data[j], sample - i)
        # A soft excursion limit keeps the cartoon silhouette over the belt.
        scale = np.array([19.0, 10.0, 14.0])
        d = scale * np.tanh(d / scale)
        d = CubicSpline(
            np.arange(25) * 4, np.concatenate((d, d[:, :1]), axis=1), axis=1, bc_type="periodic"
        )(np.arange(96))
        y = np.clip(np.arange(len(human.BODY)), rows[0], rows[-1])
        delta = CubicSpline(rows, d)(y)
        delta[-8:] *= np.linspace(1, 0, 8)[:, None, None]
        if self.sleeves is not None:
            delta = garment.outside(delta, garment.CHEST, garment.EASE)
            for h, v in zip(p["hands"].values(), mix(self.sleeves[i], self.sleeves[j], sample - i)):
                h["sleeve"] = garment.sleeve(h, v)
        p["shirt"] = garment.rest(p["rig"]) + delta


# yaw, pitch (positive down), roll. In screen space, +x is right.
HEAD = dict(
    front=(0, 0, 0),
    left=(-18, 0, -2),
    right=(18, 0, 2),
    up=(0, -12, 0),
    down=(0, 13, 0),
    tilt_left=(0, 0, -12),
    tilt_right=(0, 0, 12),
    shy=(-9, 10, 7),
    doubt=(11, -6, -8),
    sniff=(0, -9, 4),
    read=(8, 12, 4),
    recoil=(-6, -12, -6),
    peek=(16, 8, 7),
)
EYES = dict(
    center=(0, 0),
    left=(-0.8, 0),
    right=(0.8, 0),
    up=(0, -0.8),
    down=(0, 0.85),
    up_left=(-0.7, -0.64),
    up_right=(0.7, -0.64),
    down_left=(-0.62, 0.75),
    down_right=(0.62, 0.75),
)
# weight shift, knee flexion in px, trunk tilt, shoulder lift.
BODY = dict(
    easy=(0, 0, 0, 0),
    casual=(-19, 6, 1.5, -4),
    left=(-47, 10, -4, 0),
    right=(47, 10, 4, 0),
    lean_left=(-31, 20, -9, 4),
    lean_right=(31, 20, 9, 4),
    crouch=(0, 204, 0, 13),
    duck=(0, 145, -6, 25),
    brace=(0, 82, 3, 21),
    slouch=(0, 39, -4, -12),
    shrug=(0, 6, 0, 40),
    proud=(0, -13, 1, -7),
    recoil=(-51, 45, -8, 24),
    alert=(0, 3, 0, 23),
    bow=(0, 64, 2, -5),
)
LENSES = dict(
    full=(540, 1355, 0.75),
    medium=(540, 982, 0.97),
    portrait=(540, 829, 1.26),
    close=(540, 751, 1.52),
    detail=(540, 646, 1.99),
    hands=(540, 1126, 1.5),
)
MOVES = {
    "blink",
    "wink_l",
    "wink_r",
    "double_blink",
    "nod",
    "shake",
    "startle",
    "sniff",
    "sneeze",
    "laugh",
    "sigh",
    "shiver",
    "shrug",
    "wave_l",
    "wave_r",
    "jump",
    "bounce",
    "flinch",
    "gulp",
    "look_around",
    "yes",
    "no",
    "inhale",
    "exhale",
    "tremble",
    "squash",
}
LIBRARY = dict(
    face=expression.FACES,
    head=HEAD,
    gaze=EYES,
    body=BODY,
    mouth=expression.VISEMES,
    left=hands.GESTURES,
    right=hands.GESTURES,
    camera=LENSES,
)
LIMITS = dict(
    head=[(-22, 22), (-16, 16), (-16, 16)],
    gaze=[(-0.85, 0.85), (-0.86, 0.86)],
    body=[(-75, 75), (-15, 225), (-12, 12), (-20, 41)],
    camera=[(-380, 1460), (300, 1620), (0.47, 2.5)],
    mouth=[(-1, 1), (0, 1), (0, 1), (0, 1)],
)
CONTROL = dict(
    smile=(-1, 1),
    jaw=(0, 1),
    teeth=(0, 1),
    round=(0, 1),
    brow=(-0.5, 1.2),
    asym=(-1, 1),
    tense=(-1, 1),
    squint=(0, 1),
    surprise=(0, 1),
    crooked=(-1, 1),
    pupil=(0.65, 1.25),
    wind=(-1, 1),
    blink=(0, 1),
    wink_l=(0, 1),
    wink_r=(0, 1),
)
DEFAULTS = dict(
    head="front", face="neutral", body="easy", gaze="center", left="relax", right="rest"
)


def value(name, v):
    if name in CONTROL:
        lo, hi = CONTROL[name]
        check(number(v) and lo <= v <= hi, "Out of range " + name)
        return float(v)
    if isinstance(v, str):
        check(v in LIBRARY[name], "Unknown " + name + " " + v)
    elif name in ("left", "right"):
        check(
            isinstance(v, list)
            and len(v) == 5
            and all(number(n) for n in v[:4])
            and isinstance(v[4], str)
            and v[4] in hands.GRIP,
            "Use [out, down, depth, angle, grip]",
        )
    else:
        check(
            name in LIMITS
            and isinstance(v, list)
            and len(v) == len(LIMITS[name])
            and all(number(n) and a <= n <= b for n, (a, b) in zip(v, LIMITS[name])),
            "Check " + name,
        )
    if name in ("left", "right"):
        return hands.preset(v)
    return np.array(LIBRARY[name][v] if isinstance(v, str) else v, dtype=float)


class Track:
    def __init__(self, name, keys, duration):
        self.arm = name in ("left", "right")
        if isinstance(keys, str) or number(keys):
            keys = [[0, keys]]
        check(isinstance(keys, list) and 1 <= len(keys) <= 500, "Missing keys for " + name)
        self.times, self.values = [], []
        self.prop = None
        for k in keys:
            check(
                isinstance(k, list)
                and len(k) == 2
                and number(k[0])
                and 0 <= k[0] <= duration
                and (not self.times or k[0] > self.times[-1]),
                "Order keys within " + name,
            )
            self.times.append(k[0])
            self.values.append(value(name, k[1]))
        if self.arm:
            angles = np.unwrap([v[3] for v in self.values], period=360)
            for v, angle in zip(self.values, angles):
                v[3] = angle
            for prop, poses in hands.PROPS.items():
                flags = [v in poses for _, v in keys]
                check(not any(flags) or all(flags), "Keep " + prop + " in one hand for the take")
                if all(flags):
                    self.prop = prop

    def __call__(self, t):
        i = bisect_right(self.times, t)
        if i == 0 or i == len(self.times):
            return self.values[max(0, i - 1)]
        a, b = self.values[i - 1], self.values[i]
        start, end = self.times[i - 1], self.times[i]
        u = ease(start, end, t)
        if self.arm and abs(b[3] - a[3]) > 90:
            # Use more of the interval for a large sweep. Keep zero speed
            # at either end without concentrating the turn in the middle.
            f = (t - start) / (end - start)
            ramp = 0.21
            u = (
                f * f / (2 * ramp)
                if f < ramp
                else 1 - ramp - (1 - f) ** 2 / (2 * ramp)
                if f > 1 - ramp
                else f - ramp / 2
            ) / (1 - ramp)
        q = mix(a, b, u)
        if self.arm and not self.prop and max(a[1], b[1]) > 455 and min(a[1], b[1]) < 180:
            # A hanging hand travels out in front of the ribs on the way
            # up. A straight line between keys folds the elbow behind Sam.
            arc = 4 * u * (1 - u)
            # Taper the extra travel near the limit of reach. Preserve the
            # authored endpoints, including rejection of unreachable keys.
            travel = max(0.0, 355.0 - (a[2] + b[2]) * 0.5)
            room = np.sqrt(max(0.0, 527**2 - (q[0] - 155) ** 2 - (q[1] - 24) ** 2)) - q[2] - 32
            q[2] += min(arc * travel, max(0.0, room))
            q[-5:-2] = mix(q[-5:-2], [0.29, 1, -0.4], arc)
            q[-6] += arc * 23
        return q


class Take:
    def __init__(self, data, binding=None, shared=None):
        check(
            isinstance(data, dict)
            and set(data)
            <= {
                "seconds",
                "stance",
                "tracks",
                "moves",
                "steps",
                "hair",
                "breath",
                "character",
                "origin",
                "beats",
                "dynamics",
                "handling",
                "life",
                "auto_blink",
            },
            "Check performance fields",
        )
        self.rig = profile(data.get("character", "sam"))
        self.binding = binding or {}
        self.duration = data.get("seconds")
        check(number(self.duration) and 0 < self.duration <= 60, "Performance length")
        self.seated = data.get("stance") == "sit"
        check(data.get("stance", "stand") in ("sit", "stand"), "Unknown stance")
        self.origin = data.get("origin", 540)
        self.breath = data.get("breath", self.rig.breath)
        strength = data.get("hair", 1)
        check(
            number(self.origin)
            and -500 <= self.origin <= 1580
            and all(number(k) and 0 <= k <= 1.5 for k in [strength, self.breath]),
            "Check origin, breath and hair",
        )
        tracks = data.get("tracks", {})
        check(
            isinstance(tracks, dict)
            and set(tracks) <= ((set(LIBRARY) - {"camera"}) | set(CONTROL)),
            "Unknown performance control",
        )
        tracks = beats.expand(data.get("beats", []), tracks)
        self.authored = set(tracks)
        defaults = DEFAULTS.copy()
        if self.seated:
            defaults.update(left="lap", right="lap")
        self.tracks = {
            name: Track(name, v, self.duration) for name, v in {**defaults, **tracks}.items()
        }
        self.moves = []
        for move in data.get("moves", []):
            check(
                isinstance(move, list)
                and len(move) in (3, 4)
                and isinstance(move[1], str)
                and move[1] in MOVES
                and all(number(k) for k in move[:1] + move[2:]),
                "Unknown accent",
            )
            t, name, d, *amp = move
            check(
                0 <= t
                and d >= 0.08
                and t + d <= self.duration + 0.0001
                and (not amp or 0 < amp[0] <= 1.5)
                and not (self.seated and name == "jump"),
                "Check accent duration, stance or strength",
            )
            strength_default = (
                1.0 if name in ("blink", "wink_l", "wink_r", "double_blink") else self.rig.energy
            )
            self.moves.append((t, name, d, amp[0] if amp else strength_default))
        self.steps = []
        for step in data.get("steps", []):
            check(
                not self.seated
                and isinstance(step, list)
                and len(step) == 4
                and step[2] in ("left", "right")
                and all(number(k) for k in step[:2] + step[3:]),
                "Standing step [start,end,side,horizontal travel]",
            )
            a, b, side, dx = step
            check(
                0 <= a <= b - 0.2
                and b <= self.duration
                and abs(dx) <= 340
                and (not self.steps or a >= self.steps[-1][1]),
                "Check step span and travel",
            )
            self.steps.append((a, b, -1 if side == "left" else 1, dx))
        self.side = self.binding.get("side")
        check(not self.side or "handling" not in data, "One shared object per take")
        carry = self.binding.get("exchange", data.get("handling"))
        check("handling" not in data or isinstance(carry, dict), "Specify a handled object")
        self.handling = shared or (
            handling.Handling(carry, self.duration) if carry is not None else None
        )
        reserved = set([self.side] if self.side else self.handling.grips if self.handling else [])
        for touch in self.binding.get("touch", []):
            check(touch["side"] not in reserved, "Use a free hand for contact")
        reserved.update(event["side"] for event in self.binding.get("touch", []))
        for m in reserved:
            tr = self.tracks["left" if m < 0 else "right"]
            check(
                not tr.prop
                and all(not np.any(q[11 : 11 + len(hands.CONTACTS)]) for q in tr.values),
                "Free the hand before handling an object or touching a partner",
            )
        self.motion = Motion(data, binding) if "dynamics" in data else None
        amount = data.get("life", 1.0)
        auto = data.get("auto_blink", True)
        check(
            number(amount) and 0 <= amount <= 1 and type(auto) is bool, "Check life and auto_blink"
        )
        # Older physics archives need their exact pre-revision body and contact timing.
        if self.motion and self.motion.legacy_timing:
            amount = 0.0
        self.life = performance.Performance(self, amount, auto)
        self.springs = groom.Springs(self.transform, self.duration, strength, self.rig.hair)

    def transform(self, t):
        p = self.pose(t, root_only=True)
        return p["head"], p["rotation"], p["wind"]

    def pose(self, t, root_only=False):
        vals = {k: tr(t) for k, tr in self.tracks.items()}
        life = self.life.amount
        for key in ("face", "gaze", "head", "body"):
            vals[key] = performance.phrasing(self.tracks[key], t, vals[key], key, life)
        p = dict(zip(expression.FIELDS, vals["face"]))
        if "mouth" in vals:
            p.update(zip(expression.FIELDS, vals["mouth"]))
        p.update(blink=0.0, wink_l=0.0, wink_r=0.0, wind=0.0, life=life)
        p.update({k: v for k, v in vals.items() if k in CONTROL})
        yaw, pitch, roll = vals["head"]
        shift, bend, tilt, shrug = vals["body"]
        gaze = vals["gaze"].copy()
        hands_q = [vals[n].copy() for n in ("left", "right")]
        feet = {
            m: np.array([self.origin + self.rig.stance_width * m, 2315.0, 0.0]) for m in (-1, 1)
        }
        bob, jump, neck = 0.0, 0.0, 0.0
        for start, end, m, dx in self.steps:
            u = ease(start, end, t)
            wave = sin(pi * u)
            feet[m][0] += u * dx
            feet[m][1] -= wave * 99
            feet[m][2] += wave * 54
            shift -= m * wave * 24
            bob -= wave * 18
            for i, n in enumerate(("left", "right")):
                if n not in self.authored:
                    # The receding arm swings up behind the hip, never below full extension.
                    hands_q[i][:4] += np.array([16, 0, 118, -19]) * (m if i else -m) * wave
                    hands_q[i][1] -= 48 * wave
        for start, name, d, amp in self.moves:
            u = (t - start) / d
            if not 0 <= u <= 1:
                continue

            def bell(a, b, c):
                return amp * (ease(a, b, u) - ease(b, c, u))

            pulse = bell(0, 0.39, 1)
            shake = sin(u * pi * 4) * sin(pi * u) * amp
            if name in ("blink", "wink_l", "wink_r", "double_blink"):
                k = "blink" if name == "double_blink" else name
                v = bell(0, 0.16, 0.41) + bell(0.48, 0.69, 1) if name == "double_blink" else pulse
                if life:
                    blink = (
                        performance.blink(u / 0.43) + performance.blink((u - 0.49) / 0.51)
                        if name == "double_blink"
                        else performance.blink(u)
                    )
                    v = float(mix(v, blink * amp, life))
                p[k] = max(p[k], min(1, v))
            elif name in ("nod", "yes"):
                pitch += (
                    12 * pulse
                    if name == "nod"
                    else 10 * (bell(0, 0.21, 0.51) + bell(0.51, 0.73, 1))
                )
                neck += pulse * 10
            elif name in ("shake", "no"):
                yaw += 16 * shake if name == "shake" else -14 * shake
            elif name == "look_around":
                yaw += 16 * (bell(0, 0.21, 0.51) - bell(0.51, 0.73, 1))
                gaze[0] += 0.68 * (bell(0, 0.13, 0.45) - bell(0.45, 0.65, 1))
            elif name in ("wave_l", "wave_r"):
                q = hands_q[int(name == "wave_r")]
                q[3] += 23 * shake
                q[0] += 22 * shake
            elif name == "jump":
                takeoff, land = 0.22, 0.78
                v = np.clip((u - takeoff) / (land - takeoff), 0.0, 1.0)
                jump = amp * 142 * 4 * v * (1 - v)
                bend += 66 * (bell(0, 0.14, takeoff) + bell(land, 0.85, 1))
            elif name in ("bounce", "squash"):
                bend += pulse * (39 if name == "bounce" else 100)
            elif name in ("laugh", "shiver", "tremble"):
                tremor = sin(u * pi * 8) * sin(pi * u) * amp
                roll += tremor * (1.8 if name == "laugh" else 3.2)
                bob += tremor * (12 if name == "laugh" else 4)
                p["jaw"] *= 1 - 0.32 * abs(tremor)
            elif name == "sneeze":
                pre, hit = bell(0, 0.38, 0.55), bell(0.38, 0.57, 0.97)
                pitch += -13 * pre + 19 * hit
                bob += -22 * pre + 75 * hit
                shrug += 15 * pre
                p["blink"] = max(p["blink"], min(1, 1.5 * hit))
                p["jaw"] = min(1, p["jaw"] + 0.63 * pre + 0.72 * hit)
            elif name in ("startle", "flinch"):
                roll -= 6 * pulse
                pitch -= 10 * pulse
                shrug += 29 * pulse
                neck -= 17 * pulse
                if name == "flinch":
                    p["blink"] = max(p["blink"], min(1, 1.8 * pulse))
                else:
                    p["surprise"] = max(p["surprise"], min(1, pulse))
            elif name in ("sniff", "gulp"):
                pitch -= 6 * pulse
                neck -= 12 * pulse
                shrug += 7 * pulse
            elif name == "shrug":
                shrug += 41 * pulse
                roll += 6 * pulse
            elif name in ("sigh", "inhale", "exhale"):
                breath = pulse if name == "inhale" else -pulse
                shrug += 15 * breath
                pitch -= 9 * breath
                bob -= 19 * breath
        self.life.eyes(p, gaze, t)
        lift, rock, turn, counter, tip = self.life.follow(self, t, yaw, self.breath)
        sway = sin(2.87 * t) * self.breath * (1 - life)
        shrug += lift * 0.54
        # A quiet stance still has weight. Let the shoulders lead a small
        # delayed drift in the free hands, never in locked grips or contacts.
        for i, q in enumerate(hands_q):
            free = np.clip((q[1] - 455) / 64, 0, 1)
            q[0] += free * self.breath * 3 * sin(2.17 * t + 0.18 * i * t)
            q[2] += free * self.breath * 9 * sin(2.87 * t - 0.6 + 0.12 * i * t)
            q[3] += free * self.breath * (2 * sin(2.17 * t + 0.9 * i) + 2 * i - 1)
            q[-2] += free * self.breath * (5 * sin(2.55 * t - 0.7 + i) + 8 * i - 4)
        hip = np.array(
            [
                (feet[-1][0] + feet[1][0]) / 2 + shift,
                self.rig.standing - jump + min(230, bend) + bob,
                -75.0,
            ]
        )
        if self.seated:
            hip[:2] = [self.origin + shift * 0.3, 1565 + min(35, bend) * 0.45 + bob * 0.3]
        R = human.rot(yaw=turn, roll=tilt + rock)
        chest = hip + R @ [0, -540 + 4 * sway - lift, 0]
        head = chest + R @ [0, -self.rig.neck + neck + 3 * sway + 0.24 * lift, 80]
        rot = human.rot(
            np.clip(yaw, -24, 24),
            -np.clip(pitch + tip, -19, 20),
            np.clip(roll + tilt + counter, -21, 21),
        )
        p.update(
            rig=self.rig,
            head=head,
            rotation=rot,
            body_rot=R,
            torso=chest,
            shrug=min(46, shrug),
            gaze=np.clip(gaze, -0.86, 0.86),
            hip=hip,
            seated=self.seated,
        )
        if root_only:
            return p
        p["hair"] = self.springs.at(t)
        p["hands"] = {
            m: hands.solve(p, m, q, self.tracks[n].prop)
            for m, q, n in zip((-1, 1), hands_q, ("left", "right"))
        }
        if self.handling:
            self.handling.pose(p, t, self.side)
        for event in self.binding.get("touch", []):
            hands.touch(p, t, event)
        if self.motion:
            self.motion.apply(p, t)
        p["legs"] = {}
        if not self.seated:
            for m, ankle in feet.items():
                ankle[1] -= jump
                thigh = hip + [m * self.rig.hip, 0, 0]
                knee = human.elbow(thigh, ankle, np.array([m * 0.18, 0.12, 1]), *self.rig.legs)
                p["legs"][m] = (thigh, knee, ankle)
        return p
