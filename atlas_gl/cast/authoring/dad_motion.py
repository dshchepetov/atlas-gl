"""Named acting beats and a hierarchical rig for the studio's Dad."""

import numpy as np
from cat_gait import ease
from dad_sculpt import KNUCKLES, M, face
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

RIG = {
    "Root": (None, (0, 0, 0)),
    "Pelvis": ("Root", (0, 204, 0)),
    "Chest": ("Pelvis", (0, 242, 0)),
    "Drape": ("Chest", (0, 267, 101)),
    "Neck": ("Chest", (0, 377, 0)),
    "Head": ("Neck", (0, 414, 10)),
    "Tuft": ("Head", (0, 598, 26)),
    "Moustache": ("Head", (0, 463, 111)),
    "Mouth": ("Head", (0, 420, face(0, 420) + 5)),
}
for s, suffix in ((1, "_L"), (-1, "_R")):

    def add(name, parent, x, y, z):
        RIG[name + suffix] = (parent if parent in RIG else parent + suffix, (s * x, y, z))

    for label, y in (("Pupil", 496), ("Eye", 496), ("Brow", 534)):
        add(label, "Head", 33, y, face(33, y))
    add("Upper", "Chest", 96, 361, 0)
    add("Elbow", "Upper", 119, 291, 0)
    add("Lower", "Elbow", 119, 291, 0)
    add("Sleeve", "Lower", 148, 254, 0)
    add("Hand", "Lower", 119, 211, 0)
    add("Thumb", "Hand", 114, 202, 17)
    for i, name in enumerate(("Index", "Middle", "Ring", "Little")):
        add(name, "Hand", 119, 178, (18 - i * 12) * 1.17)
    add("Thigh", "Pelvis", 47, 202, 0)
    add("Knee", "Thigh", 47, 126, 0)
    add("Calf", "Knee", 47, 126, 0)
    add("Foot", "Calf", 47, 41, 0)

LEGACY = list(RIG)
for s, suffix in ((1, "_L"), (-1, "_R")):
    add("ThumbTip", "Thumb", 109, 191, 29)
    for i, name in enumerate(("Index", "Middle", "Ring", "Little")):
        mid, dist = KNUCKLES[i]
        add(name + "Mid", name, 118, 212 - mid * 1.15, (18 - i * 12) * 1.29)
        add(name + "Tip", name + "Mid", 117.7, 212 - dist * 1.15, (18 - i * 12) * 1.37)
STRIDE = 0.396
BONES = list(RIG)
INDEX = {key: i for i, key in enumerate(BONES)}
PIVOT = np.array([v[1] for v in RIG.values()]) * M
CLIPS = {
    "idle": (156, True, "Breathe, blink, shift attention."),
    "walk": (72, True, "Two slipper steps. Advance the parent by 0.396 m per cycle."),
    "look_down": (112, False, "Eyes find Boris before the brow and chin follow."),
    "listen": (126, False, "Hold a head tilt, flick the eyes, raise one brow."),
    "explain": (145, False, "Offer an open hand and nod."),
    "warning": (134, False, "Raise one finger and give a small warning."),
    "shrug": (125, False, "Both palms open as the shoulders rise."),
    "surprise": (99, False, "Eyes widen, the head recoils, the hands catch up."),
    "sigh": (168, False, "Inhale and let the shoulders sink on the exhale."),
    "no": (115, False, "Two diminishing head shakes."),
    "kneel": (146, True, "Stay on both knees and watch the cat."),
    "show_post": (162, False, "Present the scratcher from a kneeling stance."),
    "recoil": (144, False, "Startle beside the scratcher, retreat and recheck Boris."),
    "resigned": (151, False, "Kneeling, give the camera a resigned look."),
}
KNEEL = {"kneel", "show_post", "recoil", "resigned"}


def walk_leg(t, s, suffix, out):
    # Heel strike / transfer / toe-off. Roll the rigid slipper around an actual
    # edge of its sole; solve both links without changing their length.
    u = (t + (0.5 if s > 0 else 0.0)) % 1.0
    fly = np.clip((u - 0.59) / 0.41, 0, 1)
    lift = np.sin(np.pi * fly) ** 2
    toe = 10 * ease((u - 0.46) / 0.145) * (1 - ease((u - 0.61) / 0.18))
    heel = 6 * (1 - ease(u / 0.087) + ease((u - 0.82) / 0.18))
    pitch = np.deg2rad(toe - heel)
    edge = np.where(pitch > 0, 85, -43)
    co, si = np.cos(pitch), np.sin(pitch)
    foot = np.column_stack(
        (
            s * (47 + 3 * lift),
            41 * co + edge * si + lift * (18 + 3 * np.cos(np.pi * fly)),
            STRIDE / M * (0.291 - u + ease(fly)) + 41 * si + edge * (1 - co),
        )
    )
    pelvis = Rotation.from_quat(out[INDEX["Pelvis"], "rotation"])
    hip = out[INDEX["Pelvis"], "translation"] / M + pelvis.apply([s * 47, -2, 0])
    x, y, z = (foot - hip).T
    length = x * x + y * y + z * z
    if length.max() > (76 + 85) ** 2:
        raise ValueError(f"Unreachable foot {length.max() ** 0.5}")
    bend = np.arccos(np.clip((length - 76**2 - 85**2) / (2 * 76 * 85), -1, 1))
    thigh = -np.arctan2(z, np.hypot(x, y)) - np.arctan2(85 * np.sin(bend), 76 + 85 * np.cos(bend))
    plane = Rotation.from_euler("z", (np.arctan2(x, -y))[:, None])
    femur = plane * Rotation.from_euler("x", thigh[:, None])
    shin = plane * Rotation.from_euler("x", (thigh + bend)[:, None])
    for key, r in (
        ("Thigh", pelvis.inv() * femur),
        ("Knee", Rotation.from_euler("x", (bend / 2)[:, None])),
        ("Calf", Rotation.from_euler("x", (bend / 2)[:, None])),
        ("Foot", shin.inv() * Rotation.from_euler("x", (pitch)[:, None])),
    ):
        out[INDEX[key + suffix], "rotation"] = r.as_quat()


def pose(name):
    n, loop, _ = CLIPS[name]
    t = np.linspace(0, 1, n + 1)
    zero = np.zeros_like(t)

    def vec(x, y, z):
        return np.column_stack(np.broadcast_arrays(x, y, z, t)[:3])

    def rise(a, b):
        return ease((t - a) / (b - a))

    def hold(a, b, c, d):
        return rise(a, b) - rise(c, d)

    def pulse(c, w):
        return np.exp(-(((t - c) / w) ** 2)) * hold(0, 0.09, 0.91, 1.0)

    out = {}

    def setbone(key, x=0, y=0, z=0, shift=(0, 0, 0), scale=(1, 1, 1)):
        j = INDEX[key]
        parent = RIG[key][0]
        origin = PIVOT[j] - (PIVOT[INDEX[parent]] if parent else np.zeros(3))
        out[j, "translation"] = vec(*shift) * M + origin
        out[j, "rotation"] = Rotation.from_euler("xyz", vec(x, y, z), degrees=True).as_quat()
        out[j, "scale"] = vec(*scale)

    for key in BONES:
        setbone(key)
    phase = 2 * np.pi * t
    wave = np.sin(phase)
    breath = (1.0 - np.cos(phase)) * 0.5
    listen = hold(0.15, 0.35, 0.68, 0.94)
    low = name in KNEEL
    step = name == "walk"
    warn = listen if name == "warning" else zero
    show = listen if name in ("explain", "show_post") else zero
    shrug = hold(0.18, 0.39, 0.61, 0.90) if name == "shrug" else zero
    shock = name in ("surprise", "recoil")
    fear = hold(0.234, 0.322, 0.68, 0.94) if shock else zero
    recoil = (pulse(0.33, 0.096) + 0.37 * fear - 0.28 * pulse(0.18, 0.07)) if shock else zero
    sigh = hold(0.23, 0.48, 0.78, 0.99) if name in ("sigh", "resigned") else zero
    doubt = listen if name in ("listen", "resigned") else zero
    scan = hold(0.065, 0.15, 0.61, 0.81)
    follow = listen if name == "look_down" else zero
    deny = np.sin(phase * 2.1) * np.sin(0.5 * phase) ** 2 if name == "no" else zero
    blink = pulse(0.73, 0.034) if not step else zero
    if shock:
        blink = pulse(0.179, 0.033) + pulse(0.84, 0.043)
    if name == "sigh":
        blink = hold(0.26, 0.41, 0.69, 0.83)
    if name == "resigned":
        blink = pulse(0.30, 0.048) + pulse(0.79, 0.044)
    turn = (
        (52 * listen if name == "resigned" else 0) + 14 * deny - 9 * doubt - 9 * show + 2.2 * wave
    )
    tilt = 6 * doubt - 4 * shrug - 3.5 * recoil + 3 * warn
    nod = (
        4 * show
        + 9 * follow
        - 9 * recoil
        + 5 * sigh
        + (4 * pulse(0.54, 0.075) if name == "explain" else 0)
    )
    pitch = (8.0 if low else 0.0) - 8 * recoil + 5 * sigh + 4 * show + 4 * follow + 1.3 * breath
    if step:
        pitch = 4.1 - 0.9 * np.sin(2 * phase - 0.2)
        turn, tilt = 3.5 * np.cos(phase - 0.22), -2.1 * wave
        breath = 0.5 - 0.5 * np.cos(2 * phase - 0.4)
        nod = 0.65 * np.sin(2 * phase - 0.95)
    setbone(
        "Chest",
        pitch,
        -3 * show + (-8.8 * np.cos(phase - 0.15) if step else 0),
        (3.15 * wave if step else -1.6 * show + 1.1 * doubt),
        shift=(0, 1.4 * breath + 2.8 * shrug, 0),
    )
    setbone("Neck", 0.28 * nod, turn * 0.29, 0)
    setbone(
        "Head",
        (8 if low else 1) + 0.72 * nod - 0.63 * breath,
        turn * 0.71,
        tilt,
        shift=(0, 1.2 * breath, 2 * show),
    )

    # Inertial secondary turns use actual head acceleration from the beat.
    def lag(path, gain):
        a = gaussian_filter1d(path, 1.5, mode="nearest")
        f = -np.gradient(np.gradient(a)) * 3600.0 * gain
        x = v = 0.0
        trace = []
        for v0 in f:
            v += (v0 - 26 * v - 615 * x) / 60
            x += v / 60
            trace.append(x)
        return np.array(trace) * hold(0, 0.07, 0.87, 1)

    tuft = lag(nod + pitch, 1.35)
    setbone("Tuft", tuft, 0, lag(turn, 1.2))
    setbone(
        "Moustache", 0.36 * tuft, 0, 1.6 * doubt, shift=(0, 1.5 * fear + lag(nod, 0.45), 0.8 * fear)
    )
    opening = 0.235 + 0.80 * fear + 0.35 * sigh + 0.17 * shrug + 0.26 * show
    setbone(
        "Mouth",
        0,
        0,
        -10 * doubt,
        shift=(0, -1.2 * fear, 0),
        scale=(0.67 + 0.34 * opening, opening, 0.68),
    )
    excited = fear + 0.38 * shrug + 0.22 * doubt
    eyes = (0.045 + 0.955 * fear) * (1.0 - 0.91 * blink)
    gaze = (
        (-3 if low else 0)
        + (0.9 * wave if name == "idle" else 0)
        - 3.4 * scan * (name in ("show_post", "listen", "look_down"))
        + 7 * scan * (name == "resigned")
    )
    down = (
        (-3.5 if low else 0) - 3.8 * scan * (name == "look_down") + 3 * scan * (name == "resigned")
    )
    if step:
        setbone(
            "Pelvis",
            0,
            4.7 * np.cos(phase),
            -1.4 * wave,
            shift=(
                -9.4 * np.sin(phase - 0.14),
                -10.5 - 3.8 * np.cos(2 * phase - 0.59),
                1.25 * np.sin(2 * phase),
            ),
        )
    for s, suffix in ((1, "_L"), (-1, "_R")):
        setbone(
            "Eye" + suffix,
            shift=(0, 0, -13 * (1.0 - ease((eyes - 0.08) / 0.31))),
            scale=(eyes, eyes, 1),
        )
        setbone(
            "Pupil" + suffix,
            shift=(gaze, down, -0.34 * s * gaze + 0.45 * excited),
            scale=(1 - 0.31 * excited, (1.0 - 0.55 * excited) * (1.0 - 0.92 * blink), 1),
        )
        up = 14 * excited - 5 * sigh - 4 * warn + 6 * s * doubt - 5
        setbone(
            "Brow" + suffix,
            0,
            0,
            s * (19 * warn - 18 * shrug - 14 * sigh - 12 * fear) + 8 * doubt,
            shift=(0, up, -0.49 * up),
        )
        active = 1.0 if s < 0 else 0.0
        offer = show * active
        point = warn * active
        swing = -s * (16 * np.cos(phase - 0.18) + 1.4 * np.sin(2 * phase)) if step else 0.0
        shoulder = (
            -4.0 - (19.0 if low else 0.0) + swing - 23 * offer - 22 * point - 17 * shrug - 13 * fear
        )
        flex = (
            (34.0 if low else 14.0) + 2 * breath + 33 * offer + 85 * point + 56 * shrug + 71 * fear
        )
        if step:
            flex = 19 + s * 8 * np.cos(phase - 0.73) + 2.5 * np.sin(2 * phase - 0.9)
        clearance = (11.4 - 5 * offer - 5 * point - 6 * shrug - 6 * fear) if not low else 7.0
        if shock:
            clearance += 4.0 * pulse(0.18, 0.10)
        abduct = clearance + 7 * offer + 1 * point + 12 * shrug + 8 * fear
        if step:
            abduct += 2.0 + 1.8 * s * np.sin(phase - 0.22)
        setbone(
            "Upper" + suffix,
            shoulder,
            0,
            s * abduct,
            shift=(s * (4 * shrug + 2 * recoil), 5 * shrug + 5 * recoil, 0),
        )
        setbone("Elbow" + suffix, -flex * 0.5)
        setbone("Lower" + suffix, -flex * 0.5)
        wrist = 4.0 - (s * 5 * np.cos(phase - 1.2) if step else 0)
        setbone("Hand" + suffix, wrist, s * (-24 + 4 * wave), s * (5 + 2 * breath))

        # Orient the palm in chest space. This keeps the index visible during
        # the wag even when the elbow continues through its own arc.
        def rot(k):
            return Rotation.from_quat(out[INDEX[k + suffix], "rotation"])

        palm = rot("Hand")
        forearm = rot("Upper") * rot("Elbow") * rot("Lower")
        if name in ("warning", "explain", "show_post", "shrug", "recoil", "surprise"):
            wag = 12 * np.sin(phase * 3.6 - 0.42) * hold(0.31, 0.41, 0.62, 0.75)
            if name == "warning":
                # Take the palm roll about the vertical in chest space.
                goal = (
                    Rotation.from_euler("z", (wag - 4)[:, None], degrees=True)
                    * Rotation.from_euler("y", -58, degrees=True)
                    * Rotation.from_euler("x", -175, degrees=True)
                )
                a = hold(0.19, 0.37, 0.67, 0.91) * active
            else:
                spread = (10 if low else 55) if not shock else 14
                goal = (
                    Rotation.from_euler("y", s * spread, degrees=True)
                    * Rotation.from_euler(
                        "x", (-146 if shock else (-84 if low else -103)), degrees=True
                    )
                    * Rotation.from_euler(
                        "y", s * (-61 if shock else (81 if low else 60)), degrees=True
                    )
                )
                a = (
                    hold(0.25, 0.36, 0.66, 0.92)
                    if shock
                    else (
                        hold(0.21, 0.41, 0.61, 0.88)
                        if name == "shrug"
                        else hold(0.19, 0.38, 0.65, 0.89) * active
                    )
                )
            diff = (palm.inv() * forearm.inv() * goal).as_rotvec()
            out[INDEX["Hand" + suffix], "rotation"] = (
                palm * Rotation.from_rotvec(diff * a[:, None])
            ).as_quat()
        opened = offer + shrug + fear
        setbone(
            "Thumb" + suffix,
            4 - 18 * opened + 1 * point,
            -s * (4 + 11 * point + 8 * opened),
            -s * (6 + 10 * point),
        )
        setbone("ThumbTip" + suffix, 6 + 15 * point, 0, -s * (8 + 10 * point - 7 * opened))
        for i, key in enumerate(("Index", "Middle", "Ring", "Little")):
            delay = 0.012 * i
            fist = (
                hold(0.12 + delay, 0.31 + delay, 0.71 - delay, 0.93 - delay) * active
                if name == "warning"
                else zero
            )
            fan = (i - 1.5) * (4.7 * fear + 3.1 * shrug + 2.7 * offer)
            relax = 1.0 - 0.86 * opened - fist
            drift = s * 2.7 * np.sin(phase - 1.0 - i * 0.11) if step else 2 * breath
            curl = (9 + 3.1 * i + drift) * relax + (-3 if i == 0 else 47 + i * 2) * fist
            setbone(key + suffix, fan, 0, -s * curl)
            setbone(
                key + "Mid" + suffix,
                0,
                0,
                -s * ((15 + 3.2 * i + drift) * relax + (3 if i == 0 else 57) * fist + 2 * opened),
            )
            setbone(
                key + "Tip" + suffix,
                0,
                0,
                -s * ((8 + 2 * i) * relax + (1 if i == 0 else 31) * fist),
            )
        # Foot path follows an analytic stance. Planting is solved in export.
        if low:
            thigh, bend, shoe = -9.0, 99.0, 53.45
        elif step:
            walk_leg(t, s, suffix, out)
            continue
        else:
            thigh, bend, shoe = -3.0, 6.0, -3.0
        setbone("Thigh" + suffix, thigh)
        setbone("Knee" + suffix, 0.5 * bend)
        setbone("Calf" + suffix, 0.5 * bend)
        setbone("Foot" + suffix, shoe, s * 4 if not step else 0.0)
    if loop:
        for values in out.values():
            values[-1] = values[0]
    return np.arange(n + 1) / 60.0, out
