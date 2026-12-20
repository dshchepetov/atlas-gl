"""Two-handed reading with a shared rigid volume. All distances in Dad sheet units."""

import numpy as np
from cat_surface import ramp
from dad_model import BONES, INDEX, PIVOT, RIG, DadRig, M
from runtime import require
from scipy.spatial.transform import Rotation as R

GRIP_X = 104.0
GRIP_Z = 34.42
EDGE = 85.8
SLOPE = 0.38
THICK = 6.75
HEIGHT = 134.0


def normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1.0e-9)


def towards(start, end):
    a, b = np.broadcast_arrays(normalize(np.array(start)), normalize(end))
    return R.from_quat(np.column_stack((np.cross(a, b), 1.0 + np.sum(a * b, axis=-1))))


def clavicle(s, wrist, shrug, lean):
    """Sternum to acromion in chest space. Bake the arc into the upper arm
    track so the articulated chain fits the existing joint palette."""
    raised = ramp(wrist[:, 1], 281, 410)
    reach = wrist[:, 2] - 121
    lift = -15.0 + 8.5 * raised + 5.4 * shrug - 0.09 * s * lean
    forward = 8.0 + 0.42 * reach + 5.6 * raised - 2.0 * shrug + 0.12 * s * lean
    span = np.sqrt(69.0**2 - lift**2 - forward**2)
    return np.column_stack((s * (23.0 + span), 371.0 + lift, forward))


def arms(setkey, side, s, wrist, frame, shrug, lean, relax):
    shoulder = clavicle(s, wrist, shrug, lean)
    ray = wrist - shoulder
    length = np.linalg.norm(ray, axis=1)
    u = normalize(ray)
    length1, length2 = np.hypot(23.0, 70.0), 80.0
    require(length.max() < length1 + length2, f"Book is out of reach {length.max()}")
    run = (length**2 + length1**2 - length2**2) / (2 * length)
    radius = np.sqrt(length1**2 - run**2)
    # Keep clearance as the arms come down. The relaxed upper arm hangs
    # lower when reading, with a different pole for the supporting elbow.
    h = ramp(wrist[:, 1], 292, 350)
    bias = (1.24 - h * (0.38 + 0.11 * s + 0.14 * relax)) + 0.042 * s
    pole = np.column_stack((s * bias, -np.ones(len(h)), -0.26 + 0.09 * h))
    away = normalize(pole - np.sum(pole * u, axis=1, keepdims=True) * u)
    elbow = run[:, None] * u + radius[:, None] * away
    upper = towards([s * 23, -70.0, 0.0], elbow)
    lower = towards([0.0, -80.0, 0.0], ray - elbow)
    half = R.from_rotvec(0.5 * (upper.inv() * lower).as_rotvec())
    setkey("Upper" + side, rotation=upper, shift=(shoulder - [s * 96, 361, 0]).T)
    setkey("Elbow" + side, rotation=half)
    setkey("Lower" + side, rotation=half)
    setkey("Hand" + side, rotation=lower.inv() * frame * R.from_euler("x", -90.0, degrees=True))
    for k, i in enumerate(("Index", "Middle", "Ring", "Little")):
        for ph, angle in zip(("", "Mid", "Tip"), (16, 48, 20)):
            setkey(i + ph + side, z=-s * angle)
    setkey("Thumb" + side, -9, -s * 7, -s * 24)
    setkey("ThumbTip" + side, 4, -s * 4, -s * 12)


def seated_leg(key, side, s, hips, shift, settle):
    """Two rigid segments reach the original ankle, with an outward knee pole."""
    leg = R.from_euler("xy", [-85.0, s * 5.0], degrees=True)
    foot = R.from_euler("y", s * 5.0, degrees=True)
    bind = np.array([s * 47, -2, 0])
    ankle = bind + leg.apply([0, -76, 0]) + [0, -85, 0]
    target = ankle - hips.apply(bind) - shift
    axis = normalize(target)
    pole = leg.apply([0, -1.0, 0.0]) + np.column_stack((s * settle, np.zeros((len(axis), 2))))
    normal = normalize(pole - np.sum(axis * pole, axis=1, keepdims=True) * axis)
    dist = np.linalg.norm(target, axis=1)
    along = (dist**2 + 76**2 - 85**2) / (2 * dist)
    knee = along[:, None] * axis + np.sqrt(76**2 - along**2)[:, None] * normal
    upper = towards(leg.apply([0, -76, 0]), knee) * leg
    lower = towards([0.0, -85.0, 0.0], target - knee) * foot
    half = R.from_rotvec(0.5 * (upper.inv() * lower).as_rotvec())
    key("Thigh" + side, rotation=hips.inv() * upper)
    key("Knee" + side, rotation=half)
    key("Calf" + side, rotation=half)
    key("Foot" + side, rotation=lower.inv() * R.from_euler("y", s * 15.0, degrees=True))


def reading(book, actors, body=None):
    """Emit the armature and the book transform from one time series."""
    n = len(book)
    zero = np.zeros(n)
    out = {}

    def vec(x, y, z):
        return np.column_stack(np.broadcast_arrays(x, y, z, zero)[:3])

    def key(label, x=0, y=0, z=0, shift=(0, 0, 0), scale=(1, 1, 1), rotation=None):
        j = INDEX[label]
        parent = RIG[label][0]
        origin = PIVOT[j] - (PIVOT[INDEX[parent]] if parent else np.zeros(3))
        out[j, "translation"] = vec(*shift) * M + origin
        out[j, "rotation"] = (rotation or R.from_euler("xyz", vec(x, y, z), degrees=True)).as_quat()
        out[j, "scale"] = vec(*scale)

    for label in BONES:
        key(label)
    y, z, angle, roll = book.T
    frame = R.from_euler("xyz", vec(angle, 0, roll), degrees=True)
    mid = vec(0, y, z)
    pitch, yaw, lean, neck, turn, tilt, breath, squeeze, interest, alarm, sleep, smile = actors.T
    controls = body or {}

    def channel(name):
        track = np.broadcast_to(np.asarray(controls.get(name, 0.0), float), (n,))
        require(np.isfinite(track).all(), "Non-finite body channel " + name)
        return track

    inhale, brace = channel("inhale"), channel("brace")
    reach, recoil, rest = channel("reach"), channel("recoil"), channel("rest")
    # Transfer weight to the loaded hip. Compensate at the ribcage so the
    # book, head and eyelines follow their authored world trajectories.
    hips = R.from_euler("xyz", vec(0.14 * pitch, 0.21 * yaw, 0.096 * lean), degrees=True)
    shift = vec(
        -0.245 * lean + 2.7 * rest, -0.06 * abs(lean) - 1.9 * rest, 0.23 * pitch - 2.6 * recoil
    )
    key("Pelvis", rotation=hips, shift=shift.T)
    thorax = hips.inv().apply(
        vec(
            -0.58 * lean + 2.8 * recoil,
            38 + 1.8 * breath + 4.4 * inhale - 2.0 * rest,
            4.5 * reach - 5.0 * recoil,
        )
        - shift
    )
    key(
        "Chest",
        rotation=hips.inv() * R.from_euler("xyz", vec(pitch, yaw, lean), degrees=True),
        shift=(thorax - [0, 38, 0]).T,
    )
    key("Neck", 0.24 * neck, 0.26 * turn, tilt * 0.3)
    key(
        "Head",
        0.76 * neck,
        0.74 * turn,
        tilt * 0.7,
        shift=(
            0,
            15 - 6 * squeeze + breath + 4.8 * reach - 5.3 * brace - 3.0 * rest,
            3.0 + 9.5 * reach - 4.0 * recoil,
        ),
    )
    key("Tuft", -2 * breath + 6 * squeeze, 0, -0.48 * tilt - 5 * alarm)
    key(
        "Moustache",
        shift=(0, 7 * squeeze + 2 * smile + 1.6 * breath, 1.5 * squeeze),
        scale=(1 - 0.06 * squeeze, 1 + 0.12 * squeeze, 1),
    )
    key("Mouth", scale=(0.75, 0.11 + 0.75 * alarm + 0.2 * squeeze, 0.65))
    for s, side in ((1, "_L"), (-1, "_R")):
        lift = 8 * interest + 11 * alarm - 11 * squeeze - 3 * sleep + 3.6 * s * interest
        key(
            "Brow" + side,
            z=s * (10 * squeeze - 8 * interest - 9 * alarm - 7 * sleep),
            shift=(0, lift, -0.5 * lift),
        )
        # The reading shader draws lids on the curved head in bind UVs.
        for label in ("Eye", "Pupil"):
            key(label + side, shift=(0, 0, -40), scale=(0.001, 0.001, 0.001))
        seated_leg(
            key,
            side,
            s,
            hips,
            shift,
            0.025 + 0.018 * s + 0.052 * rest - 0.018 * brace - 0.019 * s * reach,
        )
        wrist = mid + frame.apply([s * GRIP_X, 0, 0])
        shrug = (
            alarm + 0.52 * squeeze + 0.95 * inhale + 1.5 * brace - 0.36 * rest + 0.27 * s * reach
        )
        arms(key, side, s, wrist, frame, shrug, lean, rest - 0.74 * brace)
    # Continuous quaternion signs are needed for portable linear samplers.
    for (_, path), values in out.items():
        if path == "rotation":
            neg = np.sum(values[1:] * values[:-1], axis=1) < 0
            values[1:] *= np.cumprod(np.where(neg, -1.0, 1.0))[:, None]
    transform = np.tile(np.eye(4), (n, 1, 1))
    transform[:, :3, :3] = frame.as_matrix()
    transform[:, :3, 3] = mid * M
    return out, transform


class Reader(DadRig):
    def __init__(self, book, actor, body=None):
        super().__init__()
        self.motion, self.book = reading(book, actor, body)
        self.catalog = dict(
            reading=dict(
                frames=len(book) - 1,
                loop=False,
                forward_metres=0.0,
                description="Seated, two-handed book grip. Pair with the shot timeline.",
            )
        )
        self.model["asset"]["extras"]["actions"] = self.catalog

    def action(self, name):
        require(name == "reading", "Missing performance")
        return np.arange(len(self.book)) / 60.0, self.motion
