"""Secondary motion in a moving parent frame, baked to ordinary glTF joints."""

import numpy as np
from cat_paws import EXTRA, FEET
from cat_performance import rot
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

# Natural frequency, damping ratio, maximum local travel in metres.
BELLY = (2.65, 0.53, 0.013)
CHEEKS = (4.65, 0.46, 0.0085)


def spring(anchor, basis, params, loop=False):
    """Drive a damped mass with acceleration, including rotation of its support.

    The reference mesh is at equilibrium under gravity. Integrate the *change*
    in local gravity and inertial force at 240 Hz. Saturation is radial.
    """
    hz, damping, limit = params
    w = 2 * np.pi * hz
    repeat = 4 if loop else 1
    r = np.tile(basis[:-1], (repeat, 1, 1)) if loop else basis
    p = np.tile(anchor[:-1], (repeat, 1)) if loop else anchor
    mode = "wrap" if loop else "nearest"
    path = gaussian_filter1d(p, 1.35, axis=0, mode=mode)
    a = (np.roll(path, -1, axis=0) - 2 * path + np.roll(path, 1, axis=0)) * 60**2
    if not loop:
        a[0], a[-1] = a[1], a[-2]
    gravity = np.array([0.0, -9.81, 0.0])
    force = np.einsum("nji,nj->ni", r, gravity - a) - r[0].T @ gravity
    x = np.zeros(3)
    v = np.zeros(3)
    motion = []
    for load in force:
        for _ in range(4):
            v += (load - 2 * damping * w * v - w * w * x) / 240.0
            x += v / 240.0
        amp = np.linalg.norm(x) / limit
        motion.append(x * (np.tanh(amp) / amp if amp > 1.0e-9 else 1.0))
    if loop:
        motion = motion[-(len(anchor) - 1) :]
        motion.append(motion[0])
    return np.asarray(motion)


class Controls:
    def __init__(self, export, channels, times):
        self.export = export
        self.c = channels
        self.ix = export.model["skins"][0]["joints"]
        self.nodes = export.model["nodes"]
        self.bind = np.linalg.inv(export.ib)
        for k in range(20, len(self.ix)):
            node = self.ix[k]
            base = self.nodes[node]
            for key, default in (
                ("rotation", [0, 0, 0, 1]),
                ("scale", [1, 1, 1]),
                ("translation", [0, 0, 0]),
            ):
                channels[node, key] = np.tile(base.get(key, default), (len(times), 1)).astype(float)

    def move(self, index, delta):
        parent = self.export.extra[index - 20][1]
        self.c[self.ix[index], "translation"] += delta @ self.bind[parent, :3, :3]

    def turn(self, index, x, y, z):
        node = self.ix[index]
        rest = Rotation.from_quat(self.nodes[node]["rotation"])
        self.c[node, "rotation"][:] = (rest * rot(x, y, z)).as_quat()

    def scale(self, index, x, y, z):
        self.c[self.ix[index], "scale"][:] = np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    def secondary(self, pose, loop):
        tracks = {}
        for k in (24, 25, 26):
            name, parent, _ = EXTRA[k - 20]
            basis = pose[:, parent, :3, :3]
            anchor = (pose[:, parent] @ self.bind[k, :, 3])[:, :3]
            if k == 24:
                # The belly is suspended between pelvis and rib cage.
                ribs = (pose[:, 2] @ self.bind[k, :, 3])[:, :3]
                mean = 0.64 * anchor + 0.36 * ribs
                self.move(k, np.einsum("nji,nj->ni", basis, mean - anchor))
                anchor = mean
            movement = spring(anchor, basis, BELLY if k == 24 else CHEEKS, loop)
            self.move(k, movement)
            tracks[name] = movement
            if k == 24:
                squash = movement[:, 1] / 0.013
                self.scale(k, 1 + 0.034 * squash, 1.0 - 0.040 * squash, 1 + 0.018 * squash)
            else:
                self.move(k + 8, movement)
        return tracks

    def expression(self, p):
        c = self.c
        name = p.name
        v, env, look, sink = p.u, p.window, p.look, p.sink
        zero = v * 0.0
        blink, alert, frown, happy, open_mouth = (zero,) * 5
        aim, ask, fan = (zero,) * 3
        if name == "slow_blink":
            blink = p.hold(0.19, 0.42, 0.65, 0.92)
            happy = 0.92 * sink
        elif name == "side_eye":
            ask = p.hold(0.19, 0.32, 0.72, 0.92)
            aim = -p.hold(0.05, 0.13, 0.69, 0.78)
            frown = 0.75 * look
        elif name == "ear_flick":
            aim = 0.8 * p.hold(0.24, 0.34, 0.61, 0.8)
            alert = 0.47 * look
        elif name == "track_up":
            aim = np.sin(2 * np.pi * (v - 0.42)) * env
            alert = 0.92 * look
        elif name == "sniff":
            frown = 0.28 * look
            fan = 0.83 * p.tickle
            blink = 0.46 * p.tickle
        elif name == "sneeze":
            blink = p.hold(0.32, 0.43, 0.57, 0.72)
            open_mouth = 0.6 * p.pulse(0.31, 0.1) + p.exhale
            alert = p.pulse(0.66, 0.09)
            fan = -1.6 * p.exhale + 0.70 * alert
        elif name == "head_shake":
            blink = p.hold(0.1, 0.24, 0.71, 0.92)
            fan = p.toss
        elif name == "startle":
            blink = p.pulse(0.24, 0.055)
            alert = 1.3 * p.surprise
            open_mouth = 0.52 * p.surprise
            fan = alert
        elif name == "knead":
            blink = 0.75 * sink + 0.20 * p.rock
            happy = sink
        elif name == "paw_shake":
            frown, aim, ask = 0.87 * look, -0.61 * look, -0.7 * look
        elif name == "stretch":
            blink, happy, fan = 0.99 * sink, sink, -sink
        elif name == "stalk":
            frown = 0.85 + v * 0.0
            fan = 0.77 + v * 0.0
        elif name == "pounce_prep":
            frown, fan = env, env
        elif name == "tail_lash":
            frown, aim, fan = 1.15 * sink, 0.96 * look, -0.8 * look
        elif name == "yawn":
            blink = p.hold(0.18, 0.37, 0.67, 0.91)
            open_mouth = 1.20 * p.hold(0.13, 0.5, 0.61, 0.86)
            happy = p.hold(0.67, 0.8, 0.86, 0.98)
            fan = -0.75 * open_mouth
        elif name == "doze":
            blink = p.hold(0.12, 0.47, 0.6, 0.72) + p.hold(0.80, 0.89, 0.92, 0.995)
            alert = 0.9 * p.rebound
        elif name == "attack":
            frown, fan = 0.65 * p.prep, 0.92 * p.prep
        elif name == "jump":
            alert = 0.81 * p.pulse(0.49, 0.24)
        elif name == "call":
            ask, happy = 0.45 * sink, 0.45 * sink
        elif name == "idle_alt":
            ask = 0.55 * look
        elif name == "hit":
            alert = p.pulse(0.6, 0.11)
        elif name == "sit":
            aim = 0.47 * p.wave
            ask = 0.44 * p.pulse(0.35, 0.15)
        # Eye aperture is relative to the upper lid. Hide the iris behind
        # the coat at full closure while the fine upper line remains visible.
        lids = c[1, "scale"]
        lids[:, 2] = np.clip(
            (lids[:, 2] + 0.76 * alert - 0.42 * frown) * (1.0 - blink), 0.048, 1.92
        )
        lids[:, 1] = 1.0 - 0.145 * np.clip((0.20 - lids[:, 2]) / 0.13, 0, 1)
        rise = 0.011 * alert - 0.003 * frown - 0.003 * happy
        c[1, "translation"] += (rise[:, None] * [0, 1, 0]) @ self.bind[4, :3, :3]
        gaze = Rotation.from_quat(c[20, "rotation"]) * rot(0, 0, 5.2 * aim)
        c[20, "rotation"] = gaze.as_quat()
        for side in (1, -1):
            offset = int(side < 0)
            brow = 0.010 * alert + 0.012 * ask * side - 0.005 * frown
            self.move(27 + offset, brow[:, None] * [0, 1, -0.28])
            self.turn(27 + offset, 0, 0, side * (21 * alert - 20 * frown + 10 * happy) + 19 * ask)
            self.turn(29 + offset, 0, 0, side * (39 * happy - 13 * frown + 7 * alert))
            self.scale(31 + offset, 1.0 + 0.33 * alert - 0.39 * frown, 1.0 + 0.025 * alert, 1.0)
            self.turn(33 + offset, 0, -6 * side * fan, side * (10 * fan + 5 * happy - 3 * frown))
            self.move(35 + offset, rise[:, None] * [0.0, 1.0, 0.0])
            self.turn(35 + offset, 0, 0, side * (2.5 * frown - 4 * alert - 4 * happy))
        if np.any(open_mouth):
            c[0, "scale"][:, 0] = 0.09 + 1.04 * np.sqrt(open_mouth)
            c[0, "scale"][:, 1] = 0.035 + 1.03 * open_mouth
        for ankle, k in FEET.items():
            pitch, spread = p.toe(ankle)
            self.turn(k, pitch, 0, 0)
            self.scale(k, 1.0 + 0.105 * spread, 1.0 - 0.092 * spread, 1.0 + 0.02 * spread)
