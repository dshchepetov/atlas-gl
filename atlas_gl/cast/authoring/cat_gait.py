"""Weight transfer and planted-foot IK in glTF coordinates (+Y up, +Z forward)."""

import numpy as np
from boris_model import STRIDE, palette
from cat_paws import FEET
from cat_performance import rot
from cat_sculpt import PIVOTS
from scipy.spatial.transform import Rotation


def ease(x):
    v = np.clip(x, 0.0, 1.0)
    return v**3 * (10 + v * (-15 + 6 * v))


class Step:
    """One paw. Stance cancels root travel. Position, velocity and acceleration
    join at both ends of flight, including the cycle seam."""

    def __init__(self, t, ankle, low):
        self.fore = fore = ankle < 15
        self.side = sign = 1 if ankle in (10, 16) else -1
        # The hind paw on a side leads its forepaw. Allow more double
        # support on the cautious gait, and land the two sides slightly off beat.
        mid = {10: 0.589, 12: 0.081, 16: 0.371, 18: 0.867}[ankle]
        duration = (0.354 if low else 0.401) + (0.006 if fore else -0.011)
        self.phase = phase = (t - mid + 0.5) % 1
        s = self.s = np.clip((phase - 0.5) / duration + 0.5, 0, 1)
        self.load = ease((abs(phase - 0.5) - duration * 0.5) / 0.105)
        arc = self.arc = 64 * (s * (1 - s)) ** 3
        # Unweight the pads before advancing the paw, and finish the
        # reach just before the toes touch. Round the apex independently
        # of the wrist roll so a changing lowest toe cannot jerk the ankle.
        u = np.clip((s - 0.032) / 0.936, 0.0, 1.0)
        u += (0.071 if fore else -0.046) * u * (1 - u)
        theta = 2 * np.pi * u
        travel = u - (0.825 * np.sin(theta) + 0.0875 * np.sin(2 * theta)) / (2 * np.pi)
        self.z = STRIDE * (travel - phase)
        self.lift = (
            (0.020 if low else 0.030)
            * (1.0 if fore else 0.88)
            * (4 * s * (1 - s)) ** 2.25
            * (1 + 0.43 * (0.5 - s))
        )
        self.x = sign * (0.0075 if fore else 0.0045) * arc * (1 + 0.58 * (0.5 - s))
        # Tuck the wrist at pickup, reach with an open sole, then set it flat.
        self.pitch = (1 if fore else 0.8) * (0.74 if low else 1.0) * arc * (10 - 64 * (s - 0.35))
        self.roll = arc * (4.0 - 31.0 * (s - 0.4))

    def curl(self, i):
        return self.arc * (9.0 - 1.4 * i) * np.tanh(7 * (0.50 + 0.06 * (i - 1) - self.s))


class Gait:
    def __init__(self, rig, c, controls, perf):
        self.rig, self.c, self.ctrl = rig, c, controls
        self.low = perf.name == "stalk"
        self.t = perf.u
        self.step = {k: Step(self.t, k, self.low) for k in FEET}
        self.bind = controls.bind
        self.world = {}
        self.body()

    def set_joint(self, j, parent, x, y, z, angles):
        # Author the anatomical pose in metres, then solve the local TRS.
        # Joint bases in the donor can differ arbitrarily between legs.
        pose = np.tile(np.eye(4), (len(self.t), 1, 1))
        pose[:, :3, 3] = np.column_stack(np.broadcast_arrays(x, y, z, self.t)[:3])
        pose[:, :3, :3] = rot(*angles).as_matrix() @ self.bind[j, :3, :3]
        self.world[j] = pose
        local = np.linalg.inv(self.world[parent]) @ pose if parent is not None else pose
        node = self.rig.ix[j]
        self.c[node, "translation"] = local[:, :3, 3].copy()
        self.c[node, "rotation"] = Rotation.from_matrix(local[:, :3, :3]).as_quat()
        self.c[node, "scale"] = np.ones_like(local[:, :3, 3])

    def body(self):
        t, low = self.t, self.low

        def wave(mid, f=1):
            return np.cos(f * 2 * np.pi * (t - mid))

        # Bias the centre of mass toward the paws still bearing weight.
        # Roll along the spine in sequence. The eyes track a nearly level target.
        rear = wave(0.865)
        fore = wave(0.082)
        a = 0.74 if low else 1.0
        haunch = 0.0069 * a * rear
        shoulder = 0.0060 * a * fore
        back = (0.149 if low else 0.155) + 0.0038 * a * wave(0.35, 2)
        breast = (0.143 if low else 0.154) + 0.0034 * a * wave(0.575, 2)
        glide = 0.0019 * wave(0.48, 2)
        self.set_joint(0, None, 0, 0, 0, (0, 0, 0))
        self.set_joint(
            1,
            0,
            haunch,
            back,
            -0.100 + glide,
            (1.45 * wave(0.24, 2), -4.1 * wave(0.516), -3.1 * rear),
        )
        self.set_joint(
            2,
            1,
            0.45 * haunch + 0.55 * shoulder,
            0.42 * back + 0.58 * breast,
            glide,
            (1.6 * wave(0.44, 2) + 2 * low, -4.8 * wave(0.736), -3.4 * fore),
        )
        self.set_joint(
            3,
            2,
            shoulder,
            breast + 0.039 - 0.004 * low,
            0.070 + glide,
            (1.28 * wave(0.49, 2) + 4 * low, -2.8 * wave(0.72), -2.25 * wave(0.115)),
        )
        self.set_joint(
            4,
            3,
            0.0036 * a * wave(0.125),
            0.231 - 0.014 * low + 0.00175 * a * wave(0.635, 2),
            0.119 + 0.008 * low + 0.0024 * wave(0.573, 2),
            (1.4 + 5 * low + 0.7 * wave(0.685, 2), 1.85 * wave(0.182), -1.08 * a * wave(0.143)),
        )
        # Tail root follows the pelvis. The distal arc catches up afterwards.
        old = self.world[1] @ self.rig.ib[1]
        base = old @ self.bind[13, :, 3]
        self.set_joint(
            13, 1, *base[:, :3].T, (3.0 - 5.0 * low + 2.7 * wave(0.49, 2), 28.0 + 8 * wave(0.19), 0)
        )
        mid = self.world[13] @ self.rig.ib[13] @ self.bind[14, :, 3]
        self.set_joint(
            14,
            13,
            *mid[:, :3].T,
            (9.0 - 6 * low + 4 * wave(0.59, 2), 37.0 + 16 * wave(0.30), -5 * wave(0.25)),
        )
        for ankle, step in self.step.items():
            parent = FEET[ankle]
            self.ctrl.turn(parent, step.roll, 0.0, 0.0)
            self.ctrl.scale(parent, 1.0 + 0.025 * step.load, 1.0 - 0.018 * step.load, 1.0)
            self.leg(ankle, step)

    def leg(self, j, s):
        x, y, z = np.array(PIVOTS[j]) * 0.001
        if not s.fore:
            z -= 0.023
        # The shoulder glides around the rib cage while the wrist folds.
        # At the back the hock trails under the haunch. Keep the elbow moving
        # throughout the contact, independently of the planted distal paw.
        roll = np.sin(2 * np.pi * (s.phase - 0.5))
        height = 0.121 - 0.004 * self.low + 0.008 * s.arc - 0.003 * s.load
        self.set_joint(
            j - 1,
            2 if s.fore else 1,
            x + 0.004 * s.side * s.arc - 0.003 * s.side * s.load,
            height + 0.002 * np.cos(4 * np.pi * s.phase),
            z + 0.42 * s.z + (-0.006 if s.fore else 0.005) * s.arc,
            (-150 * s.z + (5 if s.fore else -5) * s.arc, -2.3 * s.side * roll, 3 * s.side * s.arc),
        )
        self.set_joint(
            j,
            j - 1,
            x + s.x,
            y + s.lift,
            z + s.z,
            (s.pitch, -3 * s.side * s.arc, 2.7 * s.side * s.arc),
        )

    def plant(self):
        # Adjust only the ankle. Compensate for LBS weights on the actual
        # supporting vertex rather than moving the whole animal to its height.
        rig = self.rig
        m = palette(rig.model, self.c, rig.ib)
        for j, k in ((10, 10), (12, 5), (16, 11), (18, 4)):
            p, indices, w = rig.soles[k]
            q = np.column_stack((p, np.ones(len(p))))
            height = np.zeros((len(m), len(p)))
            influence = np.zeros(len(p))
            for joint in np.unique(indices):
                wt = ((indices == joint) * w).sum(axis=1)
                height += m[:, joint, 1] @ (q * wt[:, None]).T
                if joint in rig.foot_joints(j - 1):
                    influence += wt
            mask = influence > 0.5
            correction = ((self.step[j].lift[:, None] - height[:, mask]) / influence[mask]).max(1)
            contact = 1.0 - ease(self.step[j].lift / 0.006)
            correction = contact * correction - (1.0 - contact) * 0.0009
            self.c[rig.ix[j], "translation"] += self.world[j - 1][:, 1, :3] * correction[:, None]
