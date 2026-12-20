"""Acting beats for Boris, expressed in phase, glTF axes and degrees."""

import numpy as np
from cat_surface import ramp
from scipy.spatial.transform import Rotation

# Every new take starts from a specific existing stance. Duration is in 60 Hz
# intervals, including a separate endpoint sample for continuous interpolation.
TAKES = {
    "slow_blink": ("sit", 126, "Relax the eyelids, lower the chin, reopen slowly."),
    "side_eye": ("sit", 111, "Lead with the eyes, raise one brow and turn reluctantly."),
    "ear_flick": ("sit", 78, "Listen behind, swivel one ear, then check the source."),
    "track_up": ("idle", 118, "Follow a point up and across with the eyes and head."),
    "sniff": ("idle", 104, "Lean forward for three quick sniffs, then back off."),
    "sneeze": ("idle", 94, "Inhale, recoil, sneeze and recover with a head shake."),
    "head_shake": ("idle", 74, "Shake from the neck, with lagging cheeks and ears."),
    "startle": ("idle", 96, "Flinch down, pop up wide-eyed and freeze."),
    "knead": ("sit", 154, "Alternate forepaws with opposing shoulder load and toe spread."),
    "paw_shake": ("idle", 94, "Raise one paw, flick the wrist twice and replant."),
    "stretch": ("idle", 154, "Reach both paws forward and sink the chest below the hips."),
    "stalk": ("walk", 78, "Creep on four low, deliberate steps."),
    "pounce_prep": ("idle", 112, "Fix the gaze and waggle the hindquarters before a pounce."),
    "tail_lash": ("sit", 116, "Flatten the ears and whip the tip of the tail twice."),
    "yawn": ("sit", 158, "Lift the nose, squeeze the eyes and open into a long yawn."),
    "doze": ("sit", 174, "Lose the battle with sleep, nod and briefly snap awake."),
}
TAKE_LOOPS = {"knead", "stalk", "slow_blink", "sniff", "tail_lash", "ear_flick", "pounce_prep"}


def rot(x, y, z):
    xyz = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    return Rotation.from_rotvec(np.radians(xyz))


def add_turn(c, node, bind, turn):
    """Apply a rotation in anatomical axes, in the selected joint's local frame."""
    axes = Rotation.from_matrix(bind[:3, :3].copy())
    q = Rotation.from_quat(c[node, "rotation"])
    c[node, "rotation"] = (q * axes.inv() * turn * axes).as_quat()


class Performance:
    def __init__(self, name, t):
        self.name = name
        u = t / t[-1]
        self.u = u
        phase = 2 * np.pi * u
        self.wave = np.sin(phase)
        self.beat = np.sin(2 * phase)
        self.window = ramp(u, 0, 0.12) * (1 - ramp(u, 0.86, 1))
        self.rock = self.window * np.sin(phase * 3)

        def pulse(at, width):
            return self.window * np.exp(-(((u - at) / width) ** 2))

        def hold(a, b, c, d):
            return ramp(u, a, b) * (1 - ramp(u, c, d))

        self.hold, self.pulse = hold, pulse
        self.look = hold(0.11, 0.29, 0.69, 0.9)
        self.sink = hold(0.1, 0.40, 0.65, 0.95)
        self.tickle = pulse(0.24, 0.065) + pulse(0.44, 0.07) + pulse(0.63, 0.071)
        self.exhale = pulse(0.47, 0.055)
        self.prep = hold(0.12, 0.32, 0.60, 0.82)
        self.toss = np.sin(phase * 3.1) * np.sin(0.5 * phase) ** 2
        self.wag = np.sin(phase * 4) * self.window
        self.dip = pulse(0.57, 0.16)
        self.rebound = pulse(0.724, 0.045)
        self.blink = pulse(0.63, 0.07)
        self.surprise = hold(0.29, 0.375, 0.63, 0.94)

    def posture(self, c, ix, bind):
        # The pelvis leads the chest. Counter-rotation stabilises the head in a walk.
        name = self.name
        u, a, b = self.u, self.wave, self.beat
        env, look, sink = self.window, self.look, self.sink
        pulse = self.pulse
        zero = np.zeros_like(u)
        pelvis = chest = neck = head = (zero, zero, zero)
        tail = 0.0
        ears = (zero, zero)
        sway, bob = zero, zero
        if name in ("walk", "stalk"):
            low = name == "stalk"
            pelvis = (1.45 * b, 3.8 * a, 2.1 * a)
            chest = (-2.0 * b + 4.0 * low, -6.8 * a, -4.3 * a)
            neck = (1.7 * b, 2.1 * a, 1.35 * a)
            head = (-0.8 * b - 3.0 * low, 0.48 * a, 0.68 * a)
            tail = -6 * np.cos(2 * np.pi * u)
            sway, bob = 0.004 * a, 0.0025 * b - 0.008 * low
        elif name == "run":
            pelvis = (3.4 * a, 0.0, 0.0)
            chest = (-7.0 * a, 0.0, 0.0)
            neck = (4.0 * a, 0.0, 0.0)
        elif name == "jump":
            push = pulse(0.19, 0.084) + pulse(0.79, 0.07)
            pelvis = (3 * push, 0.0, 0.0)
            chest = (4.0 * push - 4.0 * pulse(0.5, 0.2), 0.0, 0.0)
            neck = (-5.0 * push, 0.0, 0.0)
        elif name == "attack":
            reach = pulse(0.45, 0.14)
            chest = (1.8 * reach, -4.0 * reach, -2.0 * reach)
            head = (-2.4 * reach, 1.2 * reach, 3.0 * reach)
        elif name == "slow_blink":
            neck, head = (3 * sink, 0.0, 0.0), (5 * sink, -3 * sink, -6 * sink)
            ears = (7 * sink, 6 * sink)
        elif name == "side_eye":
            follow = self.hold(0.30, 0.48, 0.68, 0.94)
            chest, head = (0.0, -4 * follow, 1.8 * follow), (-4 * follow, -16 * follow, -9 * follow)
            ears = (-13 * look, 17 * look)
        elif name == "ear_flick":
            ear = pulse(0.2, 0.064) - 0.38 * pulse(0.30, 0.052) + 0.64 * pulse(0.44, 0.043)
            head = (-3 * look, 11 * self.hold(0.35, 0.52, 0.65, 0.98), 4 * look)
            ears = (-31 * ear, -3 * look)
        elif name == "track_up":
            turn = np.sin(2 * np.pi * (u - 0.5)) * env
            chest, neck, head = (
                (-3 * sink, 5 * turn, 0.0),
                (-6 * sink, 6 * turn, 0.0),
                (-15 * sink, 15 * turn, 7 * turn),
            )
        elif name == "sniff":
            chest = (6 * look, 0.0, 0.0)
            neck = (6 * look + 3 * self.tickle, 0.0, 0.0)
            head = (12 * look + 5 * self.tickle, 6 * a * env, 3 * b * env)
            bob = -0.005 * look
        elif name == "sneeze":
            out, inhale = self.exhale, self.hold(0.05, 0.35, 0.37, 0.45)
            chest = (9 * out - 4 * inhale, 0.0, 0.0)
            neck = (10 * out - 6 * inhale, 0.0, 0.0)
            head = (17 * out - 13 * inhale - 8 * pulse(0.6, 0.063), 8 * pulse(0.59, 0.077), 7 * out)
            ears = (-22 * out, -21 * out)
            bob = 0.007 * inhale - 0.009 * out
        elif name == "head_shake":
            neck, head = (
                (2 * sink, 7 * self.toss, 0.0),
                (3 * self.toss, 18 * self.toss, 13 * self.toss),
            )
            ears = (13 * self.toss, -13 * self.toss)
        elif name == "startle":
            down, up = pulse(0.25, 0.056), self.surprise
            pelvis = (-2 * up, 0.0, 0.0)
            chest = (5 * down - 3 * up, 0.0, 0.0)
            head = (10 * down - 9 * up, 3 * up, 0.0)
            ears = (-22 * up, -22 * up)
            bob = -0.007 * down + 0.012 * up
        elif name == "knead":
            pull = self.rock
            pelvis = (0.0, 1.7 * pull, 1.6 * pull)
            chest = (2 * sink, -3.3 * pull, -5.7 * pull)
            neck = (4 * sink, 0.0, 1.7 * pull)
            head = (4 * sink, -3 * pull, 3 * pull)
            sway, bob = 0.006 * pull, 0.0025 * np.sin(12 * np.pi * u) * env
        elif name == "paw_shake":
            chest = (0.0, 2 * look, -4 * look)
            head = (11 * look, -11 * look, 8 * look)
            sway = 0.006 * look
        elif name == "stretch":
            pelvis = (-5 * sink, 0.0, 0.0)
            chest = (11 * sink, 0.0, 0.0)
            neck = (8 * sink, 0.0, 0.0)
            head = (-5 * sink, -5 * sink, 4 * sink)
            tail = 9 * sink
        elif name == "pounce_prep":
            pelvis = (1.4 * env, 7 * self.wag, 4 * self.wag)
            chest = (2.0 * env, -9 * self.wag, -5 * self.wag)
            neck = (1.5 * env, 1.7 * self.wag, 1.2 * self.wag)
            head = (-4 * env, 0.0, 0.0)
            sway, bob = 0.007 * self.wag, -0.006 * env
            tail = -16 * self.wag
        elif name == "tail_lash":
            # Sweep away from the haunch. The fast return stops just short
            # of the folded back paw even at the tip of the original curl.
            tail = self.window * (-13.0 + 14 * b - 5.0 * np.sin(8 * np.pi * u))
            ears = (-22 * sink, -23 * sink)
            head = (5 * sink, -8 * sink, 0.0)
        elif name == "yawn":
            chest = (-2 * sink, 0.0, 0.0)
            neck = (-6 * sink, 0.0, 0.0)
            head = (-17 * sink, 3 * sink, 4 * sink)
            ears = (-19 * sink, -18 * sink)
        elif name == "doze":
            nod, wake = self.dip, self.rebound
            neck = (6 * nod - 4 * wake, 0.0, 0.0)
            head = (17 * nod - 12 * wake, 3 * nod, 10 * nod)
            ears = (-12 * nod + 5 * wake, -10 * nod)
        elif name in ("idle", "sit", "sleep", "call", "idle_alt"):
            chest = (-1.3 * a, 0.0, 0.6 * a)
            neck = (0.92 * a, 0.0, -0.5 * a)
        for k, r in (
            (1, pelvis),
            (2, chest),
            (3, neck),
            (4, head),
            (7, (0.0, 0.0, ears[0])),
            (8, (0.0, 0.0, -ears[1])),
            (14, (0.0, tail, 0.0)),
        ):
            add_turn(c, ix[k], bind[k], rot(*r))
        shift = np.column_stack((sway, bob, zero))
        c[ix[1], "translation"] += shift @ bind[0, :3, :3]

    def foot(self, j, dx, dz, lift, angle, reach):
        front = j < 15
        s = 1 if j in (10, 16) else -1
        if not front and self.name in (
            "sit",
            "slow_blink",
            "side_eye",
            "ear_flick",
            "knead",
            "tail_lash",
            "yawn",
            "doze",
        ):
            dx[:] = s * 0.126
            dz[:] = -0.061
        if self.name == "attack" and j == 12:
            dz -= 0.025 * self.pulse(0.442, 0.101)
        if self.name == "knead" and front:
            unload = np.maximum(0.0, -s * self.rock) ** 1.35
            lift = 0.034 * unload
            dz += 0.015 * unload
            angle = 13.0 * unload
        if self.name == "paw_shake" and j == 12:
            flutter = self.look * np.sin(2 * np.pi * 4 * self.u)
            dx += -0.014 * self.look + 0.009 * flutter
            dz += 0.035 * self.look + 0.013 * flutter
            lift = 0.045 * self.look + 0.009 * flutter
            angle = 8.0 * self.look + 12.0 * flutter
            reach = 0.018 * self.look
        if self.name == "stretch" and front:
            dz += 0.064 * self.sink
            reach += 0.033 * self.sink
            dx += 0.009 * s * self.sink
        if self.name == "stalk":
            lift *= 0.54
            angle *= 0.60
        return dx, dz, lift, angle, reach

    def toe(self, ankle):
        pitch = spread = self.u * 0.0
        if self.name in ("walk", "stalk"):
            mid = {10: 0.59, 12: 0.09, 16: 0.83, 18: 0.33}[ankle]
            u = (self.u - mid + 0.5) % 1
            pitch = (
                9
                * np.sin(np.pi * np.clip((u - 0.32) / 0.36, 0, 1))
                * np.cos(np.pi * (u - 0.32) / 0.36)
            )
        if self.name == "knead" and ankle < 15:
            weight = self.rock * (1 if ankle == 10 else -1)
            pitch = 10.0 * np.maximum(0, -weight)
            spread = np.maximum(0, weight)
        if self.name == "paw_shake" and ankle == 12:
            pitch = -10 * self.look * np.sin(8 * np.pi * self.u)
        if self.name == "attack" and ankle == 12:
            pitch = -6 * self.pulse(0.24, 0.10)
        if self.name == "stretch" and ankle < 15:
            spread = 0.77 * self.sink
        return pitch, spread
