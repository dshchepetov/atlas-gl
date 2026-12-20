"""Seekable reaction timing for a shared rig. All delays are in performance seconds."""

from bisect import bisect_right
from math import sin

import numpy as np
from expression import FIELDS
from stage import ease, mix

# Positive values lead the base face. Each component still meets every exact key.
LEAD = dict(
    brow=0.64,
    asym=0.57,
    surprise=0.67,
    tense=0.39,
    squint=0.23,
    smile=-0.20,
    jaw=-0.40,
    teeth=-0.33,
    pupil=-0.55,
    crooked=-0.28,
    round=-0.33,
)
PHASE = np.array([LEAD[name] for name in FIELDS])


def blink(u):
    """Fast downstroke, a short closed interval, slower recovery."""
    return ease(0.0, 0.34, u) * (1.0 - ease(0.48, 1.0, u))


def look(u, seconds, distance, amount):
    # A shift of attention has a short flight and a longer fixation.
    # Limit compression on tiny changes and on tightly spaced keys.
    speed = min(1.0, distance / 0.38)
    span = min(1.0, (0.095 + 0.061 * min(1.7, distance)) / seconds)
    start = min(0.085 / seconds, 0.15 * (1.0 - span))
    return mix(ease(0.0, 1.0, u), ease(start, start + span, u), amount * speed)


def phrasing(track, t, value, name, amount):
    """Remap the interior of a key interval only. No added latency at either key."""
    i = bisect_right(track.times, t)
    if not amount or i == 0 or i == len(track.times):
        return value
    start, end = track.times[i - 1 : i + 1]
    a, b = track.values[i - 1 : i + 1]
    u = (t - start) / (end - start)
    if name == "gaze":
        return mix(a, b, look(u, end - start, np.linalg.norm(b - a), amount))
    if name == "face":
        v = u + PHASE * (amount * u * (1 - u))
    else:
        # The head finds the subject before the shoulders finish settling.
        v = u + (0.35 if name == "head" else -0.32) * amount * u * (1 - u)
    return mix(a, b, v * v * (3.0 - 2.0 * v))


class Performance:
    def __init__(self, take, amount, auto_blink):
        self.amount = amount
        self.energy = take.rig.energy
        self.rate = take.rig.breath
        self.blinks = []
        # An explicit blink or wink sequence always owns the eyelid clock.
        manual = bool({"blink", "wink_l", "wink_r"} & take.authored)
        manual |= any(
            name in ("blink", "double_blink", "wink_l", "wink_r") for _, name, _, _ in take.moves
        )
        self.breath = take.breath
        self.fixations = take.tracks["gaze"].times
        if auto_blink and not manual and amount:
            # Favour a change of attention. Offset characters with different profiles.
            turns = self.fixations[:-1]
            due = 2.45 / self.energy
            duration = 0.186 / self.energy
            while due < take.duration - duration:
                start = min(
                    (
                        t
                        for t in turns
                        if due - 0.57 < t < min(take.duration - duration, due + 0.48)
                    ),
                    key=lambda t: abs(t - due),
                    default=due,
                )
                self.blinks.append((start, duration))
                due = start + (3.15 + 0.61 * sin(len(self.blinks) * 4.17)) / self.energy

    def eyes(self, p, gaze, t):
        amount = self.amount
        if not amount:
            return
        for start, duration in self.blinks:
            if start <= t <= start + duration:
                p["blink"] = max(p["blink"], blink((t - start) / duration))
        # One tiny correction after a fixation. Stay still between corrections.
        time = t * self.energy
        shift = ease(0.46, 0.536, time % 2.91) - ease(1.46, 1.58, time % 2.91)
        i = bisect_right(self.fixations, t)
        if i:
            shift *= ease(0.0, 0.28, t - self.fixations[i - 1])
        if i < len(self.fixations):
            shift *= ease(0.0, 0.12, self.fixations[i] - t)
        if i == 0:
            shift = 0.0
        gaze += amount * self.breath * np.array([0.039, -0.021]) * shift
        p["lid_lift"] = amount * (
            p["brow"] * 0.04 + self.breath * 0.028 * sin(2.4 * time) * sin(1.3 * time)
        )

    def follow(self, take, t, yaw, breath):
        """Shoulder response and counter-tilt. Re-sample the authored turn, never the previous frame."""
        amount = self.amount
        if not amount or not breath:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        h = take.tracks["head"]
        prev = h(max(0.0, t - 0.14))
        delayed = phrasing(h, max(0.0, t - 0.14), prev, "head", amount)[0]
        turn = delayed - h.values[0][0]
        stride = t * self.rate
        # A longer exhalation and a smaller second breath displace the clavicles,
        # with the skull compensating slightly to keep the horizon stable.
        cycle = 2.02 * stride + 0.22 * sin(1.06 * stride)
        lift = 4.4 * breath * sin(cycle) * (1.0 + 0.21 * sin(0.92 * stride))
        roll = breath * (0.49 * sin(1.47 * stride) + 0.18 * sin(2.47 * stride))
        lag = 1.4 * np.tanh((yaw - delayed) / 16.0)
        return (
            amount * lift,
            amount * (roll + 0.022 * turn),
            amount * (0.18 * turn + 0.9 * lag),
            amount * (-0.6 * roll - 0.28 * lag),
            amount * breath * 0.8 * sin(cycle - 0.31) * sin(1.4 * stride),
        )
