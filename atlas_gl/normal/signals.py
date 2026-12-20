"""Reusable path, pulse, membrane, waveform and particle geometry. No frame history."""

from math import pi

import numpy as np
from stage import color, curve, ease, norm

NAVY, PAPER = "102D3B", "FFF1CD"
AIR = ("115674", "2BBCE2", "8BEAFF", "EBFEFF")
BONE = ("964127", "ED7626", "FFC342", "FFF3AE")
NERVE = ("563567", "BB5FD8", "FC9AF6", "FFF0DE")


class Route:
    """Spline resampled by arc length. Moving bands and trace positions use identical points."""

    def __init__(self, path):
        p = curve(path, max(160, len(path) * 24))
        self.distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        self.length = self.distance[-1]
        if self.length < 1 or not np.isfinite(self.length):
            raise ValueError("Degenerate signal path")
        self.xy = p
        self.distance /= self.length

    def at(self, fraction):
        return np.stack([np.interp(fraction, self.distance, u) for u in self.xy.T], axis=-1)

    def segment(self, start, end):
        return self.at(np.linspace(start, end, max(3, int((end - start) * self.length / 5))))

    def brush(self, s, z, width, palette, progress, span):
        """One calligraphic stroke, entering, coasting and leaving by arc length."""
        leading = progress * (1 + span)
        a, b = max(0, leading - span), min(1, leading)
        if s and b - a > 1e-5:
            u = np.linspace(a, b, max(20, int((b - a) * self.length / 3)))
            q = (u - a) / (b - a)
            # Both tips move with the visible interval, including during release.
            weight = np.sin(np.pi * q) ** 0.67 * (0.38 + 0.89 * q) * ease(0, span * 0.48, b - a)
            p = self.at(u)
            for j, scale in enumerate((1.48, 1.0, 0.32)):
                s.ribbon(p, z + j, width * scale * weight, palette[j])
        return self.at((a + b) * 0.5)

    def draw(self, s, z, width, palette, end=1.0, start=0.0, dashed=False):
        if end - start < 0.001:
            return
        colors = list(map(color, palette))
        p = self.segment(start, end)
        s.ribbon(p, z, width + 9, colors[0])
        s.ribbon(p, z + 1, width, colors[1])
        if dashed:
            # Keep air between rounded dashes, including the emerging final dab.
            step = max(44, width * 1.65)
            for a in np.arange(start, end, step / self.length):
                b = min(a + step * 0.45 / self.length, end)
                w = width * 0.7 * ease(0, min(step * 0.3, width * 0.45), (b - a) * self.length)
                if w > 0.01:
                    s.ribbon(self.segment(a, b), z + 2, w, colors[2])
        else:
            s.ribbon(p, z + 2, width * 0.38, colors[2])

    def pulse(self, s, z, progress, width, palette, trail=110):
        if width < 0.05:
            return
        tail = max(0, progress - trail / self.length)
        if progress > tail + 0.0003:
            p = self.segment(tail, progress)
            s.ribbon(p, z, np.linspace(1, width * 1.1, len(p)), palette[2])
            s.ribbon(p, z + 1, np.linspace(1, width * 0.51, len(p)), palette[3])
        x, y = self.at(progress)
        for k, r in enumerate((0.95, 0.68, 0.39)):
            s.disc(x, y, z + 2 + k, r * width, r * width, palette[k + 1], n=24)


def rings(s, at, z, phase, size, palette, angle=(-pi, pi), count=3, opacity=1.0):
    for k in range(count):
        q = (phase + k / count) % 1
        a = np.linspace(*angle, 80)
        xy = at + (size * (0.15 + 0.85 * q)) * np.column_stack((np.cos(a), np.sin(a)))
        weight = np.sin(q * pi) * 9 * opacity
        if weight > 0.03:
            s.ribbon(xy, z, weight, palette[2 if k % 2 else 1])


def wave(s, x, y, z, w, amp, t, palette, cycles=5, scale=1, ink=1):
    """Illustrative amplitudes, never calibrated data."""
    u = np.linspace(0, 1, 240)
    envelope = np.sin(pi * u) ** 0.7 * (
        0.58 + 0.29 * np.sin(u * pi * 5 + t * 4) + 0.13 * np.cos(21 * u)
    )
    v = np.sin(cycles * 2 * pi * u - 5 * t) * envelope * amp * scale
    xy = np.column_stack((x + w * u, y + v))
    if s and ink > 0.001:
        s.ribbon(xy, z, 17 * ink, palette[0])
        s.ribbon(xy, z + 1, 10 * ink, palette[2])
        s.ribbon(xy, z + 2, 3 * ink, palette[3])
    return xy[115]


def membrane(a, b, bend, amplitude, samples=60):
    """Pinned ends, reversible deformation in local normal direction."""
    p = np.linspace(a, b, samples)
    t = np.linspace(0, 1, samples)
    n = norm(np.subtract(b, a))[::-1] * [1, -1]
    return p + (np.sin(t * pi) ** 1.1 * bend * amplitude)[:, None] * n


def stream(route, t, count, spread, speed, seed=3):
    """Closed ensemble of particles, with a transparent return interval for drawing."""
    rng = np.random.default_rng(seed)
    q = (rng.random(count) + t * speed) % 1.0
    v = route.at(q)
    unit = norm(route.at(q + 0.002) - route.at(q - 0.002))
    lateral = (rng.uniform(-1, 1, count) + 0.09 * np.sin(10 * q + 5 * t)) * spread
    return v + unit[:, ::-1] * [1, -1] * lateral[:, None], np.sin(q * pi) ** 0.65, q
