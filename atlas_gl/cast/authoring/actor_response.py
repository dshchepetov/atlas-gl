"""Reusable soft tissue, facial controls and inertia in a character's local space.

Distances in metres. Input is a track per control, sampled on the shot clock.
All states are precomputed so seeking to any frame is deterministic.
"""

from boris_model import np
from cat_surface import ramp
from dad_motion import INDEX
from dad_sculpt import M
from runtime import CAT_JOINTS as D
from runtime import require


def response(target, hz, damping=0.62, fps=60.0, cuts=()):
    """Damped second-order modes tracking a force or a pressure target."""
    source = np.asarray(target, float)
    omega = 2 * np.pi * np.asarray(hz)
    steps = max(4, int(4 * np.max(omega) / fps) + 1)
    dt = 1.0 / (steps * fps)
    result = np.empty_like(source)
    for begin, end in zip((0, *cuts), (*cuts, len(source))):
        x = source[begin].copy()
        v = np.zeros_like(x)
        for i in range(begin, end):
            for _ in range(steps):
                v += dt * (omega**2 * (source[i] - x) - 2 * damping * omega * v)
                x += dt * v
            result[i] = x
    return result


def inertia(frame, anchors, frequency, limits, fps=60.0):
    """Spring lag at independent material points, including angular acceleration."""
    r = frame[:, :3, :3]
    world = (r @ np.asarray(anchors).T).transpose(0, 2, 1) + frame[:, None, :3, 3]
    freq = np.asarray(frequency)[:, None]
    acceleration = np.zeros_like(world)
    acceleration[1:-1] = np.diff(world, n=2, axis=0) * fps**2
    force = -acceleration @ r / (2 * np.pi * freq) ** 2
    bound = np.asarray(limits)[:, None]
    return bound * np.tanh(response(force, freq, 0.54, fps) / bound)


def facial_controls(eyes, brows, intent, cheeks, adjustments=None):
    """Two independent sides. Columns: aperture, lower lid, cheek, lip corner.
    Centre: jaw opening, nose wrinkle, lip purse and lateral jaw shift.
    Overrides are absolute values. Missing channels follow the expression.
    """
    adjustments = adjustments or {}
    n = len(eyes)

    def track(key, default):
        a = np.broadcast_to(np.asarray(adjustments.get(key, default), float), (n,))
        require(np.isfinite(a).all(), "Invalid facial channel " + key)
        return a

    joy, soft, peek, hush = cheeks.T
    smile, gape, effort, sad = intent.T
    lid = eyes[:, 0]
    sections = []
    for side, s in (("right", -1.0), ("left", 1.0)):
        asym = s * (0.008 * brows[:, 1] - 0.057 * peek + 0.035 * hush)
        sections.append(
            np.column_stack(
                (
                    track(side + "_eye", lid + asym * ramp(lid, 0.03, 0.38)),
                    track(side + "_lower_lid", joy + 0.25 * soft + s * 0.14 * peek),
                    track(
                        side + "_cheek",
                        0.73 * joy + 0.79 * effort + 0.15 * hush - 0.2 * sad + s * 0.13 * peek,
                    ),
                    track(side + "_lip", smile + s * (0.025 * brows[:, 1] + 0.11 * peek)),
                )
            )
        )
    sections.append(
        np.column_stack(
            (
                track("jaw", gape),
                track("nose", effort + 0.18 * joy),
                track("purse", effort + 0.5 * hush),
                track("slide", -0.08 * brows[:, 1]),
            )
        )
    )
    return np.stack(sections, axis=1).astype("f4")


class Tissue:
    """Broad anatomical falloffs deform the face surface under the eye and lip ink."""

    def __init__(self, cast, base, controls, root, clip="reading"):
        m = cast.dad[clip]
        self.controls = controls
        self.head = inertia(
            root @ m[:, INDEX["Head"]],
            np.array([[-64, 460, 78], [64, 460, 78], [0, 414, 62]]) * M,
            [3.65, 3.8, 4.35],
            [0.009, 0.009, 0.006],
        )
        self.belly = inertia(
            root @ m[:, INDEX["Chest"]], np.array([[0, 269, 102]]) * M, [2.65], [0.012]
        )[:, 0]
        self.skin = []
        for slot in (10, 11):
            idx = np.flatnonzero(cast.vertices[base : cast.set_start, 17] == slot) + base
            # Ear accents share the contour ID, but have their own primitive.
            idx = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)[0]
            require(len(idx) > 0, "Skin material layout")
            block = cast.vertices[idx].copy()
            x, y, z = block[:, :3].T / M
            if slot == 10:
                neck = block[:, 6] == D + INDEX["Neck"]
                cast.tc[idx[neck], 1] = -11.0
                # The neck fits into the jaw even on extension. The base fans
                # out into the upper back under the collar.
                block[neck, 1] += 0.034 * ramp(y[neck], 388, 427)
                block[neck, 0] *= 1.0 + 0.38 * (1.0 - ramp(y[neck], 376, 407))
                front = ramp(z, 4, 69) * (block[:, 6] == D + INDEX["Head"])
                face = np.exp(-(((abs(x) - 58) / 34) ** 2) - ((y - 460.0) / 29.0) ** 2) * front
                jaw = (
                    (1 - ramp(y, 405, 451))
                    * (1 - ramp(abs(x), 41, 89))
                    * ramp(z, -30, 42)
                    * (y > 392)
                    * (~neck)
                )
                mouth = np.exp(-(((abs(x) - 19.0) / 15) ** 2) - ((y - 420) / 11.0) ** 2) * front
                self.delta = np.stack((face, jaw, mouth), axis=1).astype("f4")
                self.side = (x > 0).astype(int)
            self.skin.append((int(idx[0]), block))

    def frame(self, i):
        right, left, center = self.controls[i]
        jaw, wrinkle, purse, slide = center
        at, skin = self.skin[0]
        values = skin.copy()
        p = values[:, :3]
        cheek, chin, mouth = self.delta.T
        for k, s in enumerate((-1, 1)):
            active = self.side == k
            lift, corner = self.controls[i, k, 2:]
            p += (cheek * active)[:, None] * (
                self.head[i, k] + M * np.array([s * 2.7 * lift, 5.0 * lift, 3.6 * lift])
            )
            p[:, 1] += M * (mouth * active) * 2.8 * corner
        p += chin[:, None] * (
            self.head[i, 2]
            + M * np.array([slide, -7.2 * jaw - 1.6 * purse, 1.9 * purse - 1.7 * jaw])
        )
        yield at, values
        at, nose = self.skin[1]
        values = nose.copy()
        values[:, 0] *= 1.0 + 0.085 * wrinkle
        values[:, 1] += M * (3.25 * wrinkle - 0.77 * jaw)
        values[:, 2] += M * (1.9 * wrinkle - 0.72 * jaw)
        yield at, values
