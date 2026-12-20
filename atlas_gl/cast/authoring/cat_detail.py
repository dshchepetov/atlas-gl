"""Independently flexing digits and a single contour on each moving eye."""

import numpy as np
from cat_paws import COUNT, FEET, character
from cat_sculpt import HEAD, PIVOTS, patch, stroke
from cat_surface import ramp

DIGITS = {ankle: tuple(range(COUNT + 3 * i, COUNT + 3 * i + 3)) for i, ankle in enumerate(FEET)}
EXTRA_DIGITS = []
for ankle, foot in zip(FEET, ("Front_L", "Front_R", "Back_L", "Back_R")):
    x, _, z = PIVOTS[ankle]
    side = int(np.sign(x))
    if ankle >= 16:
        x += 27 * side
    for i, part in enumerate(("Inner", "Middle", "Outer")):
        EXTRA_DIGITS.append((f"{foot}_{part}", FEET[ankle], (x + side * 22 * (i - 1), 18, z + 36)))


def split(p, w):
    # The cushion and knuckles remain on the metacarpal. Farther forward
    # each digit takes the same fraction of the existing metacarpal weight.
    w = np.pad(w, ((0, 0), (0, len(EXTRA_DIGITS))))
    for ankle, k in FEET.items():
        x, _, z = PIVOTS[ankle]
        lateral = np.sign(x) * p[:, 0] - abs(x) - (27 if ankle >= 16 else 0)
        a, b = ramp(lateral, -22, -5), ramp(lateral, 5, 22)
        influence = w[:, k] * ramp(p[:, 2] - z, 31, 63)
        w[:, DIGITS[ankle]] = influence[:, None] * np.column_stack((1 - a, a - b, b))
        w[:, k] -= influence
    return w


def eyes():
    # The upper boundaries share one curve. The lid is the only lash.
    # Sliding two separate ink strips across the iris used to show a slit
    # of colour and a double edge when the lids opened wide.
    for side in (-1, 1):
        for slot, radius, height, offset in (("Liner", 39.5, 29.8, 2.7), ("Honey", 35.0, 26, 4.15)):

            def roof(u):
                edge = side * u * radius / 39.5
                return 2.85 * edge + 0.7 * (1.0 - edge**2) - (2.45 if slot == "Honey" else 0.0)

            p, t = patch(
                side * 52, 16, radius, roof, lambda u: roof(u) - height * np.sqrt(1 - u * u), offset
            )
            p[:, :2] += HEAD[:2]
            yield "Eye", slot, p, t, 6
        line = [
            (side * x, 16 + 2.85 * ((x - 52) / 39.5) + 0.7 * (1 - ((x - 52) / 39.5) ** 2))
            for x in (11, 16, 34, 53, 72, 88, 92, 96)
        ]
        p, t = stroke(line, [0.38, 4.8, 5.5, 5.6, 5.3, 4.2, 2.6, 0.18], 9.5, steps=56)
        p[:, :2] += HEAD[:2]
        yield "Lid", "Liner", p, t, 35 + int(side < 0)


def detailed(model, data):
    for name, color, p, t, w in character(model, data):
        if name in ("Lid", "Lower lid", "Eye"):
            continue
        if not np.isscalar(w):
            w = (
                split(p, w)
                if name in ("Body", "Toe")
                else np.pad(w, ((0, 0), (0, len(EXTRA_DIGITS))))
            )
        yield name, color, p, t, w
    yield from eyes()


def articulate(ctrl, p, gait=None):
    v = p.u
    aperture = ctrl.c[1, "scale"][:, 2]
    for side in (1, -1):
        k = 35 + int(side < 0)
        ctrl.turn(k, 0, 0, side * (aperture - 1.0) * 4.12)
        ctrl.move(k, (aperture - 1.0)[:, None] * [0, 0.00062, 0])
    for ankle, ids in DIGITS.items():
        side = 1 if ankle in (10, 16) else -1
        for i, k in enumerate(ids):
            edge = i - 1
            hold = flex = v * 0.0
            if gait:
                swing = gait.step[ankle]
                hold = swing.load
                flex = swing.curl(i)
            elif p.name == "knead" and ankle < 15:
                roll = np.sin(6 * np.pi * v - 0.21 * edge) * p.window * side
                hold = np.maximum(0, roll)
                flex = 10 * np.maximum(0, -roll)
            elif p.name == "stretch" and ankle < 15:
                hold = p.sink
            elif p.name == "paw_shake" and ankle == 12:
                flex = (8.0 - 1.8 * edge) * p.look * np.sin(8 * np.pi * v - 0.31 * edge)
            elif p.name == "attack" and ankle == 12:
                flex = (9.0 - 2 * edge) * p.pulse(0.235 + 0.012 * edge, 0.083)
            elif p.name == "jump":
                flex = (6.0 - 1.5 * edge) * p.pulse(0.46 + 0.014 * edge, 0.17)
            ctrl.turn(k, flex - (1.4 - 0.35 * edge) * hold, side * edge * 4.4 * hold, 0)
            ctrl.move(
                k, hold[:, None] * [side * edge * 0.0011, -0.00035, 0.00032 * (1 - abs(edge))]
            )
