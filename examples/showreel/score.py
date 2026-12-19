"""Original 120 BPM cue. All voices, percussion and room tails are synthesized here."""

from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
PI = 2 * np.pi


def score(dest):
    rng = np.random.default_rng(16)
    mix = np.zeros((SR * 30, 2))

    def time(duration):
        return np.arange(int(SR * duration)) / SR

    def add(at, signal, pan=0):
        i = round(SR * at)
        n = min(len(signal), len(mix) - i)
        if n > 0:
            mix[i : i + n] += signal[:n, None] * np.sqrt([1 - pan, 1 + pan])

    def hz(note):
        return 440 * 2 ** ((note - 69) / 12)

    def noise(t, low, high):
        return sosfilt(
            butter(2, [low, high], fs=SR, btype="bandpass", output="sos"), rng.normal(size=len(t))
        )

    def mallet(at, note, gain, pan):
        t = time(2.4)
        w = t * PI * hz(note)
        v = (
            np.sin(w) * np.exp(-2.7 * t)
            + 0.32 * np.sin(2.004 * w) * np.exp(-4.3 * t)
            + 0.16 * np.sin(3.017 * w) * np.exp(-7 * t)
            + 0.08 * np.sin(5.34 * w) * np.exp(-14 * t)
        )
        add(at, gain * v * (1 - np.exp(-500 * t)), pan)

    # Bass, bowed fifths and suspended upper voices.
    chords = [
        (0, 38, [50, 57, 64, 65]),
        (3, 34, [50, 53, 57, 62]),
        (5, 41, [48, 53, 57, 60]),
        (7, 36, [48, 55, 62, 64]),
        (10, 38, [50, 53, 57, 64]),
        (12, 34, [46, 53, 60, 62]),
        (14, 31, [50, 55, 58, 65]),
        (16, 33, [52, 57, 62, 64]),
        (17.5, 38, [50, 53, 57, 65]),
        (19.5, 41, [48, 53, 57, 60]),
        (21.5, 36, [48, 55, 60, 64]),
        (23.5, 34, [50, 53, 57, 62]),
        (25.5, 36, [48, 55, 62, 64]),
        (27.5, 38, [50, 57, 62, 65]),
    ]
    for k, (at, root, notes) in enumerate(chords):
        duration = (chords[k + 1][0] if k + 1 < len(chords) else 30) - at
        t = time(duration + 0.85)
        env = (1 - np.exp(-t * 5)) * np.exp(-np.maximum(t - duration, 0) * 5)
        for j, n in enumerate(notes):
            for side in (-1, 1):
                w = (
                    PI * hz(n) * (1 + side * 0.0018) * t
                    + 0.05 * np.sin(PI * (4.4 + j * 0.21) * t)
                    + rng.random() * 6
                )
                string = sum(np.sin(h * w + rng.random()) / h**1.25 for h in range(1, 9))
                add(at, 0.029 * env * string * (0.89 + 0.11 * np.sin(PI * t * 2.0)), side * 0.72)
        w = t * PI * hz(root)
        add(
            at,
            0.18
            * (np.sin(w) + 0.31 * np.sin(w * 2))
            * (1 - np.exp(-32 * t))
            * np.exp(-np.maximum(t - duration + 0.1, 0) * 8),
        )
        for i in range(round(4 * duration)):
            if at == 27.5 or at == 0 and i < 6:
                continue
            n = notes[[0, 2, 1, 3, 2, 1, 3, 2][i % 8]]
            mallet(at + i / 4, n + 12, 0.072 if i % 2 == 0 else 0.036, (-1) ** i * 0.5)
    for at, n in [
        (0, 81),
        (0.75, 76),
        (1.5, 77),
        (3, 74),
        (4.5, 77),
        (5, 81),
        (6.5, 79),
        (7, 76),
        (8, 72),
        (9, 76),
        (10, 81),
        (10.75, 84),
        (11.5, 86),
        (13, 81),
        (14, 79),
        (15.5, 77),
        (16, 76),
        (17.5, 74),
        (18.25, 77),
        (19, 81),
        (20, 84),
        (21.5, 79),
        (22.25, 76),
        (23.5, 77),
        (24.5, 74),
        (25.5, 76),
        (26, 79),
        (26.5, 81),
        (27.5, 86),
        (28, 81),
        (28.5, 77),
    ]:
        mallet(at, n, 0.11, rng.uniform(-0.24, 0.24))
    for at in np.arange(3, 27.5, 0.25):
        t = time(0.12)
        add(at, 0.048 * noise(t, 6700, 11600) * np.exp(-52 * t), rng.uniform(-0.7, 0.7))
        if at % 1 == 0.5:
            t = time(0.38)
            add(
                at,
                0.135 * (noise(t, 380, 5500) + 0.33 * np.sin(PI * t * 182)) * np.exp(-21 * t),
                0.1,
            )
    for at in [
        0,
        3,
        4,
        4.75,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        12.75,
        13,
        14,
        15,
        16,
        16.75,
        17.5,
        18.5,
        19.5,
        20.5,
        21.5,
        22.5,
        23.5,
        24.5,
        25.5,
        26,
        26.5,
        27.5,
    ]:
        t = time(1)
        add(at, 0.42 * np.sin(PI * (49 * t + 2.6 * (1 - np.exp(-32 * t)))) * np.exp(-7.3 * t))
    for at in [3, 10, 17.5, 27.5]:
        t = time(2.1)
        add(at - 0.82, 0.23 * noise(t, 230, 3800) * np.exp(-abs(t - 0.82) * 4), -0.24)
        add(at, 0.22 * noise(t, 2800, 9800) * np.exp(-4 * t), 0.47)
        add(at, 0.22 * np.sin(PI * 36.71 * t) * np.exp(-2.1 * t))
    t = time(2)
    for i in range(2):
        impulse = noise(t, 250, 4600) * np.exp(-t * 3.3)
        impulse[:1800] = 0
        mix[:, i] += 0.32 * fftconvolve(mix[:, i], impulse / np.linalg.norm(impulse))[: len(mix)]
    mix = np.tanh(1.38 * mix)
    mix *= np.minimum(1, time(30) * 100)[:, None] * np.minimum(1, time(30)[::-1] * 1.3)[:, None]
    write(dest, SR, np.int16(mix * 31300))


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "output"
    out.mkdir(exist_ok=True)
    score(out / "score.wav")
