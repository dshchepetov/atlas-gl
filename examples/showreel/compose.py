"""Cut the four original Atlas renders to a 30-second stereo showreel."""

import argparse
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from score import score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
FONTS = ROOT / "assets/fonts"
W, H, S = 1920, 1080, 2
GOLD = "#ffcb70"
WHITE = "#fff9eb"
ASSET = "https://github.com/dshchepetov/atlas-gl"
CREDIT = "Terrain tiles by Mapzen. Austria © offene Daten Österreichs, Digitales Geländemodell Österreich. Copernicus EU-DEM, European Union. NOAA ETOPO1. USGS GMTED2010 and SRTM. Natural Earth. Surface textures from Poly Haven."
FACES = {
    "serif": "CormorantGaramond-700-normal",
    "mono": "IBMPlexMono-500-normal",
    "sans": "Oswald-500-normal",
}
COPY = {
    "en": [
        ("OVERVIEW", "Venice to the Alps"),
        ("TERRAIN", "Up to the pass"),
        ("DIORAMA", "From bridge to gate"),
    ],
    "ru": [
        ("OVERVIEW    /    ОБЩАЯ КАРТА", "Из Венеции в Альпы"),
        ("TERRAIN    /    РЕЛЬЕФ", "Подъём к перевалу"),
        ("DIORAMA    /    ДИОРАМА", "Через мост и ворота"),
    ],
}
# The second half of the establishing shot continues behind the end titles.
CUTS = [
    ("flyover", 0, 90, 0),
    ("overview", 90, 300, 0),
    ("terrain", 300, 525, 0),
    ("diorama", 525, 825, 0),
    ("flyover", 825, 900, 90),
]


def smooth(x):
    v = max(0, min(1, x))
    return v * v * (3 - 2 * v)


@lru_cache(None)
def font(face, size, cyr):
    return ImageFont.truetype(
        str(FONTS / (FACES[face] + ("-cyrillic" if cyr else "-latin") + ".woff2")), size * S
    )


def lettering(draw, x, y, value, face, size, tracking, color, center=False):
    chars = [(ch, font(face, size, 1024 <= ord(ch) < 1328)) for ch in value]
    advance = [f.getlength(ch) + tracking * S for ch, f in chars]
    pos = x * S - ((sum(advance) - tracking * S) / 2 if center else 0)
    for (ch, ft), step in zip(chars, advance):
        draw.text((pos, y * S), ch, font=ft, anchor="ls", fill=color)
        pos += step


def ridge(d, cx, cy, scale):
    # Three rising folds, drawn at the same aspect as the alpine skyline.
    for path in [
        [(-73, 27), (-34, -21), (2, 27)],
        [(-30, 27), (11, -38), (64, 27)],
        [(12, 27), (37, -6), (72, 27)],
    ]:
        d.line(
            [((cx + x * scale) * S, (cy + y * scale) * S) for x, y in path],
            fill=GOLD,
            width=max(2, round(5 * scale * S)),
            joint="curve",
        )


@lru_cache(None)
def plate(section, lang):
    width, height = (W, 510) if section in (0, 4) else (1460, 205) if section > 0 else (360, 94)
    im = Image.new("RGBA", (width * S, height * S))
    d = ImageDraw.Draw(im)
    if section < 0:
        ridge(d, 45, 46, 0.48)
        lettering(d, 102, 60, "ATLAS GL", "serif", 43, 3.8, WHITE)
    elif section in (0, 4):
        ridge(d, W // 2, 77, 1.05)
        lettering(d, W // 2, 305, "ATLAS GL", "serif", 202, 15, WHITE, True)
        if section == 0:
            sub = (
                "ОДИН МАРШРУТ    /    ТРИ МАСШТАБА"
                if lang == "ru"
                else "ONE ROUTE    /    THREE SCALES"
            )
            lettering(d, W // 2, 401, sub, "sans", 36, 6, GOLD, True)
        else:
            lettering(d, W // 2, 402, ASSET[8:], "mono", 44, 1, GOLD, True)
    else:
        code, title = COPY[lang][section - 1]
        lettering(d, 3, 54, "0" + str(section), "mono", 41, 2, GOLD)
        d.line([(91 * S, 40 * S), (173 * S, 40 * S)], fill=GOLD, width=S * 3)
        lettering(d, 201, 52, code, "sans", 32, 3.5, GOLD)
        lettering(d, 0, 162, title, "serif", 92 if len(title) < 25 else 79, 0, WHITE)
    return np.array(im.resize((width, height), Image.Resampling.LANCZOS))


def paint(frame, asset, x, y, alpha):
    h, w = asset.shape[:2]
    region = frame[y : y + h, x : x + w]
    a = asset[:, :, 3:4].astype(np.float32) * (alpha / 255)
    region[:] = region * (1 - a) + asset[:, :, 2::-1] * a


@lru_cache(None)
def shade(end):
    x, y = np.linspace(0, 1, W)[None, :], np.linspace(0, 1, H)[:, None]
    if end:
        v = 0.47 + 0.31 * np.exp(-((x - 0.5) ** 2 * 4 + (y - 0.5) ** 2 * 9)) + 0.16 * y**5
    else:
        v = (
            0.92 * y**3.3 * np.exp(-(x**2) * 2.35)
            + 0.61 * np.exp(-(x**2) * 15 - y**2 * 26)
            + 0.08 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)
        )
    return np.ascontiguousarray(np.repeat(v[:, :, None], 3, axis=2), dtype=np.float32)


@lru_cache(None)
def credits():
    im = Image.new("RGBA", (W * S, 96 * S))
    d = ImageDraw.Draw(im)
    for i, line in enumerate(
        [
            "Mapzen terrain   /   Austria © offene Daten Österreichs, Digitales Geländemodell Österreich",
            "Copernicus EU-DEM © European Union   /   USGS GMTED2010 & SRTM   /   NOAA ETOPO1   /   Natural Earth",
        ]
    ):
        lettering(d, 960, 27 + i * 34, line, "mono", 21, 0, WHITE, True)
    return np.array(im.resize((W, 96), Image.Resampling.LANCZOS))


def frame_art(frame, section, i, lang):
    _, start, stop, _ = CUTS[section]
    t = (i - start) / 30
    left = (stop - i) / 30
    end = section in (0, 4)
    if end:
        alpha = smooth(t / 0.37) * smooth(left / 0.36)
        if section == 4:
            alpha = smooth(t / 0.23)
    else:
        alpha = smooth((t - 0.05) / 0.42) * smooth(((4.6 if section == 3 else 4.1) - t) / 0.45)
    if section in (1, 2) and 0 < stop - i <= 7:
        # A short optical push links the two geographic scales to street level.
        a = smooth(1 - (stop - i) / 8)
        f = cv2.getRotationMatrix2D((960, 540), 0, 1 + 0.145 * a)
        frame = cv2.warpAffine(frame, f, (W, H))
    opacity = shade(end) * (0.78 + 0.22 * alpha if end else 0.28 + 0.72 * alpha)
    # Dark teal wash underneath the type, leaving the route and gate clear.
    frame = cv2.convertScaleAbs(frame * (1 - opacity) + np.array([27, 21, 5], np.float32) * opacity)
    if end:
        paint(frame, plate(section, lang), 0, 291 + round(22 * (1 - smooth(t / 0.6))), alpha)
        if section == 4:
            paint(frame, credits(), 0, 948, 0.89 * alpha)
    else:
        paint(frame, plate(-1, lang), 70, 40, 0.93)
        if alpha > 0:
            paint(frame, plate(section, lang), 95, 800 + round(35 * (1 - smooth(t / 0.55))), alpha)
        # One unbroken progress ruler across the three chapters.
        cv2.line(frame, (0, H - 2), (round(W * (i - 90) / 735), H - 2), (83, 186, 255), 4)
    if i >= 882:
        frame = cv2.convertScaleAbs(frame, alpha=smooth((899 - i) / 17))
    return frame


def compose(lang, stills=False):
    cv2.setNumThreads(3)
    dest = OUT / f"Atlas-GL-{lang.upper()}.mp4"
    if not stills:
        if dest.exists():
            raise FileExistsError(dest)
        if not (OUT / "score.wav").exists():
            score(OUT / "score.wav")
        tmp = dest.with_suffix(".partial.mp4")
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1920x1080",
            "-r",
            "30",
            "-i",
            "-",
            "-i",
            str(OUT / "score.wav"),
            "-af",
            "volume=-2.6dB",
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-threads",
            "8",
            "-crf",
            "15",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=Atlas GL | "
            + ("Один маршрут, три масштаба" if lang == "ru" else "One route, three scales"),
            "-metadata",
            "comment=" + CREDIT + " " + ASSET,
            str(tmp),
        ]
        enc = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        for section, (name, start, stop, offset) in enumerate(CUTS):
            print(lang, name, flush=True)
            cap = cv2.VideoCapture(str(OUT / (name + "-master.mp4")))
            if not cap.isOpened():
                raise RuntimeError("Render " + name + " with --name " + name + "-master first.")
            if offset:
                cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            for i in range(start, stop):
                if stills and i not in (45, 166, 382, 601, 760, 860):
                    continue
                if stills:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i - start + offset)
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError(f"Short source at {i}")
                frame = frame_art(image, section, i, lang)
                if stills:
                    cv2.imwrite(str(OUT / f"{lang}-{i}.jpg"), frame)
                else:
                    enc.stdin.write(frame.tobytes())
            cap.release()
    finally:
        if not stills:
            enc.stdin.close()
            enc.wait()
    if not stills:
        if enc.returncode:
            raise RuntimeError("Encoding failed")
        tmp.rename(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lang", choices=["ru", "en"])
    ap.add_argument("--stills", action="store_true")
    args = ap.parse_args()
    compose(args.lang, args.stills)
