"""Cut the original Atlas renders to a 30-second stereo showreel."""

import argparse
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from gate_test import project_test
from PIL import Image, ImageDraw, ImageFont
from profile_data import profiles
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

# All frame numbers are local to the film. The two town cameras share scene time.
CUTS = [
    ("flyover", 0, 60, 0),
    ("overview", 60, 210, 60),
    ("approach", 210, 495, 0),
    ("diorama", 495, 593, 0),
    ("gate", 593, 725, 98),
    ("diorama", 725, 795, 230),
    ("flyover", 795, 900, 60),
]
STILLS = (29, 102, 185, 268, 355, 450, 551, 625, 689, 742, 840)
CORAL = "#ff9578"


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
    ru = lang == "ru"
    w, h = {
        "mark": (348, 92),
        "place": (1064, 177),
        "question": (1250, 180),
        "wall": (960, 190),
        "end": (1920, 515),
    }[section]
    im = Image.new("RGBA", (w * S, h * S))
    d = ImageDraw.Draw(im)
    if section == "mark":
        ridge(d, 45, 46, 0.48)
        lettering(d, 102, 60, "ATLAS GL", "serif", 43, 3.8, WHITE)
    elif section == "place":
        lettering(d, 4, 43, "ЮЖНЫЙ ТИРОЛЬ" if ru else "SOUTH TYROL", "sans", 32, 4, GOLD)
        lettering(d, 0, 147, "Штерцинг" if ru else "Sterzing", "serif", 105, 0, WHITE)
    elif section == "question":
        lettering(
            d,
            3,
            43,
            "НА ПОДХОДЕ К ГОРОДУ" if ru else "ON THE APPROACH TO TOWN",
            "sans",
            31,
            3.7,
            GOLD,
        )
        lettering(
            d,
            0,
            148,
            "Зачем делать крюк в 2 км?" if ru else "Why take a 2 km detour?",
            "serif",
            94,
            0,
            WHITE,
        )
    elif section == "wall":
        lettering(
            d,
            4,
            44,
            "ПРОВЕРКА МАРШРУТА    /    СДВИГ НА 6 м" if ru else "ROUTE CHECK    /    6 m OFFSET",
            "sans",
            32,
            3.1,
            CORAL,
        )
        lettering(
            d,
            0,
            149,
            "Путь упирается в башню" if ru else "The route hits the tower",
            "serif",
            78,
            0,
            WHITE,
        )
    elif section == "end":
        ridge(d, W // 2, 60, 1.0)
        lettering(d, 960, 270, "ATLAS GL", "serif", 183, 14, WHITE, True)
        lettering(
            d,
            960,
            358,
            "Карты и 3D-сцены для документального кино"
            if ru
            else "Animated maps and 3D scenes for documentary films",
            "serif",
            58,
            0,
            WHITE,
            True,
        )
        lettering(d, 960, 472, ASSET[8:], "mono", 41, 0.75, GOLD, True)
    return np.array(im.resize((w, h), Image.Resampling.LANCZOS))


@lru_cache(None)
def elevation_plate(lang, idx):
    # Both profiles use the same height and distance scales. The displayed
    # numbers are rounded measurements and are not calculated from the pixels.
    data, km = profiles()
    ru = lang == "ru"
    w, h = 690, 455
    im = Image.new("RGBA", (w * S, h * S))
    d = ImageDraw.Draw(im)
    col = (WHITE, GOLD)[idx]
    names = ("Напрямик", "По долине") if ru else ("Direct", "Valley road")
    amount = f"{km[idx]:.1f}"
    if ru:
        amount = amount.replace(".", ",")
    peak = f"{round(data[idx].max() / 100) * 100:,}".replace(",", " " if ru else ",")
    if idx == 0:
        lettering(d, 6, 43, "ВЫСШАЯ ТОЧКА ПУТИ" if ru else "HIGHEST POINT", "sans", 32, 3.6, WHITE)
        d.line([(6 * S, 235 * S), (660 * S, 235 * S)], fill="#fcf1d67a", width=S)
    pts = [
        (int(S * (6 + 654 * x)), int(S * (235 - (z - 490) * 0.11)))
        for x, z in zip(np.linspace(0, km[idx] / max(km), len(data[idx])), data[idx])
    ]
    d.polygon([(6 * S, 235 * S), *pts, (pts[-1][0], 235 * S)], fill=col + "21")
    d.line(pts, fill=col, width=4 * S, joint="curve")
    px, py = pts[int(data[idx].argmax())]
    d.ellipse((px - S * 6, py - S * 6, px + S * 6, py + S * 6), fill=col)
    y = 320 + idx * 78
    lettering(d, 5, y, names[idx], "sans", 41, 0.3, col)
    lettering(d, 232, y, amount + (" км" if ru else " km"), "sans", 37, 0.5, col)
    for rise in (13, 22):
        wave = [((425 + i) * S, (y - rise - 2.7 * np.sin(i * 0.249)) * S) for i in range(26)]
        d.line(wave, fill=col, width=3 * S)
    lettering(d, 458, y, peak + (" м" if ru else " m"), "sans", 47, 0.3, col)
    return np.array(im.resize((w, h), Image.Resampling.LANCZOS))


def paint(frame, asset, x, y, alpha):
    h, w = asset.shape[:2]
    region = frame[y : y + h, x : x + w]
    a = asset[:, :, 3:4].astype(np.float32) * (alpha / 255)
    region[:] = region * (1 - a) + asset[:, :, 2::-1] * a


@lru_cache(None)
def shade(section):
    x, y = np.linspace(0, 1, W)[None, :], np.linspace(0, 1, H)[:, None]
    corner = 0.55 * np.exp(-(x**2) * 16 - y**2 * 27)
    if section == 6:
        v = 0.46 + 0.35 * np.exp(-((x - 0.5) ** 2 * 4 + (y - 0.5) ** 2 * 9)) + 0.16 * y**5
    elif section == 2:
        v = 0.87 / (1 + np.exp((x - 0.375) * 25)) / (1 + np.exp((0.485 - y) * 21)) + corner
    elif section in (4, 5):
        v = corner + 0.13 * (x - 0.5) ** 2
    else:
        v = 0.94 * y**3.25 * np.exp(-(x**2) * 2.9) + corner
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


def show_contact(frame, t, opacity):
    a, b = project_test(t)
    progress = smooth((t - 0.05) / 0.78)
    layer = frame.copy()
    # A rejected trial ends on the first triangle it meets, even as the lens moves.
    for u in np.arange(0, progress, 0.067):
        p, q = [tuple(np.rint(a + (b - a) * r).astype(int)) for r in (u, min(u + 0.048, progress))]
        cv2.line(layer, p, q, (20, 26, 71), 12, cv2.LINE_AA)
        cv2.line(layer, p, q, (103, 119, 255), 7, cv2.LINE_AA)
    if progress > 0.98:
        b = np.rint(b).astype(int)
        cv2.circle(layer, b, 26, (29, 23, 54), -1, cv2.LINE_AA)
        for side in (-1, 1):
            delta = np.array([12, 12 * side])
            cv2.line(layer, b - delta, b + delta, (113, 141, 255), 6, cv2.LINE_AA)
    cv2.addWeighted(layer, opacity, frame, 1 - opacity, 0, dst=frame)


def frame_art(frame, section, i, lang):
    _, start, stop, _ = CUTS[section]
    t = (i - start) / 30
    left = (stop - i) / 30
    fade = smooth(t / 0.27) * smooth(left / 0.31)
    strength = 0.75 + 0.25 * fade if section == 6 else 0.27 + 0.73 * fade
    opacity = shade(section) * strength
    frame = cv2.convertScaleAbs(frame * (1 - opacity) + np.array([27, 21, 5], np.float32) * opacity)
    if section == 6:
        paint(
            frame, plate("end", lang), 0, 258 + round(21 * (1 - smooth(t / 0.55))), smooth(t / 0.35)
        )
        paint(frame, credits(), 0, 954, 0.95 * smooth(t / 0.35))
    else:
        paint(frame, plate("mark", lang), 70, 40, 0.95)
    if section in (0, 1, 3):
        key = {0: "place", 1: "question", 3: "wall"}[section]
        a = fade if section != 1 else fade * smooth((3.65 - t) / 0.5)
        paint(frame, plate(key, lang), 90, 810 + round(28 * (1 - smooth(t / 0.49))), a)
        if section == 3:
            show_contact(frame, t, fade)
    if section == 2:
        for idx in (0, 1):
            panel = elevation_plate(lang, idx)
            reveal = t - idx * 2.28
            if reveal < 0:
                continue
            # Draw the sampled profile left to right, then hold for reading.
            part = panel.copy()
            part[59:238, round(680 * smooth(reveal / 1.28)) :, 3] = 0
            paint(frame, part, 79, 536, fade * smooth(reveal / 0.4))
    if i >= 884:
        frame = cv2.convertScaleAbs(frame, alpha=smooth((899 - i) / 15))
    return frame


def compose(lang, stills=False, music=None):
    cv2.setNumThreads(3)
    dest = OUT / f"Atlas-GL-{lang.upper()}.mp4"
    if music and not music.is_file():
        raise FileNotFoundError(music)
    if not stills:
        if dest.exists():
            raise FileExistsError(dest)
        if not music and not (OUT / "score.wav").exists():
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
            str(music or OUT / "score.wav"),
            "-af",
            "atrim=duration=30,apad=whole_dur=30" if music else "volume=-2.6dB",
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
            + ("Зачем делать крюк в 2 км?" if lang == "ru" else "Why take a 2 km detour?"),
            "-metadata",
            "comment=" + CREDIT + " " + ASSET,
            str(tmp),
        ]
        enc = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        for section, (name, start, stop, offset) in enumerate(CUTS):
            print(lang, name, flush=True)
            cap = cv2.VideoCapture(str(OUT / (name + "-reel.mp4")))
            if not cap.isOpened():
                raise RuntimeError("Render " + name + " with --name " + name + "-reel first.")
            if offset:
                cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            for i in range(start, stop):
                if stills and i not in STILLS:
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
    ap.add_argument("--music", type=Path, help="Use a cleared 30-second stereo track")
    args = ap.parse_args()
    compose(args.lang, args.stills, args.music)
