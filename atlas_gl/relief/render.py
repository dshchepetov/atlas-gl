"""Relief maps. One scene file in, stills or a video out. See docs/RELIEF.md.

  python atlas.py relief examples/relief/egypt.json --check
  python atlas.py relief examples/relief/egypt.json --frame 2 5.5
  python atlas.py relief examples/relief/egypt.json

The picture is drawn by WebGL 2 in a headless Chrome, Edge or Chromium. FFmpeg writes the video.
"""

import argparse
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import scene as sc
from geo import GEO, ROOT

HOME = Path(__file__).resolve().parent
OUT = ROOT / "output"
CODE = ("render.py", "scene.py", "geo.py", "looks.json", "web/index.html", "web/engine.js")
CODE += ("web/glsl.js", "web/shot.js", "web/notes.js")
TYPES = {".html": "text/html", ".js": "text/javascript", ".json": "application/json"}
TYPES |= {".png": "image/png", ".woff2": "font/woff2"}


class Pages(http.server.BaseHTTPRequestHandler):
    """Serves the page, the fonts and one compiled scene to the local browser. Nothing else."""

    def __init__(self, scene, *args):
        self.places = {"scene": scene, "fonts": HOME / "fonts"}
        super().__init__(*args)

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        folder = self.places.get(parts[0], HOME / "web")
        path = folder / (parts[-1] or "index.html")
        kind = TYPES.get(path.suffix)
        if len(parts) > 2 or not kind or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def browser(play, choice):
    """The installed Chrome or Edge first, because it draws on the video card."""
    args = ["--ignore-gpu-blocklist", "--enable-gpu", "--hide-scrollbars"]
    if sys.platform == "win32":
        args.append("--use-angle=d3d11")
    problems = []
    for channel in [choice] if choice else ["chrome", "msedge", None]:
        try:
            return play.chromium.launch(channel=channel, headless=True, args=args)
        except Exception as error:  # Playwright raises its own class for a missing browser
            problems.append(f"{channel or 'chromium'}: {str(error).splitlines()[0]}")
    raise ValueError(
        "Relief: no browser started. Install Chrome or run `python -m playwright install chromium`\n"
        + "\n".join(problems)
    )


def encoder(path, fps, crf):
    if not shutil.which("ffmpeg"):
        raise ValueError("Relief: put FFmpeg with libx264 on PATH, or use --frame for stills")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps)]
    command += [
        "-c:v",
        "mjpeg",
        "-i",
        "-",
        "-vf",
        "scale=in_color_matrix=bt601:in_range=pc:out_color_matrix=bt709:out_range=tv",
    ]
    command += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    command += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    return subprocess.Popen(command + ["-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def report(name, notes):
    for text in notes["errors"]:
        print(f"{name}: ERROR {text}")
    for text in notes["warnings"]:
        print(f"{name}: note {text}")
    return bool(notes["errors"])


def geography():
    """Coastlines, lakes and rivers of the whole world, downloaded once."""
    if not all(
        (GEO / "ne" / f"ne_10m_{t}.geojson").is_file()
        for t in ("land", "lakes", "rivers_lake_centerlines")
    ):
        subprocess.run([sys.executable, str(ROOT / "atlas.py"), "fetch-vectors"], check=True)


def main():
    parser = argparse.ArgumentParser(
        prog="atlas.py relief",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("scene", type=Path)
    parser.add_argument("--check", action="store_true", help="Check routes and names, draw nothing")
    parser.add_argument("--frame", nargs="+", type=float, help="PNG stills at these seconds")
    parser.add_argument("--material", choices=sc.MATERIALS, help="Try another look")
    parser.add_argument("--name", help="File stem in output/")
    parser.add_argument("--samples", type=int, default=160, help="Passes per frame, 160 by default")
    parser.add_argument("--draft", action="store_true", help="24 passes, for judging the movement")
    parser.add_argument("--crf", type=int, default=14)
    parser.add_argument("--browser", choices=("chrome", "msedge", "chromium"))
    args = parser.parse_args()
    path = args.scene.resolve()
    sc.need(path.is_relative_to(ROOT) and path.is_file(), "choose a scene JSON inside the checkout")
    name = args.name or path.stem + (f"-{args.material}" if args.material else "") + (
        "-draft" if args.draft else ""
    )
    sc.need(re.fullmatch(r"[\w.-]+", name) and name.strip("."), "the name is a plain file stem")
    samples = 24 if args.draft else args.samples
    sc.need(1 <= samples <= 1024, "1 to 1024 passes")
    video, receipt_path = OUT / f"{name}.mp4", OUT / f"{name}.atlas.json"
    if not args.check and not args.frame:
        sc.need(not video.exists(), f"output/{name}.mp4 exists. Choose a new --name")
        sc.need(
            shutil.which("ffmpeg"), "put FFmpeg with libx264 on PATH, or use --frame for stills"
        )
    geography()
    if args.check:
        _, _, notes = sc.compile_scene(path, material=args.material)
        bad = report(path.stem, notes)
        print(path.stem, "is not ready" if bad else "is ready")
        return int(bad)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise ValueError(
            "Relief: install the browser driver first, `python -m pip install -r requirements-relief.txt`"
        )
    OUT.mkdir(exist_ok=True)
    (ROOT / "cache").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="relief-", dir=ROOT / "cache") as folder:
        folder = Path(folder)
        spec, receipt, notes = sc.compile_scene(
            path, folder, samples=samples, material=args.material
        )
        bad = report(path.stem, notes)
        sc.need(
            args.frame or not bad, "repair the scene first. Stills with --frame show the problem"
        )
        (folder / "files.json").write_text(json.dumps(sorted(p.stem for p in folder.glob("*.png"))))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Pages, folder))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as play:
                chrome = browser(play, None if args.browser == "chromium" else args.browser)
                page = chrome.new_page(
                    viewport=dict(zip(("width", "height"), spec["size"])), device_scale_factor=1
                )
                page.set_default_timeout(600_000)
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.wait_for_function("window.ready")
                card = page.evaluate("load()")
                print(card)
                if re.search("swiftshader|llvmpipe|basic render", card, re.I):
                    print(
                        "This is a software renderer. Expect minutes per frame. Use --draft or fewer --samples"
                    )
                frames, fps = round(spec["seconds"] * spec["fps"]), spec["fps"]
                if args.frame:
                    for t in args.frame:
                        sc.need(0 <= t <= spec["seconds"], f"{t} s lies outside the shot")
                        page.evaluate(
                            "([t, n]) => draw(t, n)", [min(t, (frames - 1) / fps), samples]
                        )
                        page.screenshot(path=str(OUT / f"{name}-{t:g}.png"))
                        print(f"output/{name}-{t:g}.png", flush=True)
                    return 0
                began = time.time()
                part = OUT / f"{name}.part.mp4"
                pipe = encoder(part, fps, args.crf)
                try:
                    for k in range(frames):
                        page.evaluate("([t, n]) => draw(t, n)", [k / fps, samples])
                        pipe.stdin.write(page.screenshot(type="jpeg", quality=100))
                        if k % fps == fps - 1 or k == frames - 1:
                            print(
                                f"{k + 1}/{frames} frames, {(k + 1) / (time.time() - began):.2f} per second",
                                flush=True,
                            )
                finally:
                    pipe.stdin.close()
                    code = pipe.wait()
                sc.need(code == 0, "FFmpeg could not write the video")
                os.replace(part, video)
        finally:
            server.shutdown()
            server.server_close()
        info = dict(
            version=1, engine="atlas_relief", gpu=card, sha256=sc.digest(video), resolution=spec["size"],
            fps=fps, frames=frames, samples=samples, encoding=dict(codec="h264", crf=args.crf),
            seconds_of_rendering=round(time.time() - began, 1), **receipt,
            code={n: hashlib.sha256((HOME / n).read_bytes()).hexdigest() for n in CODE},
        )  # fmt: skip
        receipt_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"output/{name}.mp4")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as error:
        sys.exit(str(error))
