"""Atlas GL • render a route over a map, an elevation field or a model town."""

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "atlas_gl"
DEMOS = ("overview", "frontline", "terrain", "approach", "diorama", "gate", "flyover", "portrait")


def doctor():
    """Request the same hidden GLFW context used by the renderer."""
    sys.path.insert(0, str(ENGINE))
    import glkit as gl
    from PIL import ImageFont

    gl.W, gl.H = 1920, 1080
    gl.setup()
    try:
        g = gl.g
        print("OpenGL", g.glGetString(g.GL_VERSION).decode())
        if int(g.glGetIntegerv(g.GL_MAX_TEXTURE_SIZE)) < 8192:
            raise SystemExit("The town needs 8192 px shadow textures.")
        for path in (ROOT / "assets/fonts").glob("*.woff2"):
            ImageFont.truetype(str(path), 32)
    finally:
        gl.glfw.terminate()
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("FFmpeg missing. PNG preview still available.")
    if b"libx264 " not in subprocess.check_output([ff, "-hide_banner", "-encoders"]):
        raise SystemExit("Use an FFmpeg build with libx264.")
    print("FFmpeg with libx264 found. Ready.")


def fetch_vectors():
    """Only needed when rendering new regions using online elevation tiles."""
    base = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    folder = ROOT / "cache" / "geo" / "ne"
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("land", "lakes", "rivers_lake_centerlines"):
        dest = folder / f"ne_10m_{name}.geojson"
        if dest.exists():
            continue
        print("Downloading", dest.name, flush=True)
        with urllib.request.urlopen(base + dest.name, timeout=90) as r:
            data = r.read(64 * 1024 * 1024)
        if json.loads(data).get("type") != "FeatureCollection":
            raise SystemExit("Unexpected Natural Earth document")
        part = dest.with_suffix(".partial")
        part.write_bytes(data)
        part.replace(dest)


def main():
    if sys.argv[1:2] == ["cast"]:
        return subprocess.call([sys.executable, "-B", str(ENGINE / "cast"), *sys.argv[2:]])
    if sys.argv[1:2] == ["relief"]:
        return subprocess.call(
            [sys.executable, "-B", str(ENGINE / "relief/render.py"), *sys.argv[2:]]
        )
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cast", help="Build and render animated cats and people")
    commands.add_parser("relief", help="Render a map as carved relief, mosaic, parchment or print")
    commands.add_parser("doctor", help="Check the graphics context, font support and FFmpeg")
    commands.add_parser(
        "fetch-vectors", help="Download Natural Earth layers for custom online regions"
    )
    commands.add_parser("build", help="Force a rebuild of the example town")
    search = commands.add_parser("find", help="Find a registered site or the demo town")
    search.add_argument("query")
    search.add_argument("--year", type=int)
    for action, count in (("flight", 3), ("bind", 1)):
        p = commands.add_parser(
            action, help="Compile three camera shots" if count == 3 else "Bind a site revision"
        )
        p.add_argument("scenes", type=Path, nargs=count)
        p.add_argument("--out", type=Path, required=True, help="New directory inside output/")
    for cmd in ("demo", "render"):
        p = commands.add_parser(
            cmd, help="Render a bundled example" if cmd == "demo" else "Render a local JSON scene"
        )
        if cmd == "demo":
            p.add_argument("example", choices=DEMOS)
        else:
            p.add_argument("scene", type=Path)
        p.add_argument("--name", help="File stem in output/")
        p.add_argument("--draft", action="store_true", help="Native resolution, one exposure")
        p.add_argument("--frame", type=float, nargs="+", help="PNG previews at these seconds")
    args = parser.parse_args()
    if args.command == "doctor":
        return doctor()
    if args.command == "fetch-vectors":
        return fetch_vectors()
    py = [sys.executable, "-B"]
    village = py + [str(ROOT / "examples/village/build.py")]
    if args.command == "build":
        return subprocess.call(village + ["--force"])
    if args.command in ("find", "bind", "flight"):
        sys.path.insert(0, str(ENGINE))
        import direction

        if args.command == "find":
            print(
                json.dumps(
                    list(direction.find(args.query, args.year)), indent=2, ensure_ascii=False
                )
            )
            return
        if (
            args.command == "flight"
            and direction.read(args.scenes[-1].resolve()).get("world")
            == "examples/village/site.json"
        ):
            subprocess.run(village, check=True)
        return direction.compile_scenes(args.scenes, args.out)
    scene = (
        ROOT / "examples" / (args.example + ".json")
        if args.command == "demo"
        else args.scene.resolve()
    )
    if not scene.is_relative_to(ROOT) or not scene.is_file() or scene.suffix.lower() != ".json":
        parser.error("Choose a scene JSON inside the checkout.")
    spec = json.loads(scene.read_text(encoding="utf-8-sig"))
    name = args.name or scene.stem + ("-draft" if args.draft else "")
    if Path(name).name != name or name in ("", ".", "..") or ":" in name:
        parser.error("Invalid file stem")
    out = ROOT / "output"
    if not args.frame:
        if (out / (name + ".mp4")).exists():
            parser.error("Output exists. Choose a new --name.")
        if not shutil.which("ffmpeg"):
            parser.error("Install FFmpeg or use --frame for PNG previews.")
    if spec.get("world") == "examples/village/site.json":
        subprocess.run(village, check=True)
    command = py + [
        str(ENGINE / "render.py"),
        "--scene",
        str(scene),
        "--out",
        str(out),
        "--name",
        name,
    ]
    if args.draft:
        command.append("--draft")
    if args.frame:
        command += ["--frame", *map(str, args.frame)]
    code = subprocess.call(command)
    if not code:
        print("Saved to", out)
    return code


if __name__ == "__main__":
    sys.exit(main())
