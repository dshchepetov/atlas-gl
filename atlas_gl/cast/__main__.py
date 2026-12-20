"""Build a cast, export GLBs and render the ensemble with Atlas GL."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: F401
from kit import BASES, Model, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, nargs="?", default=HERE / "duet.json")
    parser.add_argument(
        "--list",
        choices=BASES,
        help="Inspect the joints, materials and actions of a rig",
    )
    parser.add_argument(
        "--export", type=Path, help="New directory for all styled GLB files"
    )
    parser.add_argument("--still", type=Path, help="Write a PNG")
    parser.add_argument(
        "--time", type=float, default=0.4, help="Time for the still in seconds"
    )
    parser.add_argument("--movie", type=Path, help="Write an MP4 at 30 fps")
    parser.add_argument(
        "--width", type=int, choices=[640, 960, 1200, 1600, 1920], default=1200
    )
    args = parser.parse_args()
    if args.list:
        model = Model(args.list)
        print(
            json.dumps(
                dict(
                    joints=model.joints,
                    materials=list(model.materials),
                    actions=model.actions,
                ),
                indent=2,
            )
        )
        return
    spec = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    models = build(spec)
    for name, m in models.items():
        print(
            f"{name} | {m.base} | {len(m.joints)} joints | {len(m.clips)} actions | {len(m.materials)} materials"
        )
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for key, m in models.items():
            m.save(args.export / (key + ".glb"))
    for path, ext in [(args.still, ".png"), (args.movie, ".mp4")]:
        if not path:
            continue
        if path.suffix != ext or path.exists():
            parser.error("Choose a fresh " + ext + " path")
        path.parent.mkdir(parents=True, exist_ok=True)
        from stage import render

        render(spec, models, path, args.time, width=args.width)


if __name__ == "__main__":
    main()
