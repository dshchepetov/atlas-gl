"""Sample a portrait performance or a scientific illustration at one frame."""

import argparse
import json
from pathlib import Path

import actor
import ensemble
import experiment
import groom
import mechanisms
import sam
import science
import voice
from illustration import PaintedRenderer
from network import Network
from PIL import Image
from stage import Stage


def prepare(path, shot):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    fps = spec["fps"]
    takes = ensemble.performances(spec)
    row = next(q for q in spec["shots"] if q["id"] == shot) if shot else spec["shots"][0]
    duration = row["frames"] / fps
    ch = spec["channel"]
    key = row["scene"]
    if key == "cast":
        model = ensemble.Shot(row, takes, duration, spec["ensembles"], ch)
    elif key == "actor":
        model = actor.Shot(row, takes, duration, fps, ch)
    elif key == "science":
        model = science.Shot(row, duration)
    elif key == "network":
        model = Network(row, duration)
    elif key == "experiment":
        model = experiment.Shot(row, duration, ch)
    elif key == "sam":

        def transform(t):
            v = sam.performance(t, row.get("acting"))
            return v["head"], v["rotation"], 0.0

        springs = groom.Springs(transform, duration + row.get("offset", 0))

    def sample(i, stage):
        if not 0 <= i < row["frames"]:
            raise ValueError("Frame falls outside the shot")
        local = i / fps
        t = local + row.get("offset", 0)
        if key in ("cast", "actor", "experiment"):
            return model.sample(t, local, stage)[0]
        if key == "science":
            return model.sample(t, stage)
        if key == "network":
            return model.frame(t, stage)
        if key == "sam":
            pose = sam.performance(t, row.get("acting"))
            pose["hair"] = springs.at(t)
            if row.get("close"):
                stage.camera([540, 743], 1.34)
            sam.draw(stage, pose)
            return sam.landmarks(pose)
        kit = voice if key in ("paths", "record", "compare") else mechanisms
        kit.draw(stage, key, t)
        return kit.points(key, t)

    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--shot")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--still", type=Path)
    args = parser.parse_args()
    stage = Stage()
    points = prepare(args.scene, args.shot)(args.frame, stage)
    print(len(points), "tracked points")
    if args.still:
        if args.still.exists() or args.still.suffix != ".png":
            parser.error("Use a new PNG file")
        args.still.parent.mkdir(parents=True, exist_ok=True)
        renderer = PaintedRenderer()
        try:
            frame = renderer.draw(stage)
            Image.frombytes("RGB", (1080, 1920), frame).save(args.still)
        finally:
            renderer.close()
