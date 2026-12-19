"""Measure two illustrative alignments on the supplied DEM, before relief exaggeration."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "atlas_gl"))
from common import even, getZ
from earth import Region


def profiles():
    scene = json.loads((ROOT / "examples/approach.json").read_text(encoding="utf-8"))
    area = Region(scene)
    height = area.grid()
    xy = area.xy(scene["layers"][0]["path"])
    road = even(xy, 540, 1.4)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(road, axis=0), axis=-1))]
    road = np.stack([np.interp(np.linspace(0, d[-1], len(d)), d, col) for col in road.T], axis=-1)
    chord = np.linspace(xy[0], xy[-1], len(d))
    distances = [
        np.linalg.norm(np.diff(q, axis=0), axis=-1).sum() * area.width / 3072 for q in (chord, road)
    ]
    return np.array([getZ(height, q) for q in (chord, road)]), distances


if __name__ == "__main__":
    data, km = profiles()
    for name, elev, distance in zip(["Direct", "Valley"], data, km):
        print(f"{name}   {distance:.2f} km   peak {elev.max():.1f} m")
