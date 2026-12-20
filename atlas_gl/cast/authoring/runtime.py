"""Local file and numerical helpers for the authoring examples."""

import hashlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CAT_JOINTS = 49


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def work(path):
    dest = Path(path).resolve()
    root = ROOT.parents[2] / "output"
    require(dest.is_relative_to(root) and dest != root, "Choose a path under output/")
    return dest


def local():
    # The authoring tools use local data and do not require a studio session.
    pass


def lease(label, gb):
    return nullcontext()


def batch(vertices, frames):
    # Evaluate packed GPU attributes in double precision, without a graphics context.
    pts = np.column_stack((vertices[:, :3], np.ones(len(vertices))))
    j, w = vertices[:, 6:10].astype(int), vertices[:, 10:14]
    result = np.zeros((len(frames), len(pts), 3))
    for k in range(4):
        for bone in np.unique(j[:, k]):
            pick = np.where((j[:, k] == bone) & (w[:, k] > 0))[0]
            if not len(pick):
                continue
            q = pts[pick] * w[pick, k, None]
            result[:, pick] += np.einsum("nak,bk->nba", frames[:, bone, :3, :], q)
    return result
