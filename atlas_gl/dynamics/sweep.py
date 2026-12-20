"""Audit moving hand solids against a finite prop and tabletop, in world units."""

import sys

import numpy as np

if __name__ == "__main__":
    from runtime import HERE

    sys.path.insert(0, str(HERE.parent / "normal"))
import handling
import hands
import stage
import wardrobe


def parts(h):
    s = stage.Stage()
    wardrobe.sleeve(s, h)
    vertices = s.vertices if h.get("rig") and h["rig"].top != "tee" else s.vertices[:2]
    yield "arm", np.concatenate([v[:, :3] for v in vertices])
    for i in range(-1, 5):
        s = stage.Stage()
        s.transform(h["w"], h["basis"])
        if i < 0:
            hands.palm(s, h)
        else:
            hands.digit(s, h["paths"][i], i, "carry" if h.get("wrap") else None)
        yield "palm" if i < 0 else str(i), s.vertices[0][:, :3]


def measures(p):
    move, c, R = p["item"]
    obj = move.solid
    for m, h in p["hands"].items():
        for label, v in parts(h):
            local = (v - c) @ R
            gap = np.maximum(handling.distance(local, *obj.dims), np.abs(local[:, 1]) - obj.h)
            plane = np.maximum(move.table - v[:, 1], move.back_edge - v[:, 2])
            yield m, label, gap.min(), plane.min(), h.get("attached", False)


def validate(take, fps):
    closest = table = float("inf")
    pad = 0.0
    dual = 0
    for i in range(round(take.duration * fps) + 1):
        p = take.pose(i / fps)
        dual += all(h.get("attached", False) for h in p["hands"].values())
        for side, label, gap, plane, hold in measures(p):
            if not np.isfinite([gap, plane]).all() or min(gap, plane) < -0.05:
                raise ValueError(
                    f"Object or table intersection at {i}, side {side}, {label}: {gap}, {plane}"
                )
            closest = min(closest, float(gap))
            table = min(table, float(plane))
            if hold and label.isdecimal():
                pad = max(pad, float(gap))
    if not 0 < pad < 4.0:
        raise ValueError(f"Incomplete grip: {pad}")
    return dict(
        prop_gap=round(closest, 3),
        table_gap=round(table, 3),
        max_pad=round(pad, 3),
        shared_samples=dual,
    )
