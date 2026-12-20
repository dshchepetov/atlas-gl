"""Audit the local geometry in a rigidly attached grasp, using MuJoCo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "normal"))
from functools import lru_cache

import hands
import numpy as np
import stage


def metres(x):
    return " ".join(map(str, np.asarray(x) / 1000))


@lru_cache(maxsize=2)
def contact_model(prop):
    import mujoco as mj

    if prop == "phone":
        shapes = (
            f'<geom type="box" pos="{metres(hands.CASE_CENTER)}" size="{metres(hands.CASE_HALF)}"/>'
        )
    elif prop == "mug":
        s = stage.Stage()
        hands.draw_prop(s, prop)
        # Extract the curved grip directly from the rendered tube.
        rail = s.vertices[0][:, :3].reshape(-1, 16, 3)[6:-6].mean(1)
        shapes = "".join(
            f'<geom type="capsule" fromto="{metres(a)} {metres(b)}" size="{hands.RAIL * 0.001}"/>'
            for a, b in zip(rail, rail[1:])
        )
    else:
        raise ValueError("Unregistered prop")
    xml = f'<mujoco><worldbody>{shapes}<body mocap="true"><geom type="sphere" size=".0001"/></body></worldbody></mujoco>'
    return mj.MjModel.from_xml_string(xml)


def gaps(prop, paths):
    import mujoco as mj

    model = contact_model(prop)
    data = mj.MjData(model)
    result = []
    for i, path in enumerate(paths):
        s = stage.Stage()
        hands.digit(s, path, i, prop)
        rings = s.vertices[0][:, :3].reshape(-1, 24, 3)[6:-6]
        centers = rings.mean(axis=1)
        # A sphere around each cross-section is conservative at oblique angles.
        radius = np.linalg.norm(rings - centers[:, None], axis=-1).max(axis=1)
        sampled = []
        for v, r in zip(centers, radius):
            data.mocap_pos[0] = v * 0.001
            mj.mj_forward(model, data)
            gap = (
                min(
                    mj.mj_geomDistance(model, data, j, model.ngeom - 1, 0.25, None)
                    for j in range(model.ngeom - 1)
                )
                * 1000
                + 0.1
            )
            sampled.append((gap - r, gap))
        result.append(np.min(sampled, axis=0))
    return np.array(result)


def inspect(prop, paths):
    scan = gaps(prop, paths)
    if not (
        scan.shape == (5, 2)
        and np.isfinite(scan).all()
        and (scan[:, 1] > 0).all()
        and scan[:, 0].min() >= -0.06
        and scan[:, 0].max() < 4.0
    ):
        raise ValueError(f"{prop} missed contact or pierced the grip: {scan.tolist()}")
    return scan[:, 0].round(3).tolist()


if __name__ == "__main__":
    for prop in ("phone", "mug"):
        print(prop, inspect(prop, hands.fingers(hands.GRIP[prop], prop)))
