"""Read the studio's pinned CC0 cat and sample its motion in glTF coordinates."""

import json
import struct

import numpy as np
from runtime import ROOT, require, sha
from scipy.spatial.transform import Rotation, Slerp

LIB = ROOT
SOURCE = LIB / "animal_cat.glb"
LICENSE = SOURCE.with_name("LICENSE.txt")
DIGEST = "326acc214d5f700940df3313647464a5a74356c96eb412d4c841de0e8cbb1d6e"


def donor():
    registry = json.loads((LIB / "sources.json").read_text(encoding="utf-8"))["vuena"]
    require(
        registry["license"] == "CC0-1.0"
        and registry["commercial"]
        and sha(LICENSE) == registry["evidence_sha256"]
        and sha(SOURCE) == registry["sha256"] == DIGEST,
        "Unverified cat motion source",
    )
    return binary(SOURCE)


def binary(path):
    buf = path.read_bytes()
    (length,) = struct.unpack_from("<I", buf, 12)
    model = json.loads(buf[20 : 20 + length])
    require(
        buf[:4] == b"glTF"
        and all("uri" not in o for o in model["buffers"] + model.get("images", [])),
        "Use the self-contained motion archive",
    )

    def data(i):
        item = model["accessors"][i]
        view = model["bufferViews"][item["bufferView"]]
        n = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)[item["type"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[item["componentType"]])
        require(
            view.get("byteStride", n * dtype.itemsize) == n * dtype.itemsize, "Use packed buffers"
        )
        offset = 28 + length + view.get("byteOffset", 0) + item.get("byteOffset", 0)
        return np.frombuffer(buf, dtype=dtype, count=n * item["count"], offset=offset).reshape(
            -1, n
        )

    return model, data


def clips(model, data, fps=30):
    expected = json.loads((LIB / "vuena.json").read_text(encoding="utf-8"))
    catalog = {row["clip"]: row for row in expected}
    extra = model["asset"].get("extras", {}).get("actions", {})
    if extra:
        require(
            model["asset"]["extras"].get("sourceSha256") == DIGEST and set(catalog) <= set(extra),
            "Missing base actions",
        )
        for key, spec in extra.items():
            if key not in catalog:
                catalog[key] = dict(end_frame=spec["frames"], fps=60)
    require(set(catalog) == {a["name"] for a in model["animations"]}, "Changed cat actions")
    for clip in model["animations"]:
        name = clip["name"]
        info = catalog[name]
        times = np.arange(round(info["end_frame"] * fps / info["fps"]) + 1) / fps
        channels = {}
        for c in clip["channels"]:
            key = c["target"]["path"]
            sampler = clip["samplers"][c["sampler"]]
            t = data(sampler["input"]).ravel().astype(float)
            values = data(sampler["output"]).astype(float)
            require(
                len(t) == len(values) and sampler["interpolation"] in ("STEP", "LINEAR"),
                "Motion format",
            )
            if sampler["interpolation"] == "STEP":
                curve = values[
                    np.clip(np.searchsorted(t, times + 1.0e-6, side="right") - 1, 0, len(t) - 1)
                ]
            elif key == "rotation":
                curve = Slerp(t, Rotation.from_quat(values))(times.clip(t[0], t[-1])).as_quat()
            else:
                curve = np.column_stack([np.interp(times, t, v) for v in values.T])
            channels[c["target"]["node"], key] = curve
        yield name, times, channels


def global_pose(model, channels):
    transforms = {}

    def visit(j, parent):
        node = model["nodes"][j]
        r = Rotation.from_quat(channels[j, "rotation"]).as_matrix()
        local = np.tile(np.eye(4), (len(r), 1, 1))
        local[:, :3, :3] = r * channels[j, "scale"][:, None]
        local[:, :3, 3] = channels[j, "translation"]
        m = parent @ local
        transforms[node["name"]] = m
        for child in node.get("children", []):
            visit(child, m)

    visit(model["skins"][0]["joints"][0], np.eye(4))
    require(len(transforms) == len(model["skins"][0]["joints"]), "Changed cat skeleton")
    return transforms


def samples():
    model, data = donor()
    return {name: global_pose(model, channels) for name, _, channels in clips(model, data)}


def joint(matrices, name, length=0.0):
    """Tip of a local +Y bone, expressed in world side, height and forward axes."""
    a = matrices[name]
    return a[:, :3, 3] + length * a[:, :3, 1]
