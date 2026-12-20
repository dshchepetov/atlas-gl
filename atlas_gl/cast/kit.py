"""Build independent animated avatars from the two bundled glTF 2.0 skins."""

import copy
import json
import re
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
BASES = ("Cat", "Human")
PROFILES = {
    "Cat": {
        "body_width": (0.85, 1.14),
        "head_width": (0.90, 1.10),
        "ears": (0.80, 1.22),
    },
    "Human": {"build": (0.90, 1.10), "head_width": (0.93, 1.07)},
}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def number(x, lo, hi):
    if type(x) not in (int, float) or not lo <= x <= hi:
        raise ValueError(f"Expected a number in [{lo}, {hi}], got {x!r}")
    return x


def keys(row, allowed):
    if not isinstance(row, dict) or not set(row) <= set(allowed):
        raise ValueError(f"Expected fields from {sorted(allowed)}, got {row!r}")


def colour(value):
    if not isinstance(value, str) or not re.fullmatch("#[0-9a-fA-F]{6}", value):
        raise ValueError(f"Expected #RRGGBB, got {value!r}")
    c = np.array(list(bytes.fromhex(value[1:]))) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist() + [
        1.0
    ]


def smooth(a, b, v):
    x = np.clip((v - a) / (b - a), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def deform(base, points, params):
    """Continuous bind-space warp. Keep the four contact patches and floor height fixed."""
    p = points.copy()
    x, y, z = points.T
    if base == "Cat":
        face = smooth(0.04, 0.142, z) * smooth(0.134, 0.21, y)
        body = smooth(0.05, 0.17, y) * (
            1 - smooth(0.184, 0.265, y) * smooth(0.00, 0.121, z)
        )
        p[:, 0] = x * (
            1
            + body * (params.get("body_width", 1) - 1) * (1 - face)
            + face * (params.get("head_width", 1) - 1)
        )
        p[:, 1] += (
            np.maximum(0, y - 0.332)
            * smooth(0.042, 0.083, np.abs(x))
            * (params.get("ears", 1) - 1)
        )
    else:
        head = smooth(0.875, 0.945, y)
        p[:, 0] = x * (
            1
            + (params.get("head_width", 1) - 1) * head
            + (params.get("build", 1) - 1) * smooth(0.22, 0.48, y) * (1 - head)
        )
    return p


def normals(v, idx):
    tri = idx.reshape(-1, 3)
    a, b, c = v[tri].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for i in tri.T:
        np.add.at(n, i, face)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-14)


class Model:
    """Packed, single-skin Atlas assets only. Preserve animation buffers on export."""

    def __init__(self, base, source=None):
        if base not in BASES:
            raise ValueError(f"Unknown rig {base!r}")
        self.base = base
        raw = (source or HERE / (base + ".glb")).read_bytes()
        magic, version, length, n, chunk = struct.unpack_from("<4sIII4s", raw)
        if (magic, version, length, chunk) != (b"glTF", 2, len(raw), b"JSON"):
            raise ValueError("Invalid GLB header")
        self.doc = json.loads(raw[20 : 20 + n])
        size, kind = struct.unpack_from("<I4s", raw, 20 + n)
        if kind != b"BIN\0" or size != len(raw) - 28 - n:
            raise ValueError("Invalid GLB data")
        self.buf = bytearray(raw[28 + n :])
        self.mesh = self.doc["meshes"][0]
        self.parts = self.mesh["primitives"]
        self.materials = {m["name"]: m for m in self.doc["materials"]}
        skin = self.doc["skins"][0]
        self.joints = [self.doc["nodes"][i]["name"] for i in skin["joints"]]
        self.clips = {c["name"]: c for c in self.doc["animations"]}
        self.actions = self.doc["asset"]["extras"]["actions"]

    def get(self, k):
        a = self.doc["accessors"][k]
        view = self.doc["bufferViews"][a["bufferView"]]
        dt = {5126: "<f4", 5123: "<u2"}[a["componentType"]]
        return np.ndarray(
            (a["count"], WIDTHS[a["type"]]),
            dtype=dt,
            buffer=self.buf,
            offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
        )

    def bounds(self, k):
        a = self.doc["accessors"][k]
        a.update(
            min=self.get(k).min(axis=0).tolist(), max=self.get(k).max(axis=0).tolist()
        )

    def append(self, arr, kind, integer=False, index=False):
        data = np.asarray(arr, dtype="<u2" if integer else "<f4").tobytes()
        views = self.doc["bufferViews"]
        views.append(
            dict(
                buffer=0,
                byteOffset=len(self.buf),
                byteLength=len(data),
                target=34963 if index else 34962,
            )
        )
        # Allocate a new buffer if an earlier numpy view is still alive.
        self.buf = self.buf + data + bytes(-len(data) % 4)
        accessor = dict(
            bufferView=len(views) - 1,
            componentType=5123 if integer else 5126,
            count=len(arr),
            type=kind,
        )
        self.doc["accessors"].append(accessor)
        return len(self.doc["accessors"]) - 1

    def sculpt(self, params):
        keys(params, PROFILES[self.base])
        for key, x in params.items():
            number(x, *PROFILES[self.base][key])
        if not params:
            return
        changed = set()
        for part in self.parts:
            attrs = part["attributes"]
            p = self.get(attrs["POSITION"])
            v = deform(self.base, p, params)
            for target in part.get("targets", []):
                idx = target["POSITION"]
                if idx in changed:
                    continue
                delta = self.get(idx)
                if np.any(delta):
                    delta[:] = deform(self.base, p + delta, params) - v
                    self.bounds(idx)
                changed.add(idx)
            n = self.get(attrs["NORMAL"])
            updated = normals(v, self.get(part["indices"]))
            updated *= np.where(
                np.sum(n * updated, axis=1, keepdims=True) < 0, -1.0, 1.0
            )
            valid = np.linalg.norm(updated, axis=1) > 0.5
            n[valid] = updated[valid]
            p[:] = v
            self.bounds(attrs["POSITION"])

    def layer(self, item, shape):
        """A closed elliptical section swept around a named bone in rest coordinates."""
        keys(item, {"name", "bone", "color", "center", "rings"})
        name = item["name"]
        if (
            not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,40}", name)
            or name in self.materials
        ):
            raise ValueError("Use a unique layer name")
        bone = self.joints.index(item["bone"])
        center = np.asarray(item.get("center", [0, 0, 0]), float)
        rows = np.asarray(item["rings"], float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or not 3 <= len(rows) <= 128
            or center.shape != (3,)
            or not np.isfinite(rows).all()
            or not np.isfinite(center).all()
            or np.any(rows[:, 1:] <= 0)
            or np.abs(rows).max() > 3
            or np.abs(center).max() > 3
        ):
            raise ValueError("Use 3 to 128 rings [y, radius_x, radius_z] in metres")
        count = 48
        y, x, z = rows.T
        t = np.arange(count) * 2 * np.pi / count
        coords = np.stack(
            np.broadcast_arrays(
                x[:, None] * np.cos(t), y[:, None], z[:, None] * np.sin(t)
            ),
            axis=2,
        )
        v = deform(self.base, coords.reshape(-1, 3) + center, shape)
        a = np.arange(len(v)).reshape(-1, count)
        b = np.roll(a, -1, axis=1)
        c, d = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
        tri = np.stack([a, c, b, b, c, d], axis=2).reshape(-1, 3)
        joint = np.zeros((len(v), 4), dtype=np.uint16)
        joint[:, 0] = bone
        weights = np.zeros_like(joint, dtype=float)
        weights[:, 0] = 1.0
        attrs = dict(
            POSITION=self.append(v, "VEC3"),
            NORMAL=self.append(normals(v, tri), "VEC3"),
            JOINTS_0=self.append(joint, "VEC4", True),
            WEIGHTS_0=self.append(weights, "VEC4"),
        )
        self.bounds(attrs["POSITION"])
        part = dict(
            attributes=attrs,
            indices=self.append(tri.ravel(), "SCALAR", True, True),
            material=len(self.materials),
        )
        if self.mesh.get("weights"):
            zero = self.append(np.zeros_like(v), "VEC3")
            self.bounds(zero)
            part["targets"] = [{"POSITION": zero} for _ in self.mesh["weights"]]
        mat = dict(
            name=name,
            doubleSided=True,
            pbrMetallicRoughness=dict(
                baseColorFactor=colour(item["color"]),
                metallicFactor=0,
                roughnessFactor=0.93,
            ),
        )
        self.doc["materials"].append(mat)
        self.materials[name] = mat
        self.parts.append(part)

    def style(self, look):
        keys(look, {"shape", "colors", "layers"})
        shape = look.get("shape", {})
        self.sculpt(shape)
        for layer in look.get("layers", []):
            self.layer(layer, shape)
        for key, value in look.get("colors", {}).items():
            if key not in self.materials:
                raise ValueError(f"Unknown {self.base} material {key}")
            self.materials[key]["pbrMetallicRoughness"]["baseColorFactor"] = colour(
                value
            )
        return self

    def save(self, path):
        self.doc["buffers"][0]["byteLength"] = len(self.buf)
        text = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode()
        text += b" " * (-len(text) % 4)
        with path.open("xb") as out:
            out.write(
                struct.pack(
                    "<4sIII4s",
                    b"glTF",
                    2,
                    28 + len(text) + len(self.buf),
                    len(text),
                    b"JSON",
                )
            )
            out.write(text)
            out.write(struct.pack("<I4s", len(self.buf), b"BIN\0"))
            out.write(self.buf)

    def pose(self, clip, time):
        """Sample local channels in seconds, then compose hierarchy and inverse bind."""
        action = self.clips[clip]
        samplers = action["samplers"]
        nodes = self.doc["nodes"]
        xyz = np.array([node.get("translation", [0, 0, 0]) for node in nodes], float)
        rot = np.array([node.get("rotation", [0, 0, 0, 1]) for node in nodes], float)
        scale = np.array([node.get("scale", [1, 1, 1]) for node in nodes], float)
        arrays = {"translation": xyz, "rotation": rot, "scale": scale}
        morph = np.array(self.mesh.get("weights", []), float)
        times = {}
        for channel in action["channels"]:
            target = channel["target"]
            path = target["path"]
            sampler = samplers[channel["sampler"]]
            k = sampler["input"]
            if k not in times:
                ticks = self.get(k).ravel()
                duration = float(ticks[-1])
                now = (
                    time % duration
                    if self.actions[clip]["loop"]
                    else min(duration, max(0.0, time))
                )
                j = min(len(ticks) - 1, max(1, int(np.searchsorted(ticks, now))))
                times[k] = (
                    len(ticks),
                    j,
                    (now - ticks[j - 1]) / (ticks[j] - ticks[j - 1]),
                )
            count, j, t = times[k]
            data = self.get(sampler["output"]).reshape(count, -1)
            lo, hi = data[j - 1], data[j]
            if path == "rotation" and np.dot(lo, hi) < 0:
                hi = -hi
            value = lo + (hi - lo) * t
            if path == "weights":
                morph = value
            else:
                arrays[path][target["node"]] = value
        m = np.tile(np.eye(4), (len(nodes), 1, 1))
        m[:, :3, 3] = xyz
        m[:, :3, :3] = Rotation.from_quat(rot).as_matrix() * scale[:, None, :]

        def compose(i):
            for j in nodes[i].get("children", []):
                m[j] = m[i] @ m[j]
                compose(j)

        for root in self.doc["scenes"][0]["nodes"]:
            compose(root)
        skin = self.doc["skins"][0]
        inv = self.get(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        return m[skin["joints"]] @ inv, morph


def profiles(spec):
    """A variant inherits the look and wardrobe, never the pose or timeline."""
    keys(spec, {"profiles", "actors", "height", "duration", "center"})
    pending = dict(spec["profiles"])
    done = {}
    while pending:
        for name, row in list(pending.items()):
            if not re.fullmatch("[a-z][a-z0-9_-]{0,39}", name):
                raise ValueError("Invalid profile name")
            keys(row, {"base", "extends", "shape", "colors", "layers"})
            if ("base" in row) == ("extends" in row):
                raise ValueError("Specify base or extends")
            if "extends" in row and row["extends"] not in done:
                continue
            result = copy.deepcopy(
                done.get(
                    row.get("extends"),
                    {"base": row.get("base"), "colors": {}, "shape": {}, "layers": []},
                )
            )
            for key in ("colors", "shape"):
                result[key].update(row.get(key, {}))
            if "layers" in row:
                result["layers"] = row["layers"]
            done[name] = result
            del pending[name]
            break
        else:
            raise ValueError("Missing or cyclic parent in profiles")
    return done


def build(spec):
    result = {}
    for name, row in profiles(spec).items():
        result[name] = Model(row.pop("base")).style(row)
    if not result:
        raise ValueError("No profiles")
    for actor in spec.get("actors", []):
        keys(
            actor,
            {
                "profile",
                "action",
                "x",
                "y",
                "z",
                "yaw",
                "size",
                "offset",
                "speed",
                "travel",
            },
        )
        model = result[actor["profile"]]
        if actor["action"] not in model.actions:
            raise ValueError(f"Unknown action {actor['action']}")
        for key in ["x", "z", "y", "yaw", "offset"]:
            number(actor.get(key, 0), -360, 360)
        for key in ["size", "speed"]:
            number(actor.get(key, 1), 0.01, 30)
        if type(actor.get("travel", False)) is not bool:
            raise ValueError("travel must be true or false")
    return result
