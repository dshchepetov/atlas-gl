"""Procedural rig for the human performer."""

import argparse
import json
import struct
import zlib

from boris_model import Export, local, normals, np, palette, sha, work
from cat_motion import binary
from dad_motion import BONES, CLIPS, INDEX, KNEEL, LEGACY, PIVOT, RIG, STRIDE, pose
from dad_sculpt import ARM, SWATCH, M, features, garments, post, profile, sleeve_axis, torso
from runtime import require

PANELS = ("Drape", "Sleeve_L", "Sleeve_R")


def plaid():
    # A seamless woven check in linear UV space for the shirt and turned cuffs.
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    n = 256
    y, x = np.mgrid[:n, :n]

    def band(u):
        return np.clip(0.064 * n - abs(u - n / 2.0), 0.0, 1.0)

    dye = 0.60 * (band(x) + band(y)) - 0.46 * band(x) * band(y)
    tint = 1.0 - dye[:, :, None] * [0.31, 0.61, 0.58]
    tint *= (1.0 - 0.016 * (np.cos(x * np.pi / 2) + np.cos(y * np.pi / 2)))[:, :, None]
    data = np.uint8(np.clip(tint * 255.0, 0, 255))
    raw = b"".join(b"\0" + row.tobytes() for row in data)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def texcoord(p):
    x, y, z = p.T
    arm = abs(x) > 54.0
    a = np.arctan2(x - np.sign(x) * sleeve_axis(1, y), z)
    return np.column_stack(
        (
            np.where(arm, a * 8 / (2 * np.pi), x / 22),
            np.where(arm, y / 24.5, (y + 0.6 * abs(x)) / 20.0),
        )
    )


def parts(prop=False):
    for name, (p, t), skin in post() if prop else (*features(), *garments()):
        weights = np.zeros((len(p), len(RIG)))
        if isinstance(skin, str):
            weights[:, INDEX[skin]] = 1
        else:
            for k, value in skin.items():
                weights[:, INDEX[k]] = value
        require(
            np.isfinite(p).all() and np.allclose(weights.sum(1), 1) and weights.min() > -1.0e-7,
            name,
        )
        j = np.argsort(-weights, axis=1)[:, :4]
        packed = np.take_along_axis(weights, j, axis=1).clip(0, 1)
        yield name, p * M, t, j, packed / packed.sum(1, keepdims=True)


def flatten(sections):
    offsets = np.cumsum([0] + [len(q[0]) for q in sections])
    return (
        np.vstack([q[0] for q in sections]),
        np.vstack([q[1] + offset for offset, q in zip(offsets, sections)]),
        np.vstack([q[2] for q in sections]),
        np.vstack([q[3] for q in sections]),
    )


def support(p, j, w, mat):
    q = np.column_stack((p, np.ones(len(p))))
    total = np.zeros((len(mat), len(p)))
    for k in np.unique(j):
        weight = (w * (j == k)).sum(1)
        if weight.any():
            total += mat[:, k, 1] @ (q * weight[:, None]).T
    return total.min(1)


class DadRig(Export):
    def __init__(self):
        self.payload = bytearray()
        self.catalog = {
            key: dict(
                frames=n, loop=loop, description=note, forward_metres=STRIDE if key == "walk" else 0
            )
            for key, (n, loop, note) in CLIPS.items()
        }
        count = len(RIG)
        nodes = []
        for i, k in enumerate(BONES):
            parent = RIG[k][0]
            offset = PIVOT[i] - (PIVOT[INDEX[parent]] if parent else np.zeros(3))
            child = [INDEX[n] for n, (par, _) in RIG.items() if par == k]
            nodes.append(
                dict(name=k, translation=offset.tolist(), **(dict(children=child) if child else {}))
            )
        nodes.extend([dict(name="Dad", skin=0, mesh=0), dict(name="DadRig", children=[0])])
        self.model = dict(
            asset=dict(
                version="2.0",
                generator="Atlas GL / Dad",
                extras=dict(surface="dad-v2", actions=self.catalog),
            ),
            scene=0,
            scenes=[dict(nodes=[count, count + 1], name="Dad")],
            nodes=nodes,
            skins=[dict(name="DadRig", skeleton=0, joints=list(range(count)))],
            meshes=[dict(name="Dad", primitives=[])],
            animations=[],
            materials=[],
            bufferViews=[],
            accessors=[],
        )
        self.ib = np.tile(np.eye(4), (count, 1, 1))
        self.ib[:, :3, 3] = -PIVOT
        self.model["skins"][0]["inverseBindMatrices"] = self.store(
            self.ib.transpose(0, 2, 1), "MAT4"
        )
        self.lower = []

    def shape(self):
        image = plaid()
        index = len(self.model["bufferViews"])
        self.model["bufferViews"].append(
            dict(buffer=0, byteOffset=len(self.payload), byteLength=len(image))
        )
        self.payload.extend(image)
        self.payload.extend(bytes(-len(self.payload) % 4))
        self.model.update(
            images=[dict(bufferView=index, mimeType="image/png")], textures=[dict(source=0)]
        )
        pieces = {}
        for name, p, t, j, w in parts():
            pieces.setdefault(name, []).append((p, t, j, w))
            if name in ("Pants", "Hem", "Slipper", "Sole", "Trim"):
                self.lower.append((p, j, w))
        self.lower = tuple(map(np.vstack, zip(*self.lower)))
        for color, sections in pieces.items():
            pos, tri, j, w = flatten(sections)
            normal = normals(pos, tri)
            require(len(pos) < 65535 and w.shape == (len(pos), 4), "Packing error")
            pigment = np.array(list(bytes.fromhex(SWATCH[color][0]))) / 255.0
            surface = dict(
                baseColorFactor=[*((pigment + 0.055) / 1.055) ** 2.4, 1.0],
                metallicFactor=0,
                roughnessFactor=0.94,
            )
            attrs = dict(
                POSITION=self.store(pos, "VEC3", target=34962),
                NORMAL=self.store(normal, "VEC3", target=34962),
                JOINTS_0=self.store(j, "VEC4", "<u2", 34962),
                WEIGHTS_0=self.store(w, "VEC4", target=34962),
            )
            if color in ("Check", "Cuff"):
                attrs["TEXCOORD_0"] = self.store(texcoord(pos / M), "VEC2", target=34962)
                surface.update(baseColorTexture=dict(index=0))
            slot = len(self.model["materials"])
            self.model["materials"].append(
                dict(name=color, doubleSided=True, pbrMetallicRoughness=surface)
            )
            self.model["meshes"][0]["primitives"].append(
                dict(
                    attributes=attrs,
                    indices=self.store(tri.ravel(), "SCALAR", "<u2", 34963),
                    material=slot,
                )
            )

    def action(self, name):
        times, c = pose(name)
        m = palette(self.model, c, self.ib)
        root = c[0, "translation"]
        p, j, w = self.lower
        select = (p[:, 1] < 0.175) if name not in KNEEL else np.ones(len(p), bool)
        root[:, 1] -= support(p[select], j[select], w[select], m)
        if CLIPS[name][1]:
            for values in c.values():
                values[-1] = values[0]
        return times, c

    def panels(self):
        # Rest panels lie on the middle of the vest and the outside of each
        # forearm. The boundary follows the pose while inner nodes can move.
        t, c = self.action("recoil")
        mats = palette(self.model, c, self.ib)
        xyz, normals, faces, pins = [], [], [], []
        for which, key in enumerate(PANELS):
            v, u = np.mgrid[-1:1:9j, -1:1:11j]
            if which == 0:
                x, y = u * 54, 268 + v * 26
                z = torso(x, y)
                p = np.stack((x, y, z), axis=-1)
                parent = "Chest"
            else:
                s = 1 if which == 1 else -1
                y = 255 + v * 21
                rx, rz, _ = np.moveaxis(profile(ARM)(y), -1, 0)
                p = np.stack(
                    (sleeve_axis(s, y) + s * rx * np.cos(u), y, -s * rz * np.sin(u)), axis=-1
                )
                parent = "Lower" + ("_L" if s > 0 else "_R")
            from dad_sculpt import surface, unit

            n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)).reshape(-1, 3))
            pos, tri = surface(p)
            a = mats[:, INDEX[parent]]
            xyz.append(
                np.einsum("nij,kj->nki", a[:, :3, :], np.column_stack((pos * M, np.ones(len(pos)))))
            )
            normals.append(n @ np.swapaxes(a[:, :3, :3], 1, 2))
            faces.append(tri + which * len(pos))
            pins.append(((abs(u) >= 0.99) | (abs(v) >= 0.99)).ravel())
        return dict(
            positions=np.concatenate(xyz, axis=1).astype("f"),
            normals=np.concatenate(normals, axis=1).astype("f"),
            faces=np.vstack(faces).astype("i"),
            pinned=np.hstack(pins),
            allowance=np.full(sum(map(len, pins)), 0.0035, "f"),
        )

    def performance(self, panels, sim):
        from scipy.ndimage import gaussian_filter1d

        with np.load(sim, allow_pickle=False) as data:
            delta = data["delta"]
            receipt = json.loads(str(data["report"]))
        require(
            receipt["source"] == sha(panels) and receipt["solver"] == "NeDO", "Stale garment solve"
        )
        with np.load(panels, allow_pickle=False) as data:
            for key, arr in self.panels().items():
                require(np.array_equal(arr, data[key]), "Changed panel " + key)
        self.model["asset"]["extras"]["cloth"] = receipt
        for key in CLIPS:
            t, c = self.action(key)
            if key == "recoil":
                m = palette(self.model, c, self.ib)
                grid = delta.reshape(len(t), 3, 9, 11, 3)
                for k, part in enumerate(PANELS):
                    motion = gaussian_filter1d(grid[:, k, 2:7, 3:8].mean((1, 2)), 0.85, axis=0)
                    parent = INDEX[RIG[part][0]]
                    c[INDEX[part], "translation"] += np.einsum(
                        "nji,nj->ni", m[:, parent, :3, :3], motion
                    )
            self.write_clip(key, t, c)


class Fabric:
    """Read standard mesh morphs once. Bind coordinates precede skinning."""

    def __init__(self, model, get):
        self.maps = {}
        self.curves = {}
        self.stride = model["asset"]["extras"]["actions"].get("walk", {}).get("forward_metres", 0.0)
        mesh = model["meshes"][0]
        if "weights" not in mesh:
            return
        rank = len(mesh["weights"])
        at = 0
        for q in mesh["primitives"]:
            count = len(get(q["attributes"]["POSITION"]))
            key = model["materials"][q["material"]]["name"]
            if key in ("Check", "Pants", "Vest"):
                self.maps[key] = (at, np.stack([get(ch["POSITION"]) for ch in q["targets"]]))
            at += count
        for entry in model["animations"]:
            (ch,) = [c for c in entry["channels"] if c["target"]["path"] == "weights"]
            stream = entry["samplers"][ch["sampler"]]
            self.curves[entry["name"]] = get(stream["output"]).reshape(-1, rank)

    def changes(self, name, i):
        for label, (start, basis) in self.maps.items():
            yield label, start, np.einsum("i,ijk->jk", self.curves[name][i], basis)


def load(path):
    model, get = binary(path)
    skin = model["skins"][0]
    expected = {"dad-v1": LEGACY, "dad-v2": BONES}.get(model["asset"]["extras"]["surface"])
    require([model["nodes"][i]["name"] for i in skin["joints"]] == expected, "Expected Dad")
    ib = get(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    actions = {}
    for entry in model["animations"]:
        c = {}
        for k in entry["channels"]:
            if k["target"]["path"] == "weights":
                continue
            a = entry["samplers"][k["sampler"]]
            c[k["target"]["node"], k["target"]["path"]] = get(a["output"]).astype(float)
        actions[entry["name"]] = palette(model, c, ib)
    return model, get, actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Three-patch NeDO test only. Use dad_tailor.py for full wardrobe exports."
    )
    parser.add_argument("folder", type=work)
    parser.add_argument("--panels", action="store_true")
    args = parser.parse_args()
    local()
    rig = DadRig()
    rig.shape()
    f = args.folder
    if args.panels:
        f.mkdir(parents=True, exist_ok=False)
        with (f / "panels.npz").open("xb") as file:
            np.savez_compressed(file, **rig.panels())
    else:
        rig.performance(f / "panels.npz", f / "nedo.npz")
        rig.save(f / "Dad.glb")
        with (f / "actions.json").open("x", encoding="utf-8") as file:
            json.dump(rig.catalog, file, indent=2)
        print(sha(f / "Dad.glb"))
