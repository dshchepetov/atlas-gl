"""Build the editable Boris cat from the licensed, local Vuena GLB, without touching release assets."""

import argparse
import copy
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent

import numpy as np
from cat_motion import DIGEST, clips, donor, global_pose
from cat_sculpt import PALETTE, PIVOTS, character, normals
from runtime import local, sha, work
from scipy.spatial.transform import Rotation


class Export:
    def __init__(self, src, legacy=False):
        self.legacy = legacy
        self.payload = bytearray()
        self.model = dict(
            asset=dict(
                version="2.0",
                generator="Atlas GL / Boris",
                extras=dict(
                    base="Vuena animal_cat CC0-1.0",
                    sourceSha256=DIGEST,
                    url="https://github.com/Vuena/free-low-poly-animals-cc0",
                ),
            ),
            scene=0,
            scenes=[dict(nodes=[19, 21], name="Boris")],
            nodes=copy.deepcopy(src["nodes"][:19])
            + [
                dict(name="Boris", skin=0, mesh=0),
                dict(name="Gaze"),
                dict(name="BorisRig", children=[18]),
            ],
            skins=copy.deepcopy(src["skins"]),
            meshes=[dict(name="Boris", primitives=[])],
            animations=[],
            materials=[],
            bufferViews=[],
            accessors=[],
        )
        self.model["nodes"][1]["children"] = [20]
        skin = self.model["skins"][0]
        skin.update(name="BorisRig", skeleton=18)
        skin["joints"].append(20)
        self.materials = {}
        self.support = []
        self.soles = {}

    def store(self, values, kind, dtype="<f4", target=None):
        data = np.ascontiguousarray(values, dtype)
        if not np.isfinite(data).all():
            raise ValueError("Non-finite buffer")
        views = self.model["bufferViews"]
        acc = self.model["accessors"]
        item = dict(buffer=0, byteOffset=len(self.payload), byteLength=data.nbytes)
        if target:
            item["target"] = target
        views.append(item)
        self.payload.extend(data.tobytes())
        self.payload.extend(bytes(-len(self.payload) % 4))
        attr = dict(
            bufferView=len(views) - 1,
            componentType={"<f4": 5126, "<u2": 5123}[dtype],
            count=len(data),
            type=kind,
        )
        if kind in ("VEC3", "SCALAR"):
            v = data.reshape(len(data), -1)
            attr.update(min=v.min(0).tolist(), max=v.max(0).tolist())
        acc.append(attr)
        return len(acc) - 1

    def geometry(self, src, data, parts=None):
        segments = {}
        if parts is None and not self.legacy:
            import cat_surface

            parts = cat_surface.character
            self.model["asset"]["extras"]["surface"] = "continuous-v2"
        elif parts is None:
            parts = character
        else:
            import cat_surface
        for tag, color, p, t, w in parts(src, data):
            if np.isscalar(w):
                w = np.tile(np.eye(len(self.model["skins"][0]["joints"]))[w], (len(p), 1))
            j = np.argsort(-w, axis=1)[:, :4]
            weight = np.take_along_axis(w, j, axis=1).clip(0, 1)
            weight /= weight.sum(1, keepdims=True)
            xyz = p * 0.001
            segments.setdefault(color, []).append((xyz, t, j, weight))
            if tag.startswith("Vuena.") or tag in ("Body", "Skull"):
                self.support.append((tag, xyz, j, weight))
            if tag == "Body":
                for k, upper in cat_surface.LEGS.items():
                    select = np.isin(j[:, 0], self.foot_joints(upper)) & (xyz[:, 1] < 0.045)
                    self.soles[k] = (xyz[select], j[select], weight[select])
            elif tag.startswith("Vuena."):
                self.soles[int(tag.split(".")[1])] = (xyz, j, weight)
        for color, sections in segments.items():
            tint = np.array(list(bytes.fromhex(PALETTE[color]))) / 255.0
            self.materials[color] = len(self.model["materials"])
            self.model["materials"].append(
                dict(
                    name=color,
                    doubleSided=True,
                    pbrMetallicRoughness=dict(
                        baseColorFactor=[*((tint + 0.055) / 1.055) ** 2.4, 1.0],
                        metallicFactor=0,
                        roughnessFactor=0.96,
                    ),
                )
            )
            offsets = np.cumsum([0] + [len(q[0]) for q in sections])
            p, j, w = (np.concatenate([q[k] for q in sections]) for k in (0, 2, 3))
            f = np.concatenate([q[1] + offset for offset, q in zip(offsets, sections)])
            if len(p) >= 65535:
                raise ValueError("Index size")
            attrs = dict(
                POSITION=self.store(p, "VEC3", target=34962),
                NORMAL=self.store(normals(p, f), "VEC3", target=34962),
                JOINTS_0=self.store(j, "VEC4", "<u2", 34962),
                WEIGHTS_0=self.store(w, "VEC4", target=34962),
            )
            self.model["meshes"][0]["primitives"].append(
                dict(
                    attributes=attrs,
                    indices=self.store(f.ravel(), "SCALAR", "<u2", 34963),
                    material=self.materials[color],
                )
            )

    def foot_joints(self, upper):
        return (upper + 1,)

    def rebind(self, src, data):
        skin = self.model["skins"][0]
        ix = skin["joints"]
        old = np.linalg.inv(
            data(src["skins"][0]["inverseBindMatrices"])
            .reshape(-1, 4, 4)
            .transpose(0, 2, 1)
            .astype(float)
        )
        new = np.concatenate([old, old[6:7]])
        for i, pivot in PIVOTS.items():
            new[i, :3, 3] = np.asarray(pivot) * 0.001
        # Local Y controls the drawn mouth opening, measured from the lip.
        new[5, :3, :3] = np.eye(3)
        self.model["nodes"][0]["rotation"] = (
            Rotation.from_matrix(new[4, :3, :3].T.copy()).as_quat().tolist()
        )
        self.model["nodes"][0]["scale"] = [0.15, 0.03, 1.0]
        new[19] = new[6]
        new = self.extend_bind(new)
        self.ib = np.linalg.inv(new)
        skin["inverseBindMatrices"] = self.store(self.ib.transpose(0, 2, 1), "MAT4")
        self.offset = {}
        for parent, j in enumerate(ix):
            for child in self.model["nodes"][j].get("children", []):
                k = ix.index(child)
                pos = (self.ib[parent] @ new[k])[:3, 3]
                self.model["nodes"][child]["translation"] = pos.tolist()
                if k < 19:
                    self.offset[child] = pos - (np.linalg.inv(old[parent]) @ old[k])[:3, 3]

    def extend_bind(self, new):
        return new

    def floor(self, channels, name):
        matrices = palette(self.model, channels, self.ib)
        ground = np.full(len(matrices), np.inf)
        for tag, p, j, w in self.support:
            if name not in ("sleep", "death", "sit", "hit", "jump") and tag in (
                "Vuena.0",
                "Vuena.13",
                "Vuena.1",
            ):
                continue
            # Work in batches by influence. Use the actual deformed vertices.
            for ids in np.unique(j[:, 0]):
                select = j[:, 0] == ids
                q = np.column_stack((p[select], np.ones(select.sum())))
                height = np.zeros((len(matrices), len(q)))
                for joint in np.unique(j[select]):
                    wt = np.sum((j[select] == joint) * w[select], axis=1)
                    if wt.any():
                        height += np.einsum("ni,ki->nk", matrices[:, joint, 1], q * wt[:, None])
                ground = np.minimum(ground, height.min(1))
        correction = -ground
        if name in ("jump", "run"):
            # Retain the flight phase. Ease out the sole offset on takeoff.
            correction *= np.clip(1.0 - ground / 0.018, 0, 1)
        channels[18, "translation"][:, 1] += correction

    def plant(self, c, name, t, gesture=None):
        if name not in ("sit", "walk", "attack", "sleep", "call") and gesture is None:
            return
        # Keep the swing order and acting. Retarget the contact positions to
        # the new shoulders. A stationary foot cancels the travel of the root.
        nodes = self.model["nodes"]
        ix = self.model["skins"][0]["joints"]
        parent = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
        bind = np.linalg.inv(self.ib)
        phase = t / t[-1]
        targets = {}
        for joint, k, mid in ((10, 10, 0.59), (12, 5, 0.09), (16, 11, 0.83), (18, 4, 0.33)):
            front = joint < 15
            sign = 1 if joint in (10, 16) else -1
            upper, lower = ix[joint - 1 : joint + 1]
            mat = palette(self.model, c, self.ib)
            a = mat[:, joint - 1] @ bind[joint - 1]
            b = mat[:, joint] @ bind[joint]
            dx = np.full(len(t), PIVOTS[joint][0] * 0.001)
            dz = np.full(len(t), PIVOTS[joint][2] * 0.001)
            lift = np.zeros(len(t))
            angle = np.zeros(len(t))
            reach = np.zeros(len(t))
            if name == "walk":
                u = (phase - mid + 0.5) % 1
                v = np.clip((u - 0.32) / 0.36, 0, 1)
                step = v * v * (3.0 - 2.0 * v)
                dz += STRIDE * (step - u)
                lift = 0.031 * np.sin(np.pi * v) ** 2
                angle = (
                    0.42
                    * Rotation.from_matrix(mat[:, joint, :3, :3].copy()).as_rotvec(degrees=True)[
                        :, 0
                    ]
                )
                angle *= np.sin(np.pi * v)
                reach = (dz - PIVOTS[joint][2] * 0.001) * 0.58
            if name == "sit":
                dx[:] = sign * (0.056 if front else 0.145)
                dz[:] = 0.132 if front else -0.024
                reach[:] = 0.029 if front else 0.057
            if name == "sleep":
                dz[:] = 0.141 if front else (-0.083 if self.legacy else -0.113)
                reach[:] = 0.035
            if name == "attack" and joint == 12:
                prepare = np.exp(-(((phase - 0.235) / 0.117) ** 2))
                swat = np.exp(-(((phase - 0.442) / 0.101) ** 2))
                dx += -0.030 * prepare + 0.026 * swat
                dz += 0.022 * prepare + 0.148 * swat
                lift += 0.071 * prepare + 0.037 * swat
                angle = -34 * prepare - 46 * swat
                reach = 0.032 * prepare + 0.067 * swat
                if not self.legacy:
                    # The wrist rolls over a nearly level paw. Leave room for
                    # the fold below the jaw during anticipation and follow-through.
                    dx[:] = -0.066 - 0.017 * prepare + 0.002 * swat
                    dz[:] = 0.141 + 0.035 * prepare + 0.147 * swat
                    lift = 0.047 * prepare + 0.023 * swat
                    angle = -7 * prepare + 5 * swat
                    reach = 0.015 * prepare + 0.051 * swat
            if not self.legacy and name == "walk":
                angle *= 0.44
                if not front:
                    # The distal end of the haunch needs clearance from the
                    # belly at the end of swing. Keep the same planted speed.
                    dz -= 0.023
            if gesture is not None:
                dx, dz, lift, angle, reach = gesture.foot(joint, dx, dz, lift, angle, reach)
            # Redistribute extension over shoulder and wrist. Blend out of
            # the donor's curled tips where they would stand on their sides.
            world = (
                Rotation.from_euler("x", angle[:, None], degrees=True).as_matrix()
                @ bind[joint, :3, :3]
            )
            m = np.swapaxes(a[:, :3, :3], 1, 2) @ world
            c[lower, "rotation"] = Rotation.from_matrix(m).as_quat()
            delta = np.stack((dx - b[:, 0, 3], np.zeros(len(t)), dz - b[:, 2, 3]), axis=1)
            shift = np.column_stack((delta[:, 0] * 0.66, np.zeros(len(t)), delta[:, 2] - reach))
            par = parent[upper]
            pa = mat[:, ix.index(par)] @ bind[ix.index(par)]
            c[upper, "translation"] += local_shift(pa, shift)
            c[lower, "translation"] += local_shift(a, delta - shift)
            targets[k] = (upper, pa, lift)
        mat = palette(self.model, c, self.ib)
        for k, (p, j, w) in self.soles.items():
            if k not in targets:
                continue
            upper, pa, lift = targets[k]
            q = np.column_stack((p, np.ones(len(p))))
            h = np.zeros((len(t), len(p)))
            for joint in np.unique(j):
                wt = np.sum((j == joint) * w, axis=1)
                if wt.any():
                    h += np.einsum("ni,ki->nk", mat[:, joint, 1], q * wt[:, None])
            c[upper, "translation"] += local_shift(pa, (lift - h.min(1))[:, None] * [0, 1, 0])

    def performance(self, src, data):
        for name, times, channels in clips(src, data):
            if not self.legacy:
                # Resolve contact at the delivery rate, including between donor keys.
                times, channels = half_steps(times, channels)
            for j, delta in self.offset.items():
                channels[j, "translation"] += delta
            face(self.model, channels, name, times, src["nodes"][0]["rotation"])
            carriage(self.model, channels, name, times, self.ib, self.legacy)
            if not self.legacy:
                sockets(self.model, channels, self.ib, name)
            self.floor(channels, name)
            self.plant(channels, name, times)
            if not self.legacy:
                self.floor(channels, name)
            self.write_clip(name, times, channels)

    def write_clip(self, name, times, channels):
        start = self.store(times, "SCALAR")
        anim = dict(name=name, samplers=[], channels=[])
        for (j, key), values in channels.items():
            output = self.store(values, "VEC4" if key == "rotation" else "VEC3")
            anim["channels"].append(
                dict(sampler=len(anim["samplers"]), target=dict(node=j, path=key))
            )
            anim["samplers"].append(dict(input=start, output=output, interpolation="LINEAR"))
        self.model["animations"].append(anim)

    def save(self, path):
        self.model["buffers"] = [dict(byteLength=len(self.payload))]
        meta = json.dumps(self.model, separators=(",", ":"), allow_nan=False).encode()
        meta += b" " * (-len(meta) % 4)
        blob = struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(meta) + len(self.payload), len(meta), b"JSON"
        )
        blob += meta + struct.pack("<I4s", len(self.payload), b"BIN\0") + self.payload
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)


STRIDE = 0.162


def half_steps(times, channels):
    dense = {}
    for (node, key), v in channels.items():
        q = np.empty((2 * len(v) - 1, v.shape[1]))
        q[::2] = v
        if key == "rotation":
            # At the midpoint a sign-corrected normalized sum is exact SLERP.
            sign = np.where((v[1:] * v[:-1]).sum(1, keepdims=True) < 0, -1.0, 1.0)
            mid = v[:-1] + v[1:] * sign
            q[1::2] = mid / np.linalg.norm(mid, axis=1, keepdims=True)
        else:
            q[1::2] = 0.5 * (v[:-1] + v[1:])
        dense[node, key] = q
    return np.linspace(times[0], times[-1], len(times) * 2 - 1), dense


def sockets(model, c, ib, name):
    # Rotate the tail round the outer rump, where the fused skin bends.
    pose = palette(model, c, ib)
    bind = np.linalg.inv(ib)
    ix = model["skins"][0]["joints"]
    hip = pose[:, 1] @ bind[1]
    shift = (pose[:, 1, :3, :3] - pose[:, 13, :3, :3]) @ [0.0, -0.012, -0.056]
    c[ix[13], "translation"] += local_shift(hip, shift)
    if name in ("run", "jump", "death"):
        # Reduce the hock and wrist roll relative to the moving pelvis/chest.
        # Preserve the airborne translation, spine and asymmetry of the clip.
        for j in (9, 11, 15, 17):
            parent = 2 if j < 15 else 1
            parent_r = pose[:, parent, :3, :3]
            local = np.linalg.inv(parent_r) @ pose[:, j, :3, :3]
            arc = Rotation.from_matrix(local).as_rotvec()
            arc *= {"run": 0.68, "jump": 0.83, "death": 0.65}[name]
            desired = Rotation.from_rotvec(arc).as_matrix() @ bind[j, :3, :3]
            rel = np.linalg.inv(bind[parent, :3, :3]) @ desired
            c[ix[j], "rotation"] = Rotation.from_matrix(rel).as_quat()
            lower = np.linalg.inv(parent_r) @ pose[:, j + 1, :3, :3]
            pitch = Rotation.from_matrix(lower).as_rotvec()
            pitch *= {"run": 0.34, "jump": 0.76, "death": 0.48}[name]
            target = Rotation.from_rotvec(pitch).as_matrix() @ bind[j + 1, :3, :3]
            c[ix[j + 1], "rotation"] = Rotation.from_matrix(
                np.linalg.inv(desired) @ target
            ).as_quat()
    # A rotated upper thigh on the original detached leg pulls a welded
    # haunch inside out. Keep the roll close to the pelvis during the tuck.
    if name in ("sit", "sleep", "walk", "attack"):
        for j in (9, 11, 15, 17):
            parent = 2 if j < 15 else 1
            target = pose[:, parent, :3, :3] @ bind[j, :3, :3]
            local = np.linalg.inv((pose[:, parent] @ bind[parent])[:, :3, :3]) @ target
            c[ix[j], "rotation"] = Rotation.from_matrix(local).as_quat()


def local_shift(parent, delta):
    return np.einsum("nji,nj->ni", parent[:, :3, :3], delta)


def carriage(model, c, name, t, ib, legacy=False, seated_correction=20):
    # Curve the tail away from the head, letting the original tip lag behind.
    pose = palette(model, c, ib)
    bind = np.linalg.inv(ib)
    joints = model["skins"][0]["joints"]
    phase = t / t[-1]

    def turn(j, par, rotation):
        parent = pose[:, par] @ bind[par]
        local = np.linalg.inv(parent[:, :3, :3]) @ rotation @ bind[j, :3, :3]
        c[joints[j], "rotation"] = Rotation.from_matrix(local).as_quat()

    if name == "sit":
        # The new belly is deeper than the source. Reduce the seated pelvic
        # roll while retaining the original independent chest and head turns.
        chest = pose[:, 2, :3, :3].copy()
        turn(
            1,
            0,
            Rotation.from_euler("x", seated_correction, degrees=True).as_matrix()
            @ pose[:, 1, :3, :3],
        )
        pose = palette(model, c, ib)
        turn(2, 1, chest)
        pose = palette(model, c, ib)
    if name in ("sit", "sleep"):
        turn(
            13,
            1,
            Rotation.from_euler("xy", [-6, 63] if legacy else [-10, 36], degrees=True).as_matrix(),
        )
        pose = palette(model, c, ib)
        wave = np.sin(2 * np.pi * phase)
        angles = (-34 + 3 * wave, 106 + 12 * wave) if legacy else (-34 + 3 * wave, 60 + 8 * wave)
        turn(14, 13, Rotation.from_euler("xy", np.column_stack(angles), degrees=True).as_matrix())
    elif name in ("idle", "idle_alt", "call", "walk", "eat", "attack"):
        turn(13, 1, Rotation.from_euler("y", 33, degrees=True).as_matrix() @ pose[:, 13, :3, :3])
    if name == "sleep":
        head = pose[:, 4, :3, :3]
        turn(4, 3, Rotation.from_euler("x", -27, degrees=True).as_matrix() @ head)
        if not legacy:
            neck = pose[:, 3] @ bind[3]
            settle = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
            drop = np.column_stack(
                (0.003 * settle, -0.026 - 0.004 * settle, 0.014 + 0.002 * settle)
            )
            c[joints[4], "translation"] += local_shift(neck, drop)


def face(model, c, name, t, jaw_rest):
    # Vuena translates the eyelid over a painted eye. Close the whole replacement
    # eye about its upper edge instead. Lids local Z is head-space up.
    blink = np.linalg.norm(c[1, "translation"] - model["nodes"][1]["translation"], axis=1) / 0.05
    phase = t / t[-1]

    def bell(at, width):
        return np.exp(-(((phase - at) / width) ** 2))

    if name in ("idle_alt", "sit", "call", "eat", "attack"):
        blink = np.maximum(
            blink,
            bell(dict(idle_alt=0.54, sit=0.62, call=0.76, eat=0.32, attack=0.45)[name], 0.046),
        )
    c[1, "translation"][:] = model["nodes"][1]["translation"]
    aperture = dict(
        call=1.0 + 0.39 * bell(0.47, 0.2),
        attack=1.0 - 0.41 * bell(0.28, 0.2),
        sleep=0.045,
        hit=1.28,
        sit=0.90,
        run=0.83,
        eat=0.74,
    ).get(name, 1.0)
    c[1, "scale"][:, 2] = np.maximum(0.048, (1 - blink.clip(0, 1)) * aperture)
    c[1, "scale"][:, 1] = 1.0 - 0.145 * np.clip((0.20 - c[1, "scale"][:, 2]) / 0.13, 0, 1)
    # Both pupils pivot together about the skull, following its curvature.
    angle = dict(
        idle=2.2 * (bell(0.31, 0.17) - bell(0.68, 0.16)),
        idle_alt=2.8 * np.sin(phase * 2 * np.pi),
        sit=2.5 * (bell(0.41, 0.19) - bell(0.81, 0.17)),
        attack=2 * bell(0.42, 0.27),
    ).get(name, t * 0)
    c[20, "translation"] = np.zeros((len(t), 3))
    c[20, "rotation"] = Rotation.from_euler("z", angle[:, None], degrees=True).as_quat()
    c[20, "scale"] = np.ones((len(t), 3))
    rest = Rotation.from_quat(model["nodes"][0]["rotation"])
    excursion = Rotation.from_quat(c[0, "rotation"]) * Rotation.from_quat(jaw_rest).inv()
    opening = (excursion.as_rotvec(degrees=True)[:, 0] / 22.0).clip(0, 1)
    c[0, "rotation"][:] = (rest * Rotation.from_euler("x", 27, degrees=True)).as_quat()
    c[0, "scale"] = np.stack(
        (0.09 + 0.91 * np.sqrt(opening), 0.035 + 0.965 * opening, np.ones(len(t))), axis=1
    )


def palette(model, channels, ib):
    frames = global_pose(model, channels)
    joints = model["skins"][0]["joints"]
    return np.stack([frames[model["nodes"][j]["name"]] for j in joints], axis=1) @ ib


def build(path, legacy=False):
    src, data = donor()
    out = Export(src, legacy)
    out.geometry(src, data)
    out.rebind(src, data)
    out.performance(src, data)
    out.save(path)
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy", action="store_true", help="Reproduce the separate-parts character study"
    )
    parser.add_argument("out", type=work)
    args = parser.parse_args()
    local()
    build(args.out, args.legacy)
