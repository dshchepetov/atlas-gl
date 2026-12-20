"""Bake Boris's extended feline rig, actions and physical follow-through into an editable GLB."""

import argparse
import json

from boris_model import (
    STRIDE,
    Export,
    Rotation,
    carriage,
    clips,
    donor,
    face,
    half_steps,
    local,
    np,
    palette,
    sha,
    sockets,
    work,
)
from cat_detail import DIGITS, EXTRA_DIGITS, articulate, detailed
from cat_dynamics import Controls
from cat_gait import Gait
from cat_paws import EXTRA, FEET, character
from cat_performance import TAKE_LOOPS, TAKES, Performance
from scipy.sparse import coo_matrix


def height_operator(support, count):
    # Sparse map from the Y rows of the skin matrices to every surface height.
    _, p, j, w = support
    h = np.column_stack((p, np.ones(len(p))))
    rows, cols = np.nonzero(w)
    r = np.repeat(rows, 4)
    c = (j[rows, cols, None] * 4 + np.arange(4)).ravel()
    x = (w[rows, cols, None] * h[rows]).ravel()
    return coo_matrix((x, (r, c)), shape=(len(p), 4 * count)).tocsr()


class Acting(Export):
    def __init__(self, src, classic=False):
        super().__init__(src)
        self.feline = not classic
        self.extra = EXTRA + (EXTRA_DIGITS if self.feline else [])
        self.catalog = {}
        self.dynamics = {}
        self.ix = self.model["skins"][0]["joints"]
        nodes = self.model["nodes"]
        for name, parent, _ in self.extra:
            nodes[self.ix[parent]].setdefault("children", []).append(len(nodes))
            self.ix.append(len(nodes))
            nodes.append(dict(name=name))
        self.model["asset"]["extras"].update(
            surface="feline-v4" if self.feline else "acting-v3", actions=self.catalog
        )

    def extend_bind(self, new):
        extra = np.tile(np.eye(4), (len(self.extra), 1, 1))
        for i, (_, parent, pivot) in enumerate(self.extra):
            extra[i, :3, 3] = np.asarray(pivot) * 0.001
            self.model["nodes"][self.ix[20 + i]]["rotation"] = (
                Rotation.from_matrix(
                    (new[parent, :3, :3] if parent < 20 else extra[parent - 20, :3, :3]).T.copy()
                )
                .as_quat()
                .tolist()
            )
        return np.concatenate([new, extra])

    def foot_joints(self, upper):
        return (upper + 1, FEET[upper + 1]) + (DIGITS[upper + 1] if self.feline else ())

    def floor(self, c, name):
        matrices = palette(self.model, c, self.ib)
        rows = np.ascontiguousarray(matrices[:, :, 1].reshape(len(matrices), -1))
        low = np.full(len(rows), np.inf)
        for tag, op in self.operators:
            if tag == "Skull" and name not in ("jump", "death", "sleep", "eat"):
                continue
            for i in range(0, len(rows), 30):
                h = op @ rows[i : i + 30].T
                low[i : i + 30] = np.minimum(low[i : i + 30], h.min(0))
        if name in ("jump", "run"):
            low *= np.clip(1.0 - low / 0.018, 0.0, 1.0)
        c[18, "translation"][:, 1] -= low

    def prepare(self, src, data):
        self.rebind(src, data)
        self.geometry(src, data, detailed if self.feline else character)
        self.operators = [(s[0], height_operator(s, len(self.ix))) for s in self.support]
        self.reference = {key: half_steps(t, c) for key, t, c in clips(src, data)}
        self.jaw = src["nodes"][0]["rotation"]

    def action(self, name):
        custom = name in TAKES
        if custom:
            base, note_frames, note = TAKES[name]
            times = np.arange(note_frames + 1) / 60.0
            raw_t, raw = self.reference[base]
            if base == "walk":
                c = {}
                for key, v in raw.items():
                    val = np.column_stack(
                        [np.interp(times / times[-1], raw_t / raw_t[-1], a) for a in v.T]
                    )
                    if key[1] == "rotation":
                        val /= np.linalg.norm(val, axis=1, keepdims=True)
                    c[key] = val
            else:
                c = {key: np.repeat(v[:1], len(times), axis=0) for key, v in raw.items()}
            loop = name in TAKE_LOOPS
        else:
            base = name
            times, raw = self.reference[name]
            c = {key: v.copy() for key, v in raw.items()}
            note = "Fitted Vuena " + name
            loop = name in ("idle", "idle_alt", "walk", "run", "eat", "sit", "sleep")
        self.catalog[name] = dict(
            base=base,
            frames=len(times) - 1,
            loop=loop,
            description=note,
            forward_metres=STRIDE if base == "walk" else 0.0,
        )
        for j, delta in self.offset.items():
            c[j, "translation"] += delta
        face(self.model, c, name, times, self.jaw)
        controls = Controls(self, c, times)
        perf = Performance(name, times)
        # A shallower pelvis angle leaves room for the swinging belly
        # between the planted hind feet and the rib cage in seated poses.
        carriage(self.model, c, base, times, self.ib, seated_correction=29)
        perf.posture(c, self.ix, controls.bind)
        sockets(self.model, c, self.ib, base)
        controls.expression(perf)
        gait = None
        if self.feline:
            if base == "walk":
                gait = Gait(self, c, controls, perf)
            articulate(controls, perf, gait)
        if loop:
            for values in c.values():
                values[-1] = values[0]
        if gait:
            gait.plant()
        else:
            self.floor(c, base)
            if base not in ("jump", "run", "hit", "death"):
                self.plant(c, base, times, perf)
        # Drive secondary motion from supported poses, in world coordinates.
        matrices = palette(self.model, c, self.ib)
        physics = controls.secondary(matrices, loop)
        self.dynamics[name] = {
            key: np.round(1000 * value, 5).tolist() for key, value in physics.items()
        }
        if not gait:
            self.floor(c, base)
        for (node, key), values in c.items():
            if key == "rotation":
                flips = np.where((values[1:] * values[:-1]).sum(1) < 0, -1.0, 1.0)
                values[1:] *= np.cumprod(flips)[:, None]
        return times, c

    def performance(self):
        for name in (*self.reference, *TAKES):
            t, c = self.action(name)
            self.write_clip(name, t, c)


def build(out, classic=False):
    src, data = donor()
    rig = Acting(src, classic)
    rig.prepare(src, data)
    rig.performance()
    out.mkdir(parents=True, exist_ok=False)
    path = out / "Boris.glb"
    rig.save(path)
    for key, items in (("actions", rig.catalog), ("dynamics_mm", rig.dynamics)):
        with (out / (key + ".json")).open("x", encoding="utf-8") as file:
            json.dump(items, file, indent=2 if key == "actions" else None, allow_nan=False)
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=work)
    parser.add_argument(
        "--v3", action="store_true", help="Reproduce the grouped toes and original gait"
    )
    args = parser.parse_args()
    local()
    build(args.out, args.v3)
