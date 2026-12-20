"""Fitted, welded cloth for Dad. Prepare motion in the Atlas environment, then pack the solved cloth."""

import argparse
import json

from boris_model import local, np, palette, sha, work
from cat_surface import ramp
from dad_model import BONES, CLIPS, DadRig, M, parts
from runtime import batch, require

# Grid excludes the redundant column at the UV cut. Caps stay sewn to the body.
SIZES = {"Vest": (49, 72), "Check": (59, 56), "Pants": (48, 56)}
FABRIC = ("Vest", "Check", "Pants")


def panels():
    offsets = dict.fromkeys(FABRIC, 0)
    for name, p, t, j, w in parts():
        if name not in offsets:
            continue
        start = offsets[name]
        offsets[name] += len(p)
        h, n = SIZES[name]
        if len(p) != h * (n + 1):
            continue
        idx = np.arange(len(p)).reshape(h, n + 1)[:, :-1]
        yield name, start, idx, np.column_stack((p, p, j, w))


def fitting(name, idx, v):
    # The ease allowance tapers off at sewn edges, ribbing, collar and seat.
    x, y, z = np.moveaxis(v[idx, :3] / M, -1, 0)
    s = np.sign(x.mean())
    angle = np.linspace(-np.pi, np.pi, idx.shape[1], endpoint=False)
    sn, cs = np.sin(angle), np.cos(angle)
    if name == "Vest":
        weight = ramp(y, 226, 242) * (1 - ramp(y, 352, 374))
        weight *= 1 - ramp(y, 294, 311) * ramp(cs, 0.59, 0.79)
        line = y + 9 * cs + 5 * sn - 3 * np.sin(2 * angle)
        folds = (0.8 + 0.2 * np.cos(2 * angle)) * np.exp(-(((y - 251) / 37) ** 2))
        bias = 0.0045 * folds * np.cos((line - 249) * 0.22) + 0.0017 * np.sin(0.132 * line + 2 * sn)
    elif name == "Check":
        weight = ramp(y, 233, 248) * (1 - ramp(y, 343, 364))
        weight *= 1 - 0.75 * ramp(-s * sn, 0.51, 0.96)
        line = y - 6 * cs + 6 * s * sn + 4 * np.sin(0.066 * y + 2 * angle)
        bias = 0.0032 * np.sin(0.29 * line) + 0.0012 * np.sin(0.437 * y + 3 * sn)
    else:
        weight = ramp(y, 57, 72) * (1 - ramp(y, 169, 200)) * (1 - ramp(-s * sn, 0.61, 0.97))
        line = y + 7 * cs + 4 * s * sn + 4 * np.sin(2 * angle + 0.041 * y)
        bias = (0.0026 * np.sin(0.24 * line) + 0.0015 * np.sin(0.39 * line)) * (
            (1 - ramp(y, 83, 115)) + 0.67 * ramp(y, 88, 128)
        )
    radial = np.stack(np.broadcast_arrays(sn, 0 * y, cs), axis=-1)
    return radial, weight, bias


def animated(rig):
    for name in rig.catalog:
        t, c = rig.action(name)
        yield name, t, c, palette(rig.model, c, rig.ib)


def proxy(idx):
    return idx[::2, ::2]


def pattern_data(mat, animations):
    outputs = []
    tris = []
    offset = 0
    for name, start, idx, v in panels():
        radial, weight, bias = fitting(name, idx, v)
        selection = proxy(idx)
        h, n = selection.shape
        data = v[selection.ravel()]
        p = batch(data, mat)
        direction = data.copy()
        direction[:, :3] += radial[::2, ::2].reshape(-1, 3)
        normal = batch(direction, mat) - p
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=0.1)
        w = weight[::2, ::2].ravel()
        # Extra meridional length and circumferential ease in the actual cut.
        rest = data[:, :3].copy()
        rest[:, 1] *= {"Vest": 1.045, "Check": 1.078, "Pants": 1.06}[name]
        rest += (
            radial[::2, ::2].reshape(-1, 3) * w[:, None] * (0.003 + bias[::2, ::2].reshape(-1, 1))
        )
        ring = np.arange(h * n).reshape(h, n)
        nxt = np.roll(ring, -1, axis=1)
        quad = np.stack([ring[:-1], nxt[:-1], nxt[1:], ring[1:]], axis=-1).reshape(-1, 4)
        tris.append(quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3) + offset)
        offset += h * n
        outputs.append(
            (p, normal, rest, w, bias[::2, ::2].ravel(), np.full(len(w), FABRIC.index(name)))
        )
    require(len(outputs) == 5, "Missing pattern pieces")
    args = dict(
        faces=np.vstack(tris).astype("i"),
        frames=np.array([len(a[1]) for a in animations]),
        names=np.array([a[0] for a in animations]),
        loops=np.array([CLIPS[a[0]][1] if a[0] in CLIPS else False for a in animations]),
    )
    for k, (key, group) in enumerate(
        zip(("target", "normal", "rest", "ease", "bias", "kind"), zip(*outputs))
    ):
        args[key] = np.concatenate(group, axis=int(k < 2)).astype("f" if k < 5 else "i")
    return args


def prepare(folder, rig=None):
    rig = rig or DadRig()
    rig.shape()
    animations = list(animated(rig))
    args = pattern_data(np.concatenate([a[-1] for a in animations]), animations)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "pattern.npz").open("xb") as f:
        np.savez(f, **args)
    print(args["target"].shape, len(args["faces"]), int((args["ease"] == 0).sum()))


def lift_grid(grid):
    # Separable cubic refinement with a periodic angular seam.
    for axis, mode in ((2, "wrap"), (1, "edge")):
        v = np.moveaxis(grid, axis, 0)
        q = np.pad(v, [(1, 2)] + [(0, 0)] * (v.ndim - 1), mode=mode)
        mid = (9 * (q[1:-2] + q[2:-1]) - q[:-3] - q[3:]) / 16
        grid = np.moveaxis(np.stack((v, mid), axis=1).reshape(-1, *v.shape[1:]), 0, axis)
    return grid


def reconstruct(name, idx, v, mat, data, delta, offset):
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    sub = proxy(idx)
    h, n = sub.shape
    sl = slice(offset, offset + sub.size)
    verts = v[sub.ravel()]
    target = data["target"][:, sl]
    # Undo the local skin gradient before glTF skinning. Filtering the residual
    # rather than world points preserves the exact timing of the rig.
    cloth = np.empty_like(delta[:, sl])
    joints, weights = verts[:, 6:10].astype(int), verts[:, 10:14]
    for i in range(0, len(mat), 36):
        f = slice(i, i + 36)
        jac = sum(mat[f, joints[:, k], :3, :3] * weights[None, :, k, None, None] for k in range(4))
        cloth[f] = (np.linalg.inv(jac) @ delta[f, sl, :, None])[..., 0]
    radial, freedom, bias = fitting(name, idx, v)
    sim = cloth.reshape(len(mat), h, n, 3)
    # Downsample noise at the proxy Nyquist limit, keep the large buckles.
    sim = gaussian_filter(sim, (0, 0.82, 0.88, 0), mode=("nearest", "nearest", "wrap", "nearest"))
    at = 0
    for count, loop in zip(data["frames"], data["loops"]):
        end = at + int(count)
        if loop:
            sim[at : end - 1] = gaussian_filter1d(sim[at : end - 1], 1.28, axis=0, mode="wrap")
            sim[end - 1] = sim[at]
        else:
            sim[at:end] = gaussian_filter1d(sim[at:end], 1.28, axis=0)
        at = end
    # Add a smaller fold band only where the animated pattern shortens.
    grid = target.reshape(len(mat), h, n, 3)
    line = np.linalg.norm(np.gradient(grid, axis=1), axis=-1)
    rest = np.linalg.norm(np.gradient(data["rest"][sl].reshape(h, n, 3), axis=0), axis=-1)
    strain = np.clip((rest - line) / rest.clip(min=0.001), 0.0, 0.75)
    strain = gaussian_filter(strain, (0, 1.3, 1), mode=("nearest", "nearest", "wrap"))
    if name == "Pants" and "kneel" in data["names"]:
        # Retain exact support at the compressed area of each grounded knee.
        offset_knee = sum(data["frames"][: list(data["names"]).index("kneel")])
        knee = mat[offset_knee : offset_knee + 1]
        height = batch(v[idx.ravel()], knee)[0, :, 1].reshape(idx.shape)
        freedom *= ramp(height, 0.004, 0.023)
    # Cotton gathers tightly above the cuff. Wool draws longer diagonal
    # valleys into the side seams, with a quiet area across the belly.
    if name == "Vest":
        xx, yy, zz = np.moveaxis(v[idx, :3] / M, -1, 0)
        a = np.arctan2(radial[:, :, 0], radial[:, :, 2])
        bias *= 0.15
        for direction in (-1, 1):
            u = direction * np.sin(a)
            for level, slope, amp, width in (
                (241, 18, 0.005, 7),
                (258, 41, 0.004, 9),
                (273, 32, 0.002, 12),
            ):
                line = yy - level - slope * (u - 0.8) + direction * 5 + 4 * np.sin(a * 2)
                gather = np.exp(
                    -(((u - 0.92 + direction * 0.06) / (0.47 if level == 241 else 0.37)) ** 2)
                )
                bias += (
                    amp
                    * gather
                    * (
                        np.exp(-(((line - width) / width) ** 2))
                        - 0.78 * np.exp(-((line / width) ** 2))
                    )
                )
    if name == "Check":
        bias *= 0.64
    result = np.empty((len(mat), *idx.shape, 3), "f")
    r = radial.astype("f")
    for start in range(0, len(mat), 64):
        f = slice(start, start + 64)
        block = lift_grid(sim[f])[:, : len(idx)]
        compression = lift_grid(strain[f])[:, : len(idx)]
        depth = (block * r).sum(-1)
        bend = np.clip(0.69 * depth + (0.97 + 1.35 * compression) * bias + 0.0021, -0.002, 0.016)
        slide = 0.47 * (block - depth[..., None] * r)
        result[f] = freedom[..., None] * (slide + bend[..., None] * r)
    return result.reshape(len(mat), -1), offset + sub.size


def separate_layers(mat, pattern, columns):
    """Project the sliding inner elbow against the simulated knit before fitting modes."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    from scipy.spatial import cKDTree

    # Evaluate only the contact band. Keep the armholes sewn into the shoulder.
    def deform(v, d, idx):
        data = v[idx]
        xyz = batch(data, mat).astype("f")
        gradient = np.zeros((*xyz.shape, 3), "f")
        for j in np.unique(data[:, 6:10].astype(int)):
            weight = np.sum((data[:, 6:10] == j) * data[:, 10:14], axis=1)
            pick = weight > 0
            gradient[:, pick] += mat[:, j, None, :3, :3] * weight[None, pick, None, None]
        xyz += (gradient @ d[:, idx, :, None])[..., 0]
        return xyz, gradient

    for (_, _, index, skin), column in zip(pattern, columns):
        if index.shape != SIZES["Vest"]:
            continue
        rows = np.arange(index.size).reshape(index.shape)[4:42]
        cloth, _ = deform(skin[index.ravel()], column.reshape(len(mat), -1, 3), rows.ravel())
        grid = cloth.reshape(len(mat), *rows.shape, 3)
        normal = np.cross(np.roll(grid, -1, 2) - np.roll(grid, 1, 2), np.gradient(grid, axis=1))
        normal = normal.reshape(cloth.shape)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=1.0e-9)
    for (name, _, index, skin), column in zip(pattern, columns):
        if name != "Check":
            continue
        v = skin[index.ravel()]
        x, y, z = (v[:, :3] / M).T
        active = np.where((abs(x) < 114) & (y > 235) & (y < 330))[0]
        delta = column.reshape(len(mat), -1, 3)
        p, gradient = deform(v, delta, active)
        correction = np.zeros(delta.shape[:2], "f")
        # Sleeve local X is nearly normal to the side of the torso. Query the
        # exact pose, so an arm lifted away receives no compensating bulge.
        axis = np.sign(x.mean()) * gradient[:, :, :, 0]
        for i in range(len(mat)):
            dist, ids = cKDTree(cloth[i]).query(p[i], distance_upper_bound=0.034)
            near = np.isfinite(dist)
            q = ids[near]
            n = normal[i, q]
            gap = np.sum((p[i, near] - cloth[i, q]) * n, axis=1)
            slope = np.sum(axis[i, near] * n, axis=1)
            correction[i, active[near]] = np.clip((0.0019 - gap) / slope.clip(min=0.52), 0, 0.014)
        correction = correction.reshape(len(mat), *index.shape)
        correction = maximum_filter(correction, size=(1, 3, 3))
        correction = gaussian_filter(
            correction, (0, 1.15, 1.18), mode=("nearest", "nearest", "wrap")
        )
        attenuation = ramp(y, 235, 252) * (1 - ramp(y, 303, 328))
        delta[:, :, 0] += np.sign(x.mean()) * attenuation * correction.reshape(len(mat), -1)


def verify_pattern(data, mat, animations):
    # A cached trajectory is valid only for the same cut, pin layout, rate
    # and body motion. Check the actual data so hand-only edits stay cheap.
    for key, expect in pattern_data(mat, animations).items():
        require(key in data and np.array_equal(data[key], expect), "Stale cloth pattern: " + key)


def pack(folder, output, rig=None):
    pattern, solution = folder / "pattern.npz", folder / "drape.npz"
    with np.load(solution, allow_pickle=False) as archive:
        delta, report = archive["delta"], json.loads(str(archive["report"]))
    require(report["source"] == sha(pattern) and report["solver"] == "Newton VBD", "Stale bake")
    with np.load(pattern, allow_pickle=False) as archive:
        data = dict(archive)
    rig = rig or DadRig()
    rig.shape()
    animations = list(animated(rig))
    mat = np.concatenate([a[-1] for a in animations])
    verify_pattern(data, mat, animations)
    offsets = []
    columns = []
    at = 0
    pattern_pieces = list(panels())
    for name, start, idx, v in pattern_pieces:
        value, at = reconstruct(name, idx, v, mat, data, delta, at)
        offsets.append((name, start, idx))
        columns.append(value)
    require(at == delta.shape[1] and delta.shape == data["target"].shape, "Incomplete solve")
    # Orthogonal compression on all clips jointly. The basis contains real
    # vertex motion, including a tangential component for the plaid.
    separate_layers(mat, pattern_pieces, columns)
    x = np.concatenate(columns, axis=1)
    values, U = np.linalg.eigh((x @ x.T).astype(float))
    U = U[:, ::-1][:, :56].astype("f")
    peak = np.abs(U).max(0)
    weights = U / peak
    basis = (U.T @ x) * peak[:, None]
    residual = ((weights @ basis) - x).reshape(len(x), -1, 3)
    errors = 1000 * np.linalg.norm(residual, axis=-1)
    report.update(
        modes=len(basis),
        rms_mm=float(np.mean(errors**2) ** 0.5),
        p99_mm=float(np.percentile(errors, 99)),
        peak_error_mm=float(errors.max()),
        energy=float(1.0 - np.sum(residual**2) / np.sum(x**2)),
        bake=sha(solution),
    )
    mesh = rig.model["meshes"][0]
    mesh.update(
        weights=[0.0] * len(basis),
        extras=dict(targetNames=[f"Fabric_{i:02}" for i in range(len(basis))]),
    )
    for q in mesh["primitives"]:
        label = rig.model["materials"][q["material"]]["name"]
        size = rig.model["accessors"][q["attributes"]["POSITION"]]["count"]
        if label not in FABRIC:
            zero = rig.store(np.zeros((size, 3)), "VEC3", target=34962)
            q["targets"] = [dict(POSITION=zero)] * len(basis)
            continue
        vectors = np.zeros((len(basis), size, 3), "f")
        at = 0
        for key, start, idx in offsets:
            count = idx.size * 3
            if label == key:
                vectors[:, start + idx] = basis[:, at : at + count].reshape(
                    len(basis), *idx.shape, 3
                )
                vectors[:, start + idx[:, -1] + 1] = vectors[:, start + idx[:, 0]]
            at += count
        q["targets"] = [dict(POSITION=rig.store(d, "VEC3", target=34962)) for d in vectors]
    at = 0
    for name, t, c, _ in animations:
        rig.write_clip(name, t, c)
        a = rig.model["animations"][-1]
        clip = weights[at : at + len(t)]
        if rig.catalog[name]["loop"]:
            clip[-1] = clip[0]
        a["channels"].append(
            dict(sampler=len(a["samplers"]), target=dict(node=len(BONES), path="weights"))
        )
        a["samplers"].append(
            dict(
                input=a["samplers"][0]["input"],
                output=rig.store(clip.ravel(), "SCALAR"),
                interpolation="LINEAR",
            )
        )
        at += len(t)
    rig.model["asset"]["extras"]["cloth"] = report
    require(report["rms_mm"] < 0.65 and report["energy"] > 0.96, "Insufficient cloth basis")
    output.mkdir(exist_ok=True, parents=True)
    rig.save(output / "Dad.glb")
    for filename, obj in (("actions.json", rig.catalog), ("fabric.json", report)):
        with (output / filename).open("x", encoding="utf-8") as file:
            json.dump(obj, file, allow_nan=False, indent=2)
    print(sha(output / "Dad.glb"), {k: v for k, v in report.items() if k != "clips"})


if __name__ == "__main__":
    local()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=work)
    parser.add_argument("--pack", type=work)
    args = parser.parse_args()
    if args.pack:
        pack(args.folder, args.pack)
    else:
        prepare(args.folder)
