"""Newton VBD fabric bake. Requires a separate CUDA environment."""

import json
import sys

import numpy as np
from runtime import lease, local, sha, work

RATE = 180


def solve(data):
    import newton as nt
    import warp as wp

    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    b = nt.ModelBuilder(up_axis=nt.Axis.Y, gravity=(0.0, -9.81, 0.0))
    order_by_material = np.argsort(data["kind"], kind="stable")
    inverse = np.argsort(order_by_material)
    for key in ("kind", "rest", "ease", "bias"):
        data[key] = data[key][order_by_material]
    for key in ("target", "normal"):
        data[key] = data[key][:, order_by_material]
    data["faces"] = inverse[data["faces"]]
    kind = data["kind"]
    # Independent material constants for wool, cotton and corduroy.
    first = 0
    for k, density, stretch, area, bend in (
        (0, 0.39, 145, 192, 0.00088),
        (1, 0.22, 115, 148, 0.00026),
        (2, 0.34, 178, 220, 0.00063),
    ):
        ids = np.where(kind == k)[0]
        faces = data["faces"]
        selected = faces[kind[faces[:, 0]] == k] - first
        b.add_cloth_mesh(
            pos=wp.vec3(),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(),
            vertices=data["rest"][ids],
            indices=selected.ravel().tolist(),
            density=density,
            tri_ke=stretch,
            tri_ka=area,
            tri_kd=0.002,
            edge_ke=bend,
            edge_kd=0.0001,
            particle_radius=0.002,
        )
        first += len(ids)
    freedom = data["ease"][:, None]
    pinned = freedom[:, 0] == 0
    for i in np.flatnonzero(pinned):
        b.particle_flags[i] = 0
        b.particle_mass[i] = 0.0
    b.color(include_bending=True)
    model = b.finalize()
    solver = nt.solvers.SolverVBD(model=model, iterations=7)
    a, c = model.state(), model.state()
    control = model.control()
    dt = 1.0 / RATE
    bias = data["bias"][:, None]
    limit = freedom * np.choose(kind, [0.016, 0.013, 0.014]).astype("f")[:, None]
    result = []
    stats = {}
    offset = 0
    for name, length, loop in zip(data["names"], data["frames"], data["loops"]):
        q = data["target"][offset : offset + length]
        n = data["normal"][offset : offset + length]
        offset += length
        # Always settle from this clip's own first pose. Give cycles a complete
        # lead-in and overlap their transient tails before emitting frame zero.
        order = ([0] * 20 + list(range(1, length - 1)) if loop else [0] * 27) + list(range(length))
        prev = q[0]
        axis = n[0]
        x = prev + axis * (0.003 + bias) * freedom
        vel = np.zeros_like(x)
        keep = []
        for i in order:
            step = (q[i] - prev) / (RATE // 60)
            for k in range(1, 1 + RATE // 60):
                u = k / (RATE // 60)
                ref = prev + k * step
                normal = axis + u * (n[i] - axis)
                normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=0.2)
                x[pinned] = ref[pinned]
                a.particle_q.assign(x)
                a.particle_qd.assign(vel)
                a.clear_forces()
                solver.step(a, c, control, None, dt)
                raw = c.particle_q.numpy()
                # Body contact against the fitted, moving normal field. Finite
                # sliding tethers stop slack drifting through the articulated limb.
                d = raw - ref
                depth = (d * normal).sum(1, keepdims=True)
                slip = d - depth * normal
                slip *= np.minimum(
                    0.993, limit / np.linalg.norm(slip, axis=1, keepdims=True).clip(min=1.0e-7)
                )
                dist = np.clip(
                    depth * 0.974 + 0.026 * (0.003 + bias) * freedom, -0.002 * freedom, limit
                )
                nxt = ref + slip + dist * normal
                nxt[:, 1] = np.maximum(nxt[:, 1], np.minimum(0.0, ref[:, 1]))
                nxt[pinned] = ref[pinned]
                vel = ((nxt - x) * 0.931 + step * 0.069) * RATE
                x = nxt
                a, c = c, a
            keep.append(x - q[i])
            prev, axis = q[i], n[i]
        delta = np.stack(keep[-length:])
        if loop:
            delta[-1] = delta[0] = 0.5 * (delta[0] + delta[-1])
        if not np.isfinite(delta).all() or abs(delta[:, pinned]).max() > 1.0e-6:
            raise ValueError(f"{name} has invalid drape")
        stats[str(name)] = dict(
            samples=int(length),
            peak_mm=float(np.linalg.norm(delta, axis=2).max() * 1000),
            pin_mm=float(abs(delta[:, pinned]).max() * 1000),
        )
        result.append(delta)
        print(name, stats[str(name)], flush=True)
    return np.vstack(result)[:, inverse], dict(
        solver="Newton VBD",
        newton=nt.__version__,
        rate=RATE,
        iterations=7,
        nodes=len(pinned),
        triangles=len(data["faces"]),
        pins=int(pinned.sum()),
        clips=stats,
    )


if __name__ == "__main__":
    local()
    folder = work(sys.argv[1])
    src = folder / "pattern.npz"
    with np.load(src, allow_pickle=False) as archive:
        data = dict(archive)
    with lease("Dad fabric / Newton VBD", 6):
        delta, report = solve(data)
    report["source"] = sha(src)
    with (folder / "drape.npz").open("xb") as file:
        np.savez(file, delta=delta, report=json.dumps(report))
