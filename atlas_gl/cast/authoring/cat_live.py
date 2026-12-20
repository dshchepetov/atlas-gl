"""Stateful local tissue dynamics for animated or externally posed Boris palettes."""

from math import ceil

import numpy as np
from cat_dynamics import BELLY, CHEEKS
from scipy.sparse import coo_matrix


class Tissue:
    """One instance per actor. Keys are immutable. Reinitialise at a camera
    discontinuity with reset(), but keep state between contiguous clips.
    Positions and collision planes are in metres in the actor's parent frame.
    A plane is (unit normal facing free space, offset along normal).
    """

    def __init__(self, cat):
        if not cat.feline:
            raise ValueError("Expected feline-v4")
        self.pivots = cat.bind[24:27, :, 3].astype(float)
        self.settings = np.array([BELLY, CHEEKS, CHEEKS])
        self.omega = 2 * np.pi * self.settings[:, 0, None]
        self.damping = 2 * self.omega * self.settings[:, 1, None]
        self.limit = self.settings[:, 2, None]
        self.probes = []
        # Sparse row for each deformable surface vertex. Displace a mass only
        # along the plane normal by the penetration divided by the skin weight.
        v = cat.vertices
        ids = v[:, 6:10].astype(int)
        weights = v[:, 10:14]
        for j in (24, 25, 26):
            fraction = (weights * (ids == j)).sum(axis=1)
            use = (fraction > 0.18) & (v[:, 17] == (1 if j == 24 else 3))
            points = np.column_stack((v[use, :3], np.ones(use.sum())))
            row, col = np.nonzero(weights[use])
            vals = (points[row] * weights[use][row, col, None]).ravel()
            columns = (ids[use][row, col, None] * 4 + np.arange(4)).ravel()
            op = coo_matrix(
                (vals, (np.repeat(row, 4), columns)), shape=(len(points), 4 * len(cat.bind))
            )
            self.probes.append((op.tocsr(), fraction[use]))
        self.reset()

    def reset(self):
        self.last = None
        self.x = np.zeros((3, 3))
        self.v = np.zeros_like(self.x)
        self.acc = np.zeros_like(self.x)
        self.velocity = None
        self.contacts = 0

    def step(self, keys, dt=1 / 60, origin=(0, 0, 0), planes=(((0, 1, 0), 0.0),), basis=None):
        """Return a fresh local palette. Advance once per time step, then share
        the result between cameras. External placement affects inertia only."""
        if not 0 < dt <= 0.1:
            raise ValueError("Subdivide long steps, or reset after a cut")
        frame = np.eye(3) if basis is None else np.asarray(basis, float)
        if basis is not None and (
            frame.shape != (3, 3)
            or not np.allclose(frame.T @ frame, np.eye(3))
            or np.linalg.det(frame) < 0
        ):
            raise ValueError("Expected a rigid rotation")
        keys = np.asarray(keys)
        out = keys.copy()
        anchors = np.einsum("ijk,ik->ij", keys[[1, 4, 4]], self.pivots)[:, :3]
        anchors[0] = 0.64 * anchors[0] + 0.36 * (keys[2] @ self.pivots[0])[:3]
        support = keys[[1, 4, 4], :3, :3]
        axes = frame @ support
        location = anchors @ frame.T + origin
        gravity = -9.81 * axes[:, 1, :]
        if self.last is None:
            self.gravity0 = gravity
        else:
            velocity = (location - self.last) / dt
            if self.velocity is not None:
                accel = 2 * (velocity - self.velocity) / (dt + self.dt)
                # Reduce sampling noise. The filter time constant is independent
                # of the renderer's refresh rate.
                self.acc += -np.expm1(-dt / 0.020) * (accel - self.acc)
            self.velocity = velocity
        self.last, self.dt = location, dt
        force = gravity - self.gravity0 - np.einsum("nji,nj->ni", axes, self.acc)
        steps = ceil(dt * 240)
        h = dt / steps
        for _ in range(steps):
            self.v += h * (force - self.damping * self.v - self.omega**2 * self.x)
            self.x += h * self.v
            self.bound()

        # Replace the baked displacement. The base transforms of whiskers
        # already contain the corresponding baked cheek translation.
        def pose():
            displacement = np.einsum("nij,nj->ni", support, self.x)
            squash = self.x[0, 1] / BELLY[2]
            out[24:27, :3, :3] = support
            out[24, :3, :3] *= 1.0 + squash * np.array([0.034, -0.040, 0.018])
            out[24:27, :3, 3] = (
                anchors
                + displacement
                - np.einsum("nij,nj->ni", out[24:27, :3, :3], self.pivots[:, :3])
            )
            out[33:35, :3, 3] = keys[33:35, :3, 3] + out[25:27, :3, 3] - keys[25:27, :3, 3]

        pose()
        self.contacts = 0
        for normal, offset in planes:
            n = np.asarray(normal, float)
            if n.shape != (3,) or not np.isclose(n @ n, 1.0):
                raise ValueError("Expected a unit plane normal")
            limit = offset - n @ origin
            local = n @ frame
            for i, (op, weight) in enumerate(self.probes):
                if local @ anchors[i] - limit > (0.19 if i == 0 else 0.13):
                    continue
                projection = (local @ out[:, :3, :]).ravel()
                gap = op @ projection - limit
                if gap.min() >= -1.0e-7:
                    continue
                direction = n @ axes[i]
                self.x[i] += direction * (-gap / weight).max()
                self.v[i] -= min(0.0, self.v[i] @ direction) * direction
                self.contacts += 1
                self.bound()
                pose()
        return out

    def bound(self):
        length = np.linalg.norm(self.x, axis=1, keepdims=True)
        self.x *= np.minimum(1.0, self.limit / np.maximum(length, 1.0e-12))
        outward = (self.x * self.v).sum(1, keepdims=True)
        self.v -= self.x * np.where(
            length >= self.limit, np.maximum(outward, 0.0) / self.limit**2, 0.0
        )
