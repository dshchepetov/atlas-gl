"""Shared instance transforms for the shadow, reflection and colour passes."""

import numpy as np
from glkit import Target, attr, bind, g, matrix, u


class Batch:
    kind = "structure"

    def __init__(self, key, mesh):
        self.key, self.mesh = key, mesh
        self.count = mesh.count
        g.glBindVertexArray(mesh.vao)
        self.buffer = g.glGenBuffers(1)
        g.glBindBuffer(g.GL_ARRAY_BUFFER, self.buffer)
        for i in range(4):
            attr(3 + i, 4, 16, 4 * i)
            g.glVertexAttribDivisor(3 + i, 1)

    def upload(self, poses):
        self.n = len(poses)
        if self.n:
            data = np.ascontiguousarray(poses.transpose(0, 2, 1), dtype="f4")
            g.glBindBuffer(g.GL_ARRAY_BUFFER, self.buffer)
            g.glBufferData(g.GL_ARRAY_BUFFER, data.nbytes, data, g.GL_STREAM_DRAW)

    def draw(self, prog=None, t=0):
        if not self.n:
            return
        g.glBindVertexArray(self.mesh.vao)
        if prog:
            bind(0, self.mesh.tx)
            u(prog, "object", {"terrain": 0, "trees": 2}.get(self.mesh.kind, 1))
            u(prog, "batch", 1)
        g.glDrawElementsInstanced(g.GL_TRIANGLES, self.count, g.GL_UNSIGNED_INT, None, self.n)
        if prog:
            u(prog, "batch", 0)


def prepare(world, stage):
    """Return a per-exposure callback. The static passes are already complete."""
    if not stage.dynamic and not stage.group:
        return None
    base = world.shadow[0]
    target = Target(base.w, base.h, True, False)
    depth = world.c.load("world_instances")
    batches = []
    if stage.group:
        mover = next(o for o in world.objs if o.kind == "mover")
        world.objs.remove(mover)
        batches.append(Batch(None, mover))
    for key in sorted(stage.dynamic):
        batches.append(Batch(key, world.Mesh(stage.parts[key])))
    world.solid.extend(batches)
    world.objs[0:0] = batches

    def draw(t):
        transforms = stage.at(t)
        for obj in batches:
            obj.upload(transforms.get(obj.key, []))
        # Restore static shadows between exposures. Moving bodies cannot leave shadows behind.
        g.glBindFramebuffer(g.GL_READ_FRAMEBUFFER, base.id)
        g.glBindFramebuffer(g.GL_DRAW_FRAMEBUFFER, target.id)
        g.glBlitFramebuffer(
            0, 0, base.w, base.h, 0, 0, target.w, target.h, g.GL_DEPTH_BUFFER_BIT, g.GL_NEAREST
        )
        target.use()
        g.glEnable(g.GL_DEPTH_TEST)
        g.glUseProgram(depth)
        matrix(depth, "vp", world.light[0])
        for obj in batches:
            obj.draw()
        bind(1, target.depth)

    return draw
