"""Local period site catalogue. Never infer rights or edit a released site."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from atlas_spatial import check_world, need, site_files, validate_detail
from contracts import project_file


def export_mesh(objects, destination, smooth=False):
    """Run in the project bpy environment. One baked, opaque sRGB atlas per group."""
    import bpy
    import numpy as np

    out = Path(destination).resolve()
    need(
        out.suffix == ".npz"
        and out.is_relative_to(ROOT / "assets" / "atlas_sites")
        and not out.exists(),
        "new site mesh path required",
    )
    verts, uvs, faces = [], [], []
    offset = 0
    graph = bpy.context.evaluated_depsgraph_get()
    for original in objects:
        obj = original.evaluated_get(graph)
        mesh = obj.to_mesh()
        try:
            need(mesh and mesh.uv_layers.active and mesh.polygons, "UV mesh required")
            mesh.calc_loop_triangles()
            xyz = np.asarray([v.co[:] for v in mesh.vertices])
            matrix = np.asarray(obj.matrix_world)
            xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
            verts.append(xyz[[l.vertex_index for l in mesh.loops]])
            uvs.append(np.asarray([x.uv[:] for x in mesh.uv_layers.active.data]))
            faces.append(np.asarray([t.loops[:] for t in mesh.loop_triangles]) + offset)
            offset += len(mesh.loops)
        finally:
            obj.to_mesh_clear()
    need(offset > 0, "empty collection")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            v=np.vstack(verts).astype("f4"),
            uv=np.vstack(uvs).astype("f4"),
            f=np.vstack(faces).astype("u4"),
            smooth=bool(smooth),
        )


def register(path):
    doc = json.loads(project_file(str(path)).read_text(encoding="utf-8-sig"))
    detail = dict(
        level="diorama",
        site=doc["site"],
        precision=doc["precision"],
        reason="other",
        before="Location before",
        after="Location after",
    )
    validate_detail(detail)
    need(
        doc.get("rights") == "verified" and doc.get("era") and doc.get("registry"),
        "check the period registry and rights first",
    )
    project_file(doc["registry"])
    out = ROOT / "assets" / "atlas_sites" / doc["site"] / "site.json"
    need(
        not out.exists() and out.resolve().is_relative_to(ROOT / "assets" / "atlas_sites"),
        "use a new site revision",
    )
    doc["files"] = site_files(doc)
    check_world(
        doc, dict(spatial=detail, era=doc["era"], world=out.relative_to(ROOT).as_posix()), False
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False, allow_nan=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--register", type=Path)
    opt = ap.parse_args()
    if opt.register:
        print(register(opt.register))
    else:
        for path in sorted((ROOT / "assets" / "atlas_sites").glob("*/site.json")):
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            print(obj["site"], obj["era"], obj["precision"], obj["source"])
