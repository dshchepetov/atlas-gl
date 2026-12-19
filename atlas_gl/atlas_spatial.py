"""Validation for a stylised landscape, a camera and a named focal action."""

import hashlib
import re

REASONS = {"inside", "detour", "blocked", "sight", "grade", "scale", "other"}
LEVEL = {"T": "terrain", "D": "diorama"}


def need(ok, msg):
    if not ok:
        raise ValueError("Atlas spatial: " + msg)


def validate_detail(p):
    need(
        isinstance(p, dict)
        and set(p) == {"level", "reason", "site", "precision", "before", "after"},
        "use level, reason, site, precision, before and after",
    )
    need(all(isinstance(x, str) and x.strip() for x in p.values()), "invalid spatial values")
    need(p["level"] in LEVEL.values() and p["reason"] in REASONS, "invalid spatial choice")
    need(
        p["reason"] != "inside" or p["level"] == "diorama",
        "use real geometry for buildings and gates",
    )
    need(p["precision"] in ("documented", "approximate"), "state precision")
    need(re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,79}", p["site"]), "use a stable site/era ID")
    need(
        all(
            6 <= len(p[k].strip()) <= 160
            and p[k].lower() not in ("unknown", "pending", "placeholder")
            for k in ("before", "after")
        )
        and p["before"].strip().casefold() != p["after"].strip().casefold(),
        "specify two distinct visible states",
    )


def site_files(manifest):
    from contracts import project_file

    files = {}
    registry = project_file(manifest["registry"])
    files[manifest["registry"]] = hashlib.sha256(registry.read_bytes()).hexdigest()
    for obj in manifest["objects"] + manifest.get("variants", []):
        for field in ("mesh", "texture"):
            ref = obj[field]
            with project_file(ref).open("rb") as f:
                files[ref] = hashlib.file_digest(f, "sha256").hexdigest()
    return files


def check_world(m, spec, demo):
    need(
        m.get("site") == spec["spatial"]["site"] and m.get("era") == spec["era"],
        "world site or period mismatch",
    )
    need(
        m.get("rights") == ("demo" if demo else "verified")
        and m.get("source")
        and m.get("license"),
        "unverified world rights or source",
    )
    need(
        m.get("precision") in ("approximate", "documented")
        and (spec["spatial"]["precision"] == "approximate" or m["precision"] == "documented"),
        "false precision",
    )
    need(m.get("units") == "m" and m.get("objects"), "provide metre-scale site objects")
    roles = set()
    for obj in m["objects"]:
        need(
            obj.get("kind") in ("terrain", "structure", "trees", "water", "deck", "mover")
            and all(obj.get(k) for k in ("mesh", "texture", "source", "license")),
            "unsupported or unsourced mesh",
        )
        roles.add(obj["kind"])
    need({"structure", "terrain"} <= roles, "diorama needs real structures on land")
    names = set()
    for part in m.get("variants", []):
        key = part.get("part")
        need(
            isinstance(key, str)
            and key
            and key not in names
            and part.get("kind") in ("terrain", "structure", "deck", "trees")
            and all(part.get(k) for k in ("mesh", "texture", "source", "license")),
            "provide a unique named, sourced variant mesh",
        )
        names.add(key)
    if not demo:
        need(
            spec["world"] == "assets/atlas_sites/" + m["site"] + "/site.json",
            "use the shared period site library",
        )
        need(m.get("registry"), "missing period registry")
        need(
            m.get("files") and m["files"] == site_files(m),
            "location inputs changed or not registered",
        )
