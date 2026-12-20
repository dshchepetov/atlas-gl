"""Immutable casting profiles. Roles, time and secondary motion belong to Takes."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from network import check, number
from portrait import CONTOURS


@dataclass(frozen=True)
class Profile:
    name: str
    reference: str
    arms: tuple
    legs: tuple
    shoulder: float
    neck: float
    stance_width: float
    taper: float
    hip: float
    build: float
    head: tuple
    skin: str
    cheeks: str
    hair: str
    brows: str
    iris: str
    lids: float
    lash: float
    beard: bool
    contour: str
    eye_width: float
    eye_y: float
    iris_size: float
    smile_width: float
    nose_y: float
    nose: float
    top: str
    fabric: str
    rib: str
    pants: str
    footwear: str
    breath: float
    energy: float

    @property
    def standing(self):
        return 2315 - 750 * sum(self.legs) / 842

    def face_frame(self, rotation):
        return rotation * np.asarray(self.head)


def registry(rows):
    check(isinstance(rows, dict) and "sam" in rows, "Missing default profile")
    resolved = {}

    def resolve(name, seen):
        check(
            isinstance(name, str)
            and re.fullmatch("[a-z][a-z0-9_]{0,47}", name)
            and name in rows
            and name not in seen,
            "Unknown or cyclic profile",
        )
        if name in resolved:
            return resolved[name]
        obj = rows[name]
        check(isinstance(obj, dict), "Character fields")
        row = {}
        if "extends" in obj:
            row.update(vars(resolve(obj["extends"], seen | {name})))
            row.pop("name")
        row.update({k: v for k, v in obj.items() if k != "extends"})
        check(set(row) == set(Profile.__annotations__) - {"name"}, "Profile fields for " + name)
        for key, n, lo, hi in [
            ("arms", 2, 220, 325),
            ("legs", 2, 360, 485),
            ("head", 3, 0.84, 1.15),
        ]:
            v = row[key]
            check(
                isinstance(v, (tuple, list))
                and len(v) == n
                and all(number(t) and lo <= t <= hi for t in v),
                key,
            )
            row[key] = tuple(v)
        p = Profile(name, **row)
        for v, lo, hi in [
            (p.shoulder, 130, 185),
            (p.hip, 90, 125),
            (p.neck, 301, 410),
            (p.stance_width, 105, 185),
            (p.taper, 0.64, 1.05),
            (p.build, 0.8, 1.2),
            (p.lids, 0.35, 1.1),
            (p.eye_width, 45, 68),
            (p.eye_y, -20, 15),
            (p.iris_size, 0.75, 1.4),
            (p.smile_width, 60, 106),
            (p.nose_y, 41, 69),
            (p.lash, 0, 1),
            (p.nose, 0.65, 1.2),
            (p.breath, 0, 1.5),
            (p.energy, 0.5, 1.5),
        ]:
            check(number(v) and lo <= v <= hi, "Proportions for " + name)
        check(
            all(
                isinstance(v, str) and re.fullmatch("[0-9a-fA-F]{6}", v)
                for v in (p.skin, p.cheeks, p.brows, p.iris, p.fabric, p.rib, p.pants)
            ),
            "Profile palette",
        )
        check(isinstance(p.contour, str) and p.contour in CONTOURS, "Unknown facial contour")
        check(
            isinstance(p.beard, bool)
            and p.hair in ("quiff", "tousled", "bun")
            and p.top in ("tee", "hoodie", "cardigan")
            and p.footwear in ("sneakers", "socks", "flats"),
            "Unknown costume or groom",
        )
        check(
            isinstance(p.reference, str) and p.reference,
            "Provide the name of the reference profile",
        )
        resolved[name] = p
        return p

    for name in rows:
        resolve(name, set())
    return resolved


SOURCE = Path(__file__).with_name("profiles.json")
PROFILES = registry(json.loads(SOURCE.read_text(encoding="utf8")))
DEFAULT = PROFILES["sam"]


def profile(name):
    check(isinstance(name, str) and name in PROFILES, "Unknown character " + str(name))
    return PROFILES[name]
