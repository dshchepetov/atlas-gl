"""Compile shared beats once in performance time, including for offline physics."""

import re

import acting
import actor
import handling
import hands
import locations
import numpy as np
from network import check, number
from stage import ease, mix

SIDES = {"left": -1, "right": 1}


def timing(row, duration):
    v = row.get("times")
    check(
        isinstance(v, list)
        and len(v) == 4
        and all(number(t) for t in v)
        and 0 <= v[0] < v[1] < v[2] < v[3] <= duration,
        "Order approach, contact, release, retreat",
    )
    return v


def bindings(spec, objects=None):
    takes = spec.get("performances", {})
    groups = spec.get("ensembles", {})
    check(isinstance(groups, dict) and len(groups) <= 16, "Check ensembles")
    result = {}
    for name, g in groups.items():
        check(
            isinstance(name, str)
            and re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,31}", name)
            and isinstance(g, dict)
            and set(g) <= {"members", "touch", "looks", "exchange"},
            "Unknown ensemble direction",
        )
        cast = g.get("members")
        check(
            isinstance(cast, list)
            and 2 <= len(cast) <= 8
            and all(
                isinstance(k, str)
                and re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,31}", k)
                and k in takes
                and isinstance(takes[k], dict)
                for k in cast
            )
            and len(set(cast)) == len(cast)
            and not set(cast) & result.keys(),
            "Give each role one distinct performance per ensemble",
        )
        length = takes[cast[0]].get("seconds")
        check(
            number(length)
            and all(
                takes[k].get("seconds") == length
                and takes[k].get("stance", "stand") == "stand"
                and "handling" not in takes[k]
                for k in cast
            ),
            "Use standing roles on one timeline and put shared handling on the ensemble",
        )
        result.update({k: {"group": name, "touch": []} for k in cast})
        if "exchange" in g:
            x = g["exchange"]
            check(isinstance(x, dict) and "owners" in x, "Assign both owners")
            owners = x["owners"]
            check(
                isinstance(owners, dict)
                and set(owners) == set(SIDES)
                and all(k in cast for k in owners.values())
                and owners["left"] != owners["right"],
                "Give each side of the object to a different role",
            )
            shared = {k: v for k, v in x.items() if k != "owners"}
            check(
                isinstance(shared.get("object"), dict) and shared["object"].get("style") != "mesh",
                "Exchange a round procedural prop",
            )
            move = handling.Handling(shared, length)
            if objects is not None:
                objects[name] = move
            check(move.solid.yaw and len(move.grips) == 2, "Two grips on a round prop required")
            early, late = sorted(move.grips.values(), key=lambda v: v[1])
            check(
                early[1] < late[1] <= early[2] - 0.08 and early[2] < late[2],
                "Show both owners supporting the object through the exchange",
            )
            for side, key in owners.items():
                result[key].update(side=SIDES[side], exchange=shared)
        for action in ("touch", "looks"):
            rows = g.get(action, [])
            check(isinstance(rows, list) and len(rows) <= 64, "Check partner cues")
            spans = {}
            for row in rows:
                check(isinstance(row, dict), "Use timed directions")
                times = timing(row, length)
                if action == "touch":
                    pt = row.get("point")
                    kind = row.get("kind", "index")
                    check(
                        kind in ("index", "high_five")
                        and set(row) - {"kind"} == {"right", "left", "point", "times"}
                        and row["right"] in cast
                        and row["left"] in cast
                        and row["right"] != row["left"]
                        and isinstance(pt, list)
                        and len(pt) == 3
                        and all(number(v) for v in pt)
                        and min(np.diff(times)) >= 0.08,
                        "Touch needs opposite hands and an xyz point",
                    )
                    for side, m in SIDES.items():
                        key = row[side]
                        result[key]["touch"].append(dict(side=m, point=pt, times=times, kind=kind))
                    slots = [(row[k], k) for k in SIDES]
                else:
                    check(
                        set(row) == {"from", "to", "times"}
                        and row["from"] in cast
                        and row["to"] in cast + (["@item"] if "exchange" in g else [])
                        and row["from"] != row["to"],
                        "Look at another role or the shared prop",
                    )
                    slots = [row["from"]]
                for slot in slots:
                    check(
                        all(a >= times[3] or b <= times[0] for a, b in spans.get(slot, [])),
                        "Overlapping partner cues on the same control",
                    )
                    spans.setdefault(slot, []).append((times[0], times[3]))
    return result


def performances(spec):
    objects = {}
    roles = bindings(spec, objects)
    takes = {}
    for key, data in spec.get("performances", {}).items():
        role = roles.get(key, {})
        move = objects[role["group"]] if "side" in role else None
        takes[key] = acting.Take(data, role, move)
    return takes


def audit(poses, cast, t, report):
    count = 0
    for key, p in poses.items():
        take = cast[key]
        active = {e["side"] for e in take.binding["touch"] if e["times"][0] <= t <= e["times"][3]}
        if take.side:
            active.add(take.side)
        for side in active:
            hand = p["hands"][side]
            degrees = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            ((hand["w"] - hand["b"]) @ hand["basis"][:, 1]) / take.rig.arms[1],
                            -1,
                            1,
                        )
                    )
                )
            )
            check(degrees < 60, f"{key} wrist bends {degrees:.1f} degrees at {t:.3f}s")
            report["peak_wrist_deg"] = max(report["peak_wrist_deg"], round(degrees, 3))
            if hand.get("attached"):
                error = np.linalg.norm(
                    hand["w"] + hand["basis"] @ hand["paths"][1][-1] - hand["socket"]
                )
                check(error < 0.001, "Grip drift in depth")
                count += 1
    report["shared_samples"] += int(count == 2)


class Shot:
    def __init__(self, row, takes, duration, groups, channel="studio"):
        self.setting = locations.Setting(row, channel)
        check(
            set(row)
            <= {
                "id",
                "scene",
                "frames",
                "cue",
                "source",
                "check",
                "offset",
                "camera",
                "no_contact_reason",
                "hold",
                "ensemble",
                "setting",
            },
            "Unexpected cast shot field",
        )
        name = row.get("ensemble")
        check(isinstance(name, str) and name in groups, "Unknown ensemble")
        self.script = groups[name]
        self.cast = {k: takes[k] for k in self.script["members"]}
        check(
            all(row.get("offset", 0) + duration <= v.duration + 1e-6 for v in self.cast.values()),
            "Cut exceeds ensemble performance",
        )
        self.camera = acting.Track("camera", row.get("camera", [[0, [540, 1235, 0.68]]]), duration)
        self.owners = self.script.get("exchange", {}).get("owners", {})

    def poses(self, t):
        poses = {k: v.pose(t) for k, v in self.cast.items()}
        for look in self.script.get("looks", []):
            a, b, c, d = look["times"]
            if a < t < d:
                p = poses[look["from"]]
                target = look["to"]
                dest = (
                    poses[self.owners["right"]]["item"][1]
                    if target == "@item"
                    else poses[target]["head"]
                )
                local = p["rotation"].T @ (dest - p["head"])
                gaze = np.tanh(local[:2] / [390, 340]) * 0.84
                weight = ease(a, b, t)
                if a < t < b:
                    weight = acting.performance.look(
                        (t - a) / (b - a), b - a, np.linalg.norm(gaze - p["gaze"]), p["life"]
                    )
                p["gaze"] = mix(p["gaze"], gaze, weight * (1 - ease(c, d, t)))
        return poses

    def sample(self, t, shot_time, s, report=None):
        poses = self.poses(t)
        if report is not None:
            audit(poses, self.cast, t, report)
        self.setting.frame(s, t, self.camera(shot_time), shared=len(poses) == 2)
        tracks, links = {}, []
        item = None
        for key, p in poses.items():
            if s:
                actor.draw(s, t, p, background=False, props=False)
            marks, local = actor.marks(p)

            def label(k):
                return k if k is None or k.split(".")[0] == "item" else key + "." + k

            tracks.update({label(k): v for k, v in marks.items()})
            links.extend((kind, label(a), label(b)) for kind, a, b in local)
            if "item" in p:
                item = p["item"]
        if item and s:
            item[0].draw(s, *item[1:])
        for event in self.script.get("touch", []):
            if event["times"][1] <= t <= event["times"][2]:
                a, b = event["right"], event["left"]
                pad = "palm" if event.get("kind") == "high_five" else "tip"
                for key, m in [(a, 1), (b, -1)]:
                    hand = poses[key]["hands"][m]
                    point = (
                        hand["tip"] if pad == "tip" else hand["w"] + hand["basis"] @ hands.PALM_PAD
                    )
                    check(np.linalg.norm(point - event["point"]) < 0.001, "Missed partner contact")
                links.append(("joint", a + ".R." + pad, b + ".L." + pad))
                if report is not None:
                    report[pad + "_samples"] += 1
        return tracks, links
