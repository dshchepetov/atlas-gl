"""Generate example scenes locally. Use atlas.py flight to compile the camera keys."""

import copy
import json
import subprocess
import sys
from pathlib import Path

from props import ROOT, D, sim

subprocess.run([sys.executable, "-B", str(ROOT / "examples/village/build.py")], check=True)
V = Path("cache/village")


def read(name):
    return json.loads((ROOT / "examples" / (name + ".json")).read_text(encoding="utf-8-sig"))


def save(name, row):
    (D / (name + ".json")).write_text(
        json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def part(name, kind="structure"):
    row = dict(
        mesh=f"cache/cinema/{name}.npz",
        texture=f"cache/cinema/{name}.png",
        source="examples/cinema/props.py",
        license="MIT and Poly Haven CC0 materials, see CREDITS.md",
        kind=kind,
    )
    if kind == "mover":
        row.update(transport="envoy")
    else:
        row.update(part=name)
    return row


m = read("village/site")
m["objects"].append(part("Wagon", "mover"))
m["variants"] = [part(name) for name in ("Stone", "Shot", "Wall")]
save("site", m)


def date(dt, start=0, state=""):
    return {
        "kind": "date",
        "cue": "Time of day",
        "text": "Sterzing" + state,
        "size": 40,
        "in": start,
        "out": dt,
        "screen": [0.855, 0.917],
    }


def new(name, dt):
    r = read(name)
    r.update(
        seconds=dt, world="cache/cinema/site.json", source="Illustrative village and vehicle study"
    )
    r["layers"] = [
        date(dt),
        dict(kind="world", cue="Show the crossing", out=dt, **{"in": 0}),
        dict(
            kind="route",
            cue="Pass through the gate",
            out=dt,
            land=dt - 0.3,
            style="gold",
            path3d=(V / "crossing.npy").as_posix(),
            **{"in": 0},
        ),
    ]
    return r


# Existing offline grids retain their original centre and scale.
wide = read("overview")
wide.update(era=m["era"], seconds=3)
wide["layers"] = wide["layers"][:1]
wide["layers"][0].update(out=3, land=2.65)
hill = read("terrain")
hill.update(era=m["era"], seconds=3, focus="Descend towards the town")
hill["spatial"].update(site=m["site"], before="The pass above town", after="The valley floor")
path = hill["layers"][0]["path"]
path = path[path.index([11.439, 46.89]) :][::-1]
path[-1] = m["anchor"]
hill["layers"][0].update(out=3, land=2.3, path=path)
hill["probe"].update(times=[0.2, 1.3, 2.5], points=[path[0], path[-4], path[-2]])
street = new("gate", 4)
street["probe"].update(
    times=[0.7, 2.37, 3.75], points=[[82, -48, 12.15], [15, -48, 11], [-42, -48, 9.5]]
)
for key, spec in zip(("wide", "terrain", "street"), (wide, hill, street)):
    spec.pop("camera", None)
    save(key, spec)

r = new("gate", 6)
r["layers"][-1].update(transport="envoy", land=5.9)
r["camera"] = [
    [0, 108, -72, 23, 91, -48, 10],
    [2, 96, -69, 20, 81, -48, 10],
    [4, 71, -89, 38, 51, -48, 11],
    [6, 42, -150, 84, 38, -48, 11],
]
r["probe"]["times"] = [0.3, 2.9, 5.6]
r["probe"]["points"] = [[92, -48, 13], [71, -48, 15], [34, -48, 27]]
r["cinema"] = dict(
    group=dict(
        kind="caravan",
        count=18,
        files=1,
        spacing_m=8.5,
        lane_m=2.8,
        lead_m=62,
        size_m=[6.5, 2.5, 3.5],
        source="Illustrative dimensions, animation time compressed",
    )
)
save("convoy", r)
r = new("gate", 5)
r["layers"] = [r["layers"][1], date(2.5, 0, "   /   Morning"), date(5, 2.5, "   /   Evening")]
for e in r["layers"][1:]:
    e["screen"][0] = 0.817
r["camera"] = [
    [0, 94, -64, 21, 55, -48, 11],
    [2.5, 82, -60, 18, 55, -48, 11],
    [5, 70, -55, 14, 55, -48, 11],
]
r["probe"] = dict(times=[0.3, 2.5, 4.7], points=[[53, -48, 10], [55.6, -48, 11], [56, -47, 11]])
r["spatial"].update(
    reason="blocked", before="The bridge is passable", after="A stone barricade blocks the bridge"
)
r["cinema"] = dict(
    epochs=[
        dict(at=0, order=1, date="Morning", show=[], source="Test state A"),
        dict(at=2.5, order=2, date="Evening", show=["Wall"], source="Test state B"),
    ],
    rays=[
        dict(at=at, visible=ok, **{"from": [63, -48, 10.05], "to": [41, -48, 10.05]})
        for at, ok in [(1, True), (3, False)]
    ],
)
save("states", r)
r = copy.deepcopy(r)
r["layers"] = [r["layers"][0], date(5)]
r["camera"] = [
    [0, 69, -55, 14, 55, -48, 10.7],
    [2, 64, -57, 13, 54, -48, 10.5],
    [5, 57, -60, 17, 51, -48, 9.7],
]
r["probe"] = dict(times=[0.1, 1.8, 4.7], points=[[55.7, -48, 11], [56, -49, 11.5], [51, -47, 11.6]])
r["spatial"].update(before="The barricade stands", after="The centre of the barrier gives way")
r["cinema"] = dict(impact=sim)
save("impact", r)
print("Created camera inputs, convoy.json, states.json and impact.json under cache/cinema/")
