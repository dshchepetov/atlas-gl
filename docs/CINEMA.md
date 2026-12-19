# From the Alps to the bridge

Follow the [setup guide](../README.md#render-the-bridge) and run these commands from the repository root with the virtual environment active. All examples here are illustrative. The roads, vehicles and events are fictional.

## Reuse a site

```sh
python atlas.py find "Vipiteno"
python examples/cinema/build.py
python atlas.py bind examples/gate.json --out output/my-site
```

Search checks names and aliases. Use `--year` for sites with a documented range in `years` or an exact list of `snapshots`. The demo town has no historical dates. To [register your own site](SCENES.md), record its sources, accuracy and rights first.

The [builder](../examples/cinema/build.py) writes examples to `cache/cinema/`. Copy files you want to edit before rebuilding. `bind` writes `output/my-site/bound.json` with the selected manifest's digest. If that manifest changes, review the new version and bind again in a fresh folder.

## Match the approach across three shots

```sh
python atlas.py flight cache/cinema/wide.json cache/cinema/terrain.json cache/cinema/street.json --out output/trip
python atlas.py render output/trip/wide.json --draft
python atlas.py render output/trip/terrain.json --draft
python atlas.py render output/trip/street.json --draft
```

Cut between the three MP4s in that order. Each has a separate route and camera. The site supplies `anchor` in longitude and latitude, `anchor_source` and the street camera's start and end distances along the route in `approach_m`. The map cameras turn towards the street's initial bearing. The street render checks the camera path against the geometry.

Use a new folder under `output/` for another compilation and a new `--name` for another MP4. Each clip has a matching `.atlas.json` file in `output/`.

## Measure the route and check visibility

Open `output/terrain-draft.atlas.json`. Under `cinema.terrain`, key `0` is the route's layer index. Heights come from the elevation grid before visual exaggeration. `climb_m` and `descent_m` are cumulative. `steepest_pct` is the signed grade of the steepest sampled segment. Results depend on grid resolution and route placement.

```sh
python atlas.py render cache/cinema/states.json --draft
```

The same line of sight is clear at one second and blocked at three. Each entry in `cinema.rays` uses `from` and `to` in metres, plus `at` in seconds. The report names the first obstacle and its distance. A conflicting `visible` expectation stops the render. These rays test static geometry in the selected state.

## Change the crossing over time

In `states.json`, the first entry in `cinema.epochs` starts at zero. At 2.5 seconds the evening caption appears with the `Wall` mesh from the site's `variants`. Each state needs a source, increasing `order`, a matching date layer and at least 1.4 seconds on whole frames. Keep permanent buildings in `objects`. Use a separate shot for travel over changing ground.

## Fit a column through the gate

```sh
python atlas.py render cache/cinema/convoy.json --draft
```

The example sends 18 lorries across the bridge. In `cinema.group`, set `count`, the number of lanes in `files`, spacing along and across the route in `spacing_m` and `lane_m`, and length, width and height in `size_m`. Pair `army`, `caravan` or `fleet` with the corresponding `army`, `envoy` or `ship` mover mesh. The renderer checks lane support and portal width. Inspect `cinema.group` in the report for the formation's dimensions.

## Simulate a hit on the wall

Only this shot needs the optional Physika package.

```sh
python -m pip install physika==0.2.1
python atlas.py render cache/cinema/impact.json --draft
```

[The example](../examples/cinema/props.py) builds 35 separate blocks. The solver compares the impact with a control run where the projectile passes above the wall, then repeats the calculation. Check `cinema.impact` for `affected` and `replayed`. Use `cascade` or `spill` in an isolated shot with a matching mesh for each moving body. The replay checks repeatability under the supplied assumptions.
