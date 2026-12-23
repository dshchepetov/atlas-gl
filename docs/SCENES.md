# Directing a shot

[English](../README.md) · [Русский](../README.ru.md) · [Data credits](../CREDITS.md)

Start inside a writable checkout. Each scene is a UTF-8 JSON file. The CLI resolves the argument after `render` from your current directory. Paths *inside* the file start at the repository root. Asset paths must resolve to files inside the checkout.

## Change a route in five minutes

1. Duplicate [overview.json](../examples/overview.json) as `examples/trip.json`.
2. Change a middle pair in `layers[0].path`. Each pair is **longitude, latitude** in decimal degrees. Keep the shot on the supplied Alps grid for this first edit.
3. Set `layers[0].land` to `5.5`. The route now reaches its endpoint at 5.5 seconds and holds until the cut. For a different destination, move the corresponding label's `ll` too.
4. Preview the bend, arrival and final framing. Adjust the centre and width of the camera if the route gets too close to the edge.
5. Export a take with a new stem. Open the MP4 alongside the JSON receipt.

```sh
python atlas.py render examples/trip.json --draft --frame 2 5.5 6.8
python atlas.py render examples/trip.json --name trip-01
```

Every shot is 1.5–90 seconds long and must fit an integer number of frames at 30 or 60 fps. `16:9` produces 1920 × 1080 and `9:16` produces 1080 × 1920. Plan the vertical framing independently. Each layer has a short `cue` explaining its job and an `in` and `out` in local seconds. A label uses `ll` with an optional pixel `offset`, or `screen` normalized from the lower left. Set `size` in output pixels. Font styles are `title`, `serif`, `italic` and `small`.

## Overview and Terrain

| Field | Meaning |
| --- | --- |
| `origin`, `width_km` | Centre in longitude and latitude, and width of the square region in kilometres. Keep the far corners of the lens inside the region. |
| `camera` | Keys of `[seconds, longitude, latitude, width_km, tilt_deg, yaw_deg]`. Begin at zero and reach the end of the shot. Use a tilt of 1–61 degrees from vertical. |
| `map_data` | Optional offline NPZ containing `height` in metres, a 3072 × 3072 land mask, `origin` and `width_km`. Row zero faces south. |
| `relief`, `base_m`, `snow_m` | Visual height multiplier, local elevation datum and snow line. The gradient check uses the original heights. |
| `layers` | Ordered map events. The examples combine an animated `route` with optional labels. Add a `realm` only with dated geometry, meaning, source and uncertainty. |
| `route_preflight` | Set to `true` to block full video export when too much of a sampled land or water route crosses the wrong surface. Inspect `metrics.routes` even when the gate is disabled. |

For a closer flight, start from [terrain.json](../examples/terrain.json). `spatial` describes the reason for the move and what changes. Its `probe` identifies three instants and three map points. When showing a climb, keep all three anchors on the route and set `route_layer` to the zero-based route index. Atlas checks elevation change and samples visibility from the rendered depth buffer. This is a framing aid. It cannot verify the historical route.

### States, fronts and area names

[frontline.json](../examples/frontline.json) uses most of these fields. It runs offline on the supplied Alps grid.

| Layer | Field | Meaning |
| --- | --- | --- |
| `label` | `role` | `territory`, `region` or `sea` lays the name on the ground along an arc |
| `label` | `curve`, `angle` | bend from 0.025 to 0.14, turn from -50 to 50 degrees |
| `route` | `represents: "front"` | a line held by an army, drawn flat with a pale edge. Needs `style: "campaign"` |
| `route` | `side` | `attack` in red, `defence` in blue. Needs a `dated_source` |
| `route` | `established` | the front is there from the first frame |
| `route` | `break`, `split_at` | the second when a finished lane or front parts, and where along the line |
| `route` | `depart`, `hold_until`, `withdraw` | when an army or ship leaves, how long it waits at the end, and `[start, end, position]` for a retreat |
| `route` | `style: "street"`, `pulse_on_stop` | an old street, and one flash at the point where a gold route stops |
| `realm` | `hatch` | occupied land in stripes |
| `realm` | `wipe` | `["enter" or "leave", start, end, west, east]`, a change of rule that crosses the ground between two longitudes |
| `realm` | `meaning: "supply"` | the area that a depot or a port can feed |
| `route` | `lines: 2` | a double city wall |
| `date` | `period_ticks` | 2 to 12 ticks under one range of years |

A city with `focus` dims the ground around it for a moment.

### A different part of the world

Run `python atlas.py fetch-vectors` once to download Natural Earth physical layers. Remove `map_data` from **a copy** of a map scene. Choose a new `origin` and `width_km`, then update the camera, path, labels and any probes. The next render downloads Terrarium elevation tiles and stores them under `cache/geo/`. Only use this option when network access is intended. Keep the region local, avoid polar limits and check the [geographic credits](../CREDITS.md) for your destination.

## Diorama

The [bridge camera](../examples/gate.json), [wide shot](../examples/diorama.json), [flyover](../examples/flyover.json) and [portrait shot](../examples/portrait.json) all use the [same site](../examples/village/site.json). Units are metres with **Z up**. Each camera key is `[seconds, eyeX, eyeY, eyeZ, targetX, targetY, targetZ]`. The renderer interpolates camera positions and aim points separately.

* **Build** the sample by running `python atlas.py build`. This regenerates files inside `cache/village/`. The normal demo command also builds missing assets on demand.
* **Change the town** in [town.py](../examples/village/town.py). [stage.py](../examples/village/stage.py) defines the valley and main road. [layers.py](../examples/village/layers.py) generates stream and ground meshes. [fir.py](../examples/village/fir.py) distributes the forest. Move the road, arch and probe together.
* **Trace a route** using a NumPy `.npy` array of finite XYZ points with no repeated segments. Set `path3d` on the route layer. For a gate, `probe.portal` is a pair of points on opposite jambs. The path must cross between them. The 3D ribbon is occluded by walls. The preflight rejects intersections with architecture and gaps over 3 m above a supporting surface.
* **Supply a site** with a terrain mesh and a structure mesh, plus optional trees, deck and water. An NPZ contains vertices `v` (N × 3), `uv` (N × 2), triangle indices `f` (M × 3) and an optional scalar `smooth`. Each object has its own texture, source and license. [site_library.py](../atlas_gl/site_library.py) includes an optional Blender mesh export helper that uses `bpy` inside Blender.

Use `rights: "demo"` for illustrative test scenes. A `verified` world also requires a registry file and matching asset hashes. After checking your sources, run `python atlas_gl/site_library.py --register path/to/manifest.json` to record a new site in `assets/atlas_sites/<site>/site.json`. The tool records the files you provide. Rights and accuracy remain your responsibility.

## Why the road bends

The last segment of the [regional map](../examples/overview.json) shares its waypoints with the [approach flight](../examples/approach.json). The shorter candidate runs straight between its endpoints. The other follows the bends of an illustrative valley road. [profile_data.py](../examples/showreel/profile_data.py) samples both on the same elevation grid, before multiplying the relief for the camera.

| Sampled path | Approximate length | Highest sampled point |
| --- | ---: | ---: |
| Direct | 23.6 km | 1,900 m |
| Valley | 25.8 km | 1,000 m |

This is a comparison of two drawn alignments on a resampled DEM. Both heights are rounded to the nearest hundred metres. The studio town is a separate, stylised model in local coordinates.

![The low camera approaches the same gate as the overhead camera](gate.jpg)

At the bridge, [gate_test.py](../examples/showreel/gate_test.py) first verifies a clear centreline against the actual town mesh. It offsets a short test segment by six metres and uses the same triangle test as the renderer to locate the first obstruction. The coral overlay in the film stops at that point. The valid route continues below the arch. The two cameras use the same local time, so cutting back to the wider view preserves the position of the moving line.

To inspect the numbers, run these commands after building the town.

```sh
python examples/showreel/profile_data.py
python examples/showreel/gate_test.py
```

## Rebuild the showreel

Use the following stems. The five shots can also serve as silent plates.

```sh
python atlas.py demo overview --name overview-reel
python atlas.py demo approach --name approach-reel
python atlas.py demo gate --name gate-reel
python atlas.py demo diorama --name diorama-reel
python atlas.py demo flyover --name flyover-reel
python examples/showreel/compose.py en
python examples/showreel/compose.py ru
```

[compose.py](../examples/showreel/compose.py) assembles 900 frames at 30 fps. Edit `CUTS` for frame ranges. Use `--stills` to preview the graphics. The camera changes at 2, 7, 16.5, 19.77, 24.17 and 26.5 seconds.

The published films use an edit of *Alpine Pass* made with Google Flow Music. For an offline build, [score.py](../examples/showreel/score.py) supplies an alternative synthesized cue. To supply your own 30-second stereo track, append `--music soundtrack.wav`. Move any existing final reel aside before composing again.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No GLFW or OpenGL context | Run `python atlas.py doctor` in a graphical session with the correct GPU driver. A hidden window still requires a display. |
| Video encoding fails | Confirm `ffmpeg -encoders` lists `libx264`. Use `--frame 1` to test the rendering path alone. |
| GPU memory pressure | Try `--draft` and the Overview scene first. The model still needs the full meshes and shadow textures in draft. |
| Missing glyphs or unreadable font | Restore `assets/fonts/` and use a Pillow build with FreeType and WOFF2 support. |
| Witness outside frame or hidden | Change the camera key, probe position or its timestamp. Inspect the location from a higher or wider angle. |
| Unexpected input path | Keep your scene, assets and output inside the repository root. Keep a backup of any custom source outside the generated `cache/` and `output/` directories. |
