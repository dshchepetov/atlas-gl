# Atlas GL

**One map, six materials.**

[![The same map of Byzantium in 1025 as a model, a mosaic, parchment, an engraving, a staff map and cut paper](docs/looks.jpg)](docs/RELIEF.md)

[Watch the one-minute showreel](https://github.com/dshchepetov/atlas-gl/releases/latest/download/Atlas-GL-relief-EN.mp4) · [Relief maps guide](docs/RELIEF.md) · [Get the source ZIP](https://github.com/dshchepetov/atlas-gl/archive/refs/heads/main.zip) · [По-русски](README.ru.md)

[Watch the map in your browser](https://shchepetov.com/en/atlas-gl/) and compare the same Mediterranean coastline in mosaic, parchment and cut paper.

Atlas GL turns a JSON file into a map shot for a documentary. The new relief renderer carves real mountains and a stepped sea floor, lays states on the ground as lacquer or gold leaf and stands their names on the map as solid letters. Six example scenes are included. You need Python, FFmpeg and Chrome, Edge or Chromium.

```sh
python -m pip install -r requirements.txt -r requirements-relief.txt
python atlas.py relief examples/relief/parchment.json --check
python atlas.py relief examples/relief/parchment.json --draft
```

`--check` finds a ship that crosses land and a name that runs out of the frame before you spend time on a render. The first run of a region downloads its elevation tiles.

| [Hannibal, 218 BC](examples/relief/model.json) | [Justinian, 554](examples/relief/mosaic.json) | [Egypt, 1798](examples/relief/engraving.json) |
| --- | --- | --- |
| ![Hannibal's route over the Alps on a carved model](docs/relief-model.jpg) | ![Justinian's conquests in mosaic](docs/relief-mosaic.jpg) | ![The French fleet near Alexandria on an engraving](docs/relief-engraving.jpg) |

## Characters

**One cat blinks. The other gives him a look. The human has no idea why.**

[![Two cats and a shrugging man in a teal sweater and a cap](docs/cast.png)](docs/Cast.mp4)

[Watch the two-second demo](docs/Cast.mp4) · [Change a character](atlas_gl/cast/README.md)

Atlas GL also renders animated characters as well as terrain, streets and maps. Try the two skinned GLBs, 42 actions and a JSON wardrobe. With the dependencies below installed, run the following in a fresh checkout.

```sh
python atlas.py cast --still output/friends.png --time 0.87
python atlas.py cast --export output/wardrobe
```

The two cats share one rig. [Edit their profiles](atlas_gl/cast/duet.json) to change ears, build, coat and eyes. The hat is an example of adding geometry to an animated joint. For a second example with shared prop timing and a scientific illustration, see the [portrait stage](docs/PERFORMERS.md).

## Maps and terrain

**Why would a traveller take the longer road into town?**

[![An amber route crosses a stone bridge, disappears beneath a gate and turns into the town square](docs/crossing.gif)](https://github.com/dshchepetov/atlas-gl/releases/tag/v0.2.1)

[**Download the source**](https://github.com/dshchepetov/atlas-gl/archive/refs/heads/main.zip) · [30s film in English](https://github.com/dshchepetov/atlas-gl/releases/download/v0.2.1/Atlas-GL-EN.mp4) · [Ролик на русском](https://github.com/dshchepetov/atlas-gl/releases/download/v0.2.1/Atlas-GL-RU.mp4) · [Руководство на русском](README.ru.md)

Atlas GL helps documentary filmmakers show how terrain and architecture shape a journey. In the film above, the valley route adds about two kilometres. Its highest point is almost 900 metres lower than the direct crossing. At the town gate, a six-metre alignment error sends the route into a tower.

The renderer samples an elevation grid to compare the approaches. In a model town it checks the path against actual triangles and tests what the camera can see at three selected moments. The gate shot lets you follow the same animation from the bridge deck and from above. [See how the measurements and collision test work](docs/SCENES.md#why-the-road-bends).

Direct the lens and time the route in a JSON file. Python and OpenGL render a PNG or H.264 video on your GPU. All eight built-in demos run offline after setup, including the town inspired by Sterzing (Vipiteno), South Tyrol.

| [Overview](examples/overview.json) | [Terrain](examples/terrain.json) | [Diorama](examples/diorama.json) |
| --- | --- | --- |
| ![Venice to the Alps](docs/overview.jpg) | ![Road climbing a valley](docs/terrain.jpg) | ![The gateway and the square](docs/diorama.jpg) |
| Put two places in context. Draw a route and keep names anchored to the map. | Lower the camera to reveal the grade, a bend or a hidden pass. | Follow a path in metres. Walls and roofs hide the ribbon until it comes out the other side. |

## Render the bridge

You need 64-bit **Python 3.11+** (tested on 3.13), a working **OpenGL 4.5 core** graphics driver and a desktop session. For video, put **FFmpeg with libx264** on your PATH. PNG previews work without FFmpeg. The demo builds its own town with NumPy. No API key, Blender or game editor is needed.

Unzip the [source ZIP](https://github.com/dshchepetov/atlas-gl/archive/refs/heads/main.zip) and open a terminal in the folder containing `atlas.py`. Alternatively, clone the repository.

```sh
git clone https://github.com/dshchepetov/atlas-gl.git
cd atlas-gl
```

On Windows PowerShell, use the virtual environment directly.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe atlas.py doctor
.\.venv\Scripts\python.exe atlas.py demo diorama --draft --frame 7.8
.\.venv\Scripts\python.exe atlas.py demo diorama
```

On Linux with a graphics session, use `python3 -m venv .venv` and `source .venv/bin/activate`. Then run the following.

```sh
python -m pip install -r requirements.txt
python atlas.py doctor
python atlas.py demo diorama --draft --frame 7.8
python atlas.py demo diorama
```

Open **`output/diorama.mp4`**. The first run builds the meshes under `cache/village/`. Give it a little time. The ten-second shot has about 8.91 million triangles including the valley and trees. The full render works internally at 3840 × 2160 with three time samples before downsampling to 1080p. Use `--draft` for native resolution and a single exposure.

## Explore the other shots

The commands below assume the environment is active. In PowerShell you can keep using `.\.venv\Scripts\python.exe` in place of `python`.

```sh
python atlas.py demo overview --draft
python atlas.py demo terrain --frame 1.8 3.6 6.8
python atlas.py demo approach --draft
python atlas.py demo gate --frame 5.2 6.7 7.6
python atlas.py demo flyover
python atlas.py demo portrait --draft
python atlas.py demo frontline --draft
python atlas.py render examples/diorama.json --name crossing-v2
```

* **Preview** several instants with `--frame` in seconds. Repeating a preview replaces its PNGs. For another MP4 take, choose a new `--name`.
* **Change the shot** by copying a JSON file inside the checkout. Move camera keys or edit the route. See [the scene guide](docs/SCENES.md).
* **Rebuild the trailer** with the [showreel scripts](docs/SCENES.md#rebuild-the-showreel). Use the bundled synth cue or your own cleared soundtrack.
* **Check the render** in its `.atlas.json` sidecar. It includes timings, input digests, frame count, graphics device, and spatial checks where requested.

## What changes when the bridge closes?

Run the following in the same environment. The first command finds Sterzing by its Italian name. The next two build the examples and render the crossing before and after the barrier goes up.

```sh
python atlas.py find "Vipiteno"
python examples/cinema/build.py
python atlas.py render cache/cinema/states.json --draft
```

Open `output/states-draft.mp4`. At 2.5 seconds the wall blocks the view down the bridge. In `output/states-draft.atlas.json`, `cinema.rays` identifies the first obstruction.

[Follow the approach from the Alps to the street](docs/CINEMA.md), measure the climb, send 18 lorries across the bridge or simulate a masonry impact. Only the impact needs Physika. See the [changelog](CHANGELOG.md).

## Compatibility and scope

The reference run used Windows x64, Python 3.13 and an RTX 4090. Other GPUs and Linux have not been qualified for this release. The town uses 8192-pixel shadow maps and large meshes. Draft mode reduces render cost but keeps the same scene geometry. Native macOS OpenGL cannot provide the requested 4.5 context. See [troubleshooting](docs/SCENES.md#troubleshooting).

The town plan and the paths are artistic examples. The three views use separate camera tracks and routes. The terrain is exaggerated for readability. For historical use, check dates, alignments and assets against your own evidence.

## Source and credits

Start with [the command line](atlas.py), [the render passes](atlas_gl/render.py), [map layers](atlas_gl/sequence.py), [metre-scale scenes](atlas_gl/world.py) and [the town generator](examples/village/town.py). To run the offline tests, use `python -m unittest discover -s tests`.

Original code and shaders are available under the [MIT license](LICENSE). See [credits and redistribution](CREDITS.md) for elevation data, Natural Earth masks, Poly Haven materials and fonts. Terrain by Mapzen and the providers listed there.
