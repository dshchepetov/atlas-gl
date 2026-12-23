# Relief maps

A second renderer for the same scene files. It carves the map as a physical model: mountains and a stepped sea floor from real elevation, states laid on the ground as lacquer or gold leaf, names standing on the map as solid letters, ships that leave a track.

![One stretch of the Mediterranean in six materials](looks.jpg)

## Try it

Install the extra package once. The picture is drawn by WebGL 2 in a headless browser, so you also need Chrome, Edge or Chromium. FFmpeg with libx264 writes the video.

```sh
python -m pip install -r requirements.txt -r requirements-relief.txt
python atlas.py relief examples/relief/parchment.json --check
python atlas.py relief examples/relief/parchment.json --frame 2 7.5
python atlas.py relief examples/relief/parchment.json --draft
python atlas.py relief examples/relief/parchment.json
```

1. `--check` takes a few seconds. It lists routes that cross the wrong surface and names that are covered or leave the frame. Repair those first.
2. `--frame` saves full-quality stills to `output/`.
3. `--draft` uses 24 passes per frame and is good enough to judge the movement. The final render uses 160.

The first run of a new region downloads elevation tiles and Natural Earth outlines to `cache/geo/`. Later runs work offline. If no installed browser is found, run `python -m playwright install chromium` and add `--browser chromium`.

## Six materials

| `look.material` | Suits | Example |
| --- | --- | --- |
| `model` | any period | [Hannibal crosses the Alps](../examples/relief/model.json) |
| `mosaic` | late antiquity, Byzantium, early Islam | [The wars of Justinian](../examples/relief/mosaic.json) |
| `parchment` | Middle Ages, Renaissance | [Richard I sails to Acre](../examples/relief/parchment.json) |
| `engraving` | 17th to early 19th century | [The French fleet sails to Egypt](../examples/relief/engraving.json) |
| `staff` | the world wars, the Cold War | [Five landings in Normandy](../examples/relief/staff.json) |
| `paper` | recent history, economy, present-day borders | [The Channel Tunnel](../examples/relief/paper.json) |

Add `--material mosaic` to any command to see the same scene in another look.

## Scene file

The format is the one described in [SCENES.md](SCENES.md). Camera keys are `[second, longitude, latitude, width in km, tilt, yaw]`. A tilt between 25 and 45 degrees shows the relief best. One shot can fly from 4000 km to 60 km wide and last 1.5 to 20 seconds. Terrain (`world`) and town (`spatial`) scenes stay with the OpenGL renderer.

These fields are read by the relief renderer only. All are optional.

| Field | Meaning |
| --- | --- |
| `look.material` | one of the six materials, `model` by default |
| `look.paint` | colour of a state by slot, such as `{"0": "blue"}`. Choose red, gold, blue, green, violet, ivory, copper, silver, black, teal, orange or rose |
| `look.routes` | colour of a line by layer number, such as `{"5": "blue"}` |
| `look.tilt` | degrees added to every camera key, for a scene written for the flat map |
| `look.towns` | `[{"rings": [...], "dated_source": "..."}]`, schematic houses for a city seen from 20 to 150 km wide |
| `look.fields` | `false` switches off fields and woods in close views |
| `spread` in a realm | `{"from": [lon, lat], "seconds": 2}`, where the colour starts and how long it takes to arrive |
| `from_ll`, `to_ll` in a link | ends that stay on their places while the camera moves |

## What it decides for you

- **Names.** Labels with the role `territory`, `region`, `sea` or `place` and the names of cities stand on the map. The program looks for a level, free spot near the point you give, breaks a long name into two lines and chooses light or dark letters. Dates, captions and measures lie above the map as paper notes.
- **States.** One with `in` set to 0 is there from the start. A later one grows from its centre or from `spread.from`.
- **Routes.** A ship has to stay on water and an army on land. The same check as in the OpenGL renderer refuses a line over the wrong surface. A ship or an army leaves a track that fades behind it.
- **Artwork.** A PNG with transparency stands on the map like a cut-out and casts a shadow. It faces the way it was drawn.

Next to each video you get `<name>.atlas.json` with the graphics card, the number of passes, file hashes and the surface that every route crosses.

## Tested on

The drawing code has rendered finished videos on Windows with an RTX 4090 at about two frames a second in full quality. The command above was tested on Linux with a software renderer, which is far slower. Other graphics cards have not been tried yet. Please [open an issue](https://github.com/dshchepetov/atlas-gl/issues) with your card and the error text if it fails.

## Files

[scene.py](../atlas_gl/relief/scene.py) checks a scene and places the names. [geo.py](../atlas_gl/relief/geo.py) loads elevation, coasts and rivers. [looks.json](../atlas_gl/relief/looks.json) holds the six materials. The [web](../atlas_gl/relief/web) folder draws: `glsl.js` has the light and the surfaces, `engine.js` the passes, `shot.js` what stands on the map at a given moment, `notes.js` the paper notes.
