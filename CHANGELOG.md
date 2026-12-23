# Changelog

## 0.3.0

- Draw a scene as a carved relief model in six materials: model, mosaic, parchment, engraving, staff map and cut paper. `python atlas.py relief` checks the scene, saves stills and writes the video. [Read the guide](docs/RELIEF.md).
- Try six new relief scenes, from Hannibal in 218 BC to the Channel Tunnel in 1994, with original artwork.
- Lay the names of countries and seas along the ground. Draw front lines, occupied land in stripes, supply areas, double walls and old streets on the flat maps. Run `python atlas.py demo frontline`.
- Break a lane or a front on a given date, hold an army before it leaves and pull it back after a battle.
- Build and export Cat and Human profiles. Play 42 actions, pose an ensemble, change proportions and attach new wardrobe layers. [Try the cast](atlas_gl/cast/README.md).
- Add the character authoring library, a second portrait stage, shared props and mechanism examples. [Open the guide](docs/PERFORMERS.md).
- Densely sample sea routes near headlands and distinguish a short river crossing from a road across a bay.
- Find a location by name, alias or year and pin its site manifest with `atlas.py bind`.
- Compile an overview, a terrain shot and a street approach with a shared destination and matched camera bearings.
- Report route grades and elevation changes. Trace a line of sight to the first obstacle in a model.
- Animate armies, caravans and fleets with route spacing and passage width checks.
- Switch geometry and captions together at dated frame boundaries.
- Render rigid-body cascades and spills with optional Physika 0.2.1. Compare a hit with a miss and verify the replay.

[Try the scenes](docs/CINEMA.md) · [Инструкции на русском](README.ru.md)

## 0.2.1

Rounded the moving route tip in screen space and smoothed the descent to the bridge.

## 0.2.0

Clipped moving routes before projection and added the valley road comparison.

## 0.1.0

Published the map, terrain and town renderers, example scenes and showreel scripts.
