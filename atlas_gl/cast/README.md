# A cast from two rigs

A cat blinks, a second cat looks across the room, and a man shrugs. [duet.json](duet.json) uses three profiles and two base assets. Set a new coat colour or change the timing in a copy. Each export includes the entire action library of its base.

| Rig | Skin joints | Actions | Loops | Materials |
| --- | ---: | ---: | ---: | ---: |
| [Cat](Cat.glb) | 49 | 28 | 14 | 10 |
| [Human](Human.glb) | 61 | 14 | 3 | 22 |

Counts include roots and animation controls. The human rig has 14 finger joints per hand. Shirt and cuffs, vest, trousers, hems and slippers have separate materials. Its 56 signed morph targets describe fabric motion baked with Newton VBD at 180 Hz. The GLB player must apply signed weights before skinning. The cat has individual toe, ear, lid, whisker, cheek and belly controls. The Atlas shader grows the fur from triangle coordinates at render time. Other viewers show the underlying mesh.

## Run

From the repository root in the public checkout, install the regular requirements. Inspect or export without a graphics context. PNG and MP4 need the same OpenGL setup as the map renderer. Video also uses FFmpeg.

```sh
python atlas.py cast --list Cat
python atlas.py cast --list Human
python atlas.py cast --still output/friends.png --time 0.87
python atlas.py cast --movie output/friends.mp4
python atlas.py cast --export output/wardrobe
```

Use a new name for each output. The direct entry point is `python atlas_gl/cast`. Run `python atlas_gl/cast/test_kit.py` for the CPU tests.

## Make another cat

Save this as `ginger.json` and run `python atlas.py cast ginger.json --export output/ginger --still output/ginger.png`.

```json
{
  "profiles": {
    "ginger": {
      "base": "Cat",
      "shape": {"ears": 1.14, "body_width": 0.92},
      "colors": {"Coat": "#c66631", "Cheeks": "#df904c", "Honey": "#bee6a9"}
    }
  },
  "actors": [{"profile": "ginger", "action": "side_eye", "yaw": 22, "size": 1.55}],
  "height": 1.03,
  "center": 0.36
}
```

- A profile has exactly one of `base` or `extends`. Name it with a lower-case letter followed by lower-case letters, digits, underscores or hyphens, up to 40 characters total. Inherit any number of variants. The renderer holds one model per used profile and draws each actor separately. Memory and draw time set the practical limit.
- Each actor can use its own `action`, `offset` in seconds, `speed`, `yaw` in degrees, `size`, and `x`, `y`, `z` in metres. Y is up, forward is +Z. Positive offsets start partway through a clip. Negative offsets hold the starting pose. Set `travel` to true to apply the recorded forward distance of a travelling action. A one-shot ends on its last pose.
- The camera is orthographic. `height` sets the vertical span in metres. `center` is the camera height. The preview is 4:3 at 30 fps. Set `duration` in seconds and choose a width with `--width`.
- Use a material name from `--list` and a six-digit sRGB hex colour. Use `Coat` and `Cheeks` together for a consistent cat. A human hairstyle has separate `Hair` and `Moustache` materials.
- Shape factors are relative to 1. Cat ranges are 0.85–1.14 for `body_width`, 0.90–1.10 for `head_width` and 0.80–1.22 for `ears`. Human ranges are 0.90–1.10 for `build` and 0.93–1.07 for `head_width`. One bind-space warp updates the mesh, normals and cloth deltas. Check grips and contact after a proportion change.

## Add a layer

The reader's cap in [duet.json](duet.json) consists of felt and a contrast band. Each new layer is a closed mesh attached to a named joint. Define a unique `name`, a `bone`, a `color`, optional `center` and an ordered array of `rings`. Each ring is [height, horizontal radius, depth radius] relative to the centre in the model's rest space. Follow the outside from bottom to top and return down the inside. The last ring closes onto the first. Change the band colour on a child profile via `colors.CuffBand`. A new `layers` array replaces inherited layers. An empty array removes the inherited accessories.

These layered accessories follow one joint. A loose shirt, coat or skirt spanning several joints needs its own fitted pattern, weights and physics bake. The seated book performance needs a separate pose and grip track. Profiles share existing skeletons. A new species needs its own rig.

## Provenance

The cat uses the [Vuena CC0 sample](https://github.com/Vuena/free-low-poly-animals-cc0/tree/5193189ee05866edf554a73e01536f533e65d24b) and twelve adapted actions. Atlas adds a new continuous surface, controls, a revised gait and sixteen more actions. See [the CC0 dedication](VUENA-CC0.txt). The human rig and wardrobe are original Atlas work.
