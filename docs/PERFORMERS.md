# Character tools

Start with [the two animated GLBs](../atlas_gl/cast/README.md) to play clips or export another cast. Watch [the silent render](Cast.mp4) for the default example. The clip uses each profile's own clock in the same camera. All examples below run from the project root and write to fresh destinations.

## Shape and motion

The optional [authoring sources](../atlas_gl/cast/authoring) include the sculpt, joints, weight transfer, planted paw motion, facial response, Newton cloth preparation, a fitted reading pose and the shaders used with it. Install `scikit-image` in the regular Python environment for surface extraction. Use a separate interpreter for Newton.

```sh
python -m pip install "scikit-image>=0.24,<0.27"
python atlas_gl/cast/authoring/test_response.py
python atlas_gl/cast/authoring/boris_acting.py output/my-cat
```

The third command builds a new feline GLB, action index and motion measurements from the pinned CC0 sample. The bundled GLBs have portable names and a separately tuned eye performance on the human. Export variants of the shipped assets with `python atlas.py cast --export output/new-cast` to preserve those settings.

## Cloth

A compatible CUDA GPU is needed only for a new Newton bake. Run the first and last commands in the regular environment. Run the middle one with Newton 1.9.0, warp-lang 1.20.1 and NumPy installed in the separate environment.

```sh
python atlas_gl/cast/authoring/dad_tailor.py output/pattern
python atlas_gl/cast/authoring/dad_vbd.py output/pattern
python atlas_gl/cast/authoring/dad_tailor.py output/pattern --pack output/dressed
```

The garment pipeline maps five panels onto the moving rig, then writes signed glTF morphs. Use `reader_stage.install_reader` as a reference when adapting a seated shot. It expects matched armrests, grip, joint palette and pose tracks. The page, cheek and chair responses are damped models. Refit contact points when you change the prop. The default preview uses its own simple lighting and the baked wardrobe.

## Portrait stage

![The two actors share a grip on a thermos](handoff.png)

This second example uses a separate procedural actor system. A shared track moves the thermos while both hands reach for it. In [cast.json](../atlas_gl/normal/examples/cast.json), look for the four times of each gesture. They mark approach, contact, release and retreat. Sample a frame without `--still` to evaluate the tracked points on the CPU.

```sh
python atlas_gl/normal atlas_gl/normal/examples/cast.json --shot Pass --frame 148 --still output/pass.png
python atlas_gl/normal atlas_gl/normal/examples/cast.json --shot Relay --frame 120
python atlas_gl/normal atlas_gl/normal/examples/mechanisms.json --frame 55 --still output/nerve.png
```

The [portrait profiles](../atlas_gl/normal/profiles.json) define the three presenters. Their face, hand and posture controls belong to that rig. The [examples](../atlas_gl/normal/examples) also include individual gestures, schematic mechanisms and a branching network. Source paintings, programme audio and editorial timelines are outside the examples.
