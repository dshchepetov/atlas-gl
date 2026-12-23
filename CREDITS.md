# Credits and redistribution

The [MIT license](LICENSE) covers the original Atlas GL source, shaders, procedural town scripts, example scene descriptions and score code by [dshchepetov](https://github.com/dshchepetov). The following inputs keep their own terms. Retain the applicable notices when sharing a fork or reusing the demos.

## Characters

The original Atlas GL human, costume, cat sculpt, rig additions, pose data, shaders and example scenes are included under the repository MIT license. The cat uses the [Vuena free sample at revision 5193189](https://github.com/Vuena/free-low-poly-animals-cc0/tree/5193189ee05866edf554a73e01536f533e65d24b). The original sample GLB and its adapted motion source retain the [CC0 dedication](atlas_gl/cast/authoring/LICENSE.txt) and [full text](atlas_gl/cast/VUENA-CC0.txt). Only the freely released cat is used here. The separately sold collection is excluded. No voice, soundtrack or programme footage is bundled. The preview is a silent render of the included scene.

## Alps, Brenner and valley

The example grids are derived from [Mapzen Terrarium tiles on AWS](https://registry.opendata.aws/terrain-tiles/). See [Tilezen’s provider list and attribution guide](https://github.com/tilezen/joerd/blob/master/docs/attribution.md). The regional examples resample those tiles and round heights to metres. The village uses a compressed and sculpted valley. The river, town plan, architecture, bridge, trees and path are illustrative. No precise road alignment, historical date or surveyed town plan is implied.

* Austrian elevation © offene Daten Österreichs – Digitales Geländemodell (DGM) Österreich. [Source](https://www.data.gv.at/katalog/dataset/b5de6975-417b-4320-afdb-eb2a9e2a1dbf) · [CC BY 3.0 AT](https://creativecommons.org/licenses/by/3.0/at/).
* European terrain uses EU-DEM layers from the Copernicus programme, funded by the European Union. This is a modified visualization.
* Global elevation and bathymetry include GMTED2010 and SRTM from the U.S. Geological Survey and ETOPO1 from the U.S. National Oceanic and Atmospheric Administration.
* Coastline and lake masks use [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) 1:10m physical layers, public domain.

For new regions check the [data sources](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md) and credit the providers that cover your shot. Additional layers and textures that you supply may have different rights.

## Materials

[Grass Path 2](https://polyhaven.com/a/grass_path_2), [Rock Face 03](https://polyhaven.com/a/rock_face_03) and [Snow 02](https://polyhaven.com/a/snow_02) are [CC0 assets from Poly Haven](https://polyhaven.com/license). The [material manifest](atlas_gl/materials/sources.json) records the source links and SHA-256 digests of the individual JPEG maps.

## Type

Bundled Latin and Cyrillic font subsets carry the SIL Open Font License 1.1. The accompanying files include copyright notices and the full terms.

* [Forum](atlas_gl/relief/fonts/forum-OFL.txt), relief maps
* [Cormorant Garamond](assets/fonts/cormorantgaramond-OFL.txt)
* [IBM Plex Mono](assets/fonts/ibmplexmono-OFL.txt)
* [Oswald](assets/fonts/oswald-OFL.txt)
* [PT Serif](assets/fonts/ptserif-OFL.txt)

## Relief examples

The ships and the walled town in [examples/relief](examples/relief) were drawn for this repository and are covered by the MIT license. Borders and routes in the six scenes are drawn by hand at overview scale from the sources named in each file. Elevation, coasts and rivers come from Terrarium tiles and Natural Earth, with the credits above.

## Showreel

The v0.3.0 videos show the example scenes and one map of Byzantium in 1025. The two city drawings and the ship on that map, also seen in [looks.jpg](docs/looks.jpg), belong to the author's own films. They are not part of the repository and not covered by the MIT license. The music was generated with Google Flow Music, some of the sounds come from Mixkit and ElevenLabs. Both are included in the mixed videos only.

All visuals in the v0.2 release videos and the other README previews come from the supplied examples. The v0.2.0 release videos use an edited excerpt of *Alpine Pass*, an instrumental generated with Google Flow Music. This recording is included in the mixed videos only and is outside the MIT code license. For a local rebuild, [score.py](examples/showreel/score.py) supplies an alternative synthesized cue. The trailers include the map and terrain credits above. The Python dependencies and FFmpeg are installed separately.
