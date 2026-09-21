# Asset credits

Everything in `viewer/assets/` is produced by `scripts/build_assets.py`.

## Fruit fly model: `fly/fly.glb`, `fly/joints.json`

- **flybody** by TuragaLab (Janelia), <https://github.com/TuragaLab/flybody>
- Commit `d015e9bfe441bd90ae431bac24c55cb74bdbce26`, `flybody/fruitfly/assets/fruitfly.xml` and its OBJ meshes
- License: Apache License 2.0; the full text is in `fly/LICENSE-flybody`. The upstream repository has no NOTICE file.
- **Changes we made (Apache-2.0 §4b):** we loaded the MJCF model in MuJoCo and kept only the visual mesh geoms
  (group 1). Large meshes were decimated to about 39% of their faces with fast-simplification (about 150k triangles
  in total), and smooth vertex normals were recomputed. MuJoCo material colours became glTF PBR materials:
  sRGB to linear, roughness chosen by us, and the wing membrane alpha-blended and double-sided. The result was
  exported as one binary glTF whose node tree mirrors the MuJoCo body tree. `joints.json` is derived from the
  MJCF bodies, joints, keyframe and springrefs.

## Room assets: `env/` (Poly Haven, CC0 1.0 public domain)

| Asset | Type | Link |
|---|---|---|
| food_apple_01 (2k) | model | <https://polyhaven.com/a/food_apple_01> |
| food_lime_01 (1k) | model | <https://polyhaven.com/a/food_lime_01> |
| lemon (1k) | model | <https://polyhaven.com/a/lemon> |
| bananas (1k) | model | <https://polyhaven.com/a/bananas> |
| wooden_table_02 (1k) | model | <https://polyhaven.com/a/wooden_table_02> |
| gingham_check (1k) | texture | <https://polyhaven.com/a/gingham_check> |
| laminate_floor_02 (1k) | texture | <https://polyhaven.com/a/laminate_floor_02> |
| white_plaster_02 (1k) | texture | <https://polyhaven.com/a/white_plaster_02> |
| kiara_interior (1k) | HDRI | <https://polyhaven.com/a/kiara_interior> |

Poly Haven assets are CC0, so no attribution is required; we credit them anyway. See <https://polyhaven.com/license>.

## Dino game sprites

`dino/sprite.png` is the sprite sheet of the offline dinosaur game in Chromium, copyright The Chromium Authors,
BSD 3-Clause licence (<https://source.chromium.org/chromium/chromium/src/+/main:LICENSE>), taken from
<https://github.com/wayou/t-rex-runner>.
