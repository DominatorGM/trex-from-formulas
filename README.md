# T-Rex from formulas

A T-Rex sculpted in one Python file. No 3D editor, no downloaded model.

![Three stages: shapes, head and teeth, noise](preview.png)

## Run it

```
pip install numpy scipy numba scikit-image
python trex_body.py
```

It writes `trex_body.obj`. Open it in Blender or any other 3D program.

| Option | What it does |
|---|---|
| `--body-only` | only the 72 shapes: no head, eyes, teeth or claws |
| `--smooth` | no folds and wrinkles |
| `-q 3` | rough and fast preview, `-q 1` is the finest |
| `-o my.obj` | another file name |

## How it works

1. **Shapes.** The body is 53 rounded cones and 19 ellipsoids, written as signed distance functions. Only one half is described, `x = abs(x)` mirrors it.
2. **One formula.** `smin(a, b, k)` melts the shapes into each other. A bigger `k` means a softer joint.
3. **Head.** It is lofted from profile curves of the skull and the jaw. The 54 teeth and the claws are bent cones.
4. **Noise.** Several layers of noise add folds, ribs and wrinkles.
5. **Mesh.** Marching cubes turns the formulas into triangles.

Want another dinosaur? Start with the `cone(...)` and `ell(...)` lines: change the numbers and run it again.

## What is not included

The `.obj` has shape only. Colors, skin textures, the rig and the animation are not in this file. The colors in the picture were added in Blender. The positions of the 30 bones are listed in `BONES`.

The code was written with AI. The dinosaur lives in my browser game.

## License

MIT
