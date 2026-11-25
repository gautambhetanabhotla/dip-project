# Poisson image editing

- `lib/` — the image-editing library (NumPy, SciPy sparse matrices, OpenCV for I/O and edges)
- `gui/` — a PySide6 (Qt) photo editor exposing every tool of the paper
- `experiments/` — scripts that produce every figure, table and chart of the report
- `tests/` — pytest suite (`python -m pytest`)
- `report/` — the Typst report (`typst compile report/main.typ`)
- `samples/` — public-domain / CC0 test images, demo selections and presets

## Setup

```sh
pip install -r requirements.txt      # numpy, scipy, opencv-python-headless, PySide6, matplotlib, pytest
```

Launching the GUI:

```sh
python -m gui                         # or: python -m gui destination.jpg source.jpg
```

## The library

```python
from lib import load_image, load_mask, seamless_clone, mixed_clone, texture_flatten, save_image

src, dst = load_image("samples/derived/galaxy.png"), load_image("samples/rocket.jpg")
mask = load_mask("samples/masks/galaxy.png")             # selection in source coordinates
res = seamless_clone(src, dst, mask, offset=(-34, 159))   # source (y, x) -> destination (y+dy, x+dx)
save_image("out.png", res.image)
print(res.timings)        # seconds per stage: prepare, domain, guidance, assemble, solve, compose
print(res.solve_info)     # solver, iterations, residual, ...
```

Every function takes `solver=` — `"direct"` (sparse LU, default), `"multigrid"`, `"mgcg"`,
`"cg"`, `"sor"`, `"jacobi"`, `"dst"` (rectangles) or `"auto"` — and `solver_options=` (e.g.
`{"tol": 1e-8}` or `{"cache": FactorCache()}` to reuse factorisations).

## Reproducing the report

```sh
make
```

### Optional: comparison with the C++ implementation by cheind

```sh
experiments/cheind/build.sh /tmp/cheind-build     # needs OpenCV C++ headers/libs; fetches Eigen
CHEIND_BENCH=/tmp/cheind-build/run_cheind python -m experiments.benchmark --only implementations
python -m experiments.plots && typst compile report/main.typ
```

If OpenCV's C++ development files are not installed system-wide, set `OPENCV_INCLUDE` and
`OPENCV_LIBDIR` for `build.sh` (e.g. to an extracted distribution package). The harness
(`experiments/cheind/bench_cheind.cpp`) only calls the library's public `blend::seamlessClone`.

## Image credits

All images come from the scikit-image data set: astronaut and Hubble deep field (NASA, public
domain), rocket (SpaceX, public domain), coffee (CC0, R. Michetti), cat (CC0, S. van der Walt),
brick, grass and gravel (CC0), handwriting (public domain), retina (CC0).
