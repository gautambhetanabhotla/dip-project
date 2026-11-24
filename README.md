# Poisson image editing

Course project for Digital Image Processing: an implementation and analysis of
P. Pérez, M. Gangnet and A. Blake, *Poisson Image Editing*, SIGGRAPH 2003.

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

## The editor

```sh
python -m gui                         # or: python -m gui destination.jpg source.jpg
```

- **Cloning** (seamless, mixed, monochrome transfer, averaged gradients): open a destination
  (Ctrl+O) and a source (Ctrl+Shift+O) — or *Use destination as source* to hide objects — select
  a loose region of the source and drag the dashed patch on the destination. With *Recompute while
  editing* on, the result follows the patch (the sparse factorisation is cached, so each update is
  cheap). *Commit* (Ctrl+Enter) keeps the result; Ctrl+Z undoes.
- **Selection editing** (texture flattening, illumination change, colour change, background
  decolourisation, seamless tiling): select the region directly on the destination.
- Selection tools: lasso `L`, rectangle `R`, ellipse `E`, brush `B`, eraser `X`, pan `H`;
  Shift adds, Alt/Ctrl subtracts, Esc clears. Wheel zooms, middle button pans, `F` fits.
- *Compare…* shows the current edit with cut-and-paste, feathering, Laplacian pyramid, OpenCV and
  the other Poisson modes. The panel reports the time of each pipeline stage.
- *Examples* loads every scene used in the report.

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
python -m experiments.scenes          # presets, masks and derived images in samples/
python -m experiments.figures         # figure panels and quality metrics
python -m experiments.benchmark       # timings (~2 minutes, peak memory < 1 GB)
python -m experiments.plots           # charts
QT_QPA_PLATFORM=offscreen python -m experiments.screenshots
typst compile report/main.typ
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
