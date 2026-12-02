# Poisson image editing

- `lib/` — the image-editing library (NumPy, SciPy sparse matrices, OpenCV for I/O and edges)
- `gui/` — a PySide6 (Qt) photo editor exposing every tool of the paper
- `experiments/` — scripts that produce every figure, table and chart of the report
- `tests/` — pytest suite (`python -m pytest`)
- `report/` — the project report
- `samples/` — public-domain / CC0 test images, demo selections and presets

## Setup

```sh
pip install -r requirements.txt
```

Launching the GUI (run `make samples` first to create the *Examples* inputs):

```sh
python -m gui                         # image editor; or: python -m gui destination.jpg source.jpg
python -m gui --video                 # video editor; or: python -m gui --video dest.mp4 source.mp4
```

The image editor's *Video editor* button opens the video window as well.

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

`solver="mvc"` replaces the linear solve by **mean-value coordinates** (Farbman et al., *Coordinates
for Instant Image Cloning*, 2009: adaptive mesh plus hierarchical boundary sampling;
`"mvc-exact"` evaluates the coordinates at every pixel). It applies whenever the guidance is
the gradient of an image (seamless cloning, monochrome transfer, averaged gradients, colour
change, decolourisation, tiling); `solver_options={"suppress": "auto"}` enables the paper's
selective boundary suppression.

Video:

```python
from lib import tracking
from lib.video import load_clip, write_video
from lib.video_editing import VideoSettings, composite_video

src, dst = load_clip("source.mp4", max_width=640), load_clip("destination.mp4", max_width=640)
track = tracking.track(src.frames, mask, key=0, method="klt", smooth=2)
offsets = tracking.placement_offsets(track, (dy, dx), "follow")
result = composite_video(src, dst, track, offsets,
                         VideoSettings(blend="poisson", temporal="average"))
write_video("out.mp4", result.frames, dst.fps)
print(result.stats)       # ms_per_frame, flicker, warp_error, seam, ...
```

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



##Green Screen Videos 
https://drive.google.com/drive/folders/1pzLjFHBBpfBEnY3ZXPG9UbU9LTy4KcXy?usp=sharing