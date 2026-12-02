# Build the report from scratch: derived samples -> figures/metrics -> benchmarks -> charts
# -> GUI screenshots -> report/main.pdf, and slides/main.pdf, which reuses its figures.
# Only the base images in samples/*.{png,jpg} and samples/paper/ and the source code are
# inputs; everything else is generated and rebuilt when its inputs change.
#
#   make              build report/main.pdf and slides/main.pdf (runs whatever is out of date)
#   make pdf          build only the report
#   make slides       build only the slides
#   make test         run the test suite
#   make samples      generate the demo inputs of the GUI (images and video clips)
#   make rebench      force the benchmarks (e.g. after setting CHEIND_BENCH) and rebuild
#   make clean        remove generated figures, charts, screenshots, derived data and the PDFs
#   make distclean    clean + remove benchmark.json and generated samples (slow to recreate)
#
# Variables:  PYTHON=...        interpreter (default: pyenv's, else python3)
#             CHEIND_BENCH=...  launcher built by experiments/cheind/build.sh; adds the C++
#                               reference to the implementation comparison

ifndef PYTHON
PYTHON := $(shell pyenv which python 2>/dev/null || command -v python3)
endif
TYPST ?= typst

# a failed script must not leave a half-written target that looks up to date
.DELETE_ON_ERROR:
.PHONY: all pdf slides samples figures bench plots screenshots test rebench clean distclean help

LIB    := $(wildcard lib/*.py)
GUI    := $(wildcard gui/*.py)
BASE   := $(wildcard samples/*.png samples/*.jpg samples/paper/*.jpg)
STAMPS := .stamps
BENCH  := report/data/benchmark.json

SCENES_STAMP  := $(STAMPS)/scenes
VIDEO_STAMP   := $(STAMPS)/video-scenes
FIGURES_STAMP := $(STAMPS)/figures
PLOTS_STAMP   := $(STAMPS)/plots
SHOTS_STAMP   := $(STAMPS)/screenshots
MVCVIDEO_STAMP := $(STAMPS)/mvc-video

all: pdf slides
samples: $(SCENES_STAMP) $(VIDEO_STAMP)
pdf: report/main.pdf
slides: slides/main.pdf
figures: $(FIGURES_STAMP)
bench: $(BENCH)
plots: $(PLOTS_STAMP)
screenshots: $(SHOTS_STAMP)

help:
	@sed -n '1,/^ifndef/p' Makefile | sed '$$d' | sed 's/^# \{0,1\}//'

# derived images, selection masks and samples/presets.json
$(SCENES_STAMP): experiments/scenes.py $(LIB) $(BASE)
	@mkdir -p $(@D)
	$(PYTHON) -m experiments.scenes
	@touch $@

# synthetic demo clips for the video window (samples/video/)
$(VIDEO_STAMP): experiments/video_scenes.py $(LIB) $(SCENES_STAMP)
	$(PYTHON) -m experiments.video_scenes
	@touch $@

# image panels and the quality metrics (report/data/{cloning_quality,figures_info,...}.json)
$(FIGURES_STAMP): experiments/figures.py experiments/plotting.py $(LIB) $(SCENES_STAMP)
	$(PYTHON) -m experiments.figures
	@touch $@

# timings of every stage and solver (takes a couple of minutes, peak memory < 1 GB)
$(BENCH): experiments/benchmark.py $(LIB) $(SCENES_STAMP)
	@mkdir -p $(@D)
	$(PYTHON) -m experiments.benchmark

# charts and report/data/derived.json, computed from the benchmark
$(PLOTS_STAMP): experiments/plots.py experiments/plotting.py $(BENCH)
	$(PYTHON) -m experiments.plots
	@touch $@

# screenshots of the editor, rendered off-screen
$(SHOTS_STAMP): experiments/screenshots.py $(GUI) $(LIB) $(SCENES_STAMP) $(VIDEO_STAMP)
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m experiments.screenshots
	@touch $@

# mean-value coordinates and video: figures, timings and report/data/{mvc,video}.json
$(MVCVIDEO_STAMP): experiments/mvc_video.py experiments/plotting.py $(LIB) $(VIDEO_STAMP)
	$(PYTHON) -m experiments.mvc_video
	@touch $@

report/main.pdf: report/main.typ report/template.typ report/refs.bib \
		$(FIGURES_STAMP) $(PLOTS_STAMP) $(SHOTS_STAMP) $(MVCVIDEO_STAMP)
	$(TYPST) compile report/main.typ $@

# the slides read report/figures and report/data, hence the repository root
slides/main.pdf: slides/main.typ $(FIGURES_STAMP) $(PLOTS_STAMP) $(MVCVIDEO_STAMP)
	$(TYPST) compile --root . slides/main.typ $@

test: samples
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest

rebench:
	rm -f $(BENCH) $(PLOTS_STAMP)
	$(MAKE) pdf

clean:
	rm -rf $(STAMPS) report/figures report/main.pdf slides/main.pdf
	rm -f $(filter-out $(BENCH),$(wildcard report/data/*.json))

distclean: clean
	rm -f $(BENCH)
	rm -rf samples/derived samples/masks samples/presets.json samples/video
