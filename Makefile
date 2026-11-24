# Build the report from scratch: derived samples -> figures/metrics -> benchmarks -> charts
# -> GUI screenshots -> report/main.pdf.  Only the base images in samples/*.{png,jpg} and the
# source code are inputs; everything else is generated and rebuilt when its inputs change.
#
#   make              build report/main.pdf (runs whatever is out of date)
#   make test         run the test suite
#   make rebench      force the benchmarks (e.g. after setting CHEIND_BENCH) and rebuild
#   make clean        remove generated figures, charts, screenshots, derived data and the PDF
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
.PHONY: all pdf figures bench plots screenshots test rebench clean distclean help

LIB    := $(wildcard lib/*.py)
GUI    := $(wildcard gui/*.py)
BASE   := $(wildcard samples/*.png samples/*.jpg)
STAMPS := .stamps
BENCH  := report/data/benchmark.json

SCENES_STAMP  := $(STAMPS)/scenes
FIGURES_STAMP := $(STAMPS)/figures
PLOTS_STAMP   := $(STAMPS)/plots
SHOTS_STAMP   := $(STAMPS)/screenshots

all: pdf
pdf: report/main.pdf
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
$(SHOTS_STAMP): experiments/screenshots.py $(GUI) $(LIB) $(SCENES_STAMP)
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m experiments.screenshots
	@touch $@

report/main.pdf: report/main.typ report/template.typ report/refs.bib \
		$(FIGURES_STAMP) $(PLOTS_STAMP) $(SHOTS_STAMP)
	$(TYPST) compile report/main.typ $@

test:
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest

rebench:
	rm -f $(BENCH) $(PLOTS_STAMP)
	$(MAKE) pdf

clean:
	rm -rf $(STAMPS) report/figures report/main.pdf
	rm -f $(filter-out $(BENCH),$(wildcard report/data/*.json))

distclean: clean
	rm -f $(BENCH)
	rm -rf samples/derived samples/masks samples/presets.json
