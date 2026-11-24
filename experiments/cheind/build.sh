#!/usr/bin/env bash
# Build the timing harness for the C++ reference implementation of
# Poisson image editing by C. Heindl (https://github.com/cheind/poisson-image-editing).
#
# usage:  experiments/cheind/build.sh [BUILD_DIR]
#
# Requirements: git, curl, a C++17 compiler and the OpenCV C++ development
# files.  OpenCV is located with pkg-config (opencv4 / opencv5) unless
# OPENCV_INCLUDE and OPENCV_LIBDIR are set, e.g. to an extracted distribution
# package.  Eigen 3.4 (header only) is downloaded automatically.
#
# The resulting binary is BUILD_DIR/bench_cheind; point the benchmark script
# at it with   CHEIND_BENCH=BUILD_DIR/bench_cheind python -m experiments.benchmark
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$(realpath -m "${1:-${TMPDIR:-/tmp}/cheind-build}")"
COMMIT=96c3ae96d1339149153ff30c4a11f8cc64a52006  # master at the time of writing
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

if [ ! -d poisson-image-editing ]; then
    git clone --quiet https://github.com/cheind/poisson-image-editing
fi
git -C poisson-image-editing checkout --quiet "$COMMIT"

if [ ! -d eigen-3.4.0 ]; then
    curl -sSfL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz | tar -xz
fi

if [ -n "${OPENCV_INCLUDE:-}" ]; then
    CV_CFLAGS="-I$OPENCV_INCLUDE"
    # DT_RPATH (not RUNPATH) so that OpenCV's own dependencies are found there too
    CV_LIBS="-L$OPENCV_LIBDIR -Wl,--disable-new-dtags,-rpath,$OPENCV_LIBDIR -lopencv_imgcodecs -lopencv_imgproc -lopencv_core"
else
    PC=$(pkg-config --exists opencv5 && echo opencv5 || echo opencv4)
    CV_CFLAGS="$(pkg-config --cflags "$PC")"
    CV_LIBS="-lopencv_imgcodecs -lopencv_imgproc -lopencv_core $(pkg-config --libs-only-L "$PC")"
fi

SRC=poisson-image-editing/src
# shellcheck disable=SC2086
g++ -O3 -march=native -DNDEBUG -std=c++17 -w \
    -Ipoisson-image-editing/inc -Ieigen-3.4.0 $CV_CFLAGS \
    "$SRC/poisson_solver.cpp" "$SRC/clone.cpp" "$SRC/blend.cpp" "$HERE/bench_cheind.cpp" \
    $CV_LIBS -o bench_cheind

# Launcher: distribution OpenCV libraries may carry a RUNPATH that hides
# sibling libraries of a non-standard OPENCV_LIBDIR, so set LD_LIBRARY_PATH.
cat > run_cheind <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${OPENCV_LIBDIR:-}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$BUILD_DIR/bench_cheind" "\$@"
EOF
chmod +x run_cheind
echo "built $BUILD_DIR/bench_cheind (run it through $BUILD_DIR/run_cheind)"
