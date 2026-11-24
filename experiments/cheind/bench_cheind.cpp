// Timing harness for the C++ reference implementation
// https://github.com/cheind/poisson-image-editing (GPL-3.0).
//
// The library is used as a black box through its public header; none of its
// code is reproduced here.  The harness times blend::seamlessClone with the
// CLONE_FOREGROUND_GRADIENTS guidance field (i.e. v = grad g, paper eq. 9),
// prints a JSON line with the timings and writes the result image.
//
// usage: bench_cheind background foreground mask offset_x offset_y repeats output.png

#include <blend/clone.h>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 8) {
        std::fprintf(stderr,
                     "usage: %s background foreground mask offset_x offset_y repeats output.png\n",
                     argv[0]);
        return 2;
    }
    const cv::Mat background = cv::imread(argv[1], cv::IMREAD_COLOR);
    const cv::Mat foreground = cv::imread(argv[2], cv::IMREAD_COLOR);
    const cv::Mat mask = cv::imread(argv[3], cv::IMREAD_GRAYSCALE);
    if (background.empty() || foreground.empty() || mask.empty()) {
        std::fprintf(stderr, "could not read the input images\n");
        return 1;
    }
    const int offsetX = std::atoi(argv[4]);
    const int offsetY = std::atoi(argv[5]);
    const int repeats = std::max(1, std::atoi(argv[6]));

    cv::Mat result;
    std::vector<double> seconds;
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        blend::seamlessClone(background, foreground, mask, offsetX, offsetY, result,
                             blend::CLONE_FOREGROUND_GRADIENTS);
        const auto stop = std::chrono::steady_clock::now();
        seconds.push_back(std::chrono::duration<double>(stop - start).count());
    }
    std::sort(seconds.begin(), seconds.end());
    std::printf("{\"median\": %.6f, \"min\": %.6f, \"repeats\": %d}\n",
                seconds[seconds.size() / 2], seconds.front(), repeats);
    if (!cv::imwrite(argv[7], result)) {
        std::fprintf(stderr, "could not write %s\n", argv[7]);
        return 1;
    }
    return 0;
}
