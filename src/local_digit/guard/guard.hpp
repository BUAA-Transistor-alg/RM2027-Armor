#pragma once

// Conditional stroke check after armor::supported() and armor::digit_supported().
// Coordinates are for the same original BGR frame that was used by refine().
#include "../../vision/armor.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace armor_guard {
namespace detail {
using Affine = cv::Matx<double, 2, 3>;

// Fit the post-refinement grid without inventing any dropped observations.
inline bool fit(const armor::Points &points, Affine &matrix) {
    cv::Matx33d a = cv::Matx33d::zeros();
    Affine b = Affine::zeros();
    int count = 0;
    for (int i = 0; i < armor::kCount; ++i) {
        const auto &p = points[i];
        if (!(p.confidence >= .5f && std::isfinite(p.confidence) && std::isfinite(p.pixel.x) &&
              std::isfinite(p.pixel.y)))
            continue;
        const auto &q = armor::kGrid[i];
        const cv::Vec3d g(q.x - 8.5, q.y - 7.5, 1.);
        a += g * g.t();
        b += cv::Vec2d(p.pixel.x, p.pixel.y) * g.t();
        ++count;
    }
    if (count < 4 || !(cv::determinant(a) > 1.e-5))
        return false;
    matrix = b * a.inv(cv::DECOMP_CHOLESKY);
    return matrix(0, 0) * matrix(1, 1) > matrix(0, 1) * matrix(1, 0);
}

inline float light(const cv::Vec3b &v, int channel) {
    return std::max(0.f, v[channel] + .35f * v[1] - .80f * v[2 - channel]);
}

struct Grid {
    static constexpr int width = 18, height = 16;
    std::array<float, width * height> samples{};
    float base = 0, inv = 0;

    bool read(const cv::Mat &image, const Affine &m, int channel) {
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                double x = m(0, 0) * (i - 8.5) + m(0, 1) * (j - 7.5) + m(0, 2);
                double y = m(1, 0) * (i - 8.5) + m(1, 1) * (j - 7.5) + m(1, 2);
                if (!(x >= 0 && y >= 0 && x < image.cols - 1 && y < image.rows - 1))
                    return false;
                const int u = int(x), v = int(y);
                const auto *r = image.ptr<cv::Vec3b>(v) + u;
                const auto *s = image.ptr<cv::Vec3b>(v + 1) + u;
                const float dx = float(x - u), dy = float(y - v);
                float top = (1 - dx) * light(r[0], channel) + dx * light(r[1], channel);
                float bottom = (1 - dx) * light(s[0], channel) + dx * light(s[1], channel);
                samples[width * j + i] = (1 - dy) * top + dy * bottom;
            }
        }
        auto sorted = samples;
        // Relative brightness against approximately the 10th and 95th percentiles.
        std::nth_element(sorted.begin(), sorted.begin() + 28, sorted.end());
        std::nth_element(sorted.begin() + 29, sorted.begin() + 273, sorted.end());
        base = sorted[28];
        inv = 1.f / std::max(10.f, sorted[273] - base);
        return true;
    }

    // Inclusive coordinates in physical LED grid units.
    float mean(int x0, int x1, int y0, int y1) const {
        float sum = 0;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                sum += samples[width * y + x];
        return (sum / float((x1 - x0 + 1) * (y1 - y0 + 1)) - base) * inv;
    }

    bool matches(int number) const {
        // Retain evidence from either horizontal rail under partial occlusion.
        if (std::max(mean(3, 14, 0, 0), mean(3, 14, 15, 15)) <= .18f)
            return false;
        switch (number) {
        case 1: {
            // A shoulder and a stem, without a prominent full-width crossbar.
            float shoulder = mean(5, 7, 4, 5);
            float arms = .5f * (mean(4, 6, 7, 8) + mean(11, 13, 7, 8));
            return shoulder > .35f && shoulder - arms > -.20f && mean(8, 10, 8, 12) > .28f;
        }
        case 3: {
            // The middle bar distinguishes 3 from an empty box or zero.
            float center = mean(8, 10, 7, 8);
            float left = .5f * (mean(5, 6, 4, 6) + mean(5, 6, 9, 11));
            float right = .5f * (mean(11, 12, 4, 6) + mean(11, 12, 9, 11));
            return center > .30f && center - left > -.10f && right > .20f;
        }
        case 4: {
            float foot = mean(10, 12, 11, 13);
            return foot > .32f && mean(6, 9, 10, 11) > .30f && foot - mean(3, 5, 6, 8) > -.30f;
        }
        case 7: {
            float stem = mean(10, 12, 6, 11);
            return mean(7, 10, 2, 4) > .38f && stem > .28f && stem - mean(6, 8, 6, 11) > -.10f;
        }
        default:
            return false;
        }
    }
};
} // namespace detail

inline bool accept(const cv::Mat &bgr, const armor::Detection &det, const armor::Refined &ref) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || (det.color != 0 && det.color != 1))
        return false;
    detail::Affine m;
    detail::Grid grid;
    return detail::fit(ref.points, m) && grid.read(bgr, m, det.color ? 0 : 2) &&
           grid.matches(det.number);
}
} // namespace armor_guard
