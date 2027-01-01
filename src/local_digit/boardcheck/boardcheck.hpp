#pragma once

// Check both reliability and the illuminated border after joint alignment.
#include "../../local_digit/reliability/reliability.hpp"
#include <algorithm>
#include <array>

namespace armor::boardcheck {
struct Evidence {
    reliability::Evidence prior;
    bool sampled = false, spill = false, dim = false, uncertain = false;
    double local_support = -1, outside = -1, rim = -1, rails = -1, vertical = -1;
    bool rejected() const { return prior.rejected() || spill || dim || uncertain; }
};

namespace detail {
using armor_guard::detail::Affine;

// In canonical LED coordinates, sample the 14x12 digit, the 64 perimeter
// cells of the 18x16 board, and the 72 exterior cells of a 20x18 rectangle.
inline bool sample(const cv::Mat &image, int channel, const Affine &m, Evidence &out) {
    if (image.empty() || image.type() != CV_8UC3)
        return false;
    std::array<float, 168> digit;
    double outer = 0, rim = 0, rails = 0, ink = 0, peak_row = 0;
    for (int j = 0; j < 18; ++j) {
        double row = 0;
        for (int i = 0; i < 20; ++i) {
            const int layer = std::min({i, 19 - i, j, 17 - j});
            if (layer == 2)
                continue; // guard band between the frame and the glyph
            const double x = m(0, 0) * (i - 9.5) + m(0, 1) * (j - 8.5) + m(0, 2);
            const double y = m(1, 0) * (i - 9.5) + m(1, 1) * (j - 8.5) + m(1, 2);
            if (!(x >= 0 && y >= 0 && x < image.cols - 1 && y < image.rows - 1))
                return false;
            const auto *a = image.ptr<cv::Vec3b>(int(y)) + int(x);
            const auto *b = image.ptr<cv::Vec3b>(int(y) + 1) + int(x);
            const float dx = float(x - int(x)), dy = float(y - int(y));
            using armor_guard::detail::light;
            const float top = (1 - dx) * light(a[0], channel) + dx * light(a[1], channel);
            const float bottom = (1 - dx) * light(b[0], channel) + dx * light(b[1], channel);
            const float v = (1 - dy) * top + dy * bottom;
            if (layer == 0)
                outer += v;
            else if (layer == 1) {
                rim += v;
                if ((j == 1 || j == 16) && i >= 3 && i <= 16)
                    rails += v;
            } else {
                digit[(j - 3) * 14 + i - 3] = v;
                row += v;
            }
        }
        ink += row;
        peak_row = std::max(peak_row, row);
    }
    // Linear interpolation at (168 - 1) * .95 = 158.65.
    std::nth_element(digit.begin(), digit.begin() + 158, digit.end());
    const double peak = .35 * digit[158] + .65 * (*std::min_element(digit.begin() + 159, digit.end()));
    if (!(peak > 0 && peak_row > 0))
        return false;
    out.outside = (outer / 72.) / (1. + ink / 168.);
    out.rim = (rim / 64.) / (1. + peak);
    out.rails = (rails / 28.) / (1. + peak);
    out.vertical = ink / (12. * peak_row);
    return true;
}

inline double local_support(const Observation &v) {
    if (!v.digit_valid || v.head_number == v.det.number)
        return -1;
    const auto &a = v.det.number_probs;
    double sum = 0;
    for (float x : a) {
        if (!(x >= 0 && x <= 1))
            return -1;
        sum += x;
    }
    auto it = std::max_element(a.begin(), a.end());
    if (std::abs(sum - 1.) > .01 || kNumbers[it - a.begin()] != v.det.number)
        return -1;
    return *it;
}
} // namespace detail

inline Evidence inspect(const cv::Mat &bgr, const Observation &v) {
    Evidence e;
    e.prior = reliability::inspect(bgr, v);
    if (e.prior.rejected() || !(e.prior.center_move >= 0))
        return e;

    // Reject only a large geometric shift combined with disagreement between
    // the local digit classifier and the detector and weak support from both.
    e.local_support = detail::local_support(v);
    e.uncertain = e.prior.center_move > 1.5 && e.prior.head_support >= 0 && e.prior.head_support < .5 &&
                  e.local_support >= 0 && e.local_support < .7;
    if (e.uncertain)
        return e;

    detail::Affine refined;
    if (!armor_guard::detail::fit(v.ref.points, refined))
        return e;
    e.sampled = detail::sample(bgr, v.det.color ? 0 : 2, refined, e);
    if (e.sampled) {
        // Allow a bright background when both geometry and glyph are strong.
        e.spill = e.outside > 1.25 && (v.glyph_score < .90f || e.prior.center_move > 1.);
        // Low overall frame support, or weak horizontal rails with a digit
        // whose intensity is concentrated in a small number of rows.
        e.dim = e.rim < 1. / 3. || e.rails * e.vertical < .28;
    }
    return e;
}
} // namespace armor::boardcheck
