#pragma once
// Reject inconsistent classifications and concentrated highlights.
// The two score tests require a valid full_glyph result and the original class scores.
// Missing evidence skips that test. This filter never changes points, classes, or pose.
#include "../../vision/pipeline.hpp"
#include "../../local_digit/guard/guard.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace armor::reliability {

struct Evidence {
    bool conflict = false;
    bool weak = false;
    bool sparse = false;
    bool sampled = false;
    double head_support = -1, joint = -1;
    double center_move = -1, vertical_fill = -1, fill = -1;
    bool rejected() const { return conflict || weak || sparse; }
};

namespace detail {
using armor_guard::detail::Affine;

inline bool bounds(double v) {
    return 0. <= v && v <= 1.;
}

inline bool fill(const cv::Mat &image, int channel, const Affine &m, Evidence &out) {
    if (image.type() != CV_8UC3 || image.empty())
        return false;
    std::array<float, 168> signal;
    double total = 0, peak_row = 0;
    for (int j = 0; j < 12; ++j) {
        double row_total = 0;
        for (int i = 0; i < 14; ++i) {
            const double x = m(0, 0) * (i - 6.5) + m(0, 1) * (j - 5.5) + m(0, 2);
            const double y = m(1, 0) * (i - 6.5) + m(1, 1) * (j - 5.5) + m(1, 2);
            if (!(x >= 0 && y >= 0 && x < image.cols - 1 && y < image.rows - 1))
                return false;
            const auto *a = image.ptr<cv::Vec3b>(int(y)) + int(x);
            const auto *b = image.ptr<cv::Vec3b>(int(y) + 1) + int(x);
            using armor_guard::detail::light;
            const float dx = float(x - int(x)), dy = float(y - int(y));
            const float top = (1 - dx) * light(a[0], channel) + dx * light(a[1], channel);
            const float bottom = (1 - dx) * light(b[0], channel) + dx * light(b[1], channel);
            const float z = (1 - dy) * top + dy * bottom;
            signal[j * 14 + i] = z;
            row_total += z;
        }
        total += row_total;
        peak_row = std::max(peak_row, row_total);
    }
    // Interpolate the 95th percentile of 168 values, using ranks 158 and 159.
    std::nth_element(signal.begin(), signal.begin() + 158, signal.end());
    const double peak =
        .35 * signal[158] + .65 * (*std::min_element(signal.begin() + 159, signal.end()));
    if (!(peak > 0 && peak_row > 0))
        return false;
    out.vertical_fill = total / (12. * peak_row);
    out.fill = total / (168. * peak);
    return true;
}
} // namespace detail

// The first check consumes only existing scalar scores and never accesses image data.
inline Evidence scores(const Observation &v) {
    Evidence e;
    const auto &d = v.det;
    auto it = std::find(kNumbers.begin(), kNumbers.end(), d.number);
    if (it == kNumbers.end() || !v.ref.used_pattern || !(v.ref.correlation > 0) ||
        !detail::bounds(d.score) || !detail::bounds(v.glyph_score))
        return e;
    double sum = 0;
    bool valid = true;
    for (float p : v.head_number_probs) {
        valid = valid && detail::bounds(p);
        sum += p;
    }
    if (valid && std::abs(sum - 1.) < .01) {
        e.head_support = v.head_number_probs[it - kNumbers.begin()];
        e.conflict = e.head_support < .02 && v.ref.correlation < .60;
    }
    e.joint = double(d.score) * d.score * v.glyph_score * v.ref.correlation;
    e.weak = e.joint < .125;
    return e;
}

// Call after M3. A large center correction can arise from a cropped rail.
// Only then check for a concentration of brightness in very few rows or pixels.
inline Evidence inspect(const cv::Mat &bgr, const Observation &v) {
    Evidence e = scores(v);
    if (e.rejected() || e.joint < 0 || (v.det.color != 0 && v.det.color != 1))
        return e;
    detail::Affine raw, refined;
    if (!armor_guard::detail::fit(v.det.points, raw) ||
        !armor_guard::detail::fit(v.ref.points, refined))
        return e;
    const double dx = refined(0, 2) - raw(0, 2), dy = refined(1, 2) - raw(1, 2);
    const double det = refined(0, 0) * refined(1, 1) - refined(0, 1) * refined(1, 0);
    if (!(det > 1.e-6))
        return e;
    e.center_move =
        std::hypot(dx * refined(1, 1) - dy * refined(0, 1), dy * refined(0, 0) - dx * refined(1, 0)) /
        det;
    if (e.center_move > 2.) {
        e.sampled = detail::fill(bgr, v.det.color ? 0 : 2, refined, e);
        e.sparse = e.sampled && (e.vertical_fill < .60 || e.fill < .42);
    }
    return e;
}
} // namespace armor::reliability
