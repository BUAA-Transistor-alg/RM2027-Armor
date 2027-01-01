#pragma once
// Board and glyph classifier on the same BGR image and refined coordinates used by locate().
#include "../guard/guard.hpp"
#include "weights.hpp"

namespace armor_robust {
namespace detail {

template <size_t I, size_t O>
inline void dense(const std::array<float, I> &input, const float (&weight)[I * O],
                  const float (&bias)[O], std::array<float, O> &output, bool relu) {
    std::copy_n(bias, O, output.data());
    for (size_t i = 0; i < I; ++i)
        for (size_t j = 0; j < O; ++j)
            output[j] += input[i] * weight[i * O + j];
    if (relu)
        for (auto &v : output)
            v = std::max(0.f, v);
}

using Features = std::array<float, 288>;

inline bool read(const cv::Mat &bgr, int color, const armor::Points &points, Features &x) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || (color != 0 && color != 1))
        return false;
    // Reuse only the geometric fit and color response. No dependency on stroke decisions.
    using armor_guard::detail::light;
    armor_guard::detail::Affine m;
    if (!armor_guard::detail::fit(points, m))
        return false;
    const int ch = color == 0 ? 2 : 0;
    float sum = 0;
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 18; ++i) {
            const double u = m(0, 0) * (i - 8.5) + m(0, 1) * (j - 7.5) + m(0, 2);
            const double v = m(1, 0) * (i - 8.5) + m(1, 1) * (j - 7.5) + m(1, 2);
            if (!(0 <= u && u < bgr.cols - 1 && 0 <= v && v < bgr.rows - 1))
                return false;
            const auto *a = bgr.ptr<cv::Vec3b>(int(v)) + int(u);
            const auto *b = bgr.ptr<cv::Vec3b>(int(v) + 1) + int(u);
            const float du = float(u - int(u)), dv = float(v - int(v));
            const float top = (1 - du) * light(a[0], ch) + du * light(a[1], ch);
            const float bot = (1 - du) * light(b[0], ch) + du * light(b[1], ch);
            float val = (1 - dv) * top + dv * bot;
            x[j * 18 + i] = val;
            sum += val;
        }
    }
    const float mean = sum / x.size();
    float ss = 0;
    for (auto &v : x) {
        v -= mean;
        ss += v * v;
    }
    if (!(ss > 4.f * x.size()))
        return false;
    const float inv = 1.f / std::sqrt(ss / x.size() + 16.f);
    for (auto &v : x)
        v *= inv;
    return true;
}

inline float infer(const Features &x) {
    std::array<float, 48> a;
    std::array<float, 24> b;
    std::array<float, 5> z;
    dense(x, weights::w1, weights::b1, a, true);
    dense(a, weights::w2, weights::b2, b, true);
    dense(b, weights::w3, weights::b3, z, false);
    const float m = *std::max_element(z.begin(), z.end());
    const float legit =
        std::exp(z[0] - m) + std::exp(z[1] - m) + std::exp(z[2] - m) + std::exp(z[3] - m);
    return legit / (legit + std::exp(z[4] - m));
}
} // namespace detail

inline float score(const cv::Mat &bgr, const armor::Detection &det, const armor::Refined &ref) {
    detail::Features x;
    if (std::find(armor::kNumbers.begin(), armor::kNumbers.end(), det.number) ==
            armor::kNumbers.end() ||
        !detail::read(bgr, det.color, ref.points, x))
        return 0.f;
    return detail::infer(x);
}
} // namespace armor_robust
