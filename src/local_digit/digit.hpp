#pragma once
// One-pass single-plate digit recheck. Requires only armor.hpp and OpenCV core.
#include "../vision/armor.hpp"
#include "weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace armor::local_digit {

struct Prediction {
    bool valid = false;
    float ratio = 0.f, stdev = 0.f;
    std::array<float, 4> logits{};
};

namespace detail {
inline float signal(const cv::Vec3b &p, int color) {
    return std::max(0.f, p[color ? 0 : 2] + .35f * p[1] - .80f * p[color ? 2 : 0]);
}

inline float sample(const cv::Mat &im, double x, double y, int color) {
    const int u = int(x), v = int(y);
    const float fx = float(x - u), fy = float(y - v);
    const auto *p = im.ptr<cv::Vec3b>(v) + u;
    const auto *q = im.ptr<cv::Vec3b>(v + 1) + u;
    const float a = signal(p[0], color) * (1 - fx) + signal(p[1], color) * fx;
    const float b = signal(q[0], color) * (1 - fx) + signal(q[1], color) * fx;
    return (1 - fy) * a + fy * b;
}

inline bool fit(const Points &points, cv::Matx<double, 2, 3> &matrix) {
    using M = cv::Matx<double, 2, 3>;
    cv::Matx33d A = cv::Matx33d::zeros();
    M B = M::zeros();
    int count = 0;
    for (int i = 0; i < kCount; ++i) {
        const Keypoint &p = points[i];
        if (!(p.confidence >= .5f && std::isfinite(p.pixel.x) && std::isfinite(p.pixel.y)))
            continue;
        const cv::Vec3d v(kGrid[i].x - 8.5, kGrid[i].y - 7.5, 1.);
        A += v * v.t();
        B += cv::Vec2d(p.pixel.x, p.pixel.y) * v.t();
        ++count;
    }
    if (count < 4 || !(cv::determinant(A) > 1e-5))
        return false;
    matrix = B * A.inv(cv::DECOMP_CHOLESKY);
    return true;
}
} // namespace detail

// bgr and unrefined detection coordinates must be in the same original pixel space.
inline Prediction predict(const cv::Mat &bgr, const Detection &d) {
    Prediction result;
    cv::Matx<double, 2, 3> m;
    if (bgr.type() != CV_8UC3 || bgr.empty() || (d.color != 0 && d.color != 1) ||
        !detail::fit(d.points, m))
        return result;
    const cv::Point2d dx(m(0, 0), m(1, 0)), dy(m(0, 1), m(1, 1));
    const double height = std::sqrt(dy.dot(dy));
    if (!(height >= .65))
        return result;
    result.ratio = float(dx.cross(dy) / (height * height));
    if (!(result.ratio > .13f && result.ratio < 1.5f && height * result.ratio > .18))
        return result;
    // Bilinear resampling of the 13 x 13 grid interval around the physical digit.
    alignas(32) float input[256], hidden[32];
    float sum = 0, energy = 0;
    for (int i = 0; i < 16; ++i) {
        const double v = (i - 7.5) * .8125;
        for (int j = 0; j < 16; ++j) {
            const double u = (j - 7.5) * .8125;
            const double x = m(0, 0) * u + m(0, 1) * v + m(0, 2);
            const double y = m(1, 0) * u + m(1, 1) * v + m(1, 2);
            if (!(x >= 0 && y >= 0 && x < bgr.cols - 1 && y < bgr.rows - 1))
                return result;
            const float s = detail::sample(bgr, x, y, d.color);
            input[i * 16 + j] = s;
            sum += s;
            energy += s * s;
        }
    }
    const float mean = sum / 256.f;
    const float variance = std::max(0.f, energy / 256.f - mean * mean);
    result.stdev = std::sqrt(variance);
    if (result.stdev < 8.f)
        return result;
    const float inv = 1.f / std::sqrt(variance + 16.f);
    for (float &s : input)
        s = (s - mean) * inv;
    for (int i = 0; i < 32; ++i) {
        const float *w = weights::w1 + 256 * i;
        float sums[8] = {};
        for (int k = 0; k < 256; k += 8)
            for (int j = 0; j < 8; ++j)
                sums[j] += w[k + j] * input[k + j];
        float v = weights::b1[i];
        for (float acc : sums)
            v += acc;
        hidden[i] = std::max(0.f, v);
    }
    for (int i = 0; i < 4; ++i) {
        float v = weights::b2[i];
        for (int j = 0; j < 32; ++j)
            v += weights::w2[i * 32 + j] * hidden[j];
        result.logits[i] = v;
    }
    result.valid = true;
    return result;
}

inline bool assign(const Prediction &p, Detection &d) {
    if (!p.valid)
        return false;
    std::array<float, 4> prob{};
    for (int i = 0; i < 4; ++i) {
        // The logits give ranking scores. Softmax scores are not calibrated probabilities.
        prob[i] = .5f * p.logits[i];
        if (!std::isfinite(prob[i]))
            return false;
    }
    const int best = int(std::max_element(prob.begin(), prob.end()) - prob.begin());
    const float vmax = prob[best];
    float total = 0;
    for (float &v : prob)
        total += (v = std::exp(v - vmax));
    for (float &v : prob)
        v /= total;
    d.number = kNumbers[best];
    d.number_probs = prob;
    return true;
}

// Call once per detection, before refine(). False means the original prediction is preserved.
inline bool apply(const cv::Mat &bgr, Detection &d) {
    return assign(predict(bgr, d), d);
}

} // namespace armor::local_digit
