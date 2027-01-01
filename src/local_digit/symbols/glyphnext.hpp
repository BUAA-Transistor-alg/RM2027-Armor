#pragma once

// Final symbol check on the original BGR8 frame.
// Invalid or unavailable evidence retains the observation.
#include "../../vision/pipeline.hpp"
#include "../../local_digit/robust/robust.hpp"
#include "weights.hpp"

namespace armor::glyphnext {

struct Evidence {
    float score = -1.f;
    bool rejected() const { return score >= 0 && score < .05f; }
};

inline float infer(const armor_robust::detail::Features &x) {
    using armor_robust::detail::dense;
    std::array<float, 64> a;
    std::array<float, 32> b;
    std::array<float, 5> y;
    dense(x, weights::w1, weights::b1, a, true);
    dense(a, weights::w2, weights::b2, b, true);
    dense(b, weights::w3, weights::b3, y, false);
    const float m = *std::max_element(y.begin(), y.end());
    const float normal =
        std::exp(y[0] - m) + std::exp(y[1] - m) + std::exp(y[2] - m) + std::exp(y[3] - m);
    return normal / (normal + std::exp(y[4] - m));
}

inline Evidence inspect(const cv::Mat &image, const Observation &v) {
    if (!v.ref.used_pattern ||
        std::find(kNumbers.begin(), kNumbers.end(), v.det.number) == kNumbers.end())
        return {};
    armor_robust::detail::Features x;
    if (!armor_robust::detail::read(image, v.det.color, v.ref.points, x))
        return {};
    return {infer(x)};
}
} // namespace armor::glyphnext
