#pragma once

#include "../digit.hpp"
#include <algorithm>

namespace armor::local_digit::plus {

// Resolve a disagreement by comparing classifier scores. The two heads
// have different calibration, so this only uses them for ranking.
inline bool prefer_head(const Detection &head, const Detection &local) {
    if (head.number == local.number)
        return false;
    const auto &h = head.number_probs;
    auto it = std::max_element(h.begin(), h.end());
    if (kNumbers[it - h.begin()] != head.number)
        return false;
    const float p = *it;
    const float q = *std::max_element(local.number_probs.begin(), local.number_probs.end());
    return (p >= .90f && q < .90f) || (head.score < .85f && p > q);
}

// API matches local_digit::apply(). A false return preserves every field.
inline bool apply(const cv::Mat &bgr, Detection &d) {
    Detection candidate = d;
    if (!local_digit::apply(bgr, candidate) || prefer_head(d, candidate))
        return false;
    d.number = candidate.number;
    d.number_probs = candidate.number_probs;
    return true;
}

} // namespace armor::local_digit::plus
