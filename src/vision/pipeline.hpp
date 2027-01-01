#pragma once
#include "armor.hpp"

namespace armor {
// Independent of a capture API. Caller owns the original frame and the camera
// parameters corresponding to the timestamp used at Detector::submit().
struct Observation {
    Detection det;
    Refined ref;
    std::vector<Pose> poses;
    int head_number = 0;
    std::array<float, 4> head_number_probs{};
    bool digit_valid = false;
    bool recovered = false;
    float glyph_score = -1.f;
    bool retried = false;
    bool aligned = false;
};

struct Processed {
    uint64_t id = 0;
    std::vector<Observation> plates;
    double digit_ms = 0, refine_ms = 0, pnp_ms = 0;
    int inspected = 0, skipped = 0, rejected = 0, guard_rejected = 0, glyph_rejected = 0;
    double retry_ms = 0;
    int retry_count = 0, retry_kept = 0;
    double align_ms = 0;
    int aligned = 0, align_fallback = 0;
    int signs_rejected = 0;
    int symbols_rejected = 0; // subset of signs_rejected
};

// On weak boxes require two points per rail, a fifth point, and template support.
// The complete PnP checks (including spread) are applied separately.
bool supported(const Refined &r, bool weak);
bool digit_supported(const Refined &r, bool same_number);

Processed locate(const Result &raw, const cv::Mat &bgr, const Camera &camera);
} // namespace armor
