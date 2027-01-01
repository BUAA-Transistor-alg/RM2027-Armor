#include "pipeline.hpp"
#include "../local_align/occluded/align.hpp"
#include "../local_digit/boardcheck/boardcheck.hpp"
#include "../local_digit/guard/guard.hpp"
#include "../local_digit/plus/gate.hpp"
#include "../local_digit/robust/robust.hpp"
#include "../local_digit/symbols/glyphnext.hpp"
#include <chrono>
#include <stdexcept>

namespace armor {
bool retry_rejected(const cv::Mat &bgr, const Detection &d, const Camera &camera, Refined &result,
                    float &glyph_score, std::vector<Pose> &poses, int attempts, float min_glyph_score);
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool supported(const Refined &r, bool weak) {
    if (!r.used_pattern || !(r.correlation > 0))
        return false;
    if (!weak)
        return true;
    int top = 0, bottom = 0, count = 0;
    for (int i = 0; i < kCount; ++i) {
        if (!(r.points[i].confidence >= .5f))
            continue;
        ++count;
        top += kGrid[i].y == 0;
        bottom += kGrid[i].y == 15;
    }
    return r.correlation >= .50 && r.rows >= 1 && top >= 2 && bottom >= 2 && count >= 5;
}

bool digit_supported(const Refined &r, bool same_number) {
    int count = 0;
    for (const auto &p : r.points)
        count += p.confidence >= .5f;
    return count >= 4 && r.glyph_correlation >= (same_number ? .40 : .60);
}

Processed locate(const Result &raw, const cv::Mat &bgr, const Camera &cam) {
    constexpr float strong = .65f, min_glyph_score = .50f;
    constexpr int max_weak = 4, max_retries = 2, retry_attempts = 2;
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::invalid_argument("expected original BGR8 frame");
    Processed out;
    out.id = raw.id;
    out.plates.reserve(raw.detections.size());
    int weak_count = 0;
    std::vector<Observation> extras;
    // Apply the image-space residual only after verification. A correction
    // must never create observations for the rejected or occluded keypoints.
    auto finish = [&](Observation &v) {
        bool applied = false;
        Refined proposal;
        if (v.ref.used_pattern) {
            auto start = Clock::now();
            proposal = v.ref;
            applied = refinenext::apply(bgr, v.det, proposal);
            out.align_ms += elapsed(start, Clock::now());
        }
        auto start = Clock::now();
        if (applied) {
            auto corrected = solve(proposal.points, cam);
            if (!corrected.empty() && (!v.retried || corrected.front().score <= 8.)) {
                v.ref = proposal;
                v.poses = std::move(corrected);
                v.aligned = true;
                ++out.aligned;
            } else {
                ++out.align_fallback;
            }
        }
        // The retry path already obtained a valid baseline pose. On the normal
        // path solve exactly once unless the proposed correction failed PnP.
        if (!v.aligned && !v.retried)
            v.poses = solve(v.ref.points, cam);
        out.pnp_ms += elapsed(start, Clock::now());
    };
    for (const auto &head : raw.detections) {
        const bool weak = head.score < strong;
        if (weak && ++weak_count > max_weak) {
            ++out.skipped;
            continue;
        }
        ++out.inspected;
        Detection d = head;
        auto start = Clock::now();
        const bool applied = local_digit::plus::apply(bgr, d);
        auto t0 = Clock::now();
        out.digit_ms += elapsed(start, t0);
        auto ref = refine(bgr, d);
        const bool verified = supported(ref, weak) && digit_supported(ref, d.number == head.number);
        const bool blocked = verified && ref.glyph_correlation < .70 &&
                             ((ref.correlation < .50 && ref.glyph_correlation < .65) ||
                              !armor_guard::accept(bgr, d, ref));
        const bool check = verified && !blocked;
        float glyph_score = check ? armor_robust::score(bgr, d, ref) : -1.f;
        const bool reject_glyph = check && !(glyph_score >= min_glyph_score);
        auto t1 = Clock::now();
        out.refine_ms += elapsed(t0, t1);
        if (!verified || blocked || reject_glyph) {
            const bool eligible = (!weak && d.score >= .65f && applied) ||
                                  (weak && d.score >= .50f && applied && ref.rows == 2);
            if (cam.up_cv && eligible && out.retry_count < max_retries) {
                auto before = Clock::now();
                ++out.retry_count;
                std::vector<Pose> candidates;
                bool ok = retry_rejected(bgr, d, cam, ref, glyph_score, candidates, retry_attempts,
                                         min_glyph_score);
                out.retry_ms += elapsed(before, Clock::now());
                if (ok) {
                    ++out.retry_kept;
                    extras.push_back({d, ref, std::move(candidates), head.number, head.number_probs,
                                      applied, weak, glyph_score, true});
                    finish(extras.back());
                    continue;
                }
            }
            ++out.rejected;
            out.guard_rejected += blocked;
            out.glyph_rejected += reject_glyph;
            continue;
        }
        out.plates.push_back({d, ref, {}, head.number, head.number_probs, applied, weak, glyph_score});
        finish(out.plates.back());
    }
    // Keep every primary observation and its order, then append second-pass candidates.
    for (auto &extra : extras)
        out.plates.push_back(std::move(extra));
    if (!out.plates.empty()) {
        auto start = Clock::now();
        auto last = std::remove_if(out.plates.begin(), out.plates.end(), [&](const Observation &v) {
            const bool rejected = boardcheck::inspect(bgr, v).rejected();
            const bool symbol = !rejected && glyphnext::inspect(bgr, v).rejected();
            if (!rejected && !symbol)
                return false;
            out.symbols_rejected += symbol;
            out.aligned -= v.aligned;
            out.retry_kept -= v.retried;
            ++out.signs_rejected;
            ++out.rejected;
            return true;
        });
        out.plates.erase(last, out.plates.end());
        out.refine_ms += elapsed(start, Clock::now());
    }
    return out;
}
} // namespace armor
