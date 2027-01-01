#pragma once

#include "tracker.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace armor::motion {

// Acceptable world Z of the mean plate height, in metres. Include the
// uncertainty of the camera frame and the observation in this interval.
struct HeightRange {
    double lower, upper;
};

enum class HeightEvidence { Unavailable, Ambiguous, RangeOnly, Geometry, Conflict };
struct HeightDecision {
    HeightEvidence evidence = HeightEvidence::Unavailable;
    // Indices into candidates. Only a multi-face decision can set confirmed.
    std::optional<std::size_t> confirmed;
    std::optional<std::size_t> provisional;
    std::vector<ForecastCandidate> candidates;
};

namespace detail {
inline HeightDecision select_height(const Status &status, std::vector<ForecastCandidate> options,
                                    HeightRange range) {
    if (!std::isfinite(range.lower) || !std::isfinite(range.upper) || range.lower > range.upper)
        throw std::invalid_argument("invalid outpost height interval");
    HeightDecision result;
    result.candidates = std::move(options);
    if (!status.confirmed || result.candidates.empty())
        return result;
    std::size_t count = 0, index = 0;
    for (std::size_t i = 0; i < result.candidates.size(); ++i) {
        const auto &candidate = result.candidates[i];
        const double z = candidate.estimate.center[2];
        const bool inside = range.lower <= z && z <= range.upper;
        // A geometry decision takes precedence. Never silently switch to
        // another branch when the external measurement disagrees.
        if (status.height_resolved && candidate.height_index == status.height_index) {
            if (inside) {
                result.evidence = HeightEvidence::Geometry;
                result.confirmed = i;
            } else {
                result.evidence = HeightEvidence::Conflict;
            }
            return result;
        }
        if (inside) {
            ++count;
            index = i;
        }
    }
    // A missing branch cannot provide evidence against that height.
    result.evidence = HeightEvidence::Ambiguous;
    if (status.height_resolved || result.candidates.size() != 3)
        return result;
    if (count == 0)
        result.evidence = HeightEvidence::Conflict;
    else if (count == 1) {
        result.evidence = HeightEvidence::RangeOnly;
        result.provisional = index;
    }
    return result;
}
} // namespace detail

// Track with no height prior. A range may be changed for each query, never
// updates the filter, and cannot mark an unobserved plate height as resolved.
class RangedOutpost {
    Tracker track_;
    static Config checked(Config cfg) {
        if (cfg.target != TargetClass::Outpost || cfg.known_outpost_z)
            throw std::invalid_argument("use an outpost without a fixed height prior");
        return cfg;
    }

  public:
    explicit RangedOutpost(Config cfg) : track_(checked(cfg)) {}
    Status step(const View &view, const std::vector<Measurement> &obs) {
        return track_.step(view, obs);
    }
    Status status() const { return track_.status(); }
    void reset() { track_.reset(); }
    HeightDecision forecast(double seconds, HeightRange range) const {
        return detail::select_height(track_.status(), track_.forecast_candidates(seconds), range);
    }
};

} // namespace armor::motion
