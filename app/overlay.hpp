#pragma once

#include "motion/tracker.hpp"
#include "video.hpp"

namespace demo {
namespace am = armor::motion;

struct Prediction {
    double origin = 0;
    uint64_t frame = 0;
    int nearest = -1;
    am::Estimate future;
};
struct Track {
    int number, color;
    am::Status status;
    std::optional<am::Estimate> now;
    std::optional<Prediction> issued, arrived;
    // Comparison uses only a previous prediction of the same face and current measurements.
    std::optional<double> error_px;
};
struct Report {
    am::View view;
    armor::Processed data;
    std::vector<Track> tracks;
    int lead_ms = 100;
};

std::vector<cv::Point2d> project_points(const am::View &v, const am::Plate &p);
cv::Mat draw(const Frame &frame, const Report &report);
} // namespace demo
