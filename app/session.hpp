#pragma once

#include "overlay.hpp"
#include <deque>
#include <map>

namespace demo {
class Session {
    struct Channel {
        am::Tracker tracker;
        std::deque<Prediction> history;
        unsigned generation = 0;
        explicit Channel(am::Config c) : tracker(c) {}
    };
    std::map<std::pair<int, int>, Channel> channels;
    int lead;
    double tolerance;

  public:
    Session(int lead_ms, double fps);
    Report step(const Frame &frame, const am::View &calibration, const armor::Result &raw);
};
} // namespace demo
