#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>

namespace demo {
struct Frame {
    uint64_t id = 0;
    double t = 0; // Display timestamp, in seconds relative to the first frame.
    cv::Mat bgr;
};

class Video {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit Video(const std::string &path);
    ~Video();
    double nominal_fps() const;
    bool next(Frame &f, double begin_s = 0.);
};
} // namespace demo
