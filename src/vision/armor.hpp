#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace armor {
constexpr int kCount = 10;
constexpr int kChannels = 41;
constexpr std::array<int, 4> kNumbers{1, 3, 4, 7};
inline const std::array<cv::Point2d, kCount> kGrid{
    {{1, 0}, {1, 15}, {16, 15}, {16, 0}, {4, 0}, {4, 15}, {13, 15}, {13, 0}, {0, 7.5}, {17, 7.5}}};

struct Keypoint {
    cv::Point2f pixel{};
    float confidence = 0;
};
using Points = std::array<Keypoint, kCount>;
struct Detection {
    cv::Rect2f box;
    float score = 0;
    int number = 0; // physical robot number, never a legacy class index
    int color = 0;  // 0 red, 1 blue
    std::array<float, 4> number_probs{};
    std::array<float, 2> color_probs{};
    Points points{};
};
struct Transform {
    cv::Rect image;
    double sx = 1, sy = 1;
    static Transform fit(cv::Size source, cv::Size net);
    void render(const cv::Mat &bgr, cv::Mat dst) const;
};
struct Plane {
    const float *data = nullptr;
    int width = 0, height = 0, stride = 0;
};
struct DecodeConfig {
    float threshold = 0.50f, nms = 0.45f;
    int max_boxes = 32, topk = 256;
};
std::vector<Detection> decode(const std::array<Plane, 2> &heads, const Transform &xf,
                              const DecodeConfig &cfg);

struct Config {
    std::string model;
    std::string device = "CPU"; // Explicitly set GPU on the target system.
    int requests = 2;
    DecodeConfig decode;
};
struct Result {
    uint64_t id = 0;
    std::vector<Detection> detections;
    double preprocess_ms = 0, decode_ms = 0;
};
struct Device {
    std::string name, architecture, version, precision;
    cv::Size net;
    std::vector<std::string> execution_devices;
    int streams = 0;
};
// Single caller. submit() copies/scales BGR before returning. receive() is FIFO.
// Keep the original image alive until locate() has finished with it.
class Detector {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit Detector(const Config &cfg);
    ~Detector();
    const Device &device() const;
    int pending() const;
    void submit(uint64_t id, const cv::Mat &bgr);
    bool ready();
    Result receive();
};

struct Camera {
    cv::Matx33d K = cv::Matx33d::eye();
    std::vector<double> dist;
    double pitch_x_mm = 0, pitch_y_mm = 0;
    std::optional<cv::Vec3d> up_cv;
    double sigma_px = 1, min_ratio = 0.20;
    // Used only with up_cv. Positive tilt means the outward normal points upwards.
    // edge_sigma_deg is the angular uncertainty of the board's horizontal axis.
    double tilt_deg = 15, tilt_sigma_deg = 3, edge_sigma_deg = 3;
    void validate() const;
};
struct Pose {
    cv::Vec3d rvec, t_mm, normal;
    double score = 0, rms_px = 0;
    std::vector<int> ids;
};
std::vector<Pose> solve(const Points &pts, const Camera &camera, float min_conf = 0.5f);

// Takes one full original frame. Only reads a small region around an accepted detection.
struct Refined {
    Points points;
    double correlation = 0;
    bool used_pattern = false;
    int rows = 0;
    double glyph_correlation = 0;
    bool wider_search = false;
};
Refined refine(const cv::Mat &bgr, const Detection &detection, float min_conf = 0.5f);
} // namespace armor
