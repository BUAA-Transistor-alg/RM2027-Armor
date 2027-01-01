#pragma once

#include "../tracker.hpp"
#include <cstdint>

namespace armor::motion {

// 每种颜色建立一个实例。各板独立估计，编号只在该实例内有意义。
struct BaseConfig {
    int color = 0;
    double timeout = 2.;
    unsigned min_updates = 5;
    // 按比赛规则图 4-12 推定的外法线仰角，单位弧度。未知安装方向时设为 std::nullopt。
    // 在初值和输出时使用。角度误差沿用 Camera 设置。
    std::optional<double> tilt = CV_PI / 12;
    // 未确认时只允许短暂中断，避免间歇误检在数秒内累计成真板。
    double tentative_timeout = .25;
    // 形状误差在相邻帧延续时，估计系统误差的上限，单位像素。零表示仅在建轨时使用安装先验。
    double shape_bias_px = .25;
};

struct BasePlate {
    std::uint64_t id = 0;
    cv::Vec3d center{};                   // 世界坐标，米
    cv::Matx33d Rwb = cv::Matx33d::eye(); // 板坐标转世界坐标，列依次为右、下、内法线
    cv::Vec3d normal() const { return -Rwb * cv::Vec3d(0, 0, 1); }
    double age = 0; // 距离最后一次成功更新的秒数
    unsigned updates = 0;
    bool confirmed = false;
    int source = -1, matched_points = 0; // 本帧输入下标，-1 表示仅保持
    bool ambiguous = false;              // 两个方向相差明显且还没有充分证据
};

class BaseTracker {
  public:
    explicit BaseTracker(BaseConfig config = {});
    ~BaseTracker();
    BaseTracker(BaseTracker &&) noexcept;
    BaseTracker &operator=(BaseTracker &&) noexcept;
    void reset();
    // 所有候选在同一曝光时刻一起输入。结果包含尚未确认的板，使用前检查 confirmed。
    std::vector<BasePlate> step(const View &view, const std::vector<Measurement> &observations);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace armor::motion
