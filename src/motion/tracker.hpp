#pragma once

#include "../vision/pipeline.hpp"
#include "../vision/target_class.hpp"
#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace armor::motion {

// 世界坐标系右、前、上，相机坐标系右、下、前。除 Camera、Pose 原有字段外用米、秒、弧度。
struct View {
    double t = 0;
    cv::Matx33d Rwc{1, 0, 0, 0, 0, 1, 0, -1, 0};
    cv::Vec3d twc{};
    Camera camera;
};
struct Config {
    TargetClass target = TargetClass::Unknown;
    int color = 0;
    double timeout = .55;
    double max_coast = .24;
    double vehicle_radius = .225;
    double vehicle_tilt = CV_PI / 12;
    double outpost_tilt = -CV_PI / 12;
    double outpost_radius = .275;
    // 正向依次为低、高、中。可按实测修改。中心高度取三块板中心的均值。
    std::array<double, 3> heights{-.102, .102, 0};
    std::optional<double> known_outpost_z;
};
struct Measurement {
    TargetClass target = TargetClass::Unknown;
    int color = -1;
    double score = 0;
    Points points{};
    // 未提供时按曝光时刻相机与目标参数求解。已提供空向量代表单板无解。
    std::optional<std::vector<Pose>> poses;
};
inline Measurement from_observation(const armor::Observation &o) {
    // 优先复用单板解。没有可复用的解时允许跟踪器按当前 View 补算。
    Measurement m{from_robot_number(o.det.number), o.det.color, o.det.score, o.ref.points,
                  std::nullopt};
    if (!o.poses.empty())
        m.poses = o.poses;
    return m;
}
struct Plate {
    cv::Vec3d center{};
    double yaw = 0, tilt = 0;
    bool seen = false;
    // 世界坐标下的图像向右、向下、板面朝外三个方向。
    cv::Vec3d right() const;
    cv::Vec3d down() const;
    cv::Vec3d normal() const;
};
struct Estimate {
    double t = 0;
    cv::Vec3d center{}, velocity{};
    double yaw = 0, omega = 0;
    std::vector<Plate> plates;
    bool height_resolved = false;
};
struct ForecastCandidate {
    int height_index = -1;
    double weight = 1.;
    Estimate estimate;
};
// 用历史预测在当前相机上的投影与新收到的同一板面关键点对照。
// 这是已经发生的偏差，不是未来误差上界。samples 为零表示暂时没有可比观测。
struct PredictionCheck {
    double seconds = 0, actual_seconds = 0;
    double rms_px = 0, age = 0;
    unsigned samples = 0;
};
struct Status {
    unsigned generation = 0, updates = 0;
    int matched = 0, matched_points = 0;
    double age = 0;
    bool initialized = false, confirmed = false, height_resolved = false;
    std::array<int, 4> sources{-1, -1, -1, -1};
    std::array<double, 3> height_prob{};
    int height_index = -1;
    std::array<PredictionCheck, 3> recent{{{.10}, {.25}, {.50}}};
};
// 每个实例跟踪一辆指定阵营和编号的车，或一座前哨站。基地无运动状态。
class Tracker {
  public:
    explicit Tracker(Config config);
    ~Tracker();
    Tracker(Tracker &&) noexcept;
    Tracker &operator=(Tracker &&) noexcept;
    void reset();
    Status step(const View &view, const std::vector<Measurement> &observations);
    Status step(const View &view, const Processed &frame);
    Status status() const;
    // 从最后一次 step 的曝光时间外推。seconds 须为有限非负数，查询不改动状态。
    // 车辆在半秒后沿切线延伸，从 0.5 + max_coast 秒起逐步消除网络速度修正，
    // 按观测历史过渡到长期趋势。周期项按完整时距推进。
    // 未初始化或当前观测已过期时返回空。预测时距不影响观测有效期。
    std::optional<Estimate> forecast(double seconds) const;
    // 未知前哨中心高度、尚未辨别板高时返回多个可能解。权重仅代表相对支持度。
    std::vector<ForecastCandidate> forecast_candidates(double seconds) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace armor::motion
