#pragma once

#include "tracker.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <deque>

namespace armor::motion::detail {

using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using V3 = Eigen::Vector3d;
using V4 = Eigen::Vector4d;
using M3 = Eigen::Matrix3d;
using M4 = Eigen::Matrix4d;
enum Index { X, Y, Z, A, VX, VY, VZ, W, R0, R1, H, T0, T1, T2, T3, D0, D1, D2, D3, N };
constexpr double turn = 2 * CV_PI;
constexpr double rated = .8 * CV_PI;
inline double wrap(double angle) {
    return std::remainder(angle, turn);
}
inline double sq(double x) {
    return x * x;
}
inline double clip(double x, double limit) {
    return std::clamp(x, -limit, limit);
}
inline V3 world(cv::Vec3d v) {
    return {v[0], v[1], v[2]};
}
inline cv::Vec3d cv3(V3 v) {
    return {v(0), v(1), v(2)};
}
inline V3 radial(double a) {
    return {std::sin(a), -std::cos(a), 0};
}
inline V3 tangent(double a) {
    return {std::cos(a), std::sin(a), 0};
}
inline M3 worldRotation(const View &v) {
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(v.Rwc.val);
}

struct Layout {
    Config cfg;
    bool fixed;
    int count;
    double step, tilt;
    explicit Layout(Config c);
    Plate plate(const Vec &x, int slot, int offset) const;
    Mat derivative(const Vec &x, int slot) const;
};

struct Candidate {
    V4 board;
    double rms;
};
struct Detection {
    int source;
    double score;
    Points points;
    std::vector<int> ids;
    std::vector<Candidate> poses;
};
struct Match {
    int slot;
    const Detection *obs;
    double cost;
};
struct History {
    double t;
    V4 state;
    V4 velocity = V4::Zero();
    double matches = 1.;
};
struct Transition {
    bool stopping = false, smooth = false;
    double duration = 1., elapsed = 0., weight = 0., direction = 1.;
    // 相对启停起点的累计转角和瞬时角速度，允许向两端延拓。
    double angle(double dt) const;
    double speed(double dt) const;
};
Transition fit_transition(const std::deque<History> &seq, int dir, double velocity, double accel);
// 仅在有新观测时拟合。角度在连续角上拟合，输出时才折回主值。
struct Curve {
    static constexpr double correction_window = .5;
    V4 p = V4::Zero(), v = V4::Zero(), a = V4::Zero();
    V4 quadratic = V4::Zero(), cubic = V4::Zero();
    V4 frequency = V4::Zero(), sine = V4::Zero(), cosine = V4::Zero();
    // 半秒处切线中来自网络的净速度，以及无网络速度到长窗趋势的差值。
    V4 learned_velocity = V4::Zero(), trend_delta = V4::Zero();
    // 视线坐标下各方向的拟合权重，已变换回世界坐标。
    M4 trend_weight = M4::Zero();
    double fade_start = correction_window;
    Transition ramp;
    Eigen::Vector2d horizontal{1., 0.};
    void evaluate(bool fixed, double dt, Vec &predicted) const;
};
// 写入修正曲线，同时返回三个网络输出均为零时的参考速度。
V4 adapt_vehicle(Curve &curve, const std::deque<History> &seq, const V3 &line);
struct Hypothesis {
    int offset = 0;
    double log_weight = 0;
    Vec x = Vec::Zero(N);
    Mat P = Mat::Identity(N, N);
    unsigned updates = 0;
    double last = 0;
    std::array<bool, 4> seen{};
    std::array<int, 4> sources{-1, -1, -1, -1};
    int points = 0;
    std::deque<History> history;
    Curve curve;
    int direction = 0;
    void fit(const Layout &model, const View &view);
    void init(const Layout &model, const Candidate &seed, int shift, double time);
    void advance(const Layout &model, double dt);
    void observe(const Layout &model, const View &view, const std::vector<Detection> &obs, bool first);
    Estimate forecast(const Layout &model, double t, double dt) const;
};
struct Equation {
    M4 information = M4::Zero();
    V4 gradient = V4::Zero();
    int count = 0;
};
struct Projection {
    std::array<Eigen::Vector2d, kCount> uv;
    std::array<Eigen::Matrix<double, 2, 4>, kCount> derivative;
    bool visible = false;
};
Projection project(const View &view, const Plate &p, bool require_front = true);
std::vector<Match> associate(const Layout &model, const View &view, const Hypothesis &hyp,
                             const std::vector<Detection> &obs);
bool correct(const Layout &model, const View &view, Hypothesis &hyp, const std::vector<Match> &matches);
} // namespace armor::motion::detail
