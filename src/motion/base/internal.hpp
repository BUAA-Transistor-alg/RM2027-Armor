#pragma once

#include "base.hpp"
#include <Eigen/Dense>

namespace armor::motion::base {

using V2 = Eigen::Vector2d;
using V3 = Eigen::Vector3d;
using V6 = Eigen::Matrix<double, 6, 1>;
using M3 = Eigen::Matrix3d;
using M6 = Eigen::Matrix<double, 6, 6>;
using J26 = Eigen::Matrix<double, 2, 6>;

inline double sq(double a) {
    return a * a;
}
inline V3 vector(const cv::Vec3d &p) {
    return {p[0], p[1], p[2]};
}
inline M3 rotation(const cv::Matx33d &m) {
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(m.val);
}

struct State {
    V3 p;
    M3 R;
};
struct Branch {
    State x;
    M6 P;
    int count;
    // 相邻更新的白化创新量和相关性统计。仅供评估安装先验相对权重。
    V3 previous = V3::Zero();
    double product = 0., energy = 0.;
    unsigned samples = 0;
};
struct Track {
    Branch primary;
    std::optional<Branch> other;
    double advantage;
    std::uint64_t id;
    double last;
    unsigned updates;
    int source;
    State output;
};
struct Candidate {
    State x;
    double score, rms;
    int count;
};
struct Observation {
    int source;
    double score;
    Points points;
    std::vector<int> ids;
    std::vector<Candidate> candidates;
    V2 pixel(int i) const {
        auto p = points[i].pixel;
        return {p.x, p.y};
    }
};
struct Projection {
    std::array<V2, kCount> uv;
    std::array<J26, kCount> J;
    bool valid = false;
};

Projection project(const View &v, const State &x);
V2 median_residual(const Observation &obs, const Projection &q);
V6 difference(const State &measurement, const State &prior);
M6 measurement_covariance(const View &v, const Candidate &m);
State estimate(const View &v, const BaseConfig &cfg, const Track &tr);
bool correct_pixels(Branch &track, const View &v, const Observation &obs, const Projection &initial);
Camera camera(const View &v, const BaseConfig &cfg);
} // namespace armor::motion::base
