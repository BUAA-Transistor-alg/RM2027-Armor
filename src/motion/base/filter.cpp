#include "internal.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace armor::motion::base {
namespace {

M3 cross(const V3 &v) {
    M3 a;
    a << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return a;
}

// 误差用世界轴表示。平移相加，旋转从左侧乘到名义姿态。
State inject(const State &x, const V6 &d) {
    const V3 a = d.tail<3>();
    const double theta = a.norm();
    M3 R = x.R;
    if (theta > 1e-12)
        R = Eigen::AngleAxisd(theta, a / theta) * R;
    return {x.p + d.head<3>(), R};
}

// Exp(a + da) = Exp(J_l(a) da) Exp(a)，用于重线性化及误差注入后的协方差变换。
M3 left_jacobian(const V3 &a) {
    const double t = a.norm();
    const M3 s = cross(a);
    const double k = t < 1e-4 ? .5 - t * t / 24 : (1 - std::cos(t)) / sq(t);
    const double h = t < 1e-4 ? 1. / 6 - t * t / 120 : (t - std::sin(t)) / (t * t * t);
    return M3::Identity() + k * s + h * s * s;
}

bool commit(Branch &track, const View &v, const V6 &delta, const M6 &cov, int count) {
    if (!delta.allFinite() || !cov.allFinite() || delta.tail<3>().norm() > .8)
        return false;
    State x = inject(track.x, delta);
    const V3 direction = x.p - vector(v.twc);
    if (!x.p.allFinite() || direction.dot(x.R.col(2)) <= 0 ||
        direction.dot(rotation(v.Rwc).col(2)) < .08)
        return false;
    M6 reset = M6::Identity();
    reset.bottomRightCorner<3, 3>() = left_jacobian(delta.tail<3>());
    const M6 p = reset * cov * reset.transpose();
    const M6 sym = .5 * (p + p.transpose());
    if (!sym.allFinite() || sym.llt().info() != Eigen::Success)
        return false;
    // 白化旋转修正量，抑制各轴不同量纲与累积样本数的影响。
    const V3 change = track.P.bottomRightCorner<3, 3>().llt().matrixL().solve(delta.tail<3>());
    V3 impulse = change * std::sqrt(track.samples + 1.);
    if (impulse.norm() > 3.)
        impulse = impulse.normalized() * 3.;
    if (track.samples > 0) {
        track.product += impulse.dot(track.previous);
        track.energy += .5 * (impulse.squaredNorm() + track.previous.squaredNorm());
    }
    ++track.samples;
    track.previous = impulse;
    track.x = x;
    track.P = sym;
    track.count = count;
    return true;
}

} // namespace

V6 difference(const State &measurement, const State &prior) {
    const Eigen::AngleAxisd a(measurement.R * prior.R.transpose());
    V6 d;
    d << measurement.p - prior.p, a.angle() * a.axis();
    return d;
}

// 同一视角反复观测不能消除固定的形状偏差。安装约束只施加在输出副本上，
// 不把它每帧反馈到内部状态。仰角和板面水平轴分别提供一条约束，航向保持自由。
State estimate(const View &v, const BaseConfig &cfg, const Track &tr) {
    const Branch &b = tr.primary;
    if (!cfg.tilt || cfg.shape_bias_px == 0 || tr.updates < 2)
        return b.x;
    const auto &c = v.camera;
    const V3 right = b.x.R.col(0), outward = -b.x.R.col(2);
    const V3 up = V3::UnitZ();
    const double s = std::clamp(outward.z(), -1., 1.);
    const double h = std::clamp(right.z(), -1., 1.);
    if (std::abs(s) > .97 || std::abs(h) > .97)
        return b.x;
    const V2 e(*cfg.tilt - std::asin(s), -std::asin(h));
    J26 J = J26::Zero();
    J.row(0).tail<3>() = outward.cross(up).transpose() / std::sqrt(1 - s * s);
    J.row(1).tail<3>() = right.cross(up).transpose() / std::sqrt(1 - h * h);
    const double px = std::max(.15, .8 * c.sigma_px);
    // 将残余的整体形变折算为有限次独立观测的等效精度。
    const double correlation = std::clamp(b.product / (2. + b.energy), 0., 1.);
    const double bias = cfg.shape_bias_px * std::min(1., 2. * correlation);
    const double inflation = std::max(1., (1. + b.samples) * sq(2. * bias / px));
    const M6 P = inflation * b.P;
    Eigen::Matrix2d S = J * P * J.transpose();
    S(0, 0) += sq(c.tilt_sigma_deg * CV_PI / 180);
    S(1, 1) += sq(c.edge_sigma_deg * CV_PI / 180);
    V6 correction = P * J.transpose() * S.ldlt().solve(e);
    if (!correction.allFinite() || correction.tail<3>().norm() > .16)
        return b.x;
    // 安装方向与单目深度相关。只把有限的角度约束传给位置，防止安装偏差放大距离误差。
    const double bound = .001 * (b.x.p - vector(v.twc)).norm();
    correction.head<3>() *= bound / std::hypot(bound, correction.head<3>().norm());
    const State result = inject(b.x, correction);
    if ((result.p - vector(v.twc)).dot(result.R.col(2)) <= 0)
        return b.x;
    return result;
}

M6 measurement_covariance(const View &v, const Candidate &m) {
    const V3 d = m.x.p - vector(v.twc);
    const double range = d.norm(), f = std::min(v.camera.K(0, 0), v.camera.K(1, 1));
    const V3 ray = d / range;
    const V3 n = m.x.R.col(2);
    const double sin_angle = n.cross(ray).norm();
    const double height = 15 * v.camera.pitch_y_mm * .001;
    const double noise = std::max(.15, .52 * v.camera.sigma_px + .35 * m.rms) *
                         std::sqrt(10. / std::clamp(m.count, 4, 10));
    const double unit = noise * range / f;
    const double across = .0008 + .80 * unit;
    const double depth = .002 + .70 * unit * range / height;
    const double spin = .003 + .65 * unit / height;
    const double tilt = .012 + unit / (height * std::max(.22, sin_angle));
    M6 out = M6::Zero();
    out.topLeftCorner<3, 3>() =
        sq(across) * M3::Identity() + (sq(depth) - sq(across)) * ray * ray.transpose();
    out.bottomRightCorner<3, 3>() =
        sq(tilt) * M3::Identity() + (sq(spin) - sq(tilt)) * n * n.transpose();
    return out;
}

Projection project(const View &v, const State &x) {
    Projection q;
    const M3 Rcw = rotation(v.Rwc).transpose();
    const V3 direction = x.p - vector(v.twc);
    if (direction.dot(x.R.col(2)) <= 0)
        return q;
    std::array<V3, kCount> offset;
    std::vector<cv::Point3d> xyz;
    xyz.reserve(kCount);
    for (int i = 0; i < kCount; ++i) {
        offset[i] = x.R.col(0) * ((kGrid[i].x - 8.5) * v.camera.pitch_x_mm * .001) +
                    x.R.col(1) * ((kGrid[i].y - 7.5) * v.camera.pitch_y_mm * .001);
        const V3 p = Rcw * (direction + offset[i]);
        if (!p.allFinite() || p.z() < .08)
            return q;
        xyz.emplace_back(p.x(), p.y(), p.z());
    }
    std::vector<cv::Point2d> uv;
    cv::Mat jac;
    cv::projectPoints(xyz, cv::Vec3d(), cv::Vec3d(), v.camera.K, v.camera.dist, uv, jac);
    for (int i = 0; i < kCount; ++i) {
        q.uv[i] = V2(uv[i].x, uv[i].y);
        auto &J = q.J[i];
        // OpenCV 对平移的导数已包含镜头畸变，再乘世界坐标到相机坐标的旋转。
        for (int k = 0; k < 2; ++k)
            J.row(k).head<3>() =
                Eigen::Map<const Eigen::RowVector3d>(jac.ptr<double>(2 * i + k) + 3) * Rcw;
        J.rightCols<3>() = -J.leftCols<3>() * cross(offset[i]);
        if (!q.uv[i].allFinite() || !J.allFinite())
            return q;
    }
    q.valid = true;
    return q;
}

V2 median_residual(const Observation &obs, const Projection &q) {
    V2 mid;
    for (int axis = 0; axis < 2; ++axis) {
        std::array<double, kCount> e;
        int n = 0;
        for (int i : obs.ids)
            e[n++] = obs.pixel(i)[axis] - q.uv[i][axis];
        std::sort(e.begin(), e.begin() + n);
        mid[axis] = .5 * (e[(n - 1) / 2] + e[n / 2]);
    }
    return mid;
}

bool correct_pixels(Branch &track, const View &v, const Observation &obs, const Projection &initial) {
    const double sigma = std::max(.15, v.camera.sigma_px * .8);
    // 每次曝光有一份公共像素偏移，来源包括图案拟合和相机外参误差。
    const double common = std::hypot(.6 * v.camera.sigma_px, .00032 * v.camera.K(0, 0));
    const M6 prior = track.P.llt().solve(M6::Identity());
    V6 delta = V6::Zero();
    int count = 0;
    constexpr int max_iterations = 5;
    for (int iter = 0; iter < max_iterations; ++iter) {
        Projection linearized;
        if (iter)
            linearized = project(v, inject(track.x, delta));
        const Projection &q = iter ? linearized : initial;
        if (!q.valid)
            return false;
        const V2 mid = median_residual(obs, q);
        const M3 T = left_jacobian(delta.tail<3>());
        M6 H = M6::Zero();
        V6 g = V6::Zero();
        J26 mean_J = J26::Zero();
        V2 mean_e = V2::Zero();
        double weight = 0;
        count = 0;
        for (int i : obs.ids) {
            const V2 e = obs.pixel(i) - q.uv[i];
            const double r = (e - mid).norm() / sigma;
            if (r > 6)
                continue;
            const double w = obs.points[i].confidence / (sq(sigma) * (1. + sq(r / 3.)));
            J26 J = q.J[i];
            J.rightCols<3>() = q.J[i].rightCols<3>() * T;
            H.noalias() += w * (J.transpose() * J);
            g.noalias() += w * J.transpose() * e;
            mean_J += w * J;
            mean_e += w * e;
            weight += w;
            ++count;
        }
        if (count < 2 || count * 2 < int(obs.ids.size()))
            return false;
        // 消去共享偏移，避免把同一偏差当成十次独立证据。
        const double scale = 1. / (weight + 1. / sq(common));
        H.noalias() -= scale * mean_J.transpose() * mean_J;
        g.noalias() -= scale * mean_J.transpose() * mean_e;
        // 所有迭代在同一先验的切空间里计算。只在循环结束时提交一次更新。
        Eigen::LLT<M6> solver(prior + H);
        if (solver.info() != Eigen::Success)
            return false;
        const V6 step = solver.solve(g - prior * delta);
        if (!step.allFinite())
            return false;
        delta += step;
        if (step.squaredNorm() < 1.e-14 || iter + 1 == max_iterations)
            return commit(track, v, delta, solver.solve(M6::Identity()), count);
    }
    return false;
}

} // namespace armor::motion::base
