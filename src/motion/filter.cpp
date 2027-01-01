#include "internal.hpp"
#include <opencv2/calib3d.hpp>
#include <stdexcept>

namespace armor::motion {
using namespace detail;
cv::Vec3d Plate::right() const {
    return cv3(tangent(yaw));
}
cv::Vec3d Plate::normal() const {
    return cv3(std::cos(tilt) * radial(yaw) + std::sin(tilt) * V3::UnitZ());
}
cv::Vec3d Plate::down() const {
    return cv3(std::sin(tilt) * radial(yaw) - std::cos(tilt) * V3::UnitZ());
}

namespace detail {
Layout::Layout(Config c)
    : cfg(c), fixed(c.target == TargetClass::Outpost), count(fixed ? 3 : 4), step(turn / count),
      tilt(fixed ? cfg.outpost_tilt : cfg.vehicle_tilt) {
    if (!is_vehicle(c.target) && !fixed)
        throw std::invalid_argument("only a vehicle or outpost can be tracked");
    if (!(c.color == 0 || c.color == 1) || !std::isfinite(c.timeout) ||
        !(c.timeout >= c.max_coast && c.max_coast >= 0 && c.timeout > 0) ||
        !(c.vehicle_radius >= .1 && c.vehicle_radius <= .4 && c.outpost_radius > 0 &&
          c.outpost_radius < 1) ||
        !(std::abs(tilt) < CV_PI / 2) || (c.known_outpost_z && !std::isfinite(*c.known_outpost_z)) ||
        !(std::abs(c.heights[0] + c.heights[1] + c.heights[2]) < 1e-6))
        throw std::invalid_argument("invalid tracker parameters");
}
Plate Layout::plate(const Vec &x, int i, int offset) const {
    const double a = wrap(x[A] + step * i);
    const double r = fixed ? cfg.outpost_radius : x[R0 + (i % 2)];
    V3 p = x.head<3>() + r * radial(a);
    const bool adjust = !fixed;
    if (adjust)
        p += x[T0 + i] * tangent(a);
    p.z() += fixed ? cfg.heights[(offset + i) % 3] : (i % 2 ? .5 : -.5) * x[H];
    return {cv3(p), adjust ? wrap(a + x[D0 + i]) : a, tilt};
}
Mat Layout::derivative(const Vec &x, int i) const {
    Mat d = Mat::Identity(4, N);
    const double a = x[A] + step * i;
    d.block<3, 1>(0, A) = (fixed ? cfg.outpost_radius : x[R0 + (i % 2)]) * tangent(a);
    if (!fixed) {
        d.block<3, 1>(0, R0 + (i % 2)) = radial(a);
        d(2, H) = i % 2 ? .5 : -.5;
        d.block<3, 1>(0, A) -= x[T0 + i] * radial(a);
        d.block<3, 1>(0, T0 + i) = tangent(a);
        d(3, D0 + i) = 1.;
    }
    return d;
}

// 使用当前曝光时刻的外参。以相机平移三列导数取得包含镜头畸变的投影导数。
Projection project(const View &view, const Plate &p, bool require_front) {
    Projection out;
    const auto &cam = view.camera;
    const M3 R = worldRotation(view).transpose();
    const V3 c = world(p.center - view.twc);
    if (require_front && c.dot(world(p.normal())) >= 0)
        return out;
    std::array<V3, kCount> da;
    std::vector<cv::Point3d> xyz;
    xyz.reserve(kCount);
    for (int k = 0; k < kCount; k++) {
        double u = (kGrid[k].x - 8.5) * cam.pitch_x_mm * .001,
               v = (kGrid[k].y - 7.5) * cam.pitch_y_mm * .001;
        V3 off = u * world(p.right()) + v * world(p.down());
        V3 q = R * (c + off);
        if (q.z() < .08 || !q.allFinite())
            return out;
        xyz.emplace_back(q[0], q[1], q[2]);
        da[k] = V3(-off.y(), off.x(), 0);
    }
    cv::Mat j;
    std::vector<cv::Point2d> uv;
    cv::projectPoints(xyz, cv::Vec3d(), cv::Vec3d(), cam.K, cam.dist, uv, j);
    for (int k = 0; k < kCount; k++) {
        out.uv[k] = {uv[k].x, uv[k].y};
        auto &D = out.derivative[k];
        for (int i = 0; i < 2; ++i) {
            const double *z = j.ptr<double>(2 * k + i) + 3;
            D.row(i).head<3>() = Eigen::Map<const Eigen::RowVector3d>(z) * R;
        }
        D.col(3) = D.leftCols<3>() * da[k];
        if (!out.uv[k].allFinite() || !D.allFinite())
            return out;
    }
    out.visible = true;
    return out;
}

namespace {
using V2 = Eigen::Vector2d;
V2 pixel(const Detection &d, int i) {
    auto p = d.points[i].pixel;
    return {p.x, p.y};
}
struct Gate {
    double xy, z, angle;
    Gate(const Layout &l, const View &view, const Hypothesis &h, const Plate &plate) {
        const double dt = view.t - h.last;
        const double range = cv::norm(plate.center - view.twc);
        const bool early = h.updates < 5;
        const double lost = std::max(0., dt - .04);
        xy = (l.fixed ? .016 : .036) + (early ? .035 : 0) + lost * (l.fixed ? .43 : 1.45);
        z = (l.fixed ? .010 : .024) + .0005 * sq(range) + (early ? .020 : 0) + lost * .12;
        angle = (l.fixed ? .16 : .23) + (early ? .13 : 0) + lost * (l.fixed ? 1.4 : 4.0);
    }
};
double pixel_distance(const Detection &obs, const Projection &proj, const Gate &gate, double fz) {
    std::vector<double> dx, dy;
    for (int i : obs.ids) {
        V2 err = pixel(obs, i) - proj.uv[i];
        dx.push_back(err.x());
        dy.push_back(err.y());
    }
    auto median = [](std::vector<double> &a) {
        int n = int(a.size()) / 2;
        std::nth_element(a.begin(), a.begin() + n, a.end());
        return a[n];
    };
    V2 mid(median(dx), median(dy));
    const double unit = std::max(1., fz * .05 * gate.angle);
    double shape = 0;
    for (int i : obs.ids)
        shape += std::min(16., (pixel(obs, i) - proj.uv[i] - mid).squaredNorm() / sq(unit));
    return sq(mid.x() / (1 + fz * gate.xy)) + sq(mid.y() / (1 + fz * gate.z)) + shape / obs.ids.size();
}
Match distance(const Layout &l, const Hypothesis &h, const View &v, int slot, const Detection &d,
               const Plate &p, const Projection &proj) {
    Match m{slot, &d, 1e10};
    const Gate g(l, v, h, p);
    if (d.ids.size() < 2 || !proj.visible)
        return m;
    const double z = (v.Rwc.t() * (p.center - v.twc))[2];
    m.cost = pixel_distance(d, proj, g, v.camera.K(0, 0) / z);
    m.cost += .8 * (1. - d.score);
    return m;
}

// 每块板有公共的定位误差。用共享噪声的边缘化阻止十个点重复提供十次相同的信息。
Equation pixels(const View &v, const Plate &p, const Match &m) {
    Equation eq;
    const Projection q = project(v, p);
    if (!q.visible)
        return eq;
    const auto &obs = *m.obs;
    const double sigma = std::max(.3, v.camera.sigma_px * .73);
    V2 displacement = V2::Zero();
    for (int i : obs.ids)
        displacement += pixel(obs, i) - q.uv[i];
    displacement /= double(obs.ids.size());
    Eigen::Matrix<double, 2, 4> common = Eigen::Matrix<double, 2, 4>::Zero();
    V2 mean = V2::Zero();
    double total = 0;
    for (int i : obs.ids) {
        V2 e = pixel(obs, i) - q.uv[i];
        const double r = (e - displacement).norm();
        double weight = obs.points[i].confidence / sq(sigma);
        weight *= std::min(1., (2.5 * sigma + .12 * displacement.norm()) / std::max(r, 1e-6));
        const auto &J = q.derivative[i];
        eq.information.noalias() += weight * J.transpose() * J;
        eq.gradient.noalias() += weight * J.transpose() * e;
        common += weight * J;
        mean += weight * e;
        total += weight;
        ++eq.count;
    }
    const double factor = 1 / (total + 1 / sq(.46 * v.camera.sigma_px));
    eq.information.noalias() -= factor * common.transpose() * common;
    eq.gradient.noalias() -= factor * common.transpose() * mean;
    return eq;
}

} // namespace

std::vector<Match> associate(const Layout &l, const View &v, const Hypothesis &h,
                             const std::vector<Detection> &obs) {
    // 枚举可见面到本帧检测的一对一关系，允许缺测与额外误检。
    constexpr double skip = 13;
    std::vector<std::vector<Match>> options(l.count);
    for (int i = 0; i < l.count; i++) {
        auto p = l.plate(h.x, i, h.offset);
        if (p.normal().dot(v.twc - p.center) <= 0)
            continue;
        const auto proj = project(v, p);
        for (auto &d : obs) {
            auto m = distance(l, h, v, i, d, p, proj);
            // 弱观测且偏离预测明显时，保留该面缺测比拉偏整车稳妥。
            if (m.cost < skip && (d.score >= .7 || m.cost < 5.0))
                options[i].push_back(m);
        }
    }
    std::vector<Match> best, cur;
    double minimum = 1e10;
    auto walk = [&](auto &&self, int slot, double c) -> void {
        if (c >= minimum)
            return;
        if (slot == l.count) {
            best = cur;
            minimum = c;
            return;
        }
        self(self, slot + 1, c + skip);
        for (const Match &m : options[slot]) {
            if (std::any_of(cur.begin(), cur.end(), [&](const Match &n) { return n.obs == m.obs; }))
                continue;
            cur.push_back(m);
            self(self, slot + 1, c + m.cost);
            cur.pop_back();
        }
    };
    walk(walk, 0, 0.);
    return best;
}

bool correct(const Layout &l, const View &v, Hypothesis &h, const std::vector<Match> &matches) {
    // 状态旋转限制在重力轴上，局部角误差在圆的切空间进行注入，重置雅可比为单位阵。
    const Mat I = Mat::Identity(N, N);
    Eigen::LDLT<Mat> prior(h.P);
    if (!prior.isPositive())
        return false;
    const Mat predicted = prior.solve(I);
    Vec delta = Vec::Zero(N);
    Mat covariance;
    for (int iter = 0; iter < 4; ++iter) {
        Vec nominal = h.x + delta;
        Mat information = predicted;
        Vec gradient = Vec::Zero(N);
        for (const auto &m : matches) {
            auto p = l.plate(nominal, m.slot, h.offset);
            auto eq = pixels(v, p, m);
            if (eq.count == 0)
                return false;
            const Mat B = l.derivative(nominal, m.slot);
            double weight = (.5 + .5 * m.obs->score) * std::min(1., 4. / std::max(.01, m.cost));
            const Mat T = weight * B.transpose() * eq.information * B;
            information += T;
            gradient += weight * B.transpose() * eq.gradient + T * delta;
        }
        Eigen::LDLT<Mat> factor(information);
        if (!factor.isPositive())
            return false;
        const Vec next = factor.solve(gradient);
        const double change = (next - delta).squaredNorm();
        delta = next;
        // 每次重线性化仍从同一预测先验更新，协方差只提交一次。
        if (iter == 3 || change < 1.e-11) {
            covariance = factor.solve(I);
            break;
        }
    }
    if (!delta.allFinite() || !covariance.allFinite() || delta.head<3>().norm() > .85 ||
        std::abs(delta[A]) > 1.25)
        return false;
    h.x += delta;
    h.x[A] = wrap(h.x[A]);
    h.P = (covariance + covariance.transpose()) * .5;
    return true;
}
} // namespace detail
} // namespace armor::motion
