#include "armor.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace armor {
using cv::Point2d;
using cv::Point3d;
using cv::Vec3d;
using M33 = cv::Matx33d;
using V6 = cv::Vec<double, 6>;
using M66 = cv::Matx<double, 6, 6>;
namespace {
bool finite(Vec3d v) {
    return std::isfinite(v.dot(v));
}
bool spread(const Points &obs, const std::vector<int> &ids, double sigma) {
    if (ids.size() < 4)
        return false;
    std::vector<cv::Point2f> grid, pixels, hull;
    for (int i : ids) {
        grid.push_back(kGrid[i]);
        pixels.push_back(obs[i].pixel);
    }
    cv::convexHull(grid, hull);
    if (cv::contourArea(hull) < .25 * 17 * 15)
        return false;
    for (auto a : grid)
        for (auto b : grid)
            if (a != b) {
                size_t same = 0;
                for (auto c : grid)
                    if (std::abs((c - a).cross(b - a)) < 1e-7)
                        ++same;
                if (same + 1 >= ids.size())
                    return false;
            }
    auto s = cv::minAreaRect(pixels).size;
    return std::min(s.width, s.height) >= 6 * sigma;
}
double ratio(const std::vector<Point3d> &xyz, const std::vector<Point2d> &uv, const Camera &cam) {
    std::vector<Point2d> norm;
    cv::undistortPoints(uv, norm, cam.K, cam.dist);
    M33 lhs = M33::zeros();
    cv::Matx<double, 3, 2> rhs = cv::Matx<double, 3, 2>::zeros();
    for (size_t i = 0; i < xyz.size(); ++i) {
        Vec3d a(xyz[i].x, xyz[i].y, 1);
        lhs += a * a.t();
        rhs += a * cv::Vec2d(norm[i].x, norm[i].y).t();
    }
    auto f = lhs.inv(cv::DECOMP_CHOLESKY) * rhs;
    double b2 = f(1, 0) * f(1, 0) + f(1, 1) * f(1, 1);
    return b2 > 1e-20 ? (f(0, 0) * f(1, 1) - f(1, 0) * f(0, 1)) / b2 : 0;
}
struct Fit {
    const Camera &cam;
    const Points &obs;
    const std::vector<int> &ids;
    std::vector<Point3d> xyz;
    std::vector<Point2d> uv;
    cv::Vec2d prior(Vec3d r) const {
        M33 R;
        cv::Rodrigues(r, R);
        Vec3d up = R.t() * cv::normalize(*cam.up_cv);
        return {(std::asin(std::clamp(-up[2], -1., 1.)) * 180 / CV_PI - cam.tilt_deg) /
                    cam.tilt_sigma_deg,
                std::asin(std::clamp(up[0], -1., 1.)) * 180 / CV_PI / cam.edge_sigma_deg};
    }
    // Analytic projection Jacobian, pseudo-Huber reweighting per two-dimensional observation.
    double eval(Vec3d r, Vec3d t, double &rms, M66 *H = nullptr, V6 *g = nullptr) const {
        cv::Mat jac;
        std::vector<Point2d> pred;
        if (H)
            cv::projectPoints(xyz, r, t, cam.K, cam.dist, pred, jac);
        else
            cv::projectPoints(xyz, r, t, cam.K, cam.dist, pred);
        double cost = 0, sum = 0, iv = 1. / (cam.sigma_px * cam.sigma_px);
        for (size_t j = 0; j < pred.size(); j++) {
            auto d = pred[j] - uv[j];
            sum += d.dot(d);
            double robust = std::sqrt(1 + d.dot(d) * iv / 4);
            double reliability = std::clamp<double>(obs[ids[j]].confidence, .25, 1);
            cost += 8 * reliability * (robust - 1);
            if (H) {
                double w = reliability * iv / robust;
                V6 x(jac.ptr<double>(2 * j)), y(jac.ptr<double>(2 * j + 1));
                *H += w * (x * x.t() + y * y.t());
                *g += w * (x * d.x + y * d.y);
            }
        }
        rms = std::sqrt(sum / pred.size());
        if (cam.up_cv) {
            auto e = prior(r);
            cost += e.dot(e);
            if (H) {
                V6 a = V6::all(0), b = V6::all(0);
                for (int i = 0; i < 3; i++) {
                    Vec3d v = r;
                    v[i] += 1e-6;
                    auto deriv = (prior(v) - e) * 1e6;
                    a[i] = deriv[0];
                    b[i] = deriv[1];
                }
                *H += a * a.t() + b * b.t();
                *g += a * e[0] + b * e[1];
            }
        }
        return cost;
    }
    std::optional<Pose> polish(Vec3d r, Vec3d t) const {
        if (!finite(r) || !finite(t) || t[2] <= 0)
            return {};
        double lambda = 1e-3, rms = 0;
        for (int it = 0; it < 12; it++) {
            M66 H = M66::zeros();
            V6 g = V6::all(0);
            double cost = eval(r, t, rms, &H, &g);
            if (!std::isfinite(cost))
                return {};
            if (cost < 1e-10)
                break;
            bool progress = false;
            for (int attempt = 0; attempt < 5; ++attempt) {
                auto A = H;
                for (int i = 0; i < 6; i++)
                    A(i, i) += lambda * std::max(H(i, i), 1e-12);
                auto d = A.solve(-g, cv::DECOMP_CHOLESKY);
                Vec3d r1 = r + Vec3d(d[0], d[1], d[2]), t1 = t + Vec3d(d[3], d[4], d[5]);
                if (finite(r1) && finite(t1) && t1[2] > 0) {
                    double c1 = eval(r1, t1, rms);
                    if (c1 < cost) {
                        r = r1;
                        t = t1;
                        lambda = std::max(1e-8, lambda * .25);
                        progress = cost - c1 > 1e-7 * (1 + cost);
                        break;
                    }
                }
                lambda *= 10;
            }
            if (!progress)
                break;
        }
        double score = eval(r, t, rms);
        if (!std::isfinite(score) || rms > 3 * cam.sigma_px)
            return {};
        M33 R;
        cv::Rodrigues(r, R);
        Vec3d normal(-R(0, 2), -R(1, 2), -R(2, 2));
        if (normal.dot(t) >= 0)
            return {};
        for (auto p : kGrid)
            if (R(2, 0) * (p.x - 8.5) * cam.pitch_x_mm + R(2, 1) * (p.y - 7.5) * cam.pitch_y_mm +
                    t[2] <=
                0)
                return {};
        return Pose{r, t, normal, score, rms, ids};
    }
};
} // namespace
void Camera::validate() const {
    if (!cv::checkRange(cv::Mat(K)) || K(0, 0) <= 0 || K(1, 1) <= 0 || K(2, 2) != 1 ||
        !std::isfinite(pitch_x_mm + pitch_y_mm + sigma_px + min_ratio) || pitch_x_mm <= 0 ||
        pitch_y_mm <= 0 || sigma_px <= 0 || min_ratio < 0)
        throw std::invalid_argument("invalid camera or pitch");
    if (up_cv && (!finite(*up_cv) || cv::norm(*up_cv) < 1e-8))
        throw std::invalid_argument("invalid gravity vector");
    if (!std::isfinite(tilt_deg) || std::abs(tilt_deg) > 90 || !std::isfinite(tilt_sigma_deg) ||
        tilt_sigma_deg <= 0 || !std::isfinite(edge_sigma_deg) || edge_sigma_deg <= 0)
        throw std::invalid_argument(
            "tilt_deg must be in [-90, 90] and both angle sigmas positive and finite");
    auto n = dist.size();
    if (n && n != 4 && n != 5 && n != 8 && n != 12 && n != 14)
        throw std::invalid_argument("invalid distortion length");
    for (double v : dist)
        if (!std::isfinite(v))
            throw std::invalid_argument("invalid distortion");
}
std::vector<Pose> solve(const Points &pts, const Camera &cam, float min_conf) {
    cam.validate();
    if (!(min_conf > 0 && min_conf <= 1))
        throw std::invalid_argument("invalid visibility threshold");
    std::vector<int> ids;
    for (int i = 0; i < kCount; i++) {
        auto p = pts[i];
        if (p.confidence >= min_conf && std::isfinite(p.confidence) && std::isfinite(p.pixel.x) &&
            std::isfinite(p.pixel.y))
            ids.push_back(i);
    }
    if (!spread(pts, ids, cam.sigma_px))
        return {};
    Fit fit{cam, pts, ids, {}, {}};
    auto collect = [&]() {
        fit.xyz.clear();
        fit.uv.clear();
        for (int i : ids) {
            auto p = kGrid[i];
            fit.xyz.emplace_back((p.x - 8.5) * cam.pitch_x_mm, (p.y - 7.5) * cam.pitch_y_mm, 0.);
            fit.uv.push_back(pts[i].pixel);
        }
    };
    collect();
    if (ids.size() > 4) {
        std::vector<Point2d> board, flat;
        for (auto p : fit.xyz)
            board.emplace_back(p.x, p.y);
        cv::undistortPoints(fit.uv, flat, cam.K, cam.dist, cv::noArray(), cam.K);
        std::vector<uchar> good;
        auto H = cv::findHomography(board, flat, cv::RANSAC, 3 * cam.sigma_px, good, 128, .995);
        if (H.empty())
            return {};
        size_t n = 0;
        for (size_t j = 0; j < ids.size(); j++)
            if (good[j])
                ids[n++] = ids[j];
        ids.resize(n);
        if (!spread(pts, ids, cam.sigma_px))
            return {};
        collect();
    }
    auto a = ratio(fit.xyz, fit.uv, cam);
    if (!(a > 0 && a >= cam.min_ratio))
        return {};
    std::vector<cv::Mat> rv, tv;
    cv::solvePnPGeneric(fit.xyz, fit.uv, cam.K, cam.dist, rv, tv, false, cv::SOLVEPNP_IPPE);
    std::vector<Pose> result;
    for (size_t i = 0; i < rv.size(); i++) {
        auto p = fit.polish(Vec3d(rv[i]), Vec3d(tv[i]));
        if (p)
            result.push_back(*p);
    }
    std::sort(result.begin(), result.end(), [](auto &p, auto &q) { return p.score < q.score; });
    if (result.size() == 2 && result[0].normal.dot(result[1].normal) > std::cos(.25 * CV_PI / 180))
        result.resize(1);
    return result;
}
} // namespace armor
