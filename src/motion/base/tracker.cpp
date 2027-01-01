#include "internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <stdexcept>

namespace armor::motion {
namespace base {
Camera camera(const View &v, const BaseConfig &cfg) {
    Camera c = v.camera;
    if (cfg.tilt) {
        c.up_cv = v.Rwc.t() * cv::Vec3d(0, 0, 1);
        c.tilt_deg = *cfg.tilt * 180. / CV_PI;
    } else {
        c.up_cv.reset();
    }
    return c;
}

namespace {
constexpr int capacity = 6;
constexpr double skip = 16.;
void candidates(Observation &o, const View &v, const BaseConfig &cfg, const Measurement &m) {
    const auto poses = m.poses ? *m.poses : solve(o.points, camera(v, cfg));
    for (const Pose &p : poses) {
        if (!vector(p.rvec).allFinite() || !vector(p.t_mm).allFinite() || p.t_mm[2] <= 80 ||
            !std::isfinite(p.score + p.rms_px) || p.rms_px < 0 || p.score < 0)
            continue;
        cv::Matx33d R;
        cv::Rodrigues(p.rvec, R);
        const State x{vector(v.Rwc * (p.t_mm * .001) + v.twc), rotation(v.Rwc * R)};
        if (!x.p.allFinite() || !x.R.allFinite() || !(x.R.col(2).dot(x.p - vector(v.twc)) > 0))
            continue;
        const Candidate c{x, p.score, p.rms_px, int(p.ids.size())};
        const auto P = measurement_covariance(v, c);
        if (P.allFinite() && P.llt().info() == Eigen::Success)
            o.candidates.push_back(c);
    }
    std::stable_sort(o.candidates.begin(), o.candidates.end(),
                     [](const auto &a, const auto &b) { return a.score < b.score; });
}

struct Match {
    double cost = skip;
};
Match pose_match(const Branch &tr, const View &v, const Observation &obs) {
    Match best;
    const V3 line = tr.x.p - vector(v.twc);
    if (line.dot(tr.x.R.col(2)) <= 0 || line.dot(rotation(v.Rwc).col(2)) < .08)
        return best;
    const double d = line.norm();
    const V3 ray = line / d;
    const double across = .008 + .0015 * d;
    const double depth = .026 + .005 * sq(d);
    for (int i = 0; i < int(obs.candidates.size()); ++i) {
        const auto &c = obs.candidates[i];
        const V6 e = difference(c.x, tr.x);
        const double z = e.head<3>().dot(ray);
        const double cost = sq(z / depth) + (e.head<3>() - z * ray).squaredNorm() / sq(across) +
                            e.tail<3>().squaredNorm() / sq(.22) +
                            std::min(6., .5 * (c.score - obs.candidates.front().score));
        if (cost < best.cost)
            best = {cost};
    }
    return best;
}

Match pixel_match(const Branch &tr, const View &v, const Projection &q, const Observation &obs) {
    if (!q.valid || obs.ids.size() < 2)
        return {};
    const double z = rotation(v.Rwc).col(2).dot(tr.x.p - vector(v.twc));
    const double scale = v.camera.K(0, 0) / z;
    const double center = std::hypot(v.camera.sigma_px, .010 * scale + .0012 * v.camera.K(0, 0));
    const double shape = std::hypot(1.2 * v.camera.sigma_px, .0018 * scale);
    const V2 mid = median_residual(obs, q);
    double cost = 0;
    for (int i : obs.ids)
        cost += std::min(25., (obs.pixel(i) - q.uv[i] - mid).squaredNorm() / sq(shape));
    return {mid.squaredNorm() / sq(center) + cost / obs.ids.size()};
}

// 两种板面朝向在单帧的成像可能几乎一样。分别更新，比较更新前对新观测的解释能力。
double evidence(const View &v, const Observation &o, const Projection &q) {
    const V2 mid = median_residual(o, q);
    const double s2 = sq(std::max(.15, v.camera.sigma_px * .8));
    double cost = 0;
    for (int i : o.ids)
        cost += std::min(16., (o.pixel(i) - q.uv[i] - mid).squaredNorm() / s2);
    return .5 * cost;
}

struct Prediction {
    Projection main, other;
};

bool update(Track &tr, const View &v, const Observation &o, const Prediction &q) {
    auto correct = [&](Branch &b, const Projection &projection) {
        const auto m = pixel_match(b, v, projection, o);
        if (m.cost >= skip)
            return std::numeric_limits<double>::infinity();
        const double loss = tr.other ? evidence(v, o, projection) : 0.;
        if (!std::isfinite(loss))
            return std::numeric_limits<double>::infinity();
        const bool good = correct_pixels(b, v, o, projection);
        return good ? loss : std::numeric_limits<double>::infinity();
    };
    const double a = correct(tr.primary, q.main);
    if (!tr.other)
        return std::isfinite(a);
    const double b = correct(*tr.other, q.other);
    if (!std::isfinite(a) && !std::isfinite(b))
        return false;
    // 限制单帧离群值的影响。不对两个不同旋转求平均。
    tr.advantage += std::clamp(b - a, -4., 4.);
    if (tr.advantage < 0 || !std::isfinite(a)) {
        std::swap(tr.primary, *tr.other);
        tr.advantage = std::isfinite(a) ? -tr.advantage : 0.;
    }
    if (difference(tr.primary.x, tr.other->x).tail<3>().norm() < .02 ||
        (tr.updates >= 8 && tr.advantage > 25))
        tr.other.reset();
    return true;
}

Track initialize(const View &v, const Observation &o, std::uint64_t id) {
    auto seed = [&](const Candidate &c) {
        Branch b{c.x, measurement_covariance(v, c), c.count};
        return b;
    };
    const auto &c = o.candidates.front();
    Track tr{seed(c), std::nullopt, 0., id, v.t, 1, o.source, c.x};
    for (const auto &alternative : o.candidates) {
        if (alternative.score - c.score > 16.)
            break;
        if (difference(c.x, alternative.x).tail<3>().norm() > .05) {
            tr.other = seed(alternative);
            tr.advantage = .5 * (alternative.score - c.score);
            break;
        }
    }
    return tr;
}

// 扫描观测，掩码表示已经匹配的轨迹。最多 6 条轨迹，每个观测只处理一次。
std::array<int, capacity> assign(const std::vector<std::vector<Match>> &cost, int n) {
    struct Option {
        double gain = 0.;
        std::array<int, capacity> index{-1, -1, -1, -1, -1, -1};
    };
    std::vector<Option> best(1 << n);
    for (int j = 0; j < int(cost.size()); ++j)
        for (int mask = (1 << n) - 1; mask >= 0; --mask) {
            if (mask && best[mask].gain == 0)
                continue;
            for (int k = 0; k < n; ++k) {
                if ((mask & (1 << k)) || cost[j][k].cost >= skip)
                    continue;
                auto &next = best[mask | (1 << k)];
                const double gain = best[mask].gain + skip - cost[j][k].cost;
                if (gain > next.gain) {
                    next = best[mask];
                    next.gain = gain;
                    next.index[k] = j;
                }
            }
        }
    return std::max_element(best.begin(), best.end(),
                            [](const Option &a, const Option &b) { return a.gain < b.gain; })
        ->index;
}
} // namespace
} // namespace base

using namespace base;
struct BaseTracker::Impl {
    BaseConfig cfg;
    std::vector<Track> tracks;
    double time = -std::numeric_limits<double>::infinity();
    std::uint64_t next_id = 1;

    explicit Impl(BaseConfig config) : cfg(config) {
        if ((cfg.color != 0 && cfg.color != 1) || !std::isfinite(cfg.timeout) || cfg.timeout <= 0 ||
            cfg.min_updates == 0 || (cfg.tilt && !(std::abs(*cfg.tilt) < CV_PI / 2)) ||
            !(cfg.tentative_timeout > 0 && std::isfinite(cfg.tentative_timeout)) ||
            !(cfg.shape_bias_px >= 0 && std::isfinite(cfg.shape_bias_px)))
            throw std::invalid_argument("invalid base parameters");
    }

    std::vector<Observation> prepare(const std::vector<Measurement> &input) const {
        std::vector<Observation> obs;
        for (int i = 0; i < int(input.size()); ++i) {
            const auto &m = input[i];
            if (m.target != TargetClass::Base || m.color != cfg.color ||
                !(m.score >= .5 && m.score <= 1))
                continue;
            Observation o{i, m.score, m.points, {}, {}};
            for (int k = 0; k < kCount; ++k) {
                auto &p = o.points[k];
                if (p.confidence >= .5 && p.confidence <= 1 && std::isfinite(p.pixel.x) &&
                    std::isfinite(p.pixel.y))
                    o.ids.push_back(k);
                else
                    p.confidence = 0;
            }
            if (o.ids.size() < 2)
                continue;
            obs.push_back(std::move(o));
        }
        std::stable_sort(obs.begin(), obs.end(),
                         [](const Observation &a, const Observation &b) { return a.score > b.score; });
        return obs;
    }

    std::vector<BasePlate> process(const View &v, const std::vector<Measurement> &input) {
        if (!std::isfinite(v.t) || v.t <= time)
            throw std::invalid_argument("non-monotone exposure time");
        const M3 R = rotation(v.Rwc);
        if (!vector(v.twc).allFinite() || !R.allFinite() || R.determinant() < .99999 ||
            (R.transpose() * R - M3::Identity()).norm() > 1.e-5)
            throw std::invalid_argument("invalid camera transform");
        v.camera.validate();
        tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                    [&](const Track &a) {
                                        const double limit =
                                            a.updates >= cfg.min_updates
                                                ? cfg.timeout
                                                : std::min(cfg.timeout, cfg.tentative_timeout);
                                        return v.t > a.last + limit;
                                    }),
                     tracks.end());
        auto obs = prepare(input);
        const int n = int(tracks.size());
        std::vector<Prediction> projections(n);
        std::vector<std::vector<Match>> cost(obs.size(), std::vector<Match>(n));
        for (int i = 0; i < n; ++i) {
            auto &tr = tracks[i];
            tr.source = -1;
            tr.primary.count = 0;
            auto &q = projections[i];
            q.main = project(v, tr.primary.x);
            if (tr.other)
                q.other = project(v, tr.other->x);
            for (int j = 0; j < int(obs.size()); ++j) {
                auto &m = cost[j][i];
                m = pixel_match(tr.primary, v, q.main, obs[j]);
                if (tr.other)
                    m.cost = std::min(m.cost, pixel_match(*tr.other, v, q.other, obs[j]).cost);
                m.cost += 1. - obs[j].score;
            }
        }
        const auto matches = assign(cost, n);
        for (int i = 0; i < n; ++i) {
            int j = matches[i];
            if (j < 0)
                continue;
            auto &tr = tracks[i];
            const auto &o = obs[j];
            if (update(tr, v, o, projections[i])) {
                ++tr.updates;
                tr.source = o.source;
                tr.last = v.t;
                tr.output = estimate(v, cfg, tr);
            }
        }
        for (int j = 0; j < int(obs.size()); ++j) {
            // 落入任一已有板的门限且未胜出的候选也不建立重复轨迹。
            if (std::any_of(cost[j].begin(), cost[j].end(), [](Match m) { return m.cost < skip; }))
                continue;
            auto &o = obs[j];
            candidates(o, v, cfg, input[o.source]);
            if (o.candidates.empty())
                continue;
            if (std::any_of(tracks.begin(), tracks.end(), [&](const Track &tr) {
                    return pose_match(tr.primary, v, o).cost < skip ||
                           (tr.other && pose_match(*tr.other, v, o).cost < skip);
                }))
                continue;
            if (tracks.size() == capacity) {
                auto stale = tracks.end();
                for (auto it = tracks.begin(); it != tracks.end(); ++it)
                    if (it->updates < cfg.min_updates && v.t > it->last + .10 &&
                        (stale == tracks.end() || it->last < stale->last))
                        stale = it;
                if (stale == tracks.end())
                    continue;
                tracks.erase(stale);
            }
            // 首帧三维解已经使用了本帧像素，不能再用它们更新一次。
            tracks.push_back(initialize(v, o, next_id++));
        }
        time = v.t;
        std::vector<BasePlate> out;
        for (const auto &tr : tracks) {
            const Eigen::Matrix<double, 3, 3, Eigen::RowMajor> Rwb = tr.output.R;
            out.push_back({tr.id, cv::Vec3d(tr.output.p.data()), cv::Matx33d(Rwb.data()),
                           time - tr.last, tr.updates, tr.updates >= cfg.min_updates, tr.source,
                           tr.primary.count, tr.other && tr.advantage < 5.});
        }
        return out;
    }
};

BaseTracker::BaseTracker(BaseConfig cfg) : impl(std::make_unique<Impl>(cfg)) {
}
BaseTracker::~BaseTracker() = default;
BaseTracker::BaseTracker(BaseTracker &&) noexcept = default;
BaseTracker &BaseTracker::operator=(BaseTracker &&) noexcept = default;
void BaseTracker::reset() {
    impl->tracks.clear();
    impl->time = -std::numeric_limits<double>::infinity();
}
std::vector<BasePlate> BaseTracker::step(const View &view,
                                         const std::vector<Measurement> &observations) {
    return impl->process(view, observations);
}
} // namespace armor::motion
