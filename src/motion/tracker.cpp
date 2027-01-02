#include "internal.hpp"
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace armor::motion {
namespace detail {

void Hypothesis::init(const Layout &l, const Candidate &seed, int shift, double time) {
    offset = shift;
    last = time;
    const double r = l.fixed ? l.cfg.outpost_radius : l.cfg.vehicle_radius;
    x.head<4>() = seed.board;
    x.head<3>() -= r * radial(x[A]);
    if (l.fixed) {
        x[Z] -= l.cfg.heights[shift];
        if (l.cfg.known_outpost_z) {
            log_weight = -.5 * sq((x[Z] - *l.cfg.known_outpost_z) / .032);
            x[Z] = *l.cfg.known_outpost_z;
        }
    }
    x[R0] = x[R1] = r;
    Vec sigma(N);
    sigma.head<11>() << .28, .28, .14, .5, 2.8, 2.8, .14, 9., .045, .045, .05;
    sigma.segment<4>(T0).setConstant(.010);
    sigma.segment<4>(D0).setConstant(.022);
    if (l.fixed) {
        sigma.segment<3>(VX).setConstant(.0001);
        sigma.segment<3>(R0).setConstant(.0001);
        sigma[W] = 2.7;
        if (l.cfg.known_outpost_z)
            sigma[Z] = .004;
    }
    P = sigma.cwiseAbs2().asDiagonal();
}

void Hypothesis::advance(const Layout &l, double dt) {
    Mat F = Mat::Identity(N, N), Q = Mat::Zero(N, N);
    auto motion = [&](int pos, double density) {
        int vel = pos + 4;
        F(pos, vel) = dt;
        Q(pos, pos) = density * dt * dt * dt / 3;
        Q(vel, pos) = Q(pos, vel) = density * dt * dt / 2;
        Q(vel, vel) = density * dt;
    };
    if (l.fixed) {
        for (int i = 0; i < 3; ++i)
            Q(i, i) = dt * 1.e-7;
        motion(A, .105);
    } else {
        motion(X, .21);
        motion(Y, .21);
        motion(Z, 7.e-6);
        motion(A, 10.);
        Q(R0, R0) = Q(R1, R1) = Q(H, H) = dt * 1e-6;
    }
    x = F * x;
    x[A] = wrap(x[A]);
    P = F * P * F.transpose() + Q;
}

void Hypothesis::observe(const Layout &l, const View &v, const std::vector<Detection> &obs,
                         bool first) {
    sources.fill(-1);
    points = 0;
    auto matches = associate(l, v, *this, obs);
    if (matches.empty() || !correct(l, v, *this, matches))
        return;
    for (auto &m : matches) {
        log_weight += std::max(0., 5. - .45 * m.cost);
        seen[m.slot] = true;
        sources[m.slot] = m.obs->source;
        points += int(m.obs->ids.size());
    }
    ++updates;
    last = v.t;
    x[R0] = std::clamp(x[R0], .10, .40);
    x[R1] = std::clamp(x[R1], .10, .40);
    x[H] = clip(x[H], .100);
    x[W] = clip(x[W], l.fixed ? 3.5 : 26.);
    if (!l.fixed) {
        for (int i = VX; i <= VY; i++)
            x[i] = clip(x[i], 10.);
        x[VZ] = clip(x[VZ], 1.);
        for (int i = 0; i < 4; i++) {
            x[T0 + i] = clip(x[T0 + i], .050);
            x[D0 + i] = clip(x[D0 + i], 5. * CV_PI / 180.);
        }
    }
    if (first)
        history.clear();
    History a{v.t, x.head<4>(), x.segment<4>(VX), double(matches.size())};
    if (!history.empty()) {
        // 遮挡期间可能已转过半圈。选取离角速度预测最近的一圈，避免把连贯自旋接成反向。
        const auto &prev = history.back();
        const double expected = prev.state[A] + prev.velocity[A] * (v.t - prev.t);
        const double nearest = prev.state[A] + wrap(a.state[A] - prev.state[A]);
        a.state[A] = nearest + turn * std::round((expected - nearest) / turn);
    }
    history.push_back(a);
    while (!history.empty() && (v.t - history.front().t > 3.25 || history.size() > 512))
        history.pop_front();
    fit(l, v);
}

Estimate Hypothesis::forecast(const Layout &l, double t, double dt) const {
    Vec predicted = x;
    curve.evaluate(l.fixed, t - last + dt, predicted);
    Estimate out;
    out.t = t + dt;
    if (!std::isfinite(out.t) || !predicted.head<8>().allFinite())
        throw std::overflow_error("forecast time or state is outside the numeric range");
    out.center = cv3(predicted.head<3>());
    out.velocity = cv3(predicted.segment<3>(VX));
    out.yaw = predicted[A];
    out.omega = predicted[W];
    for (int i = 0; i < l.count; ++i) {
        Plate p = l.plate(predicted, i, offset);
        p.seen = seen[i];
        out.plates.push_back(p);
    }
    return out;
}

std::vector<Detection> prepare(const Layout &model, const View &view,
                               const std::vector<Measurement> &measurements, bool init) {
    std::vector<Detection> result;
    auto cam = view.camera;
    cam.up_cv = view.Rwc.t() * cv::Vec3d(0, 0, 1);
    cam.tilt_deg = model.tilt * 180 / CV_PI;
    for (int i = 0; i < int(measurements.size()); ++i) {
        const Measurement &d = measurements[i];
        if (d.color != model.cfg.color || d.target != model.cfg.target ||
            !(d.score >= .5 && d.score <= 1))
            continue;
        Detection a{i, d.score, d.points, {}, {}};
        for (int j = 0; j < kCount; j++) {
            auto &k = a.points[j];
            if (!std::isfinite(k.pixel.x) || !std::isfinite(k.pixel.y) ||
                !(k.confidence >= .5 && k.confidence <= 1))
                k.confidence = 0;
            else
                a.ids.push_back(j);
        }
        if (init) {
            const auto poses = d.poses ? *d.poses : solve(a.points, cam);
            for (auto &pose : poses) {
                V3 p = world(view.Rwc * (pose.t_mm * .001) + view.twc);
                V3 n = world(view.Rwc * pose.normal);
                if (!p.allFinite() || !n.allFinite() || !(pose.t_mm[2] > 0) ||
                    !(n.head<2>().norm() > .4) || pose.normal.dot(pose.t_mm) >= 0 ||
                    !std::isfinite(pose.score + pose.rms_px))
                    continue;
                V4 z;
                z << p, std::atan2(n.x(), -n.y());
                a.poses.push_back({z, pose.rms_px});
            }
        }
        if (a.ids.size() < 2)
            continue;
        result.push_back(std::move(a));
    }
    return result;
}
} // namespace detail

using namespace detail;
struct Tracker::Impl {
    Layout model;
    std::vector<Hypothesis> bank;
    double time = -std::numeric_limits<double>::infinity();
    int best = 0;
    unsigned generation = 0;
    Status state;
    struct Origin {
        double t;
        Vec geometry;
        Curve curve;
    };
    std::deque<Origin> origins;
    // 对照时保留预测起点的几何和运动曲线。当前帧只用于选择同一块板并计算投影偏差。
    void compare_past(const View &v, const std::vector<Detection> &obs, const Hypothesis &chosen) {
        for (auto &check : state.recent) {
            if (check.samples && std::isfinite(time))
                check.age += v.t - time;
            if (!chosen.points || origins.empty())
                continue;
            const double target = v.t - check.seconds;
            auto it = std::lower_bound(origins.begin(), origins.end(), target - 1.e-9,
                                       [](const Origin &o, double t) { return o.t < t; });
            if (it == origins.end() || it->t - target > .040 || it->t >= v.t)
                continue;
            const double dt = std::min(.5, v.t - it->t);
            Vec then = it->geometry;
            it->curve.evaluate(model.fixed, dt, then);
            int count = 0;
            double sum = 0;
            for (int slot = 0; slot < model.count; ++slot) {
                const int source = chosen.sources[slot];
                if (source < 0)
                    continue;
                auto d = std::find_if(obs.begin(), obs.end(),
                                      [source](const Detection &a) { return a.source == source; });
                if (d == obs.end() || d->ids.empty())
                    continue;
                const auto projection = project(v, model.plate(then, slot, chosen.offset), false);
                if (!projection.visible)
                    continue;
                for (int i : d->ids) {
                    const auto &u = d->points[i].pixel;
                    sum += sq(u.x - projection.uv[i].x()) + sq(u.y - projection.uv[i].y());
                    ++count;
                }
            }
            if (!count || !std::isfinite(sum))
                continue;
            const double amount = check.samples ? 1. - std::exp(-check.age / .25) : 1.;
            check.rms_px = std::sqrt((1. - amount) * sq(check.rms_px) + amount * sum / count);
            check.actual_seconds = dt;
            check.age = 0.;
            ++check.samples;
        }
        if (chosen.points)
            origins.push_back({v.t, chosen.x, chosen.curve});
        while (!origins.empty() && (v.t - origins.front().t > .51 || origins.size() > 512))
            origins.pop_front();
    }
    explicit Impl(Config config) : model(config) {}
    void clear() {
        bank.clear();
        origins.clear();
        best = 0;
        state = Status{};
    }
    void process(const View &v, const std::vector<Measurement> &measurements) {
        const auto &cfg = model.cfg;
        if (!std::isfinite(v.t) || !(v.t > time))
            throw std::invalid_argument("non-monotone exposure time");
        const M3 R = worldRotation(v);
        if (!world(v.twc).allFinite() || !R.allFinite() ||
            (R.transpose() * R - M3::Identity()).norm() > 1e-5 || R.determinant() < .99999)
            throw std::invalid_argument("invalid camera transform");
        v.camera.validate();
        if (!bank.empty() && v.t > bank[best].last + cfg.timeout)
            clear();
        const bool first = bank.empty();
        const auto obs = prepare(model, v, measurements, first);
        if (first) {
            const Candidate *seed = nullptr;
            double quality = -1;
            for (auto &d : obs) {
                if (d.poses.empty())
                    continue;
                const auto &c = d.poses.front();
                const double q = d.score * (.6 + .04 * d.ids.size()) / (1 + .6 * c.rms);
                if (q > quality) {
                    quality = q;
                    seed = &c;
                }
            }
            if (!seed) {
                time = v.t;
                return;
            }
            ++generation;
            bank.resize(model.fixed ? 3 : 1);
            for (int i = 0; i < int(bank.size()); ++i)
                bank[i].init(model, *seed, i, v.t);
        } else {
            for (auto &h : bank)
                h.advance(model, v.t - time);
        }
        const auto previous = best;
        for (auto &h : bank)
            h.observe(model, v, obs, first);
        for (int i = 0; i < int(bank.size()); ++i)
            if (bank[i].log_weight > bank[best].log_weight + .001)
                best = i;
        auto &chosen = bank[best];
        if (first && !chosen.updates) {
            clear();
            time = v.t;
            return;
        }
        if (previous != best) {
            origins.clear();
            state.recent = Status{}.recent;
        }
        compare_past(v, obs, chosen);
        time = v.t;
        if (model.fixed) {
            double sum = 0;
            const double peak = chosen.log_weight;
            for (auto &h : bank) {
                h.log_weight = std::max(-36., h.log_weight - peak);
                sum += std::exp(h.log_weight);
            }
            for (auto &h : bank)
                state.height_prob[h.offset] = std::exp(h.log_weight) / sum;
            state.height_index = chosen.offset;
            const bool has_geometry =
                cfg.known_outpost_z || std::count(chosen.seen.begin(), chosen.seen.end(), true) >= 2;
            state.height_resolved = has_geometry && state.height_prob[chosen.offset] > .98;
        } else
            state.height_resolved = chosen.seen[1] || chosen.seen[3];
        state.initialized = true;
        state.generation = generation;
        state.age = v.t - chosen.last;
        state.updates = chosen.updates;
        state.sources = chosen.sources;
        state.matched = int(
            std::count_if(state.sources.begin(), state.sources.end(), [](int x) { return x >= 0; }));
        state.matched_points = chosen.points;
        state.confirmed = state.updates >= 4 && v.t <= chosen.last + cfg.max_coast;
    }
};

Tracker::Tracker(Config config) : impl(std::make_unique<Impl>(config)) {
}
Tracker::~Tracker() = default;
Tracker::Tracker(Tracker &&) noexcept = default;
Tracker &Tracker::operator=(Tracker &&) noexcept = default;
void Tracker::reset() {
    impl->clear();
    impl->time = -std::numeric_limits<double>::infinity();
}
Status Tracker::step(const View &v, const std::vector<Measurement> &obs) {
    impl->process(v, obs);
    return impl->state;
}
Status Tracker::step(const View &v, const Processed &input) {
    std::vector<Measurement> obs;
    for (auto &o : input.plates)
        obs.push_back(from_observation(o));
    return step(v, obs);
}
Status Tracker::status() const {
    return impl->state;
}
std::optional<Estimate> Tracker::forecast(double seconds) const {
    if (!std::isfinite(seconds) || seconds < 0)
        throw std::invalid_argument("forecast time must be finite and non-negative (seconds)");
    if (!impl->state.initialized ||
        impl->time > impl->bank[impl->best].last + impl->model.cfg.max_coast)
        return {};
    auto out = impl->bank[impl->best].forecast(impl->model, impl->time, seconds);
    out.height_resolved = impl->state.height_resolved;
    return out;
}
std::vector<ForecastCandidate> Tracker::forecast_candidates(double seconds) const {
    auto chosen = forecast(seconds);
    if (!chosen)
        return {};
    const auto &s = impl->state;
    if (!impl->model.fixed)
        return {{-1, 1., std::move(*chosen)}};
    std::vector<ForecastCandidate> out;
    double sum = 0.;
    for (auto &h : impl->bank) {
        if (!h.updates || impl->time > h.last + impl->model.cfg.max_coast)
            continue;
        auto e = h.forecast(impl->model, impl->time, seconds);
        e.height_resolved = s.height_resolved && h.offset == s.height_index;
        out.push_back({h.offset, s.height_prob[h.offset], std::move(e)});
        sum += out.back().weight;
    }
    if (sum > 0.)
        for (auto &candidate : out)
            candidate.weight /= sum;
    std::stable_sort(out.begin(), out.end(),
                     [](const auto &a, const auto &b) { return a.weight > b.weight; });
    return out;
}
} // namespace armor::motion
