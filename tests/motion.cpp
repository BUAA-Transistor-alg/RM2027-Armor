#include "motion/internal.hpp"
#include <opencv2/calib3d.hpp>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <limits>

namespace {
using namespace armor::motion;
using namespace armor::motion::detail;
using armor::TargetClass;
using Observations = std::vector<Measurement>;

template <class F> void invalid(F function) {
    bool caught = false;
    try {
        function();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    assert(caught);
}

View camera(double t = 0.) {
    View v;
    v.t = t;
    v.camera.K = {1470, 0, 616, 0, 1465, 528, 0, 0, 1};
    v.camera.dist = {-.18, .21, .002, -.001, -.02};
    v.camera.pitch_x_mm = v.camera.pitch_y_mm = 6.4;
    v.camera.sigma_px = .65;
    v.twc = {.012, .1, .68};
    return v;
}
Config config(bool fixed) {
    Config c;
    c.target = fixed ? TargetClass::Outpost : TargetClass::Robot3;
    return c;
}

// 板的实际几何和投影在独立函数中构造，覆盖内参、畸变和观测时的相机运动。
Plate true_plate(bool fixed, double t, int i) {
    const double a = .32 + (fixed ? -rated : 5.2) * t + turn * i / (fixed ? 3 : 4);
    const double r = fixed ? .275 : (i % 2 ? .267 : .189);
    const double height[3] = {-.102, .102, .0};
    const double z = fixed ? 1.266 + height[i] : .27 + (i % 2 ? .023 : -.023);
    return {{.085 + (fixed ? 0 : .15 * t) + r * std::sin(a),
             3.6 + (fixed ? 0 : .12 * t) - r * std::cos(a), z},
            wrap(a),
            fixed ? -CV_PI / 12 : CV_PI / 12};
}
Measurement capture(const View &v, const Config &c, const Plate &p) {
    Measurement m;
    m.target = c.target;
    m.color = c.color;
    m.score = .98;
    std::vector<cv::Point3d> scene;
    const double a = p.yaw, b = p.tilt;
    for (auto g : armor::kGrid) {
        double u = (g.x - 8.5) * .0064, d = (g.y - 7.5) * .0064;
        cv::Vec3d offset(u * std::cos(a) + d * std::sin(b) * std::sin(a),
                         u * std::sin(a) - d * std::sin(b) * std::cos(a), -d * std::cos(b));
        auto q = v.Rwc.t() * (p.center + offset - v.twc);
        scene.emplace_back(q[0], q[1], q[2]);
    }
    std::vector<cv::Point2d> uv;
    cv::projectPoints(scene, cv::Vec3d(), cv::Vec3d(), v.camera.K, v.camera.dist, uv);
    for (int j = 0; j < armor::kCount; ++j)
        m.points[j] = {cv::Point2f(uv[j]), .97f};
    return m;
}
void geometry() {
    for (bool fixed : {true, false}) {
        Layout layout(config(fixed));
        View v = camera();
        Vec x = Vec::Zero(N);
        x.head<4>() << .25, 3.9, .53, .43;
        x[R0] = .236;
        x[R1] = .284;
        x[H] = -.05;
        for (int i = 0; i < 4; i++) {
            x[T0 + i] = .007 * (i - 1);
            x[D0 + i] = -.018 * (i + 1);
        }
        for (int i = 0; i < layout.count; ++i) {
            x[A] = .43 - layout.step * i;
            auto p = layout.plate(x, i, 1);
            assert(std::abs(cv::norm(p.normal()) - 1.) < 1.e-12);
            assert(std::abs(p.right().dot(p.normal())) < 1.e-12);
            assert(cv::norm(p.down().cross(p.right()) - p.normal()) < 1.e-12);
            auto proj = project(v, p);
            const Mat analytic = layout.derivative(x, i);
            assert(proj.visible);
            auto m = capture(v, layout.cfg, p);
            for (int k = 0; k < armor::kCount; ++k)
                assert((proj.uv[k] - Eigen::Vector2d(m.points[k].pixel.x, m.points[k].pixel.y)).norm() <
                       .0001);
            for (int j = 0; j < N; ++j) {
                Vec delta = Vec::Zero(N);
                delta[j] = 1.e-6;
                auto left = layout.plate(x - delta, i, 1), right = layout.plate(x + delta, i, 1);
                V4 numeric;
                numeric << world(right.center - left.center), wrap(right.yaw - left.yaw);
                assert((numeric / (2.e-6) - analytic.col(j)).norm() < 1.e-7);
                auto lo = project(v, left), hi = project(v, right);
                assert(lo.visible && hi.visible);
                for (int k = 0; k < armor::kCount; ++k) {
                    auto difference = (hi.uv[k] - lo.uv[k]) / (2.e-6);
                    assert((difference - proj.derivative[k] * analytic.col(j)).norm() < 2.e-5);
                }
            }
            p.yaw += CV_PI;
            assert(!project(v, p).visible);
        }
    }
}
void known_motion(bool fixed) {
    auto c = config(fixed);
    Tracker tracker(c);
    int first_slot = -1;
    int multi = 0;
    for (int frame = 0; frame < 265; ++frame) {
        const double t = frame / 60.;
        View view = camera(t);
        view.twc[0] += .08 * std::sin(5. * t);
        const double yaw = .14 * std::sin(2.5 * t);
        const double cs = std::cos(yaw), sn = std::sin(yaw);
        view.Rwc = {cs, 0, sn, -sn, 0, cs, 0, -1, 0};
        Observations obs;
        std::vector<int> ids;
        for (int i = 0; i < (fixed ? 3 : 4); ++i) {
            auto p = true_plate(fixed, t, i);
            if (p.normal().dot(view.twc - p.center) / cv::norm(view.twc - p.center) < .32)
                continue;
            obs.push_back(capture(view, c, p));
            ids.push_back(i);
        }
        if (frame % 2) {
            std::reverse(ids.begin(), ids.end());
            std::reverse(obs.begin(), obs.end());
        }
        auto status = tracker.step(view, obs);
        assert(status.generation == 1);
        if (frame == 0) {
            assert(status.initialized && !status.confirmed && status.sources[0] >= 0);
            first_slot = ids[status.sources[0]];
        }
        if (status.matched == 2)
            ++multi;
        for (int i = 0; i < (fixed ? 3 : 4); i++) {
            if (status.sources[i] >= 0)
                assert(ids.at(status.sources[i]) == (first_slot + i) % (fixed ? 3 : 4));
        }
        if (frame < 186)
            continue;
        assert(status.confirmed && status.height_resolved);
        for (double dt : {.0, .073, .25, .5, .501, .75, 1., 1.375, 2., 5.}) {
            auto estimate = tracker.forecast(dt);
            assert(estimate && estimate->height_resolved);
            assert(std::abs(estimate->t - t - dt) < 1.e-10);
            const auto &plates = estimate->plates;
            assert(plates.size() == (fixed ? 3 : 4));
            cv::Vec3d gt(.085 + (fixed ? 0 : .15 * (t + dt)), 3.6 + (fixed ? 0 : .12 * (t + dt)),
                         fixed ? 1.266 : .27);
            assert(cv::norm(estimate->center - gt) < .009);
            for (int j = 0; j < int(plates.size()); ++j) {
                auto real = true_plate(fixed, t + dt, (first_slot + j) % int(plates.size()));
                assert(plates[j].seen);
                assert(cv::norm(real.center - plates[j].center) < .013);
                assert(std::abs(wrap(plates[j].yaw - real.yaw)) < .026);
            }
        }
    }
    assert(multi > 5);
}
void missing_and_coasting() {
    Config c = config(false);
    Tracker t(c);
    View v = camera();
    Observations none;
    assert(!t.forecast(0) && t.forecast_candidates(.2).empty());
    assert(!t.forecast(1.5) && t.forecast_candidates(3.).empty());
    auto good = capture(v, c, true_plate(false, 0, 0));
    auto bad = good;
    bad.target = TargetClass::Robot4;
    auto opposite = good;
    opposite.color = 1;
    auto fixture = good;
    fixture.target = TargetClass::Base;
    auto weak = good;
    weak.score = .2;
    auto malformed = good;
    for (auto &point : malformed.points)
        point.pixel.y = std::numeric_limits<float>::quiet_NaN();
    assert(!t.step(v, Observations{bad, opposite, weak, fixture, malformed}).initialized);
    invalid([&] { t.step(v, none); });
    v.t = .02;
    assert(t.step(v, Observations{good}).matched_points == 10);
    auto partial = good;
    for (int j = 2; j < armor::kCount; ++j)
        partial.points[j].confidence = .1;
    partial.poses = std::vector<armor::Pose>{};
    v.t = .04;
    assert(t.step(v, Observations{partial}).matched_points == 2);
    v.t = .08;
    assert(t.step(v, Observations{good}).matched == 1);
    v.t = .1;
    assert(t.step(v, Observations{good}).confirmed);
    auto old = t.forecast(.11);
    auto later = t.forecast(1.61);
    auto generation = t.status().generation;
    v.t = .16;
    auto coast = t.step(v, none);
    assert(coast.confirmed && !coast.matched);
    assert(cv::norm(old->center - t.forecast(.05)->center) < 1.e-9);
    const auto coast_later = t.forecast(1.55);
    assert(later && coast_later && std::abs(later->t - coast_later->t) < 1.e-12);
    assert(cv::norm(later->plates[0].center - coast_later->plates[0].center) < 1.e-9);
    v.t = .38;
    assert(!t.step(v, none).confirmed && !t.forecast(0));
    assert(!t.forecast(1.5) && t.forecast_candidates(3.).empty());
    v.t = .41;
    assert(t.step(v, Observations{good}).generation == generation);
    v.t = 1.01;
    assert(!t.step(v, none).initialized && !t.forecast(0));
    v.t = 1.04;
    assert(t.step(v, Observations{good}).generation > generation);
    assert(t.forecast(.51));
    invalid([&] { t.forecast(-.01); });
    invalid([&] { t.forecast(std::numeric_limits<double>::quiet_NaN()); });
    invalid([&] { t.forecast(std::numeric_limits<double>::infinity()); });
    invalid([&] { t.forecast_candidates(-std::numeric_limits<double>::infinity()); });
    invalid([&] { t.step(camera(-2.), none); });
    v.t = 2.;
    v.Rwc(0, 0) = -1;
    invalid([&] { t.step(v, none); });
    t.reset();
    assert(!t.forecast(0));
    v = camera();
    armor::Processed processed;
    armor::Observation observed;
    observed.ref.points = good.points;
    observed.det.number = 3;
    observed.det.color = 0;
    observed.det.score = .98;
    v.camera.up_cv = v.Rwc.t() * cv::Vec3d(0, 0, 1);
    observed.poses = armor::solve(good.points, v.camera);
    processed.plates.push_back(observed);
    assert(t.step(v, processed).matched == 1);
    assert(t.forecast_candidates(.32).size() == 1);
}
void boundary_and_points() {
    const Config cfg = config(false);
    auto m = capture(camera(), cfg, true_plate(false, 0, 0));
    armor::Processed processed;
    auto &o = processed.plates.emplace_back();
    o.det.number = 3;
    o.det.score = .98;
    o.det.color = cfg.color;
    o.ref.points = m.points;
    assert(!from_observation(o).poses);
    m.poses = std::vector<armor::Pose>{};
    for (double start : {0., 1000., 1.e9}) {
        Tracker tr(cfg);
        assert(!tr.step(camera(start - .1), Observations{m}).initialized);
        for (int j = 3; j >= 0; --j)
            assert(tr.step(camera(start - j * .02), processed).matched);
        const double hold = start + cfg.max_coast;
        assert(tr.step(camera(hold), Observations{}).confirmed);
        assert(tr.forecast(.1) && !tr.forecast_candidates(.1).empty());
        assert(!tr.step(camera(hold + .00001), Observations{}).confirmed);
        assert(!tr.forecast(.1) && tr.forecast_candidates(.1).empty());
        assert(tr.step(camera(start + cfg.timeout), Observations{}).initialized);
        assert(!tr.step(camera(start + cfg.timeout + .00001), Observations{}).initialized);
    }
}
void unwrapped_spin() {
    const Config cfg = config(false);
    for (double omega : {-7.6, 7.6}) {
        Tracker tr(cfg);
        int first = -1;
        for (int i = 0; i <= 190; ++i) {
            const double t = i / 60.;
            const auto view = camera(t);
            Observations obs;
            std::vector<int> ids;
            if (i <= 150 || i >= 180) {
                for (int j = 0; j < 4; ++j) {
                    const double yaw = omega * t + j * CV_PI / 2;
                    Plate p{{.225 * std::sin(yaw), 3.6 - .225 * std::cos(yaw), .27},
                            wrap(yaw),
                            cfg.vehicle_tilt};
                    if (p.normal().dot(view.twc - p.center) / cv::norm(view.twc - p.center) < .32)
                        continue;
                    obs.push_back(capture(view, cfg, p));
                    ids.push_back(j);
                }
            }
            const auto st = tr.step(view, obs);
            if (!i)
                first = ids.at(st.sources[0]);
            assert(st.generation == 1);
            if (i == 179)
                assert(!tr.forecast(.5));
            if (i < 180)
                continue;
            assert(st.matched && st.confirmed);
            const auto prediction = tr.forecast(.5);
            assert(prediction);
            const double error = wrap(prediction->yaw - omega * (t + .5) - first * CV_PI / 2);
            assert(std::abs(error) < .001);
        }
    }
}
void ambiguity() {
    for (bool prior : {false, true}) {
        auto c = config(true);
        if (prior)
            c.known_outpost_z = 1.266;
        Tracker tracker(c);
        View v = camera();
        auto board = true_plate(true, 0, 0);
        board.center[2] = 1.368;
        auto measure = capture(v, c, board);
        for (int i = 0; i < 24; i++) {
            v.t = .02 * i;
            assert(tracker.step(v, Observations{measure}).matched == 1);
        }
        auto status = tracker.status();
        assert(status.height_resolved == prior);
        auto alternatives = tracker.forecast_candidates(.5);
        assert(!alternatives.empty());
        double sum = 0.;
        auto later = tracker.forecast_candidates(2.75);
        assert(later.size() == alternatives.size());
        for (const auto &h : alternatives)
            sum += h.weight;
        for (size_t i = 0; i < later.size(); ++i) {
            assert(later[i].height_index == alternatives[i].height_index);
            assert(later[i].weight == alternatives[i].weight);
            assert(std::abs(later[i].estimate.t - v.t - 2.75) < 1.e-10);
            assert(later[i].estimate.plates.size() == 3);
        }
        assert(std::abs(sum - 1.) < 1.e-10);
        if (prior) {
            assert(status.height_index == 1 && alternatives[0].weight > .98);
            assert(std::abs(alternatives[0].estimate.center[2] - 1.266) < .001);
        } else {
            assert(alternatives.size() == 3);
            for (auto &a : alternatives) {
                assert(std::abs(a.weight - 1. / 3.) < 1.e-4);
                assert(!a.estimate.height_resolved);
                assert(std::abs(a.estimate.plates[0].center[2] - 1.368) < .001);
                assert(std::abs(a.estimate.center[2] + c.heights[a.height_index] - 1.368) < .001);
            }
        }
    }
}
void transition_and_direction() {
    for (double sign : {-1., 1.}) {
        for (bool smooth : {false, true})
            for (bool stop : {false, true}) {
                Transition a{stop, smooth, 2., .8, .71, sign};
                for (double t : {-1., -.8, -.71, .0, .43, 1.2, 1.6}) {
                    const double delta = 1.e-6;
                    const double numeric = (a.angle(t + delta) - a.angle(t - delta)) / (2 * delta);
                    assert(std::abs(a.speed(t) - numeric) < 1.e-6);
                }
            }
        Hypothesis h;
        auto options = config(true);
        Layout layout(options);
        for (int i = 0; i < 81; i++) {
            const double t = i / 60.;
            h.history.push_back({t, {0., 3., 1.266, sign * rated * t}});
            h.x[W] = sign * rated;
            h.fit(layout, camera(t));
            if (i > 15) {
                assert(h.direction == int(sign));
                assert(std::abs(h.curve.v[3] - sign * rated) < 1.e-8);
            }
        }
        const double yaw = h.history.back().state[A];
        for (int i = 81; i < 134; i++) {
            h.history.push_back({i / 60., {0., 3., 1.266, yaw + .0004 * std::sin(i * .4)}});
            h.x[W] = .017 * std::sin(i);
            h.fit(layout, camera(i / 60.));
            assert(h.direction == int(sign));
        }
        Vec forecast = Vec::Zero(N);
        h.curve.evaluate(true, .5, forecast);
        assert(std::abs(forecast[W]) < 1.e-7);
    }
}
void direction_recovery() {
    const Layout layout(config(true));
    for (int sign : {-1, 1}) {
        Hypothesis h;
        // 初始偏差逐渐消失，随后保持静止。单次反向跳变不能确认旋转。
        for (int i = 0; i < 60; ++i) {
            const double bias = sign * .072 * std::max(0., 1. - i / 11.);
            const double yaw = bias - (i == 42 ? sign * .20 : 0.);
            h.x[W] = i < 11 || i == 42 ? -sign * .50 : 0.;
            h.history.push_back({i / 60., {0., 3., 1.266, yaw}});
            h.fit(layout, camera(i / 60.));
            assert(h.direction == 0);
        }
        // 即使早期错锁，也必须能靠后续观测恢复。两个方向均覆盖。
        h.direction = -sign;
        for (int i = 60; i <= 180; ++i) {
            const double u = (i - 60) / 60.;
            const double yaw = sign * rated * (u < 1. ? .5 * u * u : u - .5);
            h.x[W] = sign * rated * std::min(u, 1.);
            h.history.push_back({i / 60., {0., 3., 1.266, yaw}});
            h.fit(layout, camera(i / 60.));
            if (u > .5)
                assert(h.direction == sign);
        }
        Vec estimate = Vec::Zero(N);
        h.curve.evaluate(true, .5, estimate);
        assert(std::abs(estimate[W] - sign * rated) < 1.e-8);
        assert(std::abs(wrap(estimate[A] - sign * 2. * rated)) < 1.e-8);
        h.x[W] = -sign * rated;
        h.history.push_back({181 / 60., {0., 3., 1.266, sign * (1.5 * rated - .25)}});
        h.fit(layout, camera(181 / 60.));
        assert(h.direction == sign);
    }
}
void time_derivatives() {
    for (bool fixed : {false, true}) {
        Curve c;
        c.v << .34, -.1, 0., 1.18;
        c.p << .2, 4., .36, 3.11;
        if (fixed) {
            c.v.head<3>().setZero();
            c.a[3] = 1.67;
            c.ramp = {false, true, 2.6, 1.2, .53, 1.};
        } else {
            c.quadratic << .15, -.27, 0., 3.10;
            c.cubic << -.31, .49, 0., -1.36;
            c.horizontal = {.8, .6};
            c.frequency << 2., 2.85, 0., 1.83;
            c.sine << .64, -.11, 0., .51;
            c.cosine << -.1, .6, 0., -.32;
            c.fade_start = .74;
            c.learned_velocity << .18, -.15, 0., .27;
            c.trend_delta << -.03, .04, 0., -.09;
            c.trend_weight.topLeftCorner<2, 2>() << .68, -.24, -.24, .82;
            c.trend_weight(A, A) = .6;
        }
        for (double t : {.01, .14, .25, .49, .5, .57, .73, .74, .75, 1., 1.5, 2., 2.75, 5., 60.}) {
            Vec x = Vec::Zero(N), y = x, z = x;
            constexpr double eps = 1.e-6;
            c.evaluate(fixed, t - eps, x);
            c.evaluate(fixed, t, y);
            c.evaluate(fixed, t + eps, z);
            V4 d = z.head<4>() - x.head<4>();
            d[A] = wrap(d[A]);
            assert((d / (2 * eps) - y.segment<4>(VX)).norm() < 4.e-6);
        }
    }
}
void long_horizon() {
    // Without a learned component or a fitted trend, continue along the tangent.
    Curve c;
    c.p << .3, 3., .2, .1;
    c.v << .4, -.1, 0., 4.;
    c.quadratic << .75, -.3, 0., -1.;
    c.cubic << -.6, .12, 0., .4;
    Vec boundary = Vec::Zero(N), later = boundary;
    c.evaluate(false, .5, boundary);
    for (double t : {.500001, .9, 1.7, 5., 60.}) {
        c.evaluate(false, t, later);
        V4 expected = boundary.head<4>() + (t - .5) * boundary.segment<4>(VX);
        expected[A] = wrap(expected[A]);
        assert((later.head<4>() - expected).norm() < 1.e-10);
        assert((later.segment<4>(VX) - boundary.segment<4>(VX)).norm() < 1.e-12);
    }
    c.frequency[X] = turn;
    c.sine[X] = .2;
    c.evaluate(false, 2.25, later);
    assert(std::abs(later[X] - (boundary[X] + 1.75 * boundary[VX] + .2)) < 1.e-10);
    // An isolated neural speed correction has a finite displacement integral.
    Curve fading;
    fading.fade_start = .74;
    fading.v[X] = 1.;
    fading.learned_velocity[X] = 1.;
    fading.v[Y] = -.4;
    for (double u : {0., .01, .25, 1.26, 3., 10., 60., 300.}) {
        fading.evaluate(false, .74 + u, later);
        const double fast = std::exp(-u / .25), slow = std::exp(-u / 3.);
        const double shift = .5 * (.25 * (1. - fast) + 3. * (1. - slow));
        assert(std::abs(later[X] - (.74 + shift)) < 1.e-10);
        assert(std::abs(later[VX] - .5 * (fast + slow)) < 1.e-10);
        assert(std::abs(later[Y] + .4 * (.74 + u)) < 1.e-10 && later[VY] == -.4);
    }
    assert(std::abs(later[X] - (.74 + 1.625)) < 1.e-10 && std::abs(later[VX]) < 1.e-10);
    // A braking outpost reaches zero velocity and stays there.
    Curve stop;
    stop.v[A] = rated;
    stop.a[A] = -rated / 2;
    stop.evaluate(true, 2., boundary);
    stop.evaluate(true, 10., later);
    assert(std::abs(later[W]) < 1.e-12 && std::abs(later[A] - boundary[A]) < 1.e-12);
}
void steady_vehicle() {
    // The short-window filter can report a different velocity from the multi-turn history.
    // Check the actual fit, including the rotation from the camera axes to world axes.
    for (double sign : {-1., 1.}) {
        auto cfg = config(false);
        cfg.max_coast = .37;
        Hypothesis h;
        const V4 velocity(.4 * sign, -.3, 0., sign * 5.2);
        const V4 current(1.1, 4., .27, sign * 18.5);
        for (int i = 0; i <= 192; ++i) {
            const double t = i / 60.;
            h.history.push_back({t, current + (t - 3.2) * velocity, velocity});
        }
        h.x.head<4>() = current;
        h.x.segment<4>(VX) = velocity + V4(.02, -.04, 0., .10);
        h.fit(Layout(cfg), camera(3.2));
        Vec out = Vec::Zero(N);
        assert(std::abs(h.curve.fade_start - .87) < 1.e-12);
        for (double t : {60., 2., 5.}) {
            h.curve.evaluate(false, t, out);
            V4 diff = out.head<4>() - current - t * velocity;
            diff[A] = wrap(diff[A]);
            assert(diff.norm() < 1.e-9);
            assert((out.segment<4>(VX) - velocity).norm() < 1.e-10);
        }
        // A shorter history still runs the network, but cannot supply the long fit.
        // With matching filter and reference velocities the correction must disappear.
        while (h.history.size() > 25)
            h.history.pop_front();
        h.x.segment<4>(VX) = velocity;
        h.fit(Layout(cfg), camera(3.2));
        assert(h.curve.trend_weight.isZero() && h.curve.trend_delta.isZero());
        assert(h.curve.learned_velocity.norm() > 1.e-5);
        h.curve.evaluate(false, 120., out);
        assert((out.segment<4>(VX) - velocity).norm() < 1.e-10);
    }
}
void occluded_outpost() {
    Config c = config(true);
    Tracker tr(c);
    for (int j = 0; j < 86; j++) {
        auto v = camera(j / 60.);
        Observations z;
        for (int i = 0; i < 3; i++) {
            auto p = true_plate(true, v.t, i);
            if (p.normal().dot(v.twc - p.center) / cv::norm(v.twc - p.center) > .28)
                z.push_back(capture(v, c, p));
        }
        tr.step(v, z);
    }
    auto s = tr.status();
    assert(s.height_resolved && s.confirmed && s.generation == 1);
    const auto ref = tr.forecast(.36);
    for (int j = 86; j <= 97; j++) {
        const auto coast = tr.step(camera(j / 60.), Observations{});
        assert(coast.height_index == s.height_index && coast.confirmed && !coast.matched);
        auto f = tr.forecast(.36 - (j - 85) / 60.);
        assert(ref && f && cv::norm(ref->plates[1].center - f->plates[1].center) < 1.e-9);
    }
    tr.step(camera(1.7), Observations{});
    assert(!tr.forecast(.1) && tr.forecast_candidates(.2).empty());
    tr.step(camera(2.1), Observations{});
    assert(!tr.status().initialized);
}
void causal() {
    Tracker a(config(false)), b(config(false));
    for (int i = 0; i < 145; ++i) {
        auto v = camera(.017 * i);
        auto p = true_plate(false, 0., 0);
        p.center[0] += .15 * std::sin(v.t * 2.7);
        Observations z{capture(v, config(false), p)};
        auto sa = a.step(v, z);
        if (i == 0)
            for (const auto &check : sa.recent)
                assert(!check.samples);
        if (i > 50)
            for (const auto &check : sa.recent) {
                assert(check.samples && check.rms_px >= 0. && std::isfinite(check.rms_px));
                assert(check.age == 0. && check.actual_seconds <= check.seconds + 1e-9 &&
                       check.actual_seconds > check.seconds - .018);
            }
        assert(sa.updates == b.step(v, z).updates);
        auto aa = a.forecast(.499);
        for (double dt : {0., 2.4, .011, .24, 5.2, .43, .5, 1.})
            assert(a.forecast(dt));
        auto bb = b.forecast(.499);
        assert(aa && bb && aa->yaw == bb->yaw && cv::norm(aa->center - bb->center) == 0.);
    }
    const auto s = a.status();
    const auto gap = a.step(camera(.017 * 150), Observations{});
    for (int k = 0; k < 3; ++k) {
        assert(gap.recent[k].samples == s.recent[k].samples);
        assert(gap.recent[k].rms_px == s.recent[k].rms_px);
        assert(std::abs(gap.recent[k].age - .102) < 1e-9);
    }
    a.reset();
    for (const auto &check : a.status().recent)
        assert(!check.samples);
}
} // namespace
int main() {
    cv::setNumThreads(1);
    for (auto type : {TargetClass::Unknown, TargetClass::Base}) {
        auto c = config(false);
        c.target = type;
        invalid([&] { Tracker unused(c); });
    }
    geometry();
    missing_and_coasting();
    causal();
    transition_and_direction();
    direction_recovery();
    time_derivatives();
    long_horizon();
    steady_vehicle();
    boundary_and_points();
    unwrapped_spin();
    ambiguity();
    occluded_outpost();
    known_motion(false);
    known_motion(true);
    std::cout << "motion tests passed\n";
}
