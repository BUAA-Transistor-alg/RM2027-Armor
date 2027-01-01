#include "motion/base/internal.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/calib3d.hpp>

#ifdef NDEBUG
#error "Compile the static plate tests with assertions enabled"
#endif

using namespace armor::motion;
using namespace armor::motion::base;
namespace {
using armor::TargetClass;

View view(double t) {
    View v;
    v.t = t;
    v.twc = {.15 * std::sin(t), -.2, .35};
    v.camera.K = cv::Matx33d(1410, 0, 643, 0, 1392, 361, 0, 0, 1);
    v.camera.dist = {-.20, .08, .002, -.003, .01, .001, .002, -.001};
    v.camera.pitch_x_mm = 6.43;
    v.camera.pitch_y_mm = 6.39;
    v.camera.sigma_px = .55;
    cv::Matx33d a;
    cv::Rodrigues(cv::Vec3d(.03, .06, -.05 * std::sin(t)), a);
    v.Rwc = a * v.Rwc;
    return v;
}
const V3 center{.12, 4.22, .71};

State board(const V3 &c = center, double yaw = .57, double tilt = CV_PI / 12, double roll = 0) {
    const M3 R = rotation(View{}.Rwc);
    return {c, Eigen::AngleAxisd(yaw, V3::UnitZ()) * R * Eigen::AngleAxisd(-tilt, V3::UnitX()) *
                   Eigen::AngleAxisd(roll, V3::UnitZ())};
}

Measurement observe(const View &v, const State &x) {
    Measurement o;
    o.target = TargetClass::Base;
    o.color = 0;
    o.score = .98;
    cv::Matx33d r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r(i, j) = x.R(i, j);
    cv::Vec3d rv;
    cv::Rodrigues(v.Rwc.t() * r, rv);
    const cv::Vec3d tv = v.Rwc.t() * (cv::Vec3d(x.p.data()) - v.twc);
    std::vector<cv::Point3d> p;
    for (auto b : armor::kGrid)
        p.emplace_back((b.x - 8.5) * v.camera.pitch_x_mm, (b.y - 7.5) * v.camera.pitch_y_mm, 0);
    std::vector<cv::Point2d> uv;
    cv::projectPoints(p, rv, tv * 1000, v.camera.K, v.camera.dist, uv);
    for (int i = 0; i < armor::kCount; ++i)
        o.points[i] = {cv::Point2f(uv[i]), 1};
    return o;
}

void check_projection() {
    const auto v = view(.7);
    const auto x = board(center, -.65, .32, -.28);
    const auto q = project(v, x);
    assert(q.valid);
    auto m = observe(v, x);
    for (int i = 0; i < armor::kCount; ++i) {
        assert(std::abs(q.uv[i].x() - m.points[i].pixel.x) < .0001);
        assert(std::abs(q.uv[i].y() - m.points[i].pixel.y) < .0001);
    }
    // 用中心差分检验所有三维平移和三个旋转方向的像素导数。
    for (int j = 0; j < 6; ++j) {
        constexpr double h = 1.e-6;
        auto moved = [&](double step) {
            auto z = x;
            if (j < 3)
                z.p[j] += step;
            else
                z.R = Eigen::AngleAxisd(step, V3::Unit(j - 3)) * x.R;
            return project(v, z);
        };
        const auto a = moved(h), b = moved(-h);
        for (int i = 0; i < armor::kCount; ++i)
            assert(((a.uv[i] - b.uv[i]) * (.5 / h) - q.J[i].col(j)).norm() < 1.e-5);
    }
}

void check_geometry(bool free_mount) {
    BaseConfig cfg;
    if (free_mount)
        cfg.tilt.reset();
    BaseTracker tr(cfg);
    const auto x = free_mount ? board(center, -.73, -.18, .24) : board();
    for (int i = 0; i < 100; ++i) {
        auto v = view(i / 60.);
        v.camera.up_cv = cv::Vec3d(0, 1, 0); // 接口只使用自己配置的方向
        const auto r = tr.step(v, {observe(v, x)});
        assert(r.size() == 1 && r[0].updates == unsigned(i + 1));
        assert(r[0].confirmed == (i >= 4) && r[0].source == 0);
        assert((vector(r[0].center) - x.p).norm() < 2.e-5);
        assert((rotation(r[0].Rwb) - x.R).norm() < .0001);
        assert((vector(r[0].normal()) + x.R.col(2)).norm() < .0001);
    }
}

void check_partial() {
    const auto x = board();
    BaseTracker tr;
    auto v = view(0);
    auto m = observe(v, x);
    auto empty = m;
    empty.poses = std::vector<armor::Pose>{};
    assert(tr.step(v, {empty}).empty());
    auto seed = tr.step(view(.01), {observe(view(.01), x)});
    assert(seed.size() == 1);
    for (int i = 2; i <= 10; ++i) {
        v = view(.01 * i);
        m = observe(v, x);
        m.poses = std::vector<armor::Pose>{};
        for (int k = 0; k < armor::kCount; ++k)
            if (k != 0 && k != 2)
                m.points[k].confidence = .2;
        auto r = tr.step(v, {m});
        assert(r.size() == 1 && r[0].matched_points == 2 && r[0].updates == unsigned(i));
    }
    auto held = tr.step(view(.11), {});
    assert(held[0].source == -1 && held[0].updates == 10 && held[0].confirmed);
    assert(held[0].id == seed[0].id);
    v = view(.12);
    m = observe(v, x);
    m.points[3].pixel += cv::Point2f(-55, 21);
    m.points[9].pixel.x = NAN;
    m.points[4].confidence = NAN;
    auto r = tr.step(v, {m});
    assert(r.size() == 1 && r[0].updates == 11 && r[0].matched_points == 7);
    assert((vector(r[0].center) - x.p).norm() < 2.e-5);
}

void check_six() {
    BaseTracker tr({0});
    for (int i = 0; i < 20; ++i) {
        auto v = view(.02 * i);
        std::vector<Measurement> obs;
        for (int j = 0; j < 6; ++j)
            obs.push_back(observe(v, board(center + V3(.23 * (j - 3), 0, .04 * (j % 2)))));
        if (i % 2)
            std::reverse(obs.begin(), obs.end());
        auto extra = obs[1];
        extra.score = .76;
        obs.push_back(extra);
        auto r = tr.step(v, obs);
        assert(r.size() == 6);
        for (int j = 0; j < 6; ++j) {
            assert(r[j].id == unsigned(j + 1));
            assert(r[j].updates == unsigned(i + 1));
            assert(r[j].source == ((i % 2) ? 5 - j : j));
            assert(std::abs(r[j].center[0] - (center.x() + .23 * (j - 3))) < .0001);
        }
    }
}
void check_visibility() {
    BaseTracker tr({0});
    View v = view(1.1);
    auto m = observe(v, board());
    auto wrong = m, other = m, weak = m;
    wrong.target = TargetClass::Robot7;
    other.color = 1;
    weak.score = .49;
    assert(tr.step(view(1.), {wrong, other, weak}).empty());
    auto r = tr.step(v, {wrong, m});
    assert(r.size() == 1 && r[0].source == 1);
    const auto first_id = r[0].id;
    v = view(1.36);
    r = tr.step(v, {observe(v, board())});
    assert(r[0].id != first_id && r[0].updates == 1);
    for (int i = 0; i < 4; ++i) {
        v = view(1.38 + i * .02);
        r = tr.step(v, {observe(v, board())});
    }
    assert(r[0].confirmed);
    const auto p = r[0];
    const auto same = tr.step(view(v.t + 2.), {});
    assert(same.size() == 1 && same[0].age == 2. && same[0].source == -1);
    assert(same[0].center == p.center && same[0].Rwb == p.Rwb);
    v = view(v.t + 2.001);
    r = tr.step(v, {observe(v, board())});
    assert(r.size() == 1 && r[0].id != p.id && r[0].updates == 1);
    assert(tr.step(view(5.6), {}).empty());
    tr.reset();
    assert(tr.step(view(0), {}).empty());
}

void check_alternatives() {
    BaseConfig cfg{0};
    cfg.tilt.reset();
    BaseTracker tracker(cfg);
    const auto x = board(center, .65, .23);
    auto v = view(0.);
    auto m = observe(v, x);
    auto both = armor::solve(m.points, camera(v, cfg));
    assert(both.size() == 2);
    // 人为颠倒第一帧的候选排序，后续完全依赖板面投影和相机运动消歧。
    std::swap(both[0], both[1]);
    both[0].score = 0;
    both[1].score = .01;
    m.poses = both;
    auto r = tracker.step(v, {m});
    assert(r.size() == 1 && r[0].ambiguous);
    assert((rotation(r[0].Rwb) - x.R).norm() > .4);
    for (int j = 1; j <= 120; ++j) {
        v = view(.02 * j);
        v.twc[0] += j * .005;
        r = tracker.step(v, {observe(v, x)});
        assert(r.size() == 1 && r[0].id == 1 && r[0].source == 0);
    }
    assert(!r[0].ambiguous && (rotation(r[0].Rwb) - x.R).norm() < .0001);
}
void check_capacity() {
    BaseTracker tracker({0});
    for (int j = 0; j < 5; ++j) {
        auto v = view(.02 * j);
        tracker.step(v, {observe(v, board())});
    }
    auto v = view(.20);
    std::vector<Measurement> obs;
    for (int j = 1; j <= 5; ++j)
        obs.push_back(observe(v, board(center + V3(.2 * j, 0, 0))));
    assert(tracker.step(v, obs).size() == 6);
    v = view(.35);
    auto out = tracker.step(v, {observe(v, board(center - V3(.6, 0, 0)))});
    assert(out.size() == 6 && out[0].id == 1 && out[0].confirmed);
    assert(out.back().id == 7 && out.back().source == 0);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    assert(caught);
}
void check_validation() {
    rejects([] { BaseTracker t({2}); });
    rejects([] { BaseTracker t({0, 0}); });
    rejects([] { BaseTracker t({0, .5, 0}); });
    rejects([] { BaseTracker t({0, .5, 1, NAN}); });
    BaseTracker tr;
    tr.step(view(.5), {});
    rejects([&] { tr.step(view(.5), {}); });
    rejects([&] { tr.step(view(NAN), {}); });
    auto v = view(1);
    v.Rwc(2, 1) = NAN;
    rejects([&] { tr.step(v, {}); });
    v = view(1);
    v.twc[0] = INFINITY;
    rejects([&] { tr.step(v, {}); });
    v = view(1);
    v.camera.pitch_x_mm = 0;
    rejects([&] { tr.step(v, {}); });
    assert(tr.step(view(1.), {}).empty());
}
} // namespace

int main() {
    check_projection();
    check_validation();
    check_partial();
    check_alternatives();
    check_capacity();
    check_geometry(true);
    check_geometry(false);
    check_visibility();
    check_six();
    std::cout << "base tests passed\n";
}
