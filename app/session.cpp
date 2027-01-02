#include "session.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace demo {
std::vector<cv::Point2d> project_points(const am::View &v, const am::Plate &p) {
    std::vector<cv::Point3d> xyz;
    for (const auto &g : armor::kGrid) {
        const auto w = p.center + p.right() * ((g.x - 8.5) * v.camera.pitch_x_mm * .001) +
                       p.down() * ((g.y - 7.5) * v.camera.pitch_y_mm * .001);
        const auto q = v.Rwc.t() * (w - v.twc);
        if (q[2] <= .08)
            return {};
        xyz.emplace_back(q);
    }
    std::vector<cv::Point2d> uv;
    cv::projectPoints(xyz, cv::Vec3d(), cv::Vec3d(), v.camera.K, v.camera.dist, uv);
    return uv;
}
namespace {
int nearest(const am::View &view, const am::Estimate &future) {
    auto distance = [&](const am::Plate &p) { return cv::norm(p.center - view.twc); };
    const auto &plates = future.plates;
    return int(std::min_element(plates.begin(), plates.end(),
                                [&](auto &a, auto &b) { return distance(a) < distance(b); }) -
               plates.begin());
}
void compare(Track &track, const Report &r) {
    const auto &old = *track.arrived;
    const int source = track.status.sources.at(old.nearest);
    if (source < 0)
        return;
    const auto &points = r.data.plates.at(source).ref.points;
    const auto uv = project_points(r.view, old.future.plates.at(old.nearest));
    int n = 0;
    double sum = 0;
    for (size_t i = 0; i < uv.size(); ++i) {
        if (points[i].confidence < .5f)
            continue;
        const auto delta = uv[i] - cv::Point2d(points[i].pixel);
        sum += delta.dot(delta);
        ++n;
    }
    if (n && std::isfinite(sum))
        track.error_px = std::sqrt(sum / n);
}
} // namespace

Session::Session(int lead_ms, double fps) : lead(lead_ms), tolerance(std::min(.020, .51 / fps)) {
}

Report Session::step(const Frame &frame, const am::View &calibration, const armor::Result &raw) {
    if (frame.id != raw.id)
        throw std::logic_error("inference / frame id mismatch");
    Report r;
    r.lead_ms = lead;
    r.view = calibration;
    r.view.t = frame.t;
    r.data = armor::locate(raw, frame.bgr, r.view.camera);
    for (const auto &o : r.data.plates) {
        am::Config c;
        c.target = armor::from_robot_number(o.det.number);
        c.color = o.det.color;
        c.vehicle_tilt = r.view.camera.tilt_deg * CV_PI / 180.;
        channels.try_emplace({o.det.number, c.color}, c);
    }
    // All existing channels advance on every exposure, also on empty frames.
    for (auto &[key, channel] : channels) {
        auto &filter = channel.tracker;
        const auto s = filter.step(r.view, r.data);
        auto &history = channel.history;
        if (!s.initialized || channel.generation != s.generation)
            history.clear();
        channel.generation = s.generation;
        if (!s.initialized)
            continue;
        Track track{key.first, key.second, s, {}, {}, {}, {}};
        while (!history.empty() && history.front().future.t < frame.t - tolerance)
            history.pop_front();
        // Only compare an already issued forecast, never recompute it with the new state.
        auto offset = [&](const Prediction &p) { return std::abs(p.future.t - frame.t); };
        // Due times are ordered. Long horizons can leave many future records
        // in the queue, so advance only while the next record is closer.
        while (history.size() > 1 && offset(history[1]) < offset(history.front()))
            history.pop_front();
        if (!history.empty() && offset(history.front()) <= tolerance) {
            track.arrived = std::move(history.front());
            history.pop_front();
            compare(track, r);
        }
        if (s.confirmed) {
            track.now = filter.forecast(0.);
            if (auto future = filter.forecast(lead * .001)) {
                track.issued =
                    Prediction{frame.t, frame.id, nearest(r.view, *future), std::move(*future)};
                history.push_back(*track.issued);
            }
        }
        r.tracks.emplace_back(std::move(track));
    }
    // Pick a matched, confirmed track for the detail panes. Full output retains all tracks.
    std::stable_sort(r.tracks.begin(), r.tracks.end(), [](auto &a, auto &b) {
        return std::tie(a.status.confirmed, a.status.matched, a.status.updates) >
               std::tie(b.status.confirmed, b.status.matched, b.status.updates);
    });
    return r;
}
} // namespace demo
