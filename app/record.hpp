#pragma once

#include "overlay.hpp"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace demo {
using Json = nlohmann::json;

inline am::View camera(const std::string &path, cv::Size size) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot open camera file " + path);
    const auto j = Json::parse(file);
    const int w = j.at("width"), h = j.at("height");
    if (w <= 0 || h <= 0 || int64_t(w) * size.height != int64_t(h) * size.width)
        throw std::runtime_error("camera and video aspect ratio differ; supply matching calibration");
    const double scale = double(size.width) / w;
    am::View view;
    auto &c = view.camera;
    c.K = cv::Matx33d(j.at("K").get<std::array<double, 9>>().data());
    if (std::abs(c.K(0, 1)) > 1e-8 || std::abs(c.K(1, 0)) > 1e-8 || c.K(2, 0) != 0 || c.K(2, 1) != 0 ||
        c.K(2, 2) != 1)
        throw std::runtime_error("expected [fx,0,cx,0,fy,cy,0,0,1]");
    for (int i = 0; i < 2; ++i) {
        c.K(i, i) *= scale;
        c.K(i, 2) = (c.K(i, 2) + .5) * scale - .5;
    }
    c.dist = j.at("dist").get<std::vector<double>>();
    c.pitch_x_mm = j.at("pitch_x_mm");
    c.pitch_y_mm = j.at("pitch_y_mm");
    c.sigma_px = j.at("sigma_px").get<double>() * scale;
    c.tilt_deg = j.at("tilt_deg");
    view.twc = cv::Vec3d(j.at("twc_m").get<std::array<double, 3>>().data());
    const double pitch = j.at("pitch_down_deg").get<double>() * CV_PI / 180.;
    const double roll = j.at("roll_deg").get<double>() * CV_PI / 180.;
    const double si = std::sin(pitch), co = std::cos(pitch);
    const double sr = std::sin(roll), cr = std::cos(roll);
    view.Rwc = {cr, -sr, 0., -si * sr, -si * cr, co, -co * sr, -co * cr, -si};
    c.up_cv = view.Rwc.t() * cv::Vec3d(0., 0., 1.);
    c.validate();
    return view;
}
inline Json xyz(const cv::Vec3d &p) {
    return {p[0], p[1], p[2]};
}
inline Json keypoints(const armor::Points &points) {
    Json result = Json::array();
    for (const auto &p : points)
        result.push_back({p.pixel.x, p.pixel.y, p.confidence});
    return result;
}
inline Json estimate(const am::Estimate &e) {
    Json plates = Json::array();
    for (const auto &p : e.plates)
        plates.push_back({{"center_m", xyz(p.center)},
                          {"yaw_rad", p.yaw},
                          {"tilt_rad", p.tilt},
                          {"normal", xyz(p.normal())},
                          {"seen", p.seen}});
    return {{"t_s", e.t},       {"center_m", xyz(e.center)}, {"velocity_m_s", xyz(e.velocity)},
            {"yaw_rad", e.yaw}, {"omega_rad_s", e.omega},    {"plates", std::move(plates)}};
}
inline Json record(const Report &r) {
    Json plates = Json::array(), tracks = Json::array();
    for (const auto &o : r.data.plates) {
        Json poses = Json::array();
        for (const auto &p : o.poses)
            poses.push_back({{"ids", p.ids},
                             {"t_mm", xyz(p.t_mm)},
                             {"rvec", xyz(p.rvec)},
                             {"normal", xyz(p.normal)},
                             {"rms_px", p.rms_px},
                             {"score", p.score}});
        const auto &d = o.det;
        plates.push_back({{"color", d.color},
                          {"number", d.number},
                          {"score", d.score},
                          {"box_xywh", {d.box.x, d.box.y, d.box.width, d.box.height}},
                          {"head_number", o.head_number},
                          {"head_number_probs", o.head_number_probs},
                          {"color_probs", d.color_probs},
                          {"raw", keypoints(d.points)},
                          {"refined", keypoints(o.ref.points)},
                          {"aligned", o.aligned},
                          {"retried", o.retried},
                          {"poses", std::move(poses)}});
    }
    for (const auto &tr : r.tracks) {
        const auto &s = tr.status;
        Json row{{"number", tr.number},
                 {"color", tr.color},
                 {"generation", s.generation},
                 {"updates", s.updates},
                 {"confirmed", s.confirmed},
                 {"age_s", s.age},
                 {"height_resolved", s.height_resolved},
                 {"sources", s.sources},
                 {"matched_points", s.matched_points},
                 {"now", nullptr},
                 {"future", nullptr},
                 {"nearest", nullptr},
                 {"arrival", nullptr}};
        if (tr.now)
            row["now"] = estimate(*tr.now);
        if (tr.issued) {
            row["future"] = estimate(tr.issued->future);
            row["nearest"] = tr.issued->nearest;
        }
        if (tr.arrived) {
            const auto &a = *tr.arrived;
            row["arrival"] = {{"from_frame", a.frame},
                              {"origin_s", a.origin},
                              {"target_s", a.future.t},
                              {"slot", a.nearest},
                              {"rms_px", nullptr}};
            if (tr.error_px)
                row["arrival"]["rms_px"] = *tr.error_px;
        }
        tracks.push_back(std::move(row));
    }
    return {{"frame", r.data.id},         {"t_s", r.view.t},
            {"lead_ms", r.lead_ms},       {"rejected", r.data.rejected},
            {"skipped", r.data.skipped},  {"detections", std::move(plates)},
            {"tracks", std::move(tracks)}};
}
} // namespace demo
