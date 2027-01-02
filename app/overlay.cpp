#include "overlay.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace demo {
namespace {
using Point = cv::Point2d;
using Vec = cv::Vec3d;
using Color = cv::Scalar;
using Poly = std::vector<Point>;
const Color ink(24, 19, 14), panel(34, 27, 21), line(76, 64, 53), text(246, 245, 238),
    soft(188, 172, 153), mint(178, 239, 80), blue(255, 169, 99), gold(66, 185, 255);
constexpr int aa = cv::LINE_AA;
std::string fmt(double value, int digits = 1) {
    return cv::format("%.*f", digits, value);
}
std::string tag(int number, int color) {
    return std::string(color == 1 ? "B" : "R") + std::to_string(number);
}
void label(cv::Mat dst, const std::string &s, int x, int y, double size, Color color, int weight = 1,
           bool stroke = false) {
    if (stroke)
        cv::putText(dst, s, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, ink, weight + 3, aa);
    cv::putText(dst, s, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, color, weight, aa);
}
void dot(cv::Mat dst, Point p, Color color, int radius) {
    cv::circle(dst, p, radius + 1, ink, -1, aa);
    cv::circle(dst, p, radius, color, -1, aa);
}
void edge(cv::Mat dst, Point a, Point b, Color c, int width = 1, bool dash = false) {
    if (dash) {
        double length = cv::norm(b - a);
        if (!std::isfinite(length) || length > 10000 || length < .1)
            return;
        for (double t = 0; t < length; t += 8) {
            cv::line(dst, a + (b - a) * (t / length), a + (b - a) * (std::min(t + 5., length) / length),
                     c, width, aa);
        }
    } else
        cv::line(dst, a, b, c, width, aa);
}
void outline(cv::Mat dst, const Poly &points, Color color, int width, bool dash = false) {
    if (points.size() < 4)
        return;
    for (int i = 0; i < 4; ++i) {
        edge(dst, points[i], points[(i + 1) % 4], ink, width + 2, dash);
        edge(dst, points[i], points[(i + 1) % 4], color, width, dash);
    }
}
struct ImageMap {
    double scale;
    Point offset;
    Point operator()(Point p) const { return p * scale + offset; }
    Poly operator()(Poly points) const {
        for (auto &p : points)
            p = (*this)(p);
        return points;
    }
};
// The display crops are created after detection. None of them go back into the detector.
ImageMap detail(cv::Mat dst, const cv::Mat &frame, Point center, double span) {
    const double scale = dst.rows / std::max(8., span);
    const Point shift = Point(dst.cols * .5, dst.rows * .5) - center * scale;
    cv::warpAffine(frame, dst, cv::Matx23d(scale, 0, shift.x, 0, scale, shift.y), dst.size(),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, panel);
    return {scale, shift};
}

Poly project(const am::View &v, const std::vector<Vec> &world) {
    std::vector<cv::Point3d> pts;
    for (const auto &p : world) {
        const Vec cam = v.Rwc.t() * (p - v.twc);
        if (cam[2] <= .08)
            return {};
        pts.emplace_back(cam);
    }
    Poly points;
    cv::projectPoints(pts, Vec(), Vec(), v.camera.K, v.camera.dist, points);
    for (const auto &p : points)
        if (!(std::abs(p.x) < 1e6 && std::abs(p.y) < 1e6))
            return {};
    return points;
}
// Rectangle spanning the light grid. It is not a collision or hitbox model.
Poly plate(const am::View &v, const am::Plate &p) {
    const Vec x = p.right() * (.0085 * v.camera.pitch_x_mm);
    const Vec y = p.down() * (.0075 * v.camera.pitch_y_mm);
    return project(v,
                   {p.center - x - y, p.center - x + y, p.center + x + y, p.center + x - y, p.center});
}
Poly single(const am::View &v, const armor::Pose &pose) {
    double a = 8.5 * v.camera.pitch_x_mm, b = 7.5 * v.camera.pitch_y_mm;
    std::vector<cv::Point3d> obj{{-a, -b, 0}, {-a, b, 0}, {a, b, 0}, {a, -b, 0}, {0, 0, 0}};
    Poly pts;
    cv::projectPoints(obj, pose.rvec, pose.t_mm, v.camera.K, v.camera.dist, pts);
    return pts;
}
void scene(cv::Mat dst, const ImageMap &map, const Report &r) {
    for (const auto &tr : r.tracks) {
        if (!tr.now)
            continue;
        auto center = map(project(r.view, {tr.now->center}));
        if (center.empty())
            continue;
        for (size_t i = 0; i < tr.now->plates.size(); ++i) {
            auto box = map(plate(r.view, tr.now->plates[i]));
            if (box.empty())
                continue;
            edge(dst, center.front(), box[4], blue, 1, true);
            outline(dst, box, blue, 1, tr.status.sources[i] < 0);
        }
        dot(dst, center.front(), ink, 6);
        cv::circle(dst, center.front(), 6, text, 2, aa);
        dot(dst, center.front(), text, 2);
    }
    for (auto &obs : r.data.plates) {
        if (!obs.poses.empty())
            outline(dst, map(single(r.view, obs.poses.front())), mint, 1);
        for (auto &p : obs.ref.points)
            if (p.confidence >= .5f)
                dot(dst, map(Point(p.pixel)), mint, 2);
        auto corner = map(Point(obs.det.box.tl()));
        label(dst, tag(obs.det.number, obs.det.color), cvRound(corner.x), cvRound(corner.y) - 7, .46,
              mint, 1, true);
    }
    for (const auto &tr : r.tracks) {
        if (!tr.issued || !tr.now)
            continue;
        int i = tr.issued->nearest;
        auto box = map(plate(r.view, tr.issued->future.plates.at(i)));
        auto here = map(plate(r.view, tr.now->plates.at(i)));
        if (box.empty())
            continue;
        if (!here.empty())
            edge(dst, here[4], box[4], gold, 1, true);
        outline(dst, box, gold, 2);
        cv::drawMarker(dst, box[4], ink, cv::MARKER_CROSS, 14, 4, aa);
        cv::drawMarker(dst, box[4], gold, cv::MARKER_CROSS, 14, 2, aa);
    }
}
const armor::Observation *focus(const Report &r, const Track *tr) {
    const armor::Observation *best = nullptr;
    for (const auto &o : r.data.plates) {
        if (tr && (o.det.number != tr->number || o.det.color != tr->color))
            continue;
        if (!best || o.det.box.area() > best->det.box.area())
            best = &o;
    }
    return best;
}
void points_pane(cv::Mat canvas, const Frame &frame, const Report &r, const Track *tr) {
    label(canvas, "01   KEYPOINTS", 24, 807, .53, text, 1);
    auto dst = canvas(cv::Rect(24, 823, 344, 158));
    const auto *obs = focus(r, tr);
    if (!obs) {
        label(dst, "No detection", 104, 82, .53, soft);
        return;
    }
    const auto &box = obs->det.box;
    auto map = detail(dst, frame.bgr, Point(box.x + box.width * .5, box.y + box.height * .5),
                      1.69 * std::max(box.height, box.width * .65f));
    const auto &ps = obs->ref.points;
    int n = 0;
    for (int i = 0; i < armor::kCount; i++) {
        if (ps[i].confidence < .5f)
            continue;
        ++n;
        Point p = map(Point(ps[i].pixel));
        dot(dst, p, mint, 3);
        auto g = armor::kGrid[i];
        label(dst, std::to_string(i),
              cvRound(p.x) + (i == 8   ? -19
                              : i == 9 ? 9
                                       : -5),
              cvRound(p.y) + (g.y == 0    ? -10
                              : g.y == 15 ? 20
                                          : 5),
              .44, text, 1, true);
    }
    const auto count = obs->poses.empty() ? 0 : obs->poses.front().ids.size();
    label(canvas, "USE " + std::to_string(n) + "   PnP " + std::to_string(count), 220, 807, .45, mint,
          1);
}
void check_pane(cv::Mat canvas, const Frame &f, const Report &r, const Track *tr) {
    label(canvas, "02   ARRIVAL CHECK", 392, 807, .53, text);
    auto dst = canvas(cv::Rect(392, 823, 399, 158));
    if (!tr || !tr->arrived) {
        label(dst, "Waiting for past forecast", 79, 83, .52, soft);
        return;
    }
    const auto &a = *tr->arrived;
    auto future = a.future.plates.at(a.nearest);
    const auto box = plate(r.view, future);
    if (box.empty()) {
        label(dst, "Outside camera view", 87, 83, .52, soft);
        return;
    }
    auto map = detail(dst, f.bgr, box[4],
                      1.68 * std::max({cv::norm(box[0] - box[1]), cv::norm(box[2] - box[3]), 8.}));
    auto expected = map(project_points(r.view, future));
    outline(dst, map(box), gold, 1);
    int source = tr->status.sources.at(a.nearest);
    for (int i = 0; i < int(expected.size()); ++i) {
        auto old = expected[i];
        if (source >= 0) {
            const auto &now = r.data.plates.at(source).ref.points[i];
            if (now.confidence >= .5f) {
                Point z = map(Point(now.pixel));
                edge(dst, z, old, text);
                dot(dst, z, mint, 3);
            }
        }
        cv::circle(dst, old, 5, ink, 3, aa);
        cv::circle(dst, old, 5, gold, 1, aa);
    }
    label(dst, "#" + std::to_string(a.frame) + "  >  #" + std::to_string(f.id), 10, 20, .42, text, 1,
          true);
    label(canvas, tr->error_px ? fmt(*tr->error_px, 2) + " px RMS" : "No match", 664, 807, .47,
          tr->error_px ? gold : soft);
}
void state_pane(cv::Mat canvas, const Report &r, const Track *tr) {
    label(canvas, "03   TOP VIEW", 815, 807, .53, text);
    const auto status = !tr                  ? "SEARCH"
                        : !tr->now           ? (tr->status.updates < 4 ? "INIT" : "LOST")
                        : tr->status.matched ? "TRACK"
                                             : "COAST";
    label(canvas, tr ? tag(tr->number, tr->color) + "   " + status : status, 1114, 807, .50,
          tr && tr->now && tr->status.matched ? mint : gold);
    auto dst = canvas(cv::Rect(815, 823, 441, 158));
    dst.setTo(panel);
    if (!tr || !tr->now) {
        label(dst, "Waiting for a confirmed track", 77, 83, .52, soft);
        return;
    }
    Point origin(92, 79);
    const auto &now = *tr->now;
    double range = .23;
    for (auto &p : now.plates)
        range = std::max(range, cv::norm(p.center - now.center));
    // Keep a distant future plate inside the top view, clear of the readouts.
    if (tr->issued) {
        const auto &f = *tr->issued;
        range = std::max(range, cv::norm(f.future.plates.at(f.nearest).center - now.center));
    }
    auto top = [&](Vec p) {
        Vec d = p - now.center;
        return origin + Point(d[0], -d[1]) * (57. / range);
    };
    cv::circle(dst, origin, 57, line, 1, aa);
    for (int i = 0; i < int(now.plates.size()); ++i) {
        const auto &p = now.plates[i];
        const auto h = p.right() * .055;
        edge(dst, origin, top(p.center), line, 1);
        edge(dst, top(p.center - h), top(p.center + h), tr->status.sources[i] < 0 ? blue : mint, 4);
    }
    dot(dst, origin, text, 3);
    if (tr->issued) {
        const auto &p = tr->issued->future.plates.at(tr->issued->nearest);
        const auto h = p.right() * .055;
        edge(dst, top(p.center - h), top(p.center + h), ink, 7);
        edge(dst, top(p.center - h), top(p.center + h), gold, 4);
    }
    auto row = [&](const std::string &key, const std::string &value, int y) {
        label(dst, key, 192, y, .43, soft);
        label(dst, value, 289, y, .51, text);
    };
    row("RANGE", fmt(cv::norm(now.center - r.view.twc), 2) + " m", 33);
    row("SPIN", fmt(now.omega, 2) + " rad/s", 67);
    row("SPEED", fmt(cv::norm(now.velocity), 2) + " m/s", 101);
    row("AGE", fmt(1000 * tr->status.age, 0) + " ms", 135);
}
} // namespace

cv::Mat draw(const Frame &frame, const Report &r) {
    cv::Mat out(1000, 1280, CV_8UC3, ink);
    label(out, "ARMOR 10", 24, 35, .70, text, 2);
    label(out, "#" + std::to_string(frame.id) + "    " + fmt(frame.t, 3) + " s", 188, 35, .52, soft);
    auto legend = [&](int x, Color c, const std::string &s) {
        cv::circle(out, {x, 29}, 5, c, -1, aa);
        label(out, s, x + 14, 35, .50, text);
    };
    legend(461, mint, "Observed");
    legend(641, blue, "Four plates");
    legend(850, text, "Center");
    legend(1001, gold, "Nearest   +" + std::to_string(r.lead_ms) + " ms");
    cv::Mat view = out(cv::Rect(0, 56, 1280, 720));
    double ratio = std::min(1280. / frame.bgr.cols, 720. / frame.bgr.rows);
    int w = std::max(1, cvRound(ratio * frame.bgr.cols)),
        h = std::max(1, cvRound(ratio * frame.bgr.rows));
    cv::Rect rect((1280 - w) / 2, (720 - h) / 2, w, h);
    cv::resize(frame.bgr, view(rect), rect.size(), 0., 0., cv::INTER_AREA);
    scene(view, {ratio, {rect.x + .5 * ratio - .5, rect.y + .5 * ratio - .5}}, r);
    const Track *tr = r.tracks.empty() ? nullptr : &r.tracks.front();
    points_pane(out, frame, r, tr);
    check_pane(out, frame, r, tr);
    state_pane(out, r, tr);
    return out;
}
} // namespace demo
