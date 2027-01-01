#include "vision/pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
using namespace armor;

static int checks = 0;
static void require(bool ok, const std::string &name) {
    if (!ok)
        throw std::runtime_error(name);
    ++checks;
}

static Camera calibration() {
    Camera c;
    c.K = {1312., 0., 645., 0., 1310., 520., 0., 0., 1.};
    c.dist = {-.08, .2, -.001, .0002, -.2};
    c.pitch_x_mm = 6.45;
    c.pitch_y_mm = 6.4;
    c.up_cv = cv::Vec3d(0, -1, 0);
    c.sigma_px = .5;
    return c;
}
static const cv::Vec3d center(125., -41., 3150.);
static Points synth(const Camera &c, double yaw, std::vector<int> hidden = {}) {
    cv::Matx33d Y, X;
    cv::Rodrigues(cv::Vec3d(0, yaw * CV_PI / 180, 0), Y);
    cv::Rodrigues(cv::Vec3d(-15 * CV_PI / 180, 0, 0), X);
    cv::Vec3d rv;
    cv::Rodrigues(Y * X, rv);
    std::vector<cv::Point3d> obj;
    for (auto g : kGrid)
        obj.emplace_back((g.x - 8.5) * c.pitch_x_mm, (g.y - 7.5) * c.pitch_y_mm, 0.);
    std::vector<cv::Point2d> image;
    cv::projectPoints(obj, rv, center, c.K, c.dist, image);
    Points pts{};
    for (int i = 0; i < kCount; i++)
        pts[i] = {image[i], 1};
    for (int i : hidden)
        pts.at(i) = {};
    return pts;
}
static void test_solve() {
    auto cam = calibration();
    for (double yaw : {-68., -40., 0., 40., 68.}) {
        for (auto hidden : std::vector<std::vector<int>>{
                 {}, {8}, {0, 1, 8}, {2, 3, 9}, {0, 1, 2, 3, 8, 9}, {0, 3, 4, 7}}) {
            auto result = solve(synth(cam, yaw, hidden), cam);
            std::string tag = std::to_string(yaw) + " / " + std::to_string(hidden.size());
            require(!result.empty(), "no IPPE candidate " + tag);
            auto &best = result.front();
            require(cv::norm(best.t_mm - center) < .04, "translation " + tag);
            require(std::abs(std::atan2(-best.normal[0], -best.normal[2]) * 180 / CV_PI - yaw) < .005,
                    "yaw " + tag);
            require(best.ids.size() == kCount - hidden.size(), "inlier count " + tag);
        }
    }
    for (auto keep :
         std::vector<std::vector<int>>{{0, 1, 2}, {0, 3, 4, 7}, {0, 3, 4, 1}, {0, 1, 4, 5}}) {
        auto p = synth(cam, 30);
        for (int i = 0; i < kCount; i++)
            if (std::find(keep.begin(), keep.end(), i) == keep.end())
                p[i] = {};
        require(solve(p, cam).empty(), "accepted degenerate point set");
    }
    auto p = synth(cam, 44);
    p[5].pixel += cv::Point2f(13, 32);
    p[6].pixel.x = std::numeric_limits<float>::quiet_NaN();
    p[8].confidence = .18;
    auto out = solve(p, cam);
    require(!out.empty() && out[0].ids.size() == 7 && cv::norm(out[0].t_mm - center) < .04,
            "outlier rejection");
    require(solve(synth(cam, 83), cam).empty(), "foreshortening");
    auto mirrored = synth(cam, 35);
    for (auto [a, b] : std::vector<std::pair<int, int>>{{0, 3}, {1, 2}, {4, 7}, {5, 6}, {8, 9}})
        std::swap(mirrored[a], mirrored[b]);
    require(solve(mirrored, cam).empty(), "mirrored observation");
    cam.up_cv.reset();
    auto direct = solve(synth(cam, -41), cam);
    require(!direct.empty() && cv::norm(direct[0].t_mm - center) < .05, "unconstrained IPPE");
    cam.pitch_x_mm = 0;
    bool bad = false;
    try {
        cam.validate();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "invalid pitch");
}
static void test_resize() {
    cv::RNG rng(23571);
    for (auto src : {cv::Size(1280, 1080), cv::Size(1280, 720), cv::Size(10, 5), cv::Size(30, 115),
                     cv::Size(961, 541)}) {
        cv::Size net =
            src.width > 900 ? cv::Size(1024, 864) : cv::Size(src.width * 4 / 5, src.height * 4 / 5);
        auto xf = Transform::fit(src, net);
        cv::Mat original(src.height + 2, src.width + 7, CV_8UC3);
        cv::Mat padded(net.height + 5, net.width + 8, CV_8UC3, cv::Scalar::all(37));
        cv::Mat expected = padded.clone();
        auto whole = cv::Rect(1, 2, net.width, net.height);
        auto frame = original(cv::Rect(2, 1, src.width, src.height));
        for (int i = 0; i < 3; i++) {
            rng.fill(original, cv::RNG::UNIFORM, 0, 256);
            xf.render(frame, padded(whole));
            expected(whole).setTo(cv::Scalar::all(114));
            cv::resize(frame, expected(whole)(xf.image), xf.image.size(), 0, 0, cv::INTER_LINEAR);
            require(cv::norm(padded, expected, cv::NORM_INF) == 0,
                    "resize must match OpenCV to the byte");
        }
    }
}
static void test_decode() {
    auto tr = Transform::fit({1280, 720}, {1024, 864});
    require(tr.image == cv::Rect(0, 144, 1024, 576), "letterbox");
    cv::Mat img(720, 1280, CV_8UC3, cv::Scalar(0, 1, 254)), dst(864, 1024, CV_8UC3);
    tr.render(img, dst);
    require(dst.at<cv::Vec3b>(0, 100) == cv::Vec3b(114, 114, 114), "padding");
    require(dst.at<cv::Vec3b>(144, 100) == cv::Vec3b(0, 1, 254), "BGR");
    const int width = 128, height = 108, n = width * height;
    std::vector<float> a(n * kChannels), b(n / 4 * kChannels);
    std::fill_n(a.begin(), n, -50);
    std::fill_n(b.begin(), n / 4, -50);
    std::array<Plane, 2> heads{{{a.data(), width, height, 8}, {b.data(), width / 2, height / 2, 16}}};
    int i = 30 * width + 22, j = 15 * (width / 2) + 11;
    a[i] = 5;
    a[8 * n + i] = 7;
    a[10 * n + i] = 6;
    a[11 * n + i] = 1.5;
    a[12 * n + i] = -1;
    a[31 * n + i] = -8;
    a[32 * n + i] = 8;
    b[j] = 3;
    b[n / 4 + j] = -.25f;
    b[2 * n / 4 + j] = -.25f;
    b[3 * n / 4 + j] = b[4 * n / 4 + j] = std::log(.5f);
    auto dets = decode(heads, tr, {});
    require(dets.size() == 1, "NMS of overlapping levels");
    auto d = dets[0];
    require(d.color == 1 && d.number == 7 && d.number_probs[3] > .99 && d.color_probs[1] > .99,
            "separate softmax");
    require(cv::norm(d.points[0].pixel - cv::Point2f(240, 115)) < 1e-4, "point mapping");
    require(d.points[0].confidence < .01 && d.points[1].confidence > .99, "visibility mapping");
    a[i] = std::numeric_limits<float>::infinity();
    b[j] = std::numeric_limits<float>::quiet_NaN();
    require(decode(heads, tr, {}).empty(), "bad logits");
}
static void test_refine() {
    for (int color = 0; color <= 1; color++) {
        cv::Mat image = cv::Mat::zeros(140, 160, CV_8UC3);
        cv::Scalar tint = color ? cv::Scalar(255, 120, 25) : cv::Scalar(25, 120, 255);
        for (int y : {24, 114})
            cv::line(image, {35, y}, {125, y}, tint, 3, cv::LINE_AA);
        cv::line(image, {29, 30}, {29, 108}, tint, 3, cv::LINE_AA);
        Detection d;
        d.color = color;
        d.box = {25, 21, 108, 96};
        for (int i = 0; i < kCount; i++)
            d.points[i] = {kGrid[i] * 6. + cv::Point2d(29, 25.2), 1};
        d.points[2].confidence = 0;
        auto ref = refine(image, d);
        require(ref.rows == 2, "line refinement");
        require(ref.points[2].confidence == 0, "re-enabled invisible point");
        require(ref.points[8].confidence >= .5 && ref.points[9].confidence == 0, "side support");
        require(std::abs(ref.points[4].pixel.y - 24) < .25, "line center");
        require(std::abs(ref.points[4].pixel.x - d.points[4].pixel.x) < .01, "tangent motion");
        image.setTo(cv::Scalar::all(0));
        for (auto &p : refine(image, d).points)
            require(p.confidence < .5, "black ROI");
    }
}
int main() try {
    cv::setNumThreads(1);
    test_resize();
    test_decode();
    test_solve();
    test_refine();
    std::cout << checks << " checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Failure after " << checks << " checks: " << e.what() << "\n";
    return 1;
}
