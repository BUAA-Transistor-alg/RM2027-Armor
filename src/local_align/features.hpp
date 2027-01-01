#pragma once
#include "../vision/armor.hpp"
#include <algorithm>
#include <array>
#include <cmath>
namespace local_align {
namespace detail {
static_assert(armor::kCount == 10 && armor::kNumbers.size() == 4,
              "model requires the 10-point, 4-number layout");
using P = cv::Point2d;
using V = cv::Vec3d;
using M = cv::Matx33d;
constexpr int W = 31, H = 29, D = 928;
using Features = std::array<float, D>;
using Delta = std::array<float, 6>;
struct Geometry {
    M fit;
    M inv;
    double scale;
};
// Coordinates on the nominal LED grid, normalized to the half width and height.
inline V basis(int i) {
    auto p = armor::kGrid[i];
    return {(p.x - 8.5) / 8.5, (p.y - 7.5) / 7.5, 1.};
}
inline bool geometry(const armor::Points &pts, Geometry &info) {
    M X = M::zeros(), Y = M::zeros();
    int count = 0;
    for (int i = 0; i < 10; ++i)
        if (pts[i].confidence >= .5) {
            auto z = basis(i);
            auto p = pts[i].pixel;
            X += z * z.t();
            Y += V(p.x, p.y, 1.) * z.t();
            ++count;
        }
    if (count < 4 || cv::determinant(X) < 1.e-4)
        return false;
    auto inv = X.inv(cv::DECOMP_CHOLESKY);
    M fit = Y * inv;
    auto s = std::hypot(fit(0, 1), fit(1, 1)) / 7.5;
    if (!(s >= 1.05 && s <= 3.85))
        return false;
    double a = (fit(0, 0) * fit(1, 1) - fit(0, 1) * fit(1, 0)) / (8.5 * 7.5 * s * s);
    if (!(a > .19 && a < 1.3))
        return false;
    info = {fit, inv, s};
    return true;
}
inline float light(const cv::Vec3b &p, int ch) {
    return std::max(0.f, .69f * p[ch] + .31f * p[1] - .65f * p[2 - ch]);
}
inline float sample(const cv::Mat &img, int ch, double x, double y) {
    auto a = img.ptr<cv::Vec3b>(int(y)) + int(x);
    auto b = img.ptr<cv::Vec3b>(int(y) + 1) + int(x);
    float dx = x - int(x), dy = y - int(y);
    return (1 - dy) * ((1 - dx) * light(a[0], ch) + dx * light(a[1], ch)) +
           dy * ((1 - dx) * light(b[0], ch) + dx * light(b[1], ch));
}
inline bool read(const cv::Mat &img, int number, int color, const armor::Refined &ref, Features &f,
                 Geometry &info) {
    if (!ref.used_pattern || img.type() != CV_8UC3 || color < 0 || color > 1 ||
        !geometry(ref.points, info))
        return false;
    if (!std::isfinite(ref.correlation) || !std::isfinite(ref.glyph_correlation))
        return false;
    int type =
        std::find(armor::kNumbers.begin(), armor::kNumbers.end(), number) - armor::kNumbers.begin();
    if (type == 4)
        return false;
    const M &m = info.fit;
    double s = info.scale;
    float total = 0, energy = 0;
    int ch = color == 0 ? 2 : 0;
    int k = 0;
    // Project a 31 x 29 lattice (0.7 LED pitches between samples) to the source frame.
    for (int y = 0; y < H; y++) {
        double v = (y - 14) * .7 / 7.5;
        auto p = m * V(-10.5 / 8.5, v, 1.);
        for (int x = 0; x < W; ++x, p[0] += .7 / 8.5 * m(0, 0), p[1] += .7 / 8.5 * m(1, 0)) {
            if (!(p[0] >= 0 && p[0] < img.cols - 1 && p[1] >= 0 && p[1] < img.rows - 1))
                return false;
            float a = sample(img, ch, p[0], p[1]);
            total += a;
            energy += a * a;
            f[k++] = a;
        }
    }
    float mean = total / (W * H);
    float sd = std::sqrt(std::max(0.f, energy / (W * H) - mean * mean));
    if (sd < 5)
        return false;
    for (int i = 0; i < W * H; i++)
        f[i] = (f[i] - mean) / sd;
    for (int i = 0; i < 4; ++i)
        f[k++] = type == i ? 1.f : 0.f;
    f[k++] = color;
    f[k++] = ref.correlation;
    f[k++] = ref.glyph_correlation;
    f[k++] = ref.rows;
    f[k++] = s;
    f[k++] = m(0, 0) / (8.5 * s);
    f[k++] = m(1, 0) / (8.5 * s);
    f[k++] = m(0, 1) / (7.5 * s);
    f[k++] = m(1, 1) / (7.5 * s);
    f[k++] = mean / 100;
    f[k++] = sd / 100;
    for (const auto &p : ref.points)
        f[k++] = p.confidence >= .5f ? 1.f : 0.f;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            double z = m(a, b);
            f[k++] = z - std::floor(z);
        }
    }
    return k == D;
}
} // namespace detail
} // namespace local_align
