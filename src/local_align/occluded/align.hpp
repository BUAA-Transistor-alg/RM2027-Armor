#pragma once
#include "../../local_align/align.hpp"
#include "weights.hpp"

namespace refinenext {
namespace detail {
using local_align::detail::basis;
using local_align::detail::Delta;
using local_align::detail::dense;
using local_align::detail::Features;
using local_align::detail::Geometry;
using local_align::detail::read;
using P = cv::Point2d;

inline Delta predict(const Features &x) {
    std::array<float, 144> a;
    std::array<float, 80> b;
    std::array<float, 48> c;
    Delta d;
    dense(x, weights::w0, weights::b0, a, true);
    dense(a, weights::w1, weights::b1, b, true);
    dense(b, weights::w2, weights::b2, c, true);
    dense(c, weights::w3, weights::b3, d, false);
    auto base = local_align::detail::predict(x);
    // Slightly favor the original regression along the two scale axes.
    constexpr Delta mix{.54f, .5f, .5f, .5f, .58f, .5f};
    for (size_t i = 0; i < d.size(); ++i)
        d[i] += mix[i] * (base[i] - d[i]);
    return d;
}

// Cap the whole affine displacement field with a single factor. Clipping the
// corners independently would distort the pattern, especially at oblique views.
inline bool shift(const cv::Size size, double pitch, const Delta &d, armor::Points &pts, double cap,
                  double gain, double &radius) {
    std::array<P, 10> off{};
    double largest = 0;
    for (int i = 0; i < 10; ++i)
        if (pts[i].confidence >= .5f) {
            auto z = basis(i);
            off[i] = P(d[0] * z[0] + d[1] * z[1] + d[2], d[3] * z[0] + d[4] * z[1] + d[5]);
            largest = std::max(largest, off[i].dot(off[i]));
        }
    radius = std::sqrt(largest);
    double step = pitch * gain * (radius > cap ? cap / radius : 1.);
    auto proposal = pts;
    for (int i = 0; i < 10; ++i)
        if (pts[i].confidence >= .5f) {
            auto q = P(pts[i].pixel) + off[i] * step;
            if (!(q.x >= 0 && q.x < size.width && q.y >= 0 && q.y < size.height))
                return false;
            proposal[i].pixel = q;
        }
    pts = proposal;
    return true;
}

} // namespace detail

// Blend the two regressors on one sample grid. Revisit the pixels only after a large correction.
inline bool apply(const cv::Mat &bgr, const armor::Detection &det, armor::Refined &ref) {
    using namespace detail;
    Geometry geo;
    Features x;
    if (!read(bgr, det.number, det.color, ref, x, geo))
        return false;
    auto next = ref;
    double first = 0, second = 0;
    if (!shift(bgr.size(), geo.scale, predict(x), next.points, 2.25, 1., first))
        return false;
    if (first >= .4 && read(bgr, det.number, det.color, next, x, geo)) {
        auto q = predict(x);
        // A strong fit of both horizontal rails already anchors the height.
        if (ref.rows >= 2) {
            q[4] *= .18f;
            q[5] *= .5f;
        }
        shift(bgr.size(), geo.scale, q, next.points, 1., .75, second);
    }
    ref.points = next.points;
    return true;
}
} // namespace refinenext
