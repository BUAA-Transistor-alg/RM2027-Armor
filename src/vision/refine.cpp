#include "../local_digit/robust/robust.hpp"
#include "armor.hpp"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) &&         \
    !defined(ARMOR10_DISABLE_AVX2)
#include <immintrin.h>
#define ARMOR10_NORMAL_AVX2
#endif
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace armor {
namespace {
using P = cv::Point2d;
using H33 = cv::Matx33d;
using V3 = cv::Vec3d;

// Work in a local ROI only after full-frame inference.
cv::Mat1f response(const cv::Mat &roi, int color) {
    cv::Mat1f diff(roi.size()), base(roi.size()), bg;
    for (int y = 0; y < roi.rows; y++) {
        auto *row = roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < roi.cols; x++) {
            auto p = row[x];
            diff(y, x) = std::max(0, p[color ? 0 : 2] - p[color ? 2 : 0]);
        }
    }
    cv::blur(diff, base, {5, 5});
    for (int y = 0; y < roi.rows; y++) {
        auto *row = roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < roi.cols; x++) {
            auto p = row[x];
            float a = p[color ? 0 : 2], g = p[1];
            float m = std::min(1.f, base(y, x) / 65);
            base(y, x) = std::max(0.f, .24f * diff(y, x) + .47f * m * (a + g) + .06f * (a - g));
        }
    }
    int k = std::max(5, (roi.rows / 21) | 1);
    cv::erode(base, bg, cv::getStructuringElement(cv::MORPH_RECT, {k, k}));
    cv::addWeighted(base, 1., bg, -.7, 0., base);
    return base;
}
double sample(const cv::Mat1f &a, P p) {
    if (!(p.x >= 0 && p.y >= 0 && p.x < a.cols - 1 && p.y < a.rows - 1))
        return 0;
    int i = int(p.x), j = int(p.y);
    double u = p.x - i, v = p.y - j;
    return ((1 - u) * a(j, i) + u * a(j, i + 1)) * (1 - v) +
           ((1 - u) * a(j + 1, i) + u * a(j + 1, i + 1)) * v;
}
P project(const H33 &H, P p) {
    auto v = H * V3(p.x, p.y, 1);
    return {v[0] / v[2], v[1] / v[2]};
}
std::optional<H33> fit(const Points &pts, float cut) {
    H33 A = H33::zeros(), B = H33::zeros();
    int count = 0;
    for (int i = 0; i < kCount; i++)
        if (pts[i].confidence >= cut) {
            auto g = kGrid[i];
            auto p = pts[i].pixel;
            V3 v(g.x, g.y, 1);
            A += v * v.t();
            B += V3(p.x, p.y, 1) * v.t();
            ++count;
        }
    if (count < 4 || cv::determinant(A) < 1.e-6)
        return {};
    auto M = B * A.inv(cv::DECOMP_CHOLESKY);
    P dx(M(0, 0), M(1, 0)), dy(M(0, 1), M(1, 1));
    if (!(cv::norm(dy) >= .80 && dx.cross(dy) > .13 * dy.dot(dy) && dx.cross(dy) < 1.6 * dy.dot(dy)))
        return {};
    return M;
}

// All digit bitmaps use grid origin (3,2) in the LED coordinate system.
constexpr unsigned short digits[4][12] = {
    {0xe0, 0xf0, 0xf8, 0xfc, 0xec, 0xe0, 0xe0, 0xe0, 0xe0, 0xe0, 0xe0, 0xe0},
    {0x1f8, 0x3fc, 0x30c, 0x300, 0x300, 0x1f0, 0x1f0, 0x300, 0x300, 0x30c, 0x3fc, 0x1f8},
    {0x300, 0x380, 0x3c0, 0x3e0, 0x3b0, 0x398, 0x38c, 0x386, 0x7fe, 0x7fe, 0x380, 0x380},
    {0x3fc, 0x3fc, 0x3fc, 0x380, 0x380, 0x380, 0x380, 0x380, 0x380, 0x380, 0x380, 0x380}};
struct Pattern {
    static constexpr int W = 43, H = 39;
    cv::Mat1f plain, centered, deriv;
    double energy;
    std::array<float, W * H> importance{};
    explicit Pattern(int type, double sx = 0, double sy = 0) : plain(H, W), deriv(H * W, 8) {
        cv::Mat1f image(19 * 12 + 1, 21 * 12 + 1, 0.f);
        std::vector<cv::Point> outline;
        for (auto p :
             std::array<P, 8>{{{1, 0}, {16, 0}, {17, 1}, {17, 14}, {16, 15}, {1, 15}, {0, 14}, {0, 1}}})
            outline.push_back((p + P(2, 2)) * 12.);
        cv::polylines(image, outline, true, .54, 4);
        auto spot = [&](double x, double y, int r = 3, double value = .93) {
            cv::circle(image, cv::Point((x + 2) * 12, (y + 2) * 12), r, value, -1);
        };
        for (int x = 1; x <= 16; x++) {
            spot(x, 0);
            spot(x, 15);
        }
        for (int y = 1; y <= 14; y++) {
            spot(0, y);
            spot(17, y);
        }
        for (double x : {.5, 16.5})
            for (double y : {.5, 14.5})
                spot(x, y);
        for (int j = 0; j < 12; j++)
            for (int i = 0; i < 12; i++)
                if ((digits[type][j] >> i) & 1)
                    spot(i + 3, j + 2, 4, 1);
        cv::GaussianBlur(image, image, {}, 12 * std::hypot(.29, .32));
        for (int j = 0; j < H; j++)
            for (int i = 0; i < W; i++)
                plain(j, i) = image(j * 6, i * 6);
        if (sx > 0 && sy > 0)
            cv::GaussianBlur(plain, plain, {}, sx, sy);
        centered = plain - cv::mean(plain)[0];
        energy = centered.dot(centered);
        cv::Mat1f du, dv;
        cv::Sobel(plain, du, -1, 1, 0, 3, .25);
        cv::Sobel(plain, dv, -1, 0, 1, 3, .25);
        for (int j = 0; j < H; j++)
            for (int i = 0; i < W; i++) {
                float x = (.5f * i - 10.5f) / 8, y = (.5f * j - 9.5f) / 8;
                float a = du(j, i), b = dv(j, i), w = a * x + b * y;
                importance[j * W + i] = (i > 8 && i < 34 && j > 6 && j < 32) ? 1.45f : 1.f;
                float *p = deriv.ptr<float>(j * W + i);
                p[0] = a * x;
                p[1] = a * y;
                p[2] = a;
                p[3] = b * x;
                p[4] = b * y;
                p[5] = b;
                p[6] = -w * x;
                p[7] = -w * y;
            }
    }
    // A narrow plate can be several pitches off along its horizontal axis.
    // Search a small warp grid over the digit and rails in original pixels, then
    // refine the selected initialization. The digit interior is more reliable
    // than either vertical edge under self-occlusion.
    double coarse(const cv::Mat1f &light, H33 &M) const {
        P dx(M(0, 0), M(1, 0)), dy(M(0, 1), M(1, 1));

        P center = project(M, {8.5, 7.5});
        auto corr = [&](P c, P u, P v) {
            double sw = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
            for (int j = 0; j <= 15; j++) {
                P pt = c + v * (j - 7.5) - u * 8.5;
                for (int i = 0; i < 18; i++, pt += u) {
                    double a = sample(light, pt);
                    double b = plain(2 * j + 4, 2 * i + 4);
                    double w = i <= 1 || i >= 16 ? .32 : 1.;
                    sa += w * a;
                    sb += w * b;
                    sw += w;
                    saa += w * a * a;
                    sbb += w * b * b;
                    sab += w * a * b;
                }
            }
            double va = saa - sa * sa / sw, vb = sbb - sb * sb / sw;
            return va > sw * 16 ? (sab - sa * sb / sw) / std::sqrt(va * vb) : 0.;
        };
        double best = corr(center, dx, dy);
        if (best > .64)
            return best;
        P origin = center, u = dx, v = dy;
        // If a row was found far away from the first estimate, search the vertical scale as well.
        if (best < .60) {
            for (int h = -4; h <= 2; h++)
                for (int cy = -3; cy <= 3; cy++) {
                    P dv = dy * (1 + .045 * h);
                    P dc = center + dy * (cy * .42);
                    double q = corr(dc, dx, dv) - .0025 * (h * h + cy * cy);
                    if (q > best) {
                        best = q;
                        origin = dc;
                        v = dv;
                    }
                }
        }
        P base = origin;
        dy = v;
        for (int a = -3; a <= 3; a++)
            for (int b = -2; b <= 2; b++) {
                P dc = base + dx * (a * .72);
                P du = dx * (1 + .095 * b);
                double q = corr(dc, du, dy) - .004 * (a * a + b * b);
                if (q > best) {
                    best = q;
                    origin = dc;
                    u = du;
                }
            }
        base = origin;
        for (int c = -2; c <= 2; c++)
            for (int d = -1; d <= 1; d++) {
                P dv = dy + dx * (c * .105);
                P dc = base + dy * (d * .4);
                double q = corr(dc, u, dv) - .007 * (c * c + d * d);
                if (q > best) {
                    best = q;
                    v = dv;
                    origin = dc;
                }
            }
        P corner = origin - u * 8.5 - v * 7.5;
        M = H33(u.x, v.x, corner.x, u.y, v.y, corner.y, 0, 0, 1);
        return best;
    }
    // Verify the interior independently from the bright frame. The reference
    // spans u = 2.5..14.5, v = 1.5..13.5, at half-grid spacing.
    double glyph(const cv::Mat1f &light, const H33 &F) const {
        double a = 0, b = 0, aa = 0, ab = 0, bb = 0;
        constexpr double count = 25 * 25;
        for (int j = 7; j <= 31; ++j) {
            for (int i = 9; i <= 33; ++i) {
                double x = sample(light, project(F, {i * .5 - 2, j * .5 - 2}));
                double y = plain(j, i);
                a += x;
                b += y;
                aa += x * x;
                ab += x * y;
                bb += y * y;
            }
        }
        double va = aa - a * a / count, vb = bb - b * b / count;
        if (!(va > 16 * count && vb > 1.e-6))
            return 0;
        return (ab - a * b / count) / std::sqrt(va * vb);
    }
#ifdef ARMOR10_NORMAL_AVX2
    // Accumulate one normal-equation row per register. SIMD lanes denote
    // coordinates, never pixels. Preserve the scalar order of additions.
    template <int N>
    __attribute__((target("avx2"))) void equations(const cv::Mat1f &rect, float scale, bool compressed,
                                                   float edge, cv::Matx<float, 8, 8> &A,
                                                   cv::Vec<float, 8> &b) const {
        static_assert(N == 6 || N == 8);
        __m256 rows[N], rhs = _mm256_setzero_ps();
        for (auto &row : rows)
            row = rhs;
        constexpr int count = W * H;
        alignas(32) float rs[count], qs[count];
        // Compute weights eight pixels at a time. Start with the prefix that
        // does not divide into vectors so the final pixel is never over-read.
        for (int k = 0; k < count % 8; ++k) {
            const float r = rect.ptr<float>()[k] * scale - centered.ptr<float>()[k];
            rs[k] = r;
            qs[k] = importance[k] / std::sqrt(1 + 25 * r * r);
        }
        for (int k = count % 8; k < count; k += 8) {
            const auto x = _mm256_loadu_ps(rect.ptr<float>() + k);
            const auto y = _mm256_loadu_ps(centered.ptr<float>() + k);
            const auto r = _mm256_sub_ps(_mm256_mul_ps(x, _mm256_set1_ps(scale)), y);
            const auto a = _mm256_mul_ps(_mm256_set1_ps(25.f), r);
            const auto d = _mm256_add_ps(_mm256_set1_ps(1.f), _mm256_mul_ps(a, r));
            const auto q = _mm256_div_ps(_mm256_loadu_ps(importance.data() + k), _mm256_sqrt_ps(d));
            _mm256_storeu_ps(rs + k, r);
            _mm256_storeu_ps(qs + k, q);
        }
        for (int j = 0; j < H; ++j) {
            for (int i = 0; i < W; ++i) {
                const float r = rs[j * W + i];
                float q = qs[j * W + i];
                if (compressed && (i < 9 || i >= 34))
                    q *= edge;
                const float *ptr = deriv.ptr<float>(j * W + i);
                const auto J = _mm256_loadu_ps(ptr);
                const auto z = _mm256_mul_ps(J, _mm256_set1_ps(q));
                rhs = _mm256_sub_ps(rhs, _mm256_mul_ps(z, _mm256_set1_ps(r)));
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                for (int l = 0; l < N; ++l) {
                    const auto w = _mm256_permutevar8x32_ps(z, _mm256_set1_epi32(l));
                    rows[l] = _mm256_add_ps(rows[l], _mm256_mul_ps(w, J));
                }
            }
        }
        _mm256_storeu_ps(b.val, rhs);
        for (int l = 0; l < N; ++l)
            _mm256_storeu_ps(A.val + 8 * l, rows[l]);
        // The affine solve has no perspective terms.
        if constexpr (N == 6)
            b[6] = b[7] = 0.f;
    }
#endif
    // Small, regularized inverse-compositional update in grid units.
    double align(const cv::Mat1f &light, H33 &M) const {
        const double pitch = std::hypot(M(0, 1), M(1, 1));
        const double sx = std::hypot(M(0, 0), M(1, 0));
        bool compressed = sx / pitch < .72;
        const H33 T(1, 0, 8.5, 0, 1, 7.5, 0, 0, 1), U(1, 0, -8.5, 0, 1, -7.5, 0, 0, 1);
        const H33 S(.5, 0, -2, 0, .5, -2, 0, 0, 1);
        cv::Mat1f rect;
        double cor = 0;
        // Retain the last affine estimate in case a missing strip drives the
        // perspective terms beyond the small-field range.
        H33 affine = M;
        double affine_corr = 0;
        for (int step = 0; step <= 10; step++) {
            cv::warpPerspective(light, rect, M * S, {W, H}, cv::WARP_INVERSE_MAP | cv::INTER_LINEAR);
            cv::GaussianBlur(rect, rect, {5, 5}, .64);
            rect -= cv::mean(rect)[0];
            double e = rect.dot(rect);
            if (e < 1e-6)
                return 0;
            cor = rect.dot(centered) / std::sqrt(energy * e);
            if (step == 6) {
                affine = M;
                affine_corr = cor;
            }
            if (!(cor > .18) || step == 10)
                break;
            float scale = std::sqrt(energy / e);
            int n = (step < 6 || sx < 1.3) ? 6 : 8;
            cv::Matx<float, 8, 8> A = cv::Matx<float, 8, 8>::zeros();
            cv::Vec<float, 8> b = cv::Vec<float, 8>::all(0);
#ifdef ARMOR10_NORMAL_AVX2
            if (rect.isContinuous() && centered.isContinuous() && __builtin_cpu_supports("avx2")) {
                const float edge = sx < 1.15 ? .36f : .72f;
                if (n == 6)
                    equations<6>(rect, scale, compressed, edge, A, b);
                else
                    equations<8>(rect, scale, compressed, edge, A, b);
            } else
#endif
            {
                for (int j = 0; j < H; j++)
                    for (int i = 0; i < W; i++) {
                        float r = rect(j, i) * scale - centered(j, i);
                        float q = importance[j * W + i] / std::sqrt(1 + 25 * r * r);
                        if (compressed && (i < 9 || i >= 34))
                            q *= (sx < 1.15 ? .36f : .72f);
                        auto J = deriv.ptr<float>(j * W + i);
                        for (int l = 0; l < n; l++) {
                            float z = q * J[l];
                            b[l] -= z * r;
                            for (int k = 0; k <= l; k++)
                                A(l, k) += z * J[k];
                        }
                    }
            }
            for (int l = 0; l < 8; l++) {
                A(l, l) += l >= 6 ? 1.78f : (l % 3 == 2 ? .014f : .031f);
                for (int k = 0; k < l; k++)
                    A(k, l) = A(l, k);
            }
            auto d = A.solve(b, cv::DECOMP_CHOLESKY);
            double len = cv::norm(d);
            if (len < .008) {
                if (n == 8 || sx < 1.3)
                    break;
                step = 5;
                continue;
            }
            d *= std::min(.86, .72 / len);
            H33 B(1 + d[0] / 8, d[1] / 8, d[2], d[3] / 8, 1 + d[4] / 8, d[5], d[6] / 64, d[7] / 64, 1);
            M = M * T * B * U;
            if (std::abs(M(2, 2)) < 1e-6)
                return 0;
            M *= 1 / M(2, 2);
        }
        if (affine_corr > 0 && (std::abs(M(2, 0)) >= .0055 || std::abs(M(2, 1)) >= .0055)) {
            M = affine;
            return affine_corr;
        }
        return cor;
    }
};
const Pattern &pattern(int idx) {
    static const std::array<Pattern, 4> patterns{Pattern(0), Pattern(1), Pattern(2), Pattern(3)};
    return patterns.at(idx);
}
// Estimate a common normal displacement before searching individual profiles.
// Rotation or cropping of a side edge does not change the physical u of a retained point.
bool line(const cv::Mat1f &light, const H33 &M, Points &pts, double v, float cut) {
    P dx(M(0, 0), M(1, 0)), dy(M(0, 1), M(1, 1));
    P n = P(-dx.y, dx.x) / cv::norm(dx);
    double pitch = n.dot(dy);
    if (pitch < .88 || cv::norm(dx) < .28)
        return false;
    constexpr int N = 29, L = 24;
    double profiles[N][2 * L + 1], pooled[2 * L + 1]{};
    double radius = std::clamp(3.1 * pitch, 6., 8.5);
    double step = radius / L;
    for (int i = 0; i < N; i++) {
        double u = 2 + i * 13. / (N - 1);
        P c = project(M, {u, v});
        for (int j = 0; j <= 2 * L; j++) {
            double z = sample(light, c + n * ((j - L) * step));
            profiles[i][j] = z;
            pooled[j] += std::min(z, 140.) / N;
        }
    }
    int peak = L;
    double merit = 0;
    for (int j = 2; j <= 2 * L - 2; j++) {
        double z = pooled[j];
        double a = (j - L) * step / std::max(pitch, 1.5);
        double contrast = z - .5 * (pooled[std::max(0, j - 6)] + pooled[std::min(2 * L, j + 6)]);
        double score = pitch > 2.95 ? z / (1 + .09 * a * a) : (z + .65 * contrast) / (1 + .045 * a * a);
        if (score > merit) {
            merit = score;
            peak = j;
        }
    }
    if (merit < 10)
        return false;
    double eps = std::clamp(.9 * pitch, 1.3, 3.5);
    int half = std::clamp(int(std::round(eps / step)), 4, L);
    std::vector<P> valid;
    for (int i = 0; i < N; i++) {
        const double *s = profiles[i];
        int center = peak;
        int search = std::max(2, half / 2);
        for (int j = std::max(1, peak - search); j <= std::min(2 * L - 1, peak + search); j++)
            if (s[j] > s[center])
                center = j;
        int lo = std::max(0, center - half), hi = std::min(2 * L, center + half);
        if (s[center] < 13 || s[center] - .5 * (s[lo] + s[hi]) < 10)
            continue;
        double bg = .85 * std::min(s[lo], s[hi]) + .15 * s[center], sw = 0, sz = 0;
        for (int j = lo; j <= hi; j++) {
            double w = std::max(0., s[j] - bg);
            sw += w;
            sz += w * (j - L) * step;
        }
        if (sw > 0 && std::abs(sz / sw - (peak - L) * step) < .8 * eps)
            valid.emplace_back(2 + i * 13. / (N - 1), sz / sw);
    }
    double slope = 0, offset = 0;
    for (int k = 0; k < 3; k++) {
        if (valid.size() < 8 || valid.back().x - valid.front().x < 4.75)
            return false;
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (auto p : valid) {
            sx += p.x;
            sy += p.y;
            sxx += p.x * p.x;
            sxy += p.x * p.y;
        }
        slope = (sxy * valid.size() - sx * sy) / (sxx * valid.size() - sx * sx);
        offset = (sy - slope * sx) / valid.size();
        valid.erase(std::remove_if(valid.begin(), valid.end(),
                                   [&](P p) {
                                       return std::abs(p.y - slope * p.x - offset) >
                                              std::max(.35, .19 * pitch);
                                   }),
                    valid.end());
    }
    if (valid.size() < 8 || valid.back().x - valid.front().x < 4.75 ||
        std::abs(slope) > .32 * cv::norm(dx))
        return false;
    Points next = pts;
    int used = 0;
    for (int i = 0; i < 8; i++)
        if (kGrid[i].y == v && pts[i].confidence >= cut) {
            double move = (project(M, kGrid[i]) - P(pts[i].pixel)).dot(n) + slope * kGrid[i].x + offset;
            if (std::abs(move) > radius + .35 * pitch)
                return false;
            next[i].pixel = P(pts[i].pixel) + n * move;
            ++used;
        }
    if (used < 2)
        return false;
    pts = next;
    return true;
}

void check_support(const cv::Mat1f &light, const H33 &M, Points &pts, float cut) {
    P dx(M(0, 0), M(1, 0)), dy(M(0, 1), M(1, 1));
    double quality[kCount]{};
    std::vector<double> values;
    for (int i = 0; i < kCount; i++)
        if (pts[i].confidence >= cut) {
            P along = i < 8 ? dx : dy, across = i < 8 ? dy : dx * 1.35;
            std::vector<double> scores;
            int steps = i < 8 ? 2 : 7;
            for (int j = -steps; j <= steps; j++) {
                P p = P(pts[i].pixel) + along * (j * (i < 8 ? .16 : .4));
                double top = std::max({sample(light, p), sample(light, p + across * .23),
                                       sample(light, p - across * .23)});
                scores.push_back(
                    top - .5 * (sample(light, p + across * 1.15) + sample(light, p - across * 1.15)));
            }
            std::nth_element(scores.begin(), scores.begin() + steps, scores.end());
            quality[i] = scores[steps];
            values.push_back(quality[i]);
        }
    if (values.empty())
        return;
    std::sort(values.begin(), values.end());
    double limit = std::max(10., .20 * values[size_t(.65 * (values.size() - 1))]);
    for (int i = 0; i < kCount; i++)
        if (pts[i].confidence >= cut && quality[i] < limit)
            pts[i].confidence = 0;
}
} // namespace

Refined refine(const cv::Mat &bgr, const Detection &d, float cut) {
    if (bgr.empty() || bgr.type() != CV_8UC3 || !(cut > 0 && cut <= 1))
        throw std::invalid_argument("invalid refinement input");
    Refined result{d.points};
    auto &pts = result.points;
    for (auto &p : pts)
        if (!(p.pixel.x >= 0 && p.pixel.x < bgr.cols && p.pixel.y >= 0 && p.pixel.y < bgr.rows &&
              std::isfinite(p.confidence)))
            p.confidence = 0;
    double pad = std::max(d.box.width, d.box.height) * .36 + 3;
    if (!(pad >= 4 && pad < bgr.rows && d.box.x >= -bgr.cols && d.box.x < bgr.cols &&
          d.box.y >= -bgr.rows && d.box.y < bgr.rows))
        return result;
    cv::Rect area(cvFloor(d.box.x - pad), cvFloor(d.box.y - pad), cvCeil(d.box.width + 2 * pad),
                  cvCeil(d.box.height + 2 * pad));
    area &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (area.width < 8 || area.height < 8)
        return result;
    auto global = fit(pts, cut);
    if (!global)
        return result;
    cv::Point2f shift(area.tl());
    for (auto &p : pts)
        p.pixel -= shift;
    auto M = *global;
    M(0, 2) -= shift.x;
    M(1, 2) -= shift.y;
    auto light = response(bgr(area), d.color);
    for (double v : {0., 15.})
        result.rows += line(light, M, pts, v, cut);
    auto init = fit(pts, cut);
    auto it = std::find(kNumbers.begin(), kNumbers.end(), d.number);
    if (init && it != kNumbers.end() && d.number_probs[it - kNumbers.begin()] >= .50f) {
        H33 F = *init;
        double pitch = std::hypot(F(0, 1), F(1, 1));
        if (pitch >= 1.05) {
            const auto &tmpl = pattern(int(it - kNumbers.begin()));
            double ratio = std::hypot(F(0, 0), F(1, 0)) / pitch;
            bool narrow = ratio < .84 || pitch < 1.55 || result.rows < 2;
            if (ratio < .68 || result.rows < 2 || pitch < 1.55)
                tmpl.coarse(light, F);
            double corr = tmpl.align(light, F);
            bool good = corr >= (narrow ? .40 : .50) && std::abs(F(2, 0)) < .0055 &&
                        std::abs(F(2, 1)) < .0055 && cv::determinant(F) > 0;
            // A cropped rail may bias the network's tangential position by several LEDs.
            // Accept a wider correction only when the interior also agrees independently.
            double max_move = 0;
            Points proposed = pts;
            for (int i = 0; i < kCount && good; i++)
                if (pts[i].confidence >= cut) {
                    auto q = project(F, kGrid[i]);
                    max_move = std::max(max_move, cv::norm(q - P(pts[i].pixel)));
                    good = q.x >= 0 && q.y >= 0 && q.x < area.width && q.y < area.height &&
                           max_move <= 4.0 * pitch;
                    proposed[i].pixel = q;
                }
            const bool wide = max_move > (narrow ? 3.0 : 1.6) * pitch;
            if (wide && (d.score < .82f || corr < .48))
                good = false;
            double glyph = good ? tmpl.glyph(light, F) : 0;
            if (good && (!wide || glyph >= .70)) {
                result.used_pattern = true;
                result.wider_search = wide;
                result.correlation = corr;
                result.glyph_correlation = glyph;
                pts = proposed;
                M = F;
            }
        }
    }
    check_support(light, M, pts, cut);
    for (auto &p : pts)
        p.pixel += shift;
    return result;
}

// For rejected boxes only, try wider point spread functions starting at the
// network estimate. Do not use the potentially biased first-stage row fit.
namespace {
const Pattern &retry_template(int idx, int level) {
    static const std::array<Pattern, 4> mild{Pattern(0, 1.4, 1.2), Pattern(1, 1.4, 1.2),
                                             Pattern(2, 1.4, 1.2), Pattern(3, 1.4, 1.2)};
    static const std::array<Pattern, 4> broad{Pattern(0, 1.8, 2.0), Pattern(1, 1.8, 2.0),
                                              Pattern(2, 1.8, 2.0), Pattern(3, 1.8, 2.0)};
    return level == 0 ? mild.at(idx) : level == 1 ? broad.at(idx) : pattern(idx);
}
} // namespace

bool retry_rejected(const cv::Mat &bgr, const Detection &d, const Camera &camera, Refined &result,
                    float &glyph_score, std::vector<Pose> &poses, int attempts, float min_glyph_score) {
    constexpr float cut = .50f;
    if (!(d.score >= .50f && d.box.width > 0 && d.box.height > 0 && d.box.width < bgr.cols &&
          d.box.height < bgr.rows && d.box.x > -bgr.cols && d.box.y > -bgr.rows && d.box.x < bgr.cols &&
          d.box.y < bgr.rows))
        return false;
    auto valid = d.points;
    for (auto &p : valid)
        if (!(p.pixel.x >= 0 && p.pixel.x < bgr.cols && p.pixel.y >= 0 && p.pixel.y < bgr.rows &&
              std::isfinite(p.confidence)))
            p.confidence = 0;
    auto initial = fit(valid, cut);
    auto it = std::find(kNumbers.begin(), kNumbers.end(), d.number);
    if (!initial || it == kNumbers.end())
        return false;
    const int type = static_cast<int>(it - kNumbers.begin());
    const double pitch = std::hypot((*initial)(0, 1), (*initial)(1, 1));
    if (pitch < 1.0)
        return false;
    cv::Rect area(d.box);
    const int pad = int(std::max(area.width, area.height) * .40 + 6.);
    area += cv::Point(-pad, -pad);
    area += cv::Size(2 * pad, 2 * pad);
    area &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (area.width < 10 || area.height < 10)
        return false;
    const auto light = response(bgr(area), d.color);
    auto M = *initial;
    M(0, 2) -= area.x;
    M(1, 2) -= area.y;
    for (int k = 0; k < std::min(attempts, 3); ++k) {
        const auto &tmpl = retry_template(type, k);
        auto F = M;
        if (k != 1)
            tmpl.coarse(light, F);
        const double corr = tmpl.align(light, F);
        if (!(corr >= .43 && std::abs(F(2, 0)) <= .0055 && std::abs(F(2, 1)) <= .0055 &&
              cv::determinant(F) > 0))
            continue;
        const double glyph = tmpl.glyph(light, F);
        if (!(glyph >= .50))
            continue;
        Refined r{valid, corr, true, 0, glyph};
        double move = 0;
        bool fits = true;
        for (int i = 0; i < kCount; ++i) {
            auto &p = r.points[i];
            p.pixel -= cv::Point2f(area.tl());
            if (p.confidence < cut)
                continue;
            auto q = project(F, kGrid[i]);
            if (!(q.x >= 0 && q.y >= 0 && q.x < area.width && q.y < area.height)) {
                fits = false;
                break;
            }
            move = std::max(move, cv::norm(q - P(p.pixel)));
            p.pixel = q;
        }
        if (!fits || move > 4. * pitch)
            continue;
        r.wider_search = move > 1.6 * pitch;
        check_support(light, F, r.points, cut);
        int count = 0;
        for (auto &p : r.points) {
            p.pixel += cv::Point2f(area.tl());
            count += p.confidence >= cut;
        }
        if (count < 5)
            continue;
        auto fitted = fit(r.points, cut);
        if (!fitted || std::hypot((*fitted)(0, 1), (*fitted)(1, 1)) < 1.10)
            continue;
        const float score = armor_robust::score(bgr, d, r);
        if (!(score >= std::max(.90f, min_glyph_score)))
            continue;
        auto solutions = solve(r.points, camera);
        if (solutions.empty() || !(solutions.front().score <= 8.))
            continue;
        result = std::move(r);
        glyph_score = score;
        poses = std::move(solutions);
        return true;
    }
    return false;
}
} // namespace armor
