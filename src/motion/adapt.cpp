#include "internal.hpp"
#include "weights.hpp"
namespace armor::motion::detail {
namespace {
constexpr std::array<double, 12> lags{0., .05, .10, .15, .225, .30, .40, .525, .70, .95, 1.25, 1.65};
using Input = Eigen::Matrix<float, 26, 1>;

template <int Out, int In>
Eigen::Matrix<float, Out, 1> dense(const Eigen::Matrix<float, In, 1> &x, const float (&w)[Out * In],
                                   const float (&b)[Out]) {
    using Weight = Eigen::Matrix<float, Out, In, Eigen::RowMajor>;
    return Eigen::Map<const Weight>(w) * x + Eigen::Map<const Eigen::Matrix<float, Out, 1>>(b);
}
template <int n> Eigen::Matrix<float, n, 1> silu(const Eigen::Matrix<float, n, 1> &x) {
    return (x.array() / (1.f + (-x.array()).exp())).matrix();
}
V3 transform(const Input &x) {
    using namespace weights;
    auto a = silu(dense(x, W0, B0));
    auto b = silu(dense(a, W1, B1));
    return dense(b, W2, B2).cast<double>();
}

V3 residual(Input x) {
    x = x.cwiseMax(-5.f).cwiseMin(5.f);
    V3 p = transform(x);
    x.head<19>() *= -1.f;
    return .5 * (p - transform(x));
}
struct Record {
    V3 p, v;
    double n;
};
} // namespace

// 在最新观测的固定水平方向上重采样过去的世界坐标，避免将相机自身转动当作目标运动。
V4 adapt_vehicle(Curve &c, const std::deque<History> &seq, const V3 &line) {
    const double span = seq.back().t - seq.front().t;
    const double dist = line.head<2>().norm();
    if (span < .20 || dist < .01)
        return c.v;
    M3 axes;
    axes << line.y() / dist, -line.x() / dist, 0, line.x() / dist, line.y() / dist, 0, 0, 0, .22;
    std::array<Record, lags.size()> data;
    auto sample = [&](const V4 &v) -> V3 { return axes * V3(v[0], v[1], v[3]); };
    auto j = seq.size() - 1;
    for (size_t k = 0; k < lags.size(); ++k) {
        const double t = seq.back().t - lags[k];
        while (j > 1 && seq[j - 1].t > t)
            --j;
        const History &a = seq[j - 1], &b = seq[j];
        const double f = std::clamp((t - a.t) / (b.t - a.t), 0., 1.);
        data[k] = {sample(a.state + f * (b.state - a.state)),
                   sample(a.velocity + f * (b.velocity - a.velocity)),
                   a.matches + f * (b.matches - a.matches)};
    }
    const V3 ref = (data[0].p - data[3].p) / .15;
    V3 primary, quad, cubic;
    for (int k = 0; k < 3; k++) {
        Input x = Input::Zero();
        x[0] = float(ref[k]);
        for (int i = 1; i < 12; i++)
            x[i] = float(3. * ((data[i - 1].p[k] - data[i].p[k]) / (lags[i] - lags[i - 1]) - ref[k]));
        for (int i = 0; i < 7; i++)
            x[12 + i] = float(3. * (data[i].v[k] - ref[k]));
        x[19 + k] = 1;
        x[22] = float(dist * .25 - 1.);
        x[23] = float(std::min(span, 1.65) - .9);
        x[24] = float(seq.back().t - seq[seq.size() - 2].t);
        x[25] = float((data[0].n + data[1].n + data[2].n + data[3].n + data[5].n) / 5. - 1.5);
        const V3 y = residual(x);
        // 校正未来三个时距的平均速度，位置为连续三次曲线，瞬时速度由求导得到。
        primary[k] = ref[k] + y[0];
        quad[k] = -6. * y[0] + 8. * y[1] - 2. * y[2];
        cubic[k] = 8. * (y[0] - 2. * y[1] + y[2]);
    }
    auto restore = [&](V4 &out, const V3 &a) {
        out.head<2>() = axes.topLeftCorner<2, 2>().transpose() * a.head<2>();
        out[3] = a[2] / .22;
    };
    V4 reference = c.v;
    restore(reference, ref);
    restore(c.v, primary);
    restore(c.quadratic, quad);
    restore(c.cubic, cubic);
    return reference;
}
} // namespace armor::motion::detail
