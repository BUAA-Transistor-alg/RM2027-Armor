#include "internal.hpp"

namespace armor::motion::detail {
namespace {
using Data = std::deque<History>;
struct Fit {
    V4 p = V4::Zero(), v = V4::Zero(), a = V4::Zero(), err = V4::Zero(), line = V4::Zero(),
       slope = V4::Zero(), intercept = V4::Zero();
    double span = 0;
    int count = 0;
    bool valid() const { return count >= 5 && span >= .075; }
};

// 对同一组曝光时刻同时求匀速、匀加速两条最小二乘曲线，时间原点为最新观测。
Fit polynomial(const Data &data, double window) {
    Fit fit;
    M3 normal = M3::Zero();
    Eigen::Matrix<double, 3, 4> rhs = Eigen::Matrix<double, 3, 4>::Zero();
    V4 square = V4::Zero();
    for (auto it = data.rbegin(); it != data.rend(); ++it) {
        const double t = it->t - data.back().t;
        if (t < -window - 1e-7)
            break;
        const V3 basis(1, t, .5 * sq(t));
        const V4 sample = it->state - data.back().state;
        normal.noalias() += basis * basis.transpose();
        rhs.noalias() += basis * sample.transpose();
        square += sample.cwiseAbs2();
        fit.span = -t;
        ++fit.count;
    }
    if (!fit.valid())
        return fit;
    const Eigen::Matrix<double, 3, 4> result = normal.ldlt().solve(rhs);
    fit.p = result.row(0).transpose() + data.back().state;
    fit.v = result.row(1).transpose();
    fit.a = result.row(2).transpose();
    const Eigen::Matrix<double, 2, 4> linear =
        normal.topLeftCorner<2, 2>().ldlt().solve(rhs.topRows<2>());
    fit.intercept = linear.row(0).transpose() + data.back().state;
    fit.slope = linear.row(1).transpose();
    fit.err = ((square - (rhs.cwiseProduct(result)).colwise().sum().transpose()) / (fit.count - 3))
                  .cwiseMax(0)
                  .cwiseSqrt();
    fit.line = ((square - (rhs.topRows<2>().cwiseProduct(linear)).colwise().sum().transpose()) /
                (fit.count - 2))
                   .cwiseMax(0)
                   .cwiseSqrt();
    return fit;
}

double ramp(double value, double low, double high) {
    double z = std::clamp((value - low) / (high - low), 0., 1.);
    return sq(z) * (3. - 2 * z);
}
double blend(double a, double b, double w) {
    return a + w * (b - a);
}

void tower(Curve &c, const Data &seq, int &locked) {
    const auto recent = polynomial(seq, .22);
    const auto longfit = polynomial(seq, .46);
    if (!recent.valid() || longfit.span < .15)
        return;
    double w = c.v[3];
    // 方向在一局中固定，但初次估计可能有误。滤波速度和两段历史必须相符，
    // 且在最新样本到达前就有足够的转角。纠正已有方向需要更长的观测。
    const int candidate = longfit.slope[3] > 0 ? 1 : -1;
    if (candidate != locked && longfit.span >= (locked ? .28 : .18) &&
        longfit.count >= (locked ? 9 : 6) && candidate * w > .25 && candidate * recent.slope[3] > .25 &&
        candidate * longfit.slope[3] > .25) {
        const auto &first = seq[seq.size() - longfit.count];
        const auto &previous = seq[seq.size() - 2];
        const double displacement = candidate * (previous.state[A] - first.state[A]);
        if (displacement > (locked ? .12 : .085))
            locked = candidate;
    }
    const int dir = locked ? locked : (recent.slope[3] >= 0. ? 1 : -1);
    const double accel = clip(.48 * longfit.a[3] + .52 * recent.a[3], 4.5);
    const double change = recent.slope[3] - longfit.slope[3];
    if (std::abs(longfit.slope[3] * dir - rated) < .046 && std::abs(w * dir - rated) < .065) {
        c.v[3] = dir * rated;
    } else if ((std::abs(longfit.slope[3]) < .026 && std::abs(w) < .055) ||
               (locked && recent.slope[3] * dir < .028 && w * dir < .05)) {
        c.v[3] = 0;
    } else {
        c.a[3] = accel * .94 * ramp(std::abs(accel), .08, .31);
        if (change * accel < 0)
            c.a[3] *= .5;
        c.v[3] = dir * std::clamp(dir * (.24 * w + .76 * (recent.slope[3] + .5 * recent.span * c.a[3])),
                                  0., rated);
        if (longfit.span > .25 && std::abs(accel) > .095)
            c.ramp = fit_transition(seq, dir, c.v[3], accel);
        if (!c.v[3])
            c.a[3] = 0.;
    }
}

// 多数单板的深度误差远大于横向误差。在此次曝光的固定视线下检验各方向的匀速假设。
void vehicle(Curve &c, const Data &data, const V3 &line) {
    c.v[2] *= .10;
    if (data.back().t - data.front().t < .20 || line.head<2>().norm() < .01)
        return;
    const V4 filtered = c.v;
    const V4 reference = adapt_vehicle(c, data, line);
    M4 axes = M4::Identity();
    const Eigen::Vector2d dir = line.head<2>().normalized();
    axes.topLeftCorner<2, 2>() << dir.y(), -dir.x(), dir.x(), dir.y();
    V4 rate = axes * c.v, quad = axes * c.quadratic, cubic = axes * c.cubic;
    V4 base = axes * reference;
    const V4 raw = axes * filtered;
    const double scale = std::clamp(line.norm() / 4., .65, 1.55);
    const V4 noise(.0022 * scale, .0060 * scale * scale, .0015, .0052 * scale);
    const double span = data.back().t - data.front().t;
    const auto shortterm = polynomial(data, .14);
    double shift = 0;
    if (shortterm.valid()) {
        shift = .65 * clip((axes * (shortterm.p - c.p))[1], noise[1] * 2.);
    }
    constexpr double h = Curve::correction_window;
    constexpr double q = -3.8, r = 3.6;
    for (int k : {0, 1, 3}) {
        const double amount = k == 1 ? .18 : (k == 0 ? .60 : .69);
        const double change = amount * (raw[k] - rate[k]);
        rate[k] += change;
        quad[k] += change * q;
        cubic[k] += change * r;
        // 在同一组融合权重下，直接计算网络输出为零时的末端切线，不重复推理。
        base[k] += amount * (raw[k] - base[k]) * (1. + 2. * h * q + 3. * h * h * r);
    }
    if (span > .45) {
        Data local;
        for (auto it = data.rbegin(); it != data.rend(); ++it) {
            if (data.back().t - it->t > 1.4)
                break;
            local.push_front({it->t, axes * (it->state - data.back().state)});
        }
        const auto fast = polynomial(local, .15);
        for (double duration : {.72, 1.4}) {
            const auto fit = polynomial(local, duration);
            if (!fast.valid() || !fit.valid() || fit.span < .68 * duration)
                continue;
            for (int k : {0, 1, 3}) {
                const double n = noise[k];
                const double residual = std::max({fit.line[k], std::abs(fit.intercept[k]) * .41,
                                                  std::abs(fit.slope[k] - fast.slope[k]) * .062}) /
                                        n;
                const double gap = std::abs(raw[k] - fit.slope[k]);
                const double gate = k == 3 ? .21 : (k ? .10 : .044);
                const double agree = 1. - ramp(gap / gate, .45, 1.45);
                const double quality = 1. - ramp(residual, .78, 1.50);
                const double coverage = ramp(fit.span, .52, 1.04);
                const double amount = (k == 1 ? .15 : 1.) * agree * quality * coverage;
                if (amount <= 0.)
                    continue;
                rate[k] = blend(rate[k], fit.slope[k], amount);
                base[k] = blend(base[k], fit.slope[k], amount);
                quad[k] *= 1. - amount;
                cubic[k] *= 1. - amount;
                if (k == 1)
                    shift = blend(shift, clip(fit.intercept[k], 2.5 * n), .24 * amount);
            }
        }
    }
    c.v = axes.transpose() * rate;
    c.quadratic = axes.transpose() * quad;
    c.cubic = axes.transpose() * cubic;
    c.learned_velocity =
        c.v + (2. * h) * c.quadratic + (3. * h * h) * c.cubic - axes.transpose() * base;
    c.p.head<3>() += line.normalized() * shift;

    // 两段直线拟合都只使用滤波历史，长时趋势中不包含网络对速度的修正。
    if (span < .72)
        return;
    const auto recent = polynomial(data, std::min(.72, .5 * span));
    const auto history = polynomial(data, 3.);
    if (!recent.valid() || recent.span < .30 || !history.valid() || history.span <= recent.span)
        return;
    const V4 slope = axes * history.slope, gap = axes * (history.slope - recent.slope);
    const V4 offset = axes * (history.intercept - recent.intercept);
    V4 stable = V4::Zero(), delta = V4::Zero();
    for (int k : {X, Y, A}) {
        // 将斜率差折算为近期半个窗口内的位移差，与两条直线的截距差一起检查。
        const double error = std::max(std::abs(offset[k]), .5 * recent.span * std::abs(gap[k]));
        const double weight = 1. - ramp(error / noise[k], 2., 6.);
        stable[k] = weight * ramp(history.span, .72, 1.4);
        // 变速时，平移只保留各段速度共同支持的部分。转动改用当前滤波角速度，
        // 避免因较早的反向运动或噪声把持续自旋也逐渐减到零。
        double fallback = raw[k];
        if (k != A) {
            const double variation = std::max(std::abs(gap[k]), std::abs(slope[k] - raw[k]));
            fallback = std::copysign(std::max(0., std::abs(slope[k]) - 2. * variation), slope[k]);
        }
        delta[k] = blend(fallback, slope[k], weight) - base[k];
    }
    c.trend_delta = axes.transpose() * delta;
    c.trend_weight = axes.transpose() * stable.asDiagonal() * axes;
}

// 周期成分需要在历史窗口的前段拟合后，还能正确预测已观测的末段。
// 线性趋势允许持续转动和周期变速并存。频率来自观测，不输入转动周期。
struct Oscillator {
    double frequency = 0, error = 1e30, variation = 0;
    V4 beta = V4::Zero();
    static V4 basis(double t, double w) { return {1., t, std::sin(t * w), std::cos(t * w)}; }
    double at(double t) const { return basis(t, frequency).dot(beta); }
};
struct Sample {
    double t;
    V3 y;
};
using Series = std::vector<Sample>;
using Triple = std::array<Oscillator, 3>;
Triple harmonic(const Series &seq, int stop, double frequency) {
    M4 m = M4::Zero();
    Eigen::Matrix<double, 4, 3> y = Eigen::Matrix<double, 4, 3>::Zero();
    V3 energy = V3::Zero();
    for (int i = 0; i < stop; i++) {
        const V4 u = Oscillator::basis(seq[i].t, frequency);
        m.noalias() += u * u.transpose();
        y.noalias() += u * seq[i].y.transpose();
        energy += seq[i].y.cwiseAbs2();
    }
    // 短窗内线性项和正弦项可能互相抵消，给过大的平移漂移留少量惩罚。
    const double penalty = .00040 * stop;
    m(1, 1) += penalty;
    const auto trans = m.ldlt();
    Triple out;
    for (int k = 0; k < 3; k++) {
        auto &a = out[k];
        a.frequency = frequency;
        if (k == 2) {
            m(1, 1) -= penalty;
            a.beta = m.ldlt().solve(y.col(k));
        } else
            a.beta = trans.solve(y.col(k));
        a.error = std::sqrt(std::max(0., energy[k] - y.col(k).dot(a.beta)) / (stop - 4));
        a.variation = std::sqrt(
            std::max(0., energy[k] - y.col(k).head<2>().dot(
                                         m.topLeftCorner<2, 2>().ldlt().solve(y.col(k).head<2>()))) /
            (stop - 2));
    }
    return out;
}
void periodic(Curve &c, const Data &seq, const V3 &line) {
    if (seq.size() < 27 || seq.back().t - seq.front().t < 1.45)
        return;
    const double range = line.head<2>().norm();
    if (range < .01)
        return;
    const double df = line[0] / range, dr = line[1] / range;
    c.horizontal = {dr, df};
    const std::array<V4, 3> axes{V4(dr, -df, 0, 0), V4(df, dr, 0, 0), V4(0, 0, 0, 1)};
    Series samples;
    const auto n = std::min<size_t>(seq.size(), 65);
    samples.reserve(n);
    const V4 p = seq.back().state;
    int split = 0;
    for (size_t i = 0; i < n; i++) {
        const auto &s = seq[(seq.size() - 1) * i / (n - 1)];
        const double t = s.t - seq.back().t;
        const V4 d = s.state - p;
        samples.push_back({t, {axes[0].dot(d), axes[1].dot(d), d[3]}});
        if (t < -.29)
            ++split;
    }
    if (split < 18 || split + 3 > int(n))
        return;
    Triple best;
    for (double frequency = .83; frequency < 5.81; frequency += .115) {
        if (-frequency * samples.front().t < 2.45)
            continue;
        auto fit = harmonic(samples, split, frequency);
        for (int k = 0; k < 3; k++)
            if (fit[k].error < best[k].error)
                best[k] = fit[k];
    }
    for (int k = 0; k < 3; k++) {
        auto opt = best[k];
        const int dim = k == 2 ? 3 : k;
        const double tol = V3(.006, .016, .022)[k];
        if (opt.variation < 2.4 * tol || opt.error > .38 * opt.variation)
            continue;
        for (double step : {.041, .014, .005}) {
            const auto center = opt.frequency;
            for (double mult : {-2., -1., 1., 2.}) {
                auto alt = harmonic(samples, split, center + step * mult)[k];
                if (alt.error < opt.error)
                    opt = alt;
            }
        }
        double test = 0;
        for (size_t i = split; i < n; i++)
            test += sq(samples[i].y[k] - opt.at(samples[i].t));
        test = std::sqrt(test / (n - split));
        auto all = harmonic(samples, int(n), opt.frequency)[k];
        const double confidence = 1. - ramp(opt.error / opt.variation, .06, .17);
        const double check = 1. - ramp(test / (tol + .021 * opt.variation), 1.3, 3.4);
        const double stable =
            1. - ramp(std::abs(all.at(.5) - opt.at(.5)) / (tol + .026 * opt.variation), 1.75, 5.);
        const double drift =
            std::abs(all.at(.5) - all.at(0) - .5 * axes[k].dot(c.v + .5 * c.quadratic + .25 * c.cubic));
        const double consistency = 1. - ramp(drift / (tol + .13 * opt.variation), 1., 4.);
        const double weight =
            confidence * check * stable * (.32 + .68 * consistency) * (k == 1 ? .5 : 1.);
        if (weight <= 0 || !all.beta.allFinite() ||
            all.beta.tail<2>().norm() * opt.frequency > (k == 2 ? 20. : 4.5))
            continue;
        c.frequency[dim] = opt.frequency;
        c.sine[dim] = weight * all.beta[2];
        c.cosine[dim] = weight * all.beta[3];
        const auto &axis = axes[k];
        c.v += axis * (weight * (all.beta[1] - axis.dot(c.v)));
        c.p += axis * (weight * .12 * (all.at(0) - axis.dot(c.p - p)));
        c.quadratic -= axis * (weight * axis.dot(c.quadratic));
        c.cubic -= axis * (weight * axis.dot(c.cubic));
        c.learned_velocity -= axis * (weight * axis.dot(c.learned_velocity));
        c.trend_delta -= axis * (weight * axis.dot(c.trend_delta));
    }
}
} // namespace

void Hypothesis::fit(const Layout &l, const View &view) {
    curve = Curve{};
    // 总时距包含最后观测的年龄。即使短时遮挡，查询未来半秒也不提前进入衰减段。
    curve.fade_start = Curve::correction_window + l.cfg.max_coast;
    curve.p = history.back().state;
    curve.v = x.segment<4>(VX);
    if (history.size() < 5)
        return;
    if (l.fixed)
        tower(curve, history, direction);
    else {
        // 长时间无观测后，短窗采样会跨过整段空窗。先用滤波速度外推，
        // 等到足够拟合短窗的连续样本后恢复修正，保留之前的长窗与安装参数。
        for (size_t j = history.size() - 1; j > 0; --j) {
            if (history.size() - j >= 5 && history.back().t - history[j].t >= .075)
                break;
            if (history[j].t - history[j - 1].t > .20)
                return;
        }
        vehicle(curve, history, x.head<3>() - world(view.twc));
        periodic(curve, history, x.head<3>() - world(view.twc));
    }
}

void Curve::evaluate(bool fixed, double dt, Vec &state) const {
    V4 value = p, vel = v;
    if (fixed) {
        double w = clip(v[3], rated);
        double end = clip(w + a[3] * dt, rated);
        if (w * end < 0)
            end = 0;
        const double time = std::abs(a[3]) > 1.e-6 ? std::clamp((end - w) / a[3], 0., dt) : dt;
        value[3] +=
            blend(end * dt + .5 * (w - end) * time, ramp.angle(dt) - ramp.angle(0), ramp.weight);
        vel[3] = blend(end, ramp.speed(dt), ramp.weight);
    } else {
        const double linear_time = std::min(dt, fade_start);
        value += v * linear_time;
        // 前半秒使用三次位移曲线，随后沿半秒处的切线延伸到衰减起点。
        const double time = std::min(correction_window, dt);
        const V4 rate = 2. * time * quadratic + 3. * sq(time) * cubic;
        value += sq(time) * (quadratic + time * cubic) + (linear_time - time) * rate;
        vel += rate;
        if (dt > fade_start) {
            // 用长窗直线作参考。网络的净修正一半快衰减、一半慢衰减，
            // 基础速度与长窗速度之差只用快项。直接积分，避免大位移相减。
            constexpr double fast = .25, slow = 3.;
            const double u = dt - fade_start;
            const double f = -std::expm1(-u / fast), s = -std::expm1(-u / slow);
            const V4 base = vel - learned_velocity;
            const V4 trend = base + trend_delta;
            const V4 anchor = p + trend * fade_start;
            const V4 shift = value - anchor + learned_velocity * (.5 * (fast * f + slow * s)) -
                             trend_delta * (fast * f);
            const V4 drift = learned_velocity * (1. - .5 * (f + s)) - trend_delta * (1. - f);
            // 按拟合可信度平滑消除偏移。速度中的 dw 项是位置混合权重的导数。
            const double duration = std::max(2. - fade_start, .5);
            const double x = std::min(1., u / duration);
            const double w = x * x * (3. - 2. * x);
            const double dw = 6. * x * (1. - x) / duration;
            value = p + trend * dt + shift - trend_weight * (w * shift);
            vel = trend + drift - trend_weight * (w * drift + dw * shift);
        }
        for (int k : {0, 1, 3}) {
            if (frequency[k] == 0.)
                continue;
            double phi = frequency[k] * dt;
            const double s = std::sin(phi), c = std::cos(phi);
            const V4 axis = k == 3 ? V4(0., 0., 0., 1.)
                                   : (k == 0 ? V4(horizontal[0], -horizontal[1], 0., 0.)
                                             : V4(horizontal[1], horizontal[0], 0., 0.));
            value += axis * (sine[k] * s + cosine[k] * (c - 1.));
            vel += axis * (frequency[k] * (sine[k] * c - cosine[k] * s));
        }
    }
    state.head<4>() = value;
    state[A] = wrap(value[3]);
    state.segment<4>(VX) = vel;
}
} // namespace armor::motion::detail
