#include "internal.hpp"

namespace armor::motion::detail {

double Transition::angle(double dt) const {
    const double t = elapsed + dt;
    const double u = std::clamp(t / duration, 0., 1.);
    const double accum = smooth ? u * u * u * (1. - .5 * u) : .5 * u * u;
    const double integral = duration * accum + std::max(0., t - duration);
    return direction * rated * (stopping ? t - integral : integral);
}

double Transition::speed(double dt) const {
    const double u = std::clamp((elapsed + dt) / duration, 0., 1.);
    const double speed = smooth ? u * u * (3. - 2. * u) : u;
    return direction * rated * (stopping ? 1. - speed : speed);
}

// 对过去的转角尝试匀加速和加速度连续的两条曲线。起点、持续时间和相位均未知。
// 比较的是减去平均偏差后的转角残差，绝对相位始终使用当前滤波结果。
Transition fit_transition(const std::deque<History> &seq, int dir, double velocity, double accel) {
    const auto &now = seq.back();
    std::array<double, 30> times{}, angles{};
    int count = 0;
    for (auto i = seq.rbegin(); i != seq.rend(); ++i) {
        const double t = i->t - now.t;
        if (t < -1.45 || count >= int(times.size()))
            break;
        if (count && times[count - 1] - t < .048)
            continue;
        times[count] = t;
        angles[count] = i->state[3] - now.state[3];
        ++count;
    }
    Transition best;
    if (count < 7 || -times[count - 1] < .30)
        return best;
    double minimum = 1.e30;
    auto evaluate = [&](const Transition &trial) {
        if (trial.duration < .35 || trial.duration > 5.0 || trial.elapsed < 0. ||
            trial.elapsed > trial.duration + .12)
            return;
        const double start = trial.angle(0);
        double s = 0., s2 = 0.;
        for (int i = 0; i < count; i++) {
            const double e = trial.angle(times[i]) - start - angles[i];
            s += e;
            s2 += e * e;
        }
        const double cost = std::max(0., s2 / count - sq(s / count)) + .15 * sq(s / count) +
                            sq(.012 * (trial.speed(0) - velocity));
        if (cost < minimum) {
            best = trial;
            minimum = cost;
        }
    };
    const bool stopping = accel * dir < 0.;
    double fraction = std::clamp(dir * velocity / rated, 0., 1.);
    if (stopping)
        fraction = 1. - fraction;
    for (bool smooth : {true, false}) {
        const double progress = smooth ? .5 - std::sin(std::asin(1. - 2. * fraction) / 3.) : fraction;
        for (double duration = .5; duration <= 5.01; duration += .25) {
            for (double offset : {-.08, 0., .08, .16}) {
                evaluate({stopping, smooth, duration, progress * duration + offset, 0., double(dir)});
            }
        }
    }
    for (double scale : {.12, .06, .03, .015, .0075, .00375}) {
        const auto reference = best;
        for (int j = -2; j <= 2; j++) {
            for (int i = -2; i <= 2; i++) {
                Transition trial = reference;
                trial.duration += j * scale;
                trial.elapsed += i * scale * .38 + j * scale * fraction * .50;
                evaluate(trial);
            }
        }
    }
    // 不足以判别启停，或多次换板造成明显相位跳变时保留局部外推。
    const double err = std::sqrt(minimum);
    const double amount = std::min(1., std::abs(accel) / .40);
    const double observed = std::clamp((best.elapsed - .115) / .27, 0., 1.);
    if (err < .03 && std::abs(best.speed(0) - velocity) < .4)
        best.weight = .97 * observed * amount / (1. + sq(err / .009));
    return best;
}

} // namespace armor::motion::detail
