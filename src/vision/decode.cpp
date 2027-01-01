#include "armor.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
namespace armor {

Transform Transform::fit(cv::Size src, cv::Size dst) {
    if (std::min({src.width, src.height, dst.width, dst.height}) <= 0)
        throw std::invalid_argument("invalid image size");
    double s = std::min(double(dst.width) / src.width, double(dst.height) / src.height);
    int w = std::max(1, cvRound(src.width * s)), h = std::max(1, cvRound(src.height * s));
    return {{(dst.width - w) / 2, (dst.height - h) / 2, w, h},
            double(w) / src.width,
            double(h) / src.height};
}
static float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-std::clamp(x, -60.f, 60.f)));
}
template <size_t N> static int softmax(const float *p, std::array<float, N> &out) {
    int idx = int(std::max_element(p, p + N) - p);
    float total = 0;
    for (size_t i = 0; i < N; i++)
        total += (out[i] = std::exp(p[i] - p[idx]));
    for (auto &a : out)
        a /= total;
    return idx;
}

std::vector<Detection> decode(const std::array<Plane, 2> &heads, const Transform &xf,
                              const DecodeConfig &cfg) {
    if (!(cfg.threshold > 0 && cfg.threshold < 1 && cfg.nms > 0 && cfg.nms <= 1 && cfg.topk > 0 &&
          cfg.max_boxes > 0 && xf.sx > 0 && xf.sy > 0))
        throw std::invalid_argument("invalid decoder settings");
    struct Cell {
        float logit;
        int level, index;
    };
    std::vector<Cell> candidates;
    candidates.reserve(64);
    const float cut = std::log(cfg.threshold / (1.f - cfg.threshold));
    for (int l = 0; l < 2; l++) {
        auto &h = heads[l];
        if (!h.data || h.height <= 0 || h.width <= 0 || h.stride != (8 << l))
            throw std::invalid_argument("invalid raw head");
        const int n = h.width * h.height;
        for (int i = 0; i < n; i++)
            if (h.data[i] >= cut && std::isfinite(h.data[i]))
                candidates.push_back({h.data[i], l, i});
    }
    auto less = [](const Cell &a, const Cell &b) {
        if (a.logit != b.logit)
            return a.logit > b.logit;
        return a.level != b.level ? a.level < b.level : a.index < b.index;
    };
    auto count = std::min(candidates.size(), size_t(cfg.topk));
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(), less);
    std::vector<Detection> keep;
    for (size_t k = 0; k < count; k++) {
        auto [score, l, i] = candidates[k];
        auto &h = heads[l];
        float p[kChannels];
        bool ok = true;
        for (int j = 0; j < kChannels; j++) {
            p[j] = h.data[j * h.width * h.height + i];
            ok &= std::isfinite(p[j]);
        }
        if (!ok)
            continue;
        float x = i % h.width + .5f, y = i / h.width + .5f;
        auto pixel = [&](int j) {
            return cv::Point2f(float(((x + p[j]) * h.stride - xf.image.x) / xf.sx),
                               float(((y + p[j + 1]) * h.stride - xf.image.y) / xf.sy));
        };
        cv::Point2f c = pixel(1);
        float w = h.stride * std::exp(std::clamp(p[3], -4.f, 4.f)) / xf.sx;
        float height = h.stride * std::exp(std::clamp(p[4], -4.f, 4.f)) / xf.sy;
        cv::Rect2f box(c.x - w * .5f, c.y - height * .5f, w, height);
        for (auto &prev : keep) {
            float a = (prev.box & box).area();
            if (a > cfg.nms * (prev.box.area() + box.area() - a)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            continue;
        Detection d;
        d.score = sigmoid(score);
        d.box = box;
        d.number = kNumbers[softmax(p + 5, d.number_probs)];
        d.color = softmax(p + 9, d.color_probs);
        for (int j = 0; j < kCount; j++)
            d.points[j] = {pixel(11 + 2 * j), sigmoid(p[31 + j])};
        keep.push_back(d);
        if (keep.size() >= size_t(cfg.max_boxes))
            break;
    }
    return keep;
}
} // namespace armor
