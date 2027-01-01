#pragma once
#include "features.hpp"
#include "weights.hpp"

// The static tables include feature normalization and output de-normalization.
// They are shared by callers. Inference has no writable global or heap buffers.
namespace local_align {
namespace detail {
template <size_t I, size_t O>
inline void dense(const std::array<float, I> &x, const float (&w)[I * O], const float (&b)[O],
                  std::array<float, O> &y, bool relu) {
    std::copy_n(b, O, y.begin());
    for (size_t i = 0; i < I; i++)
        for (size_t j = 0; j < O; j++)
            y[j] += x[i] * w[i * O + j];
    if (relu)
        for (auto &a : y)
            a = std::max(a, 0.f);
}
inline Delta predict(const Features &features) {
    std::array<float, 96> a;
    std::array<float, 48> b;
    Delta y;
    dense(features, weights::w0, weights::b0, a, true);
    dense(a, weights::w1, weights::b1, b, true);
    dense(b, weights::w2, weights::b2, y, false);
    return y;
}
} // namespace detail
} // namespace local_align
