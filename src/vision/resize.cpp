#include "armor.hpp"
#include <opencv2/imgproc.hpp>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cstring>
#include <immintrin.h>
#define ARMOR_AVX2 __attribute__((target("avx2")))
#endif

namespace armor {
#ifdef ARMOR_AVX2
namespace {
// For exact scale 4/5 the linear weights repeat as (7,1), (5,3), (3,5), (1,7) over 8.
// Each 128-bit lane reads 15 bytes of BGR plus one byte *inside* the same 30-byte block.
struct Terms {
    __m256i first, last;
};

ARMOR_AVX2 inline Terms row_terms(const unsigned char *p) {
    const auto v = _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 14)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
    const auto idx = _mm256_setr_epi8(0, 3, 1, 4, 2, 5, 3, 6, 4, 7, 5, 8, 6, 9, 7, 10, 1, 4, 2, 5, 3, 6,
                                      4, 7, 5, 8, 6, 9, 7, 10, 8, 11);
    const auto end = _mm256_setr_epi8(8, 11, 9, 12, 10, 13, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, 9,
                                      12, 10, 13, 11, 14, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const auto w0 =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(7, 1, 7, 1, 7, 1, 5, 3, 5, 3, 5, 3, 3, 5, 3, 5));
    const auto w1 =
        _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 5, 1, 7, 1, 7, 1, 7, 0, 0, 0, 0, 0, 0, 0, 0));
    return {_mm256_maddubs_epi16(_mm256_shuffle_epi8(v, idx), w0),
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, end), w1)};
}

template <int w> ARMOR_AVX2 inline __m256i blend(__m256i a, __m256i b) {
    // Match the two truncations in OpenCV INTER_LINEAR for 8-bit images.
    const auto u = _mm256_mulhi_epu16(a, _mm256_set1_epi16((8 - w) << 12));
    const auto v = _mm256_mulhi_epu16(b, _mm256_set1_epi16(w << 12));
    return _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(u, v), _mm256_set1_epi16(2)), 2);
}

template <int w> ARMOR_AVX2 inline void merge(Terms a, Terms b, unsigned char *p) {
    const auto result = _mm256_packus_epi16(blend<w>(a.first, b.first), blend<w>(a.last, b.last));
    const auto lo = _mm256_castsi256_si128(result);
    const auto hi = _mm256_extracti128_si256(result, 1);
    const auto start = _mm_or_si128(lo, _mm_slli_si128(hi, 12));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), start);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(p + 16), _mm_srli_si128(hi, 4));
}

ARMOR_AVX2 void shrink(const cv::Mat &src, cv::Mat dst) {
    const size_t si = src.step, so = dst.step;
    for (int y = 0; y < dst.rows; y += 4) {
        const auto *p = src.ptr<unsigned char>(y / 4 * 5);
        auto *q = dst.ptr<unsigned char>(y);
        for (int x = 0; x < dst.cols; x += 8, p += 30, q += 24) {
            auto a = row_terms(p);
            auto b = row_terms(p + si);
            merge<1>(a, b, q);
            auto c = row_terms(p + si * 2);
            merge<3>(b, c, q + so);
            auto d = row_terms(p + si * 3);
            merge<5>(c, d, q + so * 2);
            merge<7>(d, row_terms(p + si * 4), q + so * 3);
        }
    }
}
} // namespace
#endif

void Transform::render(const cv::Mat &bgr, cv::Mat dst) const {
    if (bgr.type() != CV_8UC3 || dst.type() != CV_8UC3 || bgr.empty() || dst.empty())
        throw std::invalid_argument("8-bit BGR required");
    if (image.width < dst.cols || image.height < dst.rows)
        dst.setTo(cv::Scalar::all(114));
    auto target = dst(image);
    if (bgr.size() == target.size()) {
        bgr.copyTo(target);
        return;
    }
#ifdef ARMOR_AVX2
    if (bgr.cols % 10 == 0 && bgr.rows % 5 == 0 && bgr.cols / 5 * 4 == target.cols &&
        bgr.rows / 5 * 4 == target.rows && __builtin_cpu_supports("avx2")) {
        shrink(bgr, target);
        return;
    }
#endif
    cv::resize(bgr, target, target.size(), 0, 0, cv::INTER_LINEAR);
}
} // namespace armor
