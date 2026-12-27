/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include <cstddef>
#include <cstring>
#include <immintrin.h>
#include <memory>
namespace {
using std::size_t;
using V = double __attribute__((vector_size(32)));
struct Row {
    V elements[@SLOTS@];
    V& operator[](size_t i) { return elements[i]; }
    V operator[](size_t i) const { return elements[i]; }
};
using Moments = V[@MOMENTS@];

// Keep one growing buffer per thread. With a new allocation per batch,
// glibc can return the pages after each call (from L22 upward) and every
// batch then faults them in again.
template<class T> static T* workspace(size_t n) {
    static thread_local std::unique_ptr<T[]> data;
    static thread_local size_t size = 0;
    if (n > size) {
        data.reset();
        size = 0;
        data.reset(new T[n]);
        size = n;
    }
    return data.get();
}

static V splat(double x) { return V{x,x,x,x}; }
static V load(const double* p) { V x; std::memcpy(&x,p,sizeof(x)); return x; }
// The coefficients of the species pair in lane l start at c+ids[l]. With
// a single species every lane uses the first pair.
template<bool Single> static V pair(const double* c, const size_t* ids, size_t i) {
    if (Single) return splat(c[i]);
    return V{c[ids[0]+i], c[ids[1]+i], c[ids[2]+i], c[ids[3]+i]};
}

// Load four consecutive coefficients per lane and transpose them, so that
// lane l of wk holds c[ids[l]+i+k].
template<bool Single> static void pairs(const double* c, const size_t* ids, size_t i,
                                        V& w0, V& w1, V& w2, V& w3) {
    if (Single) {
        w0 = splat(c[i]); w1 = splat(c[i+1]); w2 = splat(c[i+2]); w3 = splat(c[i+3]);
        return;
    }
    const __m256d a = _mm256_loadu_pd(c+ids[0]+i), b = _mm256_loadu_pd(c+ids[1]+i);
    const __m256d e = _mm256_loadu_pd(c+ids[2]+i), f = _mm256_loadu_pd(c+ids[3]+i);
    const __m256d ab0 = _mm256_unpacklo_pd(a, b), ab1 = _mm256_unpackhi_pd(a, b);
    const __m256d ef0 = _mm256_unpacklo_pd(e, f), ef1 = _mm256_unpackhi_pd(e, f);
    w0 = (V)_mm256_permute2f128_pd(ab0, ef0, 0x20);
    w1 = (V)_mm256_permute2f128_pd(ab1, ef1, 0x20);
    w2 = (V)_mm256_permute2f128_pd(ab0, ef0, 0x31);
    w3 = (V)_mm256_permute2f128_pd(ab1, ef1, 0x31);
}

template<bool Single>
static void prepare(Row& t, const double* c, const size_t* ids, const double* p, const double* pos) {
    const V x = load(pos), y = load(pos+4), z = load(pos+8), d = load(pos+12);
    const double lo = p[0], hi = p[1], rb = p[2], scale = p[3];
    @PREP@
}
