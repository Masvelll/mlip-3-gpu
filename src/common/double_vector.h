/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_DOUBLE_VECTOR_H
#define MLIP_DOUBLE_VECTOR_H

// Host FP64 arithmetic across independent rows. The target flags of
// the build determine the width. The same loops work on scalar doubles.
#if defined(__GNUC__) && (defined(__SSE2__) || defined(__ARM_NEON))
using MlipDoublePair = double __attribute__((vector_size(16)));
#else
using MlipDoublePair = double;
#endif

#if defined(__GNUC__) && defined(__AVX__)
using MlipDoubleVector = double __attribute__((vector_size(32)));
#else
using MlipDoubleVector = MlipDoublePair;
#endif

// A portable GNU build can select AVX kernels at runtime. Other targets
// (and explicit --avx builds) use their configured instruction set.
#if defined(__GNUC__) && __GNUC__ >= 9 && defined(__x86_64__) && !defined(__AVX__) && \
    !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__CUDACC__) && !defined(_WIN32)
#define MLIP_DISPATCH_AVX
#include <cstdlib>
#include <cstring>

inline bool mlip_use_avx()
{
    static const bool available = [] {
        const char* setting = std::getenv("MLIP_CPU_AVX");
        return (!setting || std::strcmp(setting, "0") != 0) && __builtin_cpu_supports("avx");
    }();
    return available;
}
#endif

#endif
