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

#endif
