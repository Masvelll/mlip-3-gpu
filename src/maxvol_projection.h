/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_MAXVOL_PROJECTION_H
#define MLIP_MAXVOL_PROJECTION_H

#include "common/blas.h"
#include "common/double_vector.h"
#include "common/multidimensional_arrays.h"
#include <algorithm>
#include <cstring>
#include <stdint.h>

namespace grade_projection {

#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS) || defined(_WIN32)
#ifdef MLIP_BUILD_AVX_KERNELS
#pragma GCC push_options
#pragma GCC target("avx")
#endif
// For the reference BLAS and pure C++ builds, evaluate independent dot
// products together. Keep the order of every sum, including split radial
// and linear contributions. Vendor BLAS builds use their own DGEMM.
// Each word holds independent rows. Pack inputs by coefficient. The
// inverse active matrix is already contiguous by column.
template<class Word, int Words, int Columns>
inline void Block(const double* rows, const double* inverse, double* output,
                  int length, int stride, int columns, bool add)
{
    const int height = Words * sizeof(Word) / sizeof(double);
    // Each packed column starts at a vector boundary. Without this hint
    // some compilers copy a wide load through several narrow stack stores.
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5)
    if (sizeof(Word) > sizeof(double))
        rows = static_cast<const double*>(__builtin_assume_aligned(rows, sizeof(Word)));
#endif
    Word sums[Columns][Words] = {};
    double values[Columns][height];
#if defined(MLIP_NOBLAS) || defined(_WIN32)
    // The C++ fallback starts each dot product with the old value.
    if (add) {
        for (int j = 0; j < Columns; ++j)
            for (int i = 0; i < height; ++i)
                values[j][i] = output[i*columns+j];
        std::memcpy(sums, values, sizeof(sums));
        add = false;
    }
#endif
    for (int k = 0; k < length; ++k) {
        Word x[Words];
        std::memcpy(x, rows + k*height, sizeof(x));
        for (int j = 0; j < Columns; ++j)
            for (int w = 0; w < Words; ++w)
                sums[j][w] += x[w] * inverse[j*stride+k];
    }
    // The bundled DGEMM adds the previous result after each dot product.
    std::memcpy(values, sums, sizeof(values));
    for (int i = 0; i < height; ++i)
        for (int j = 0; j < Columns; ++j) {
            double& dst = output[i*columns+j];
            dst = add ? values[j][i] + dst : values[j][i];
        }
}

template<class Word, int Words>
inline void Panel(const double* rows, const double* inverse, double* output,
                  int length, int stride, int columns, bool add, int count)
{
    // Two vectors per column leave registers for the factors.
    const int height = Words * sizeof(Word) / sizeof(double);
    const int width = 6;
    int j = 0;
    for (; j+width <= columns; j += width)
        for (int i = 0; i < count; i += height)
            Block<Word, Words, width>(rows+i*length, inverse+j*stride, output+i*columns+j,
                                      length, stride, columns, add);
    for (; j < columns; ++j)
        for (int i = 0; i < count; i += height)
            Block<Word, Words, 1>(rows+i*length, inverse+j*stride, output+i*columns+j,
                                  length, stride, columns, add);
}

// Keep a few columns of the inverse hot across several blocks of site
// rows. This matters when all MPI ranks stream their own inverse. Never
// split a dot product or include a padding row in the maximum.
template<class Word, int Words>
inline int Packed(const double* rows, const double* inverse, Array2D& out, Array2D& scratch,
                  int stride, int length, bool add, int first)
{
    const int height = Words * sizeof(Word) / sizeof(double);
    const int full = (out.size1-first)/height * height;
    if (!full) return first;
    const int capacity = std::min(full, 16*height);
    // One extra column leaves enough space to align the first vector.
    if (scratch.size1*scratch.size2 < capacity*(length+1))
        scratch.resize(capacity, length+1);
    const size_t lanes = sizeof(Word) / sizeof(double);
    double* packed = scratch.data();
    packed += (lanes - (uintptr_t(packed) / sizeof(double)) % lanes) % lanes;
    const int end = first + full;
    for (int base = first; base < end; base += capacity) {
        const int count = std::min(capacity, end-base);
        for (int i = 0; i < count; i += height)
            for (int k = 0; k < length; ++k)
                for (int r = 0; r < height; ++r)
                    packed[i*length+k*height+r] = rows[(base+i+r)*stride+k];
        Panel<Word, Words>(packed, inverse, out.data()+base*out.size2, length, stride, out.size2, add, count);
    }
    return end;
}

#ifdef MLIP_BUILD_AVX_KERNELS
#pragma GCC pop_options
#endif
#ifdef MLIP_DISPATCH_AVX
int PackedAvx(const double*, const double*, Array2D&, Array2D&, int, int, bool);
#endif
#endif

#ifndef MLIP_BUILD_AVX_KERNELS
// out = rows * inverse^T, optionally added to out. Inputs start at the
// requested coefficient interval and have the same physical row stride.
inline void Multiply(double* rows, double* inverse, Array2D& out, Array2D& scratch,
                     int stride, int length, bool add = false)
{
#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS) || defined(_WIN32)
    const int cols = out.size2;
    int i = 0;
#ifdef MLIP_DISPATCH_AVX
    if (out.size1 >= 8 && mlip_use_avx())
        i = PackedAvx(rows, inverse, out, scratch, stride, length, add);
#endif
    i = Packed<MlipDoubleVector, 2>(rows, inverse, out, scratch, stride, length, add, i);
    if (sizeof(MlipDoublePair) > sizeof(double) && i+1 < out.size1)
        i = Packed<MlipDoublePair, 1>(rows, inverse, out, scratch, stride, length, add, i);
    // A single frame row or one remaining site needs no packing.
    if (i < out.size1)
        Panel<double, 1>(rows+i*stride, inverse, out.data()+i*cols, length, stride, cols, add, 1);
#else
    BLAS_M3_equal_M1_mult_M2T(rows, inverse, out.data(), out.size1, out.size2, length, stride, add);
#endif
}
#endif

} // namespace grade_projection
#endif
