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
                  int length, int stride, int columns, bool add, int active)
{
    const int height = Words * sizeof(Word) / sizeof(double);
    // Each packed column starts at a vector boundary. Without this hint
    // some compilers copy a wide load through several narrow stack stores.
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5)
    if (sizeof(Word) > sizeof(double))
        rows = static_cast<const double*>(__builtin_assume_aligned(rows, sizeof(Word)));
#endif
    Word sums[Columns][Words] = {};
    double values[Columns][height] = {};
#if defined(MLIP_NOBLAS) || defined(_WIN32)
    // The C++ fallback starts each dot product with the old value.
    if (add) {
        for (int j = 0; j < Columns; ++j)
            for (int i = 0; i < active; ++i)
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
    for (int i = 0; i < active; ++i)
        for (int j = 0; j < Columns; ++j) {
            double& dst = output[i*columns+j];
            dst = add ? values[j][i] + dst : values[j][i];
        }
}

// Keep the final partial block in the same pass over the inverse. A
// short block only needs one word. Never read or write a padding row
// in the output, particularly when adding the second interval.
template<class Word, int Columns>
inline void ColumnGroup(const double* rows, const double* inverse, double* output,
                        int length, int stride, int columns, bool add, int count)
{
    const int height = 2 * sizeof(Word) / sizeof(double);
    for (int i = 0; i < count; i += height) {
        const int active = std::min(height, count-i);
        if (active <= height/2)
            Block<Word, 1, Columns>(rows+i*length, inverse, output+i*columns,
                                    length, stride, columns, add, active);
        else
            Block<Word, 2, Columns>(rows+i*length, inverse, output+i*columns,
                                    length, stride, columns, add, active);
    }
}

template<class Word>
inline void Panel(const double* rows, const double* inverse, double* output,
                  int length, int stride, int columns, bool add, int count)
{
    // Two vectors per column leave registers for the factors.
    const int width = 6;
    int j = 0;
    for (; j+width <= columns; j += width)
        ColumnGroup<Word, width>(rows, inverse+j*stride, output+j, length, stride, columns, add, count);
    for (; j < columns; ++j)
        ColumnGroup<Word, 1>(rows, inverse+j*stride, output+j, length, stride, columns, add, count);
}

// Keep a few columns of the inverse hot across several blocks of site
// rows. This matters when all MPI ranks stream their own inverse. Never
// split a dot product or include a padding row in the maximum.
template<class Word>
inline void Packed(const double* rows, const double* inverse, Array2D& out, Array2D& scratch,
                   int stride, int length, bool add)
{
    const int height = 2 * sizeof(Word) / sizeof(double);
    const int capacity = std::min(1+(out.size1-1)/height, 16)*height;
    // One extra column leaves enough space to align the first vector.
    if (scratch.size1*scratch.size2 < capacity*(length+1))
        scratch.resize(capacity, length+1);
    const size_t lanes = sizeof(Word) / sizeof(double);
    double* packed = scratch.data();
    packed += (lanes - (uintptr_t(packed) / sizeof(double)) % lanes) % lanes;
    for (int base = 0; base < out.size1; base += capacity) {
        const int count = std::min(capacity, out.size1-base);
        int i = 0;
        for (; i+height <= count; i += height)
            for (int k = 0; k < length; ++k)
                for (int r = 0; r < height; ++r)
                    packed[i*length+k*height+r] = rows[(base+i+r)*stride+k];
        if (i < count) {
            // Repeat a valid input only in spare lanes of the last word.
            const int h = count-i <= height/2 ? height/2 : height;
            for (int k = 0; k < length; ++k)
                for (int r = 0; r < h; ++r)
                    packed[i*length+k*h+r] = rows[(base+std::min(i+r,count-1))*stride+k];
        }
        Panel<Word>(packed, inverse, out.data()+base*out.size2, length, stride, out.size2, add, count);
    }
}

#ifdef MLIP_BUILD_AVX_KERNELS
#pragma GCC pop_options
#endif
#ifdef MLIP_DISPATCH_AVX
void PackedAvx(const double*, const double*, Array2D&, Array2D&, int, int, bool);
#endif
#endif

#ifndef MLIP_BUILD_AVX_KERNELS
// out = rows * inverse^T, optionally added to out. Inputs start at the
// requested coefficient interval and have the same physical row stride.
inline void Multiply(double* rows, double* inverse, Array2D& out, Array2D& scratch,
                     int stride, int length, bool add = false)
{
#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS) || defined(_WIN32)
    if (!out.size1) return;
    if (out.size1 == 1) {
        // A single frame row needs no packing.
        Panel<double>(rows, inverse, out.data(), length, stride, out.size2, add, 1);
        return;
    }
#ifdef MLIP_DISPATCH_AVX
    if (out.size1 > 4 && mlip_use_avx())
        return PackedAvx(rows, inverse, out, scratch, stride, length, add);
#endif
    if (out.size1 <= 4)
        Packed<MlipDoublePair>(rows, inverse, out, scratch, stride, length, add);
    else
        Packed<MlipDoubleVector>(rows, inverse, out, scratch, stride, length, add);
#else
    BLAS_M3_equal_M1_mult_M2T(rows, inverse, out.data(), out.size1, out.size2, length, stride, add);
#endif
}
#endif

} // namespace grade_projection
#endif
