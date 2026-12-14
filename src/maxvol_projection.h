/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_MAXVOL_PROJECTION_H
#define MLIP_MAXVOL_PROJECTION_H

#include "common/blas.h"
#include "common/double_vector.h"
#include "common/multidimensional_arrays.h"
#include <cstring>

namespace grade_projection {

#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS) || defined(_WIN32)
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
                  int length, int stride, int columns, bool add)
{
    // Two vectors per column leave registers for the factors.
    const int width = 6;
    int j = 0;
    for (; j+width <= columns; j += width)
        Block<Word, Words, width>(rows, inverse+j*stride, output+j, length, stride, columns, add);
    for (; j < columns; ++j)
        Block<Word, Words, 1>(rows, inverse+j*stride, output+j, length, stride, columns, add);
}
#endif

// out = rows * inverse^T, optionally added to out. Inputs start at the
// requested coefficient interval and have the same physical row stride.
inline void Multiply(double* rows, double* inverse, Array2D& out, Array2D& scratch,
                     int stride, int length, bool add = false)
{
#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS) || defined(_WIN32)
    const int height = 2 * sizeof(MlipDoubleVector) / sizeof(double);
    const int cols = out.size2;
    int i = 0;
    if (out.size1 >= height && (scratch.size1 < length || scratch.size2 != height))
        scratch.resize(length, height);
    for (; i+height <= out.size1; i += height) {
        double* packed = scratch.data();
        for (int k = 0; k < length; ++k)
            for (int r = 0; r < height; ++r)
                packed[k*height+r] = rows[(i+r)*stride+k];
        Panel<MlipDoubleVector, 2>(packed, inverse, out.data()+i*cols, length, stride, cols, add);
    }
    // A single frame row and the tail of a site batch need no packing.
    for (; i < out.size1; ++i)
        Panel<double, 1>(rows+i*stride, inverse, out.data()+i*cols, length, stride, cols, add);
#else
    BLAS_M3_equal_M1_mult_M2T(rows, inverse, out.data(), out.size1, out.size2, length, stride, add);
#endif
}

} // namespace grade_projection
#endif
