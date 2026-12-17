/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_CUDA_GRADE_CUH
#define MLIP_CUDA_GRADE_CUH

#include <math_constants.h>

// Complete the coefficient row after the force sweep. Angular derivatives
// live in the former x/y/z columns. Reuse the two radial tables for the
// Chebyshev values, in tiles so this also fits models with R > 2*K.
template<class T>
__device__ void mtpr_grade_row(const MtprFlatPot& p, int tc, const int* type, int count,
                               int cap, const T* distance, const T* angular, T* basis,
                               const T* moment, double* gradient)
{
    const int tid = threadIdx.x, nt = blockDim.x;
    const int span = p.K * p.R;
    const int first = tc * p.C * span, end = first + p.C * span;
    for (int k = tid; k < p.Rsize; k += nt)
        if (k < first || k >= end) gradient[k] = 0;
    for (int k = tid; k < p.C; k += nt) gradient[p.Rsize + k] = (k == tc);
    for (int k = tid; k < p.alpha_scalar_moments; k += nt)
        gradient[p.Rsize + p.C + k] = moment[__ldg(p.amm + k)];

    for (int base = 0; base < p.R; base += 2*p.K) {
        const int n = min(p.R-base, 2*p.K);
        for (int j = tid; j < count; j += nt) {
            const double d = p.repuls && distance[j] <= p.rb_min ? p.rb_min : distance[j];
            const double dm = d - p.rb_max;
            const double x = (2*d - (p.rb_min+p.rb_max))/(p.rb_max-p.rb_min);
            double a = p.rb_scaling * (dm*dm), b = p.rb_scaling * (x*dm*dm);
            for (int k = 0; k < base+n; ++k) {
                if (k >= base) basis[(k-base)*cap+j] = a*p.scaling;
                const double c = 2*x*b-a;
                a = b;
                b = c;
            }
        }
        __syncthreads();
        for (int k = tid; k < p.C*p.K*n; k += nt) {
            const int xi = k % n, pair = k/n, mu = pair % p.K, tn = pair / p.K;
            double sum = 0;
            // Keep each dot product in neighbor order. Load independent
            // operands together, and skip type lookups in a single species.
            if (p.C == 1) {
                #pragma unroll 4
                for (int j = 0; j < count; ++j)
                    sum += angular[mu*cap+j]*basis[xi*cap+j];
            } else {
                #pragma unroll 4
                for (int j = 0; j < count; ++j)
                    if (type[j] == tn)
                        sum += angular[mu*cap+j]*basis[xi*cap+j];
            }
            gradient[first + pair*p.R + base+xi] = sum;
        }
        __syncthreads();
    }
}

// Sum a tile on its producing stream. Independent partials avoid atomic
// floating point updates. On the final pass the streams have all joined.
template<bool FINAL>
__global__ void mtpr_grade_sum(const double* rows, int count, int width, double* sums)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= width) return;
    double sum = 0, correction = 0;
    for (int i = group; i < count; i += gridDim.y*blockDim.y) {
        const double y = rows[size_t(i)*width+k] - correction;
        const double next = sum + y;
        correction = (next-sum) - y;
        sum = next;
    }
    if (FINAL) sums[k] = sum;
    else sums[group*width+k] += sum;
}

// G * inv(A). A block computes a 32-site by 64-column tile. Only its
// absolute row maxima leave the block. The transposed inverse is already
// laid out for contiguous loads. A nonnegative double has the same order
// as its unsigned bit pattern.
__global__ void mtpr_grade_project(const double* rows, const double* inverse,
                                    int count, int width, double* grades)
{
    __shared__ double a[32][17], b[64][17];
    __shared__ double maxima[32][16];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.x*32, col = blockIdx.y*64;
    double acc[4][4] = {};
    for (int k = 0; k < width; k += 16) {
        #pragma unroll
        for (int i = 0; i < 32; i += 8)
            a[y+i][x] = row+y+i < count && k+x < width ? rows[size_t(row+y+i)*width+k+x] : 0;
        #pragma unroll
        for (int j = 0; j < 64; j += 8)
            b[y+j][x] = col+y+j < width && k+x < width ? inverse[size_t(col+y+j)*width+k+x] : 0;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 16; ++t)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[y+i*8][t]*b[x+j*16][t];
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        double g = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const double value = acc[i][j];
            g = isfinite(value) ? fmax(g, fabs(value)) : CUDART_INF;
        }
        maxima[y+8*i][x] = g;
    }
    __syncthreads();
    const int r = y*16+x;
    if (r < 32 && row+r < count) {
        double g = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) g = fmax(g, maxima[r][j]);
        atomicMax(reinterpret_cast<unsigned long long*>(grades+row+r),
                  static_cast<unsigned long long>(__double_as_longlong(g)));
    }
}
#endif
