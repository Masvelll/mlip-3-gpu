/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   CUDA training loss gradient for non-magnetic MTP (see mtpr_cuda_train.h).
 *
 *   Two persistent kernels, each looping over sites with one thread block per site at a time:
 *
 *   train_fwd_kernel   per-neighbor tables -> basic moments (a warp sums four at a time, lanes
 *                      over the neighbors) -> chain forward -> site energy -> chain backward (site-energy
 *                      derivatives) -> moments and derivatives stored per site ("cache") ->
 *                      derivatives w.r.t. the neighbor positions (pieces of basic moments x
 *                      tiles of 32 neighbors, partial sums in a per-block global scratch).
 *                      Forces and stresses are then reduced in fixed order by two small kernels.
 *   train_grad_kernel  the device version of MLMTPR::AccumulateCombinationGradFlat:
 *                      tables -> pass 1 (weighted position derivatives of the basic moments,
 *                      dloss_dsenders) -> chain: forward sweep of dloss_dsenders, then one
 *                      backward sweep of dloss_dmom that also forms the mixed term -> linear
 *                      coefficients -> pass 2 (basic moments contracted per neighbor and radial
 *                      function) -> pass 3 (radial coefficients). Each block accumulates into its
 *                      own slot of a global gradient array; a final kernel sums the slots in
 *                      fixed order, so results do not vary from run to run.
 *
 *   Chain sweeps are level-scheduled: the moments of one dependency level are independent
 *   targets; a group of g lanes (per level or per warp, a power of two up to 32) sums those of a
 *   target and reduces with shuffles. Each block works in one array ("workspace") of dynamic
 *   shared memory whose regions are reused between phases (see the kernels); the moments and
 *   their energy derivatives are either copied into it (if 4 * alpha_moments_count values
 *   fit) or read from the per-site cache in global memory.
 *
 *   The order of the floating-point operations differs from the CPU code (sums in the chain,
 *   neighbor sums, FMA contraction), so results agree with it up to round-off.
 *
 *   Both kernels are templates of the type V of the values within a site (TrainArgs): double, or
 *   float for the experimental precision fp32 of mtpr_train_create(). The least squares are FP64
 *   unless MLIP_GPU_TRAIN_SLAE_FP32 is set.
 *
 *   Environment overrides (testing / tuning):
 *     MLIP_GPU_TRAIN_FAST=1         opt in to precomputed powers, packed chains, Horner evaluation
 *                                   and fast linear fitting. Changes floating-point order.
 *                                   Also caches checkpoint index lists and repeated evaluations.
 *     MLIP_GPU_TRAIN_FAST=ordered  (default) cache the original coordinate powers, keep the original
 *                                   reduction trees and leave Tensor Cores off by default.
 *     MLIP_GPU_TRAIN_FAST=0         original sweeps without caches or reuse.
 *     MLIP_GPU_TRAIN_REUSE=0|1      override reuse of identical BFGS points (mtpr_trainer.cpp)
 *     MLIP_GPU_TRAIN_TENSOR=0|1|cuda  regular, MMA or sparse CUDA for linear fitting.
 *                                   0 and cuda also disable fast FP64 MMA moments.
 *                                   MMA uses compensated TF32 for FP32 linear derivatives.
 *     MLIP_GPU_TRAIN_TPB=<n>        block size of both kernels: 256, 512 (default) or 1024
 *     MLIP_GPU_TRAIN_BPS=[f,]g      resident blocks per SM the kernels are compiled for (register cap);
 *                                   default forward 2, gradient 1 with the moments in shared memory, else 2;
 *                                   with precision fp32 on sm_8x and later 4 for both
 *                                   (1 or 2; also 4 with 512 or 256 threads and 8 with 256)
 *     MLIP_GPU_TRAIN_MS=0|1         moments in shared memory: 1 if they fit, 0 never (default: if they
 *                                   fit, except on sm_9x, where 2 blocks per SM without them are faster,
 *                                   and with precision fp32 on sm_8x and later)
 *     MLIP_GPU_TRAIN_WS=global      workspace in global memory (when shared memory is too small)
 *     MLIP_GPU_TRAIN_PIECE=<n>      basic moments per piece in the position-derivative passes (32)
 *     MLIP_GPU_TRAIN_SHMEM=<bytes>  shared memory per block to assume instead of the device's limit
 *     MLIP_GPU_TRAIN_SLAE=0         least-squares steps on the CPU
 *     MLIP_GPU_TRAIN_SLAE_MIB=<n>   fixed linear batch budget in MiB (1..8192) instead of
 *                                   half the free memory capped at 8 GiB. Keep the same value
 *                                   for every fit when sharing a GPU. Other buffers are extra.
 *     MLIP_GPU_TRAIN_SLAE_FP32=1    with precision fp32 (experimental): the derivative kernel of the least
 *                                   squares in FP32 too (half the workspace; rows and system stay FP64)
 *     MLIP_GPU_TRAIN_JTPB=512       block size of the least-squares derivative kernel (1024 default)
 */
#include "mtpr_cuda_train.h"
#include "mtpr_warp.h"
#include "mtpr_horner.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <limits>
#include <memory>
#include <vector>

// CUDA errors are recovered by the group leader in MtprCudaLoss. Never terminate a rank:
// the other ranks may already be waiting in the next group collective.
#define TRAIN_CHECK(call) do { \
    const cudaError_t e = (call); \
    if (e != cudaSuccess) \
        throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e)); \
    } while (0)

// Phase timing (profiling builds, -DMLIP_TRAIN_TIMING): thread 0 of each block adds the clock
// cycles between phase boundaries (taken after the barriers) to g_train_tt[kernel][phase].
#define TRAIN_NPHASE 12
#ifdef MLIP_TRAIN_TIMING
__device__ unsigned long long g_train_tt[3][TRAIN_NPHASE];
#define TT_INIT long long tt0 = clock64(); unsigned long long tt_acc[TRAIN_NPHASE] = {0};
#define TT(k) if (threadIdx.x == 0) { const long long t1 = clock64(); tt_acc[k] += t1 - tt0; tt0 = t1; }
#define TT_FLUSH(K) if (threadIdx.x == 0) for (int q = 0; q < TRAIN_NPHASE; q++) atomicAdd(&g_train_tt[K][q], tt_acc[q]);
#else
#define TT_INIT
#define TT(k)
#define TT_FLUSH(K)
#endif

//! Level-scheduled chain (device pointers). Level L has targets tgt[lvl[L] .. lvl[L+1]),
//! group size grp[L]; target t has entries ent[es[t] .. es[t+1]), packed as
//! (a | b << 16, c): forward (x, y, c) with arr[w] += c * f(x, y), backward (o, w, c) for the
//! products in which the target is an operand (o is the other operand, w the product).
//! The optional packed schedule uses warp offsets in lvl, (start, width and height)
//! pairs in es, and one destination per lane in tgt. grp is then unused.
struct TrainChain
{
    int nf = 0, nb = 0;
    const int  *f_lvl = nullptr, *f_grp = nullptr, *f_tgt = nullptr, *f_es = nullptr;
    const int2 *f_ent = nullptr;
    const int  *b_lvl = nullptr, *b_grp = nullptr, *b_tgt = nullptr, *b_es = nullptr;
    const int2 *b_ent = nullptr;
};

//! Everything a kernel needs (passed by value). V is the type of the values and of the arithmetic
//! within a site: double, or float (precision fp32, see mtpr_train_create): then the tables, moments,
//! chain sweeps and per-neighbor derivatives are FP32, and FP64 stay the neighbor vectors as
//! uploaded, the site energy sum, the sums over the sites (energies, forces, stresses, the gradient
//! accumulators) and the least squares.
template <class V>
struct TrainArgs
{
    MtprFlatPot P;              // pointers to device memory
    const V* coeffs = nullptr;  // P.coeffs in the value type
    TrainChain CH;
    // basic moments sorted by mu and cut into pieces: piece p is bperm[pc_start[p] .. pc_start[p+1]),
    // all with radial function pc_mu[p]; the pieces of mu are mu_pc[mu] .. mu_pc[mu+1]
    const int *bperm = nullptr, *pc_start = nullptr, *pc_mu = nullptr, *mu_pc = nullptr;
    const int4* aibp = nullptr;     // alpha_index_basic in piece order: aibp[m] = aib[bperm[m]]
    int npieces = 0;
    bool horner = false;           // pieces are complete groups of monomials, see mtpr_horner.h
    MtprTrace trace;
    const int* tiles = nullptr;    // [count][8 descriptors, 64 scatter indices] per angular tile
    // training set
    int nsites = 0, nmax = 0;
    const int *off = nullptr, *center = nullptr, *stype = nullptr, *scfg = nullptr;
    const double *vx = nullptr, *vy = nullptr, *vz = nullptr, *dist = nullptr;
    const int *ntype = nullptr, *natom = nullptr;
    // per site: moments and their site-energy derivatives [s][2][amc]
    V* cache = nullptr;
    // forward outputs
    V *der = nullptr;           // [nnbrs][3] derivative of the site energy w.r.t. the neighbor vector
    double *site_e = nullptr;   // [nsites]
    double *dsum = nullptr;     // [nsites][3] sum of der over the site's neighbors
    double *vir = nullptr;      // [nsites][9] -sum der[a] * vec[b]
    // gradient
    const V *dLdE = nullptr, *dLdF = nullptr, *dLdS = nullptr;
    double* gpart = nullptr;    // [gridDim.x][ncoeff]
    int ncoeff = 0;
    // workspaces
    V* gws = nullptr;           // global workspace (if not in shared memory), ws_stride per block
    size_t ws_stride = 0;
    V* part = nullptr;          // partial sums of the position-derivative passes, part_stride per block
    size_t part_stride = 0;
    int f0 = 0;                 // gradient kernel: base of the last phase's region
    // least squares (train_jac_kernel): the sites [s_begin, s_end) of a batch, whose neighbor entries
    // start at e_begin
    int s_begin = 0, s_end = 0, e_begin = 0;
    V* jn = nullptr;            // [entry - e_begin][3][alpha_scalar_moments] derivatives of the scalar
                                // moments w.r.t. the neighbor vector
    V* bval = nullptr;          // [site - s_begin][alpha_scalar_moments] scalar moments
};

// ---------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------

template <class V>
__device__ inline V warp_sum(V v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

//! Sum of v over the block (fixed order); red has >= 32 values. Ends synchronized.
template <class V>
__device__ inline V block_sum(V v, V* red)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    V t = V(0.0);
    for (int w = 0; w < nw; w++) t += red[w];
    __syncthreads();
    return t;
}

//! Sums over the warp of four per-lane values with 6 shuffles (a butterfly that halves the
//! number of values per lane at the first two steps). Lane l ends with the sum of value l >> 3.
template <class V>
__device__ inline V warp_sum4(V s0, V s1, V s2, V s3)
{
    const int lane = threadIdx.x & 31;
    const bool h16 = lane & 16, h8 = lane & 8;
    V a = h16 ? s0 : s2, b = h16 ? s1 : s3;                // what the partner keeps
    a = __shfl_xor_sync(0xffffffffu, a, 16);
    b = __shfl_xor_sync(0xffffffffu, b, 16);
    const V u0 = (h16 ? s2 : s0) + a, u1 = (h16 ? s3 : s1) + b;
    V c = h8 ? u0 : u1;
    c = __shfl_xor_sync(0xffffffffu, c, 8);
    V v = (h8 ? u1 : u0) + c;
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

//! x^a (as the CPU power tables: 1 * x * x ...) and x^(a-1) (1 if a == 0).
template <class V>
__device__ inline void powers(V x, int a, V& pa, V& pa1)
{
    V q = V(1.0);
    for (int i = 1; i < a; i++) q *= x;
    pa1 = q;
    pa = (a > 0) ? q * x : V(1.0);
}

//! Level-scheduled sweep over the chain: arr[target] += sum over its entries of f(entry).
//! Every thread of the block must call it; ends synchronized.
template <bool BWD, bool PACKED = false, class V, class F>
__device__ inline void run_chain(const TrainChain& C, V* arr, F f)
{
    const int nlev = BWD ? C.nb : C.nf;
    const int* lvl = BWD ? C.b_lvl : C.f_lvl;
    const int* grp = BWD ? C.b_grp : C.f_grp;
    const int* tgt = BWD ? C.b_tgt : C.f_tgt;
    const int* es  = BWD ? C.b_es : C.f_es;
    const int2* ent = BWD ? C.b_ent : C.f_ent;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int L = 0; L < nlev; L++) {
        const int t0 = __ldg(lvl + L), t1 = __ldg(lvl + L + 1);
        if (PACKED) {
            // A whole warp reads a column of 32 terms per iteration.
            // Short rows share a warp. A long row gets up to 32 lanes.
            for (int w = t0 + warp; w < t1; w += nw) {
                const int2 d = __ldg(reinterpret_cast<const int2*>(es) + w);
                const int width = 1 << (unsigned(d.y) >> 16), rows = d.y & 65535;
                const int dst = __ldg(tgt + 32*w + lane);
                int i = 0, pos = d.x + lane;
                V v = V(0);
                // Fetch independent operands before the dependent sum.
                for (; i+3 < rows; i += 4, pos += 128) {
                    int2 ops[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) ops[k] = __ldg(ent + pos + 32*k);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) v += f(ops[k]);
                }
                #pragma unroll 3
                for (; i < rows; ++i, pos += 32) v += f(__ldg(ent + pos));
                for (int o = width >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (dst >= 0) arr[dst] += v;
            }
        } else {
            const int g = __ldg(grp + L);
            const int gpw = 32 / g, sub = lane / g, gl = lane - sub * g;
            // the loop bound is uniform over the warp, so the shuffles see all 32 lanes
            for (int base = t0 + warp * gpw; base < t1; base += nw * gpw) {
                const int t = base + sub;
                V v = V(0.0);
                if (t < t1) {
                    const int e1 = __ldg(es + t + 1);
                    #pragma unroll 4
                    for (int e = __ldg(es + t) + gl; e < e1; e += g) v += f(__ldg(ent + e));
                }
                for (int o = g >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (gl == 0 && t < t1) arr[__ldg(tgt + t)] += v;
            }
        }
        __syncthreads();
    }
}

//! The same sweep (forward schedule only) for gradients with three components, arr[3*m + t]: the
//! target's value is set to the sum of f over its entries (targets start from zero, so no
//! accumulation is needed). f(entry, v0, v1, v2) adds an entry's three terms.
template <bool PACKED, class V, class F>
__device__ inline void run_chain3(const TrainChain& C, V* arr, F f)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int L = 0; L < C.nf; L++) {
        const int t0 = __ldg(C.f_lvl + L), t1 = __ldg(C.f_lvl + L + 1);
        const int g = PACKED ? 32 : __ldg(C.f_grp + L);
        const int gpw = 32 / g, sub = lane / g, gl = lane - sub * g;
        for (int base = t0 + warp * gpw; base < t1; base += nw * gpw) {
            const int t = base + sub;
            V v0 = V(0.0), v1 = V(0.0), v2 = V(0.0);
            int width = g, dst = -1;
            if (PACKED) {
                // One warp per descriptor. Preserve the reduction for
                // each coordinate of the original forward derivative.
                const int2 d = __ldg(reinterpret_cast<const int2*>(C.f_es) + base);
                width = 1 << (unsigned(d.y) >> 16);
                dst = __ldg(C.f_tgt + 32*base + lane);
                const int rows = d.y & 65535;
                #pragma unroll 2
                for (int i = 0; i < rows; ++i)
                    f(__ldg(C.f_ent + d.x + lane + 32*i), v0, v1, v2);
            } else if (t < t1) {
                const int e1 = __ldg(C.f_es + t + 1);
                #pragma unroll 4
                for (int e = __ldg(C.f_es + t) + gl; e < e1; e += g) f(__ldg(C.f_ent + e), v0, v1, v2);
                if (gl == 0) dst = __ldg(C.f_tgt + t);
            }
            for (int o = width >> 1; o > 0; o >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                v2 += __shfl_xor_sync(0xffffffffu, v2, o);
            }
            if (dst >= 0) {
                V* a = arr + 3 * dst;
                a[0] = v0; a[1] = v1; a[2] = v2;
            }
        }
        __syncthreads();
    }
}

// Per-neighbor tables, columns of length n: X, Y, Z, 1/d, 1/d^k (k < max_pow), then optionally
// the weights wx, wy, wz, (w, vec), then optionally the radial functions F[mu] and their
// derivatives G[mu] (scaled, summed with the coefficients of the species pair).
// The fast tables replace inverse distance powers with three normalized
// coordinate power columns per exponent and their three derivatives.
// The ordered tables keep the inverse distance powers and add the three
// unnormalized Cartesian powers, preserving the original products.
enum PowerMode { DIRECT_POWERS, UNIT_POWERS, ORDERED_POWERS };

struct TabCols
{
    int ipk, w, f, g, ncol, xp, yp, zp;
    __device__ TabCols(const MtprFlatPot& P, bool with_w, bool with_fg, PowerMode table = DIRECT_POWERS)
    {
        ipk = 4;
        w = ipk + (table == UNIT_POWERS ? 0 : P.max_aib_pow);
        f = w + (with_w ? 4 : 0);
        g = f + P.K;
        xp = f + (with_fg ? 2 * P.K : 0);
        yp = xp + P.max_aib_pow;
        zp = yp + P.max_aib_pow;
        ncol = table == UNIT_POWERS ? zp + 4*P.max_aib_pow :
               table == ORDERED_POWERS ? zp + P.max_aib_pow : xp;
    }
};

//! Radial basis of distance d, times MLMTPR::scaling: calls out(xi, value, derivative) for
//! xi = 0 .. R-1 (the recursion of mtpr_flat_radial, without arrays).
template <class V, class F>
__device__ inline void radial_basis(const MtprFlatPot& P, V d, F out)
{
    const V rb_min = (V)P.rb_min, rb_max = (V)P.rb_max;
    const bool frozen = P.repuls && d <= rb_min;
    if (frozen) d = rb_min;
    const V mult = V(2.0) / (rb_max - rb_min);
    const V ksi  = (V(2.0) * d - (rb_min + rb_max)) / (rb_max - rb_min);
    const V dm   = d - rb_max;
    const V s    = (V)P.rb_scaling, sc = (V)P.scaling;
    V v2 = V(0.0), v1 = s * (dm * dm), d2 = V(0.0), d1 = s * (V(2.0) * dm);
    out(0, v1 * sc, frozen ? V(0.0) : d1 * sc);
    if (P.R > 1) {
        const V v = s * (ksi * dm * dm), dd = s * (mult * dm * dm + V(2.0) * ksi * dm);
        out(1, v * sc, frozen ? V(0.0) : dd * sc);
        v2 = v1; v1 = v; d2 = d1; d1 = dd;
    }
    for (int xi = 2; xi < P.R; xi++) {
        const V v = V(2.0) * ksi * v1 - v2;
        const V dd = V(2.0) * (mult * v1 + ksi * d1) - d2;
        out(xi, v * sc, frozen ? V(0.0) : dd * sc);
        v2 = v1; v1 = v; d2 = d1; d1 = dd;
    }
}

//! Fill the tables of the site's n neighbors (geometry: a thread per neighbor; radial functions: a
//! thread per (mu, neighbor)). With weights: the derivative weight of neighbor j as in
//! AnyLocalMLIP::AccumulateEFSCombinationGrad, dLdF[center] - dLdF[neighbor] + dLdS * vec.
template <class V, PowerMode TABLE = DIRECT_POWERS, bool VALUES_ONLY = false>
__device__ inline void build_tables(const TrainArgs<V>& A, const TabCols& TC, V* T, int o, int n,
                                    int tc, bool with_w, bool with_fg, const V* fc, const V* sw,
                                    bool need_powers = true)
{
    const MtprFlatPot& P = A.P;
    const int MP = P.max_aib_pow, K = P.K, R = P.R, C = P.C;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const V x = (V)A.vx[o + j], y = (V)A.vy[o + j], z = (V)A.vz[o + j], d = (V)A.dist[o + j];
        T[0*n + j] = x; T[1*n + j] = y; T[2*n + j] = z;
        T[3*n + j] = V(1.0) / d;
        if (TABLE == UNIT_POWERS && need_powers) {
            // With u = x/d, store u^k and k*u^(k-1)/d. The radial
            // derivative accounts for the dependence of d on x, y and z.
            // No division by a Cartesian coordinate, including on an axis.
            const V id = V(1)/d, ux = x*id, uy = y*id, uz = z*id;
            V xx = V(1), yy = V(1), zz = V(1);
            const int dx = TC.xp + 3*MP, dy = TC.yp + 3*MP, dz = TC.zp + 3*MP;
            for (int k = 0; k < MP; ++k) {
                T[(TC.xp+k)*n + j] = xx;
                T[(TC.yp+k)*n + j] = yy;
                T[(TC.zp+k)*n + j] = zz;
                if (!VALUES_ONLY && k+1 < MP) {
                    const V scale = V(k+1)*id;
                    T[(dx+k+1)*n + j] = scale*xx;
                    T[(dy+k+1)*n + j] = scale*yy;
                    T[(dz+k+1)*n + j] = scale*zz;
                }
                xx *= ux; yy *= uy; zz *= uz;
            }
            if (!VALUES_ONLY) T[dx*n + j] = T[dy*n + j] = T[dz*n + j] = V(0);
        } else if (TABLE != UNIT_POWERS) {
            if (TABLE == ORDERED_POWERS) {
                V xx = V(1), yy = V(1), zz = V(1);
                for (int k = 0; k < MP; ++k) {
                    T[(TC.xp+k)*n + j] = xx;
                    T[(TC.yp+k)*n + j] = yy;
                    T[(TC.zp+k)*n + j] = zz;
                    xx *= x; yy *= y; zz *= z;
                }
            }
            V dk = V(1.0);
            T[TC.ipk*n + j] = V(1.0);
            for (int k = 1; k < MP; k++) {
                dk *= d;
                T[(TC.ipk + k)*n + j] = V(1.0) / dk;
            }
        }
        if (with_w) {
            const int nb = A.natom[o + j];
            const V v[3] = {x, y, z};
            V w[3];
            for (int a = 0; a < 3; a++) {
                w[a] = fc[a] - A.dLdF[3*(size_t)nb + a];
                for (int b = 0; b < 3; b++) w[a] += sw[a*3 + b] * v[b];
            }
            T[(TC.w + 0)*n + j] = w[0];
            T[(TC.w + 1)*n + j] = w[1];
            T[(TC.w + 2)*n + j] = w[2];
            const V wv = w[0]*x + w[1]*y + w[2]*z;
            T[(TC.w + 3)*n + j] = wv;
            if (TABLE == UNIT_POWERS && with_fg) {
                // In gradient pass 1 the derivative is along w. Split it
                // once into dr = w.u and du = (w - dr*u)/r, u = v/r.
                // Each power derivative already includes the factor 1/r.
                const V id = T[3*n+j], dr = wv*id;
                T[(TC.w + 3)*n+j] = dr;
                for (int a = 0; a < 3; ++a) {
                    const V dw = w[a] - dr*(v[a]*id);
                    for (int i = 1; i < MP; ++i)
                        T[(TC.xp + (3+a)*MP + i)*n + j] *= dw;
                }
            }
        }
    }
    if (TABLE == UNIT_POWERS && with_w && with_fg) __syncthreads();
    if (with_fg)
        for (int idx = threadIdx.x; idx < K * n; idx += blockDim.x) {
            const int mu = idx / n, j = idx - mu * n;
            const V* cf = A.coeffs + ((tc*C + A.ntype[o + j]) * K + mu) * R;
            V f = V(0.0), g = V(0.0);
            radial_basis(P, (V)A.dist[o + j], [&](int xi, V v, V dv) {
                const V c = __ldg(cf + xi);
                f += c * v;
                g += c * dv;
            });
            T[(TC.f + mu)*n + j] = f;
            T[(TC.g + mu)*n + j] = TABLE == UNIT_POWERS && with_w ? g*T[(TC.w+3)*n + j] : g;
        }
}

//! With unit powers q already includes the exponent and 1/d.
//! The regular path keeps the original unnormalized powers and products.
template <PowerMode TABLE, class V>
__device__ inline void angular(int mp, const V* T, int n, int j, int col, V x, int a, V& p, V& q)
{
    if (TABLE == UNIT_POWERS) {
        p = T[(col + a)*n + j];
        q = T[(col + 3*mp + a)*n + j];
    } else if (TABLE == ORDERED_POWERS) {
        p = T[(col + a)*n + j];
        q = T[(col + (a > 0 ? a-1 : 0))*n + j];
    } else {
        powers(x, a, p, q);
    }
}

// One warp contracts a tile of eight x powers against eight F_mu*y^b*z^c
// columns. For the directional derivative, accumulate dX*B + X*dB using
// the same FP64 accumulator. The products never round to TF32.
__device__ __forceinline__ void angular_mma(double a, double b, double* d)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
#endif
}

template <bool DER, class V>
__device__ inline void angular_tiles(const TrainArgs<V>& A, const TabCols& TC, const V* T, int n, V* sums)
{
    const int lane = threadIdx.x % 32, nw = blockDim.x/32;
    const int mp = A.P.max_aib_pow, delta = 3*mp*n;
    const int count = __ldg(A.tiles);
    for (int q = threadIdx.x/32; q < count; q += nw) {
        const int* tile = A.tiles + 1 + q*MtprHornerPlan::tile_words;
        const unsigned op = __ldg(tile + lane/4);
        const int mu = op & 255, y = (op>>8) & 255, z = (op>>16) & 255;
        const int x = min(mp-1, int(op>>24)+lane/4);
        const int i = __ldg(tile+8+lane*2), j = __ldg(tile+9+lane*2);
        const V* X = T+(TC.xp+x)*n;
        const V* Y = T+(TC.yp+y)*n;
        const V* Z = T+(TC.zp+z)*n;
        const V* F = T+(TC.f+mu)*n;
        const V* G = T+(TC.g+mu)*n;
        double d[2] = {};
        #pragma unroll 4
        for (int k = 0; k < n; k += 4) {
            // Repeat a valid input for the tail, with a zero radial
            // weight. An empty environment never enters this loop.
            const int r = min(n-1, k+lane%4);
            const double px = X[r], py = Y[r], pz = Z[r];
            const double f = k+lane%4 < n ? F[r] : 0.;
            if (DER) {
                const double g = k+lane%4 < n ? G[r] : 0.;
                angular_mma(px, f*(Y[r+delta]*pz + py*Z[r+delta]) + g*py*pz, d);
                angular_mma(X[r+delta], f*py*pz, d);
            } else angular_mma(px, f*py*pz, d);
        }
        if (i >= 0) sums[i] = d[0];
        if (j >= 0) sums[j] = d[1];
    }
}

//! Basic moments of a site from its tables (with radial functions): a warp sums four moments at a
//! time, lanes over the neighbors. Called by every thread of the block; not synchronized.
template <PowerMode TABLE = DIRECT_POWERS, class V>
__device__ inline void basic_moments(const MtprFlatPot& P, const TabCols& TC, const V* T, int n, V* mom,
                                      const int* ids = nullptr, int count = 0)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const int aib = ids ? count : P.aib_count;
    for (int i0 = warp * 4; i0 < aib; i0 += nw * 4) {
        V m[4];
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            m[g] = V(0.0);
            if (i0 + g >= aib) continue;
            const int4 b = __ldg(aib4 + (ids ? __ldg(ids+i0+g) : i0+g));
            const int k = b.y + b.z + b.w;
            const V* Fm = T + (TC.f + b.x)*n;
            const V* ip = T + (TC.ipk + k)*n;
            for (int j = lane; j < n; j += 32) {
                V px, py, pz, q;
                if (TABLE == UNIT_POWERS) {
                    px = T[(TC.xp+b.y)*n+j];
                    py = T[(TC.yp+b.z)*n+j];
                    pz = T[(TC.zp+b.w)*n+j];
                } else {
                    angular<TABLE>(P.max_aib_pow, T, n, j, TC.xp, T[0*n + j], b.y, px, q);
                    angular<TABLE>(P.max_aib_pow, T, n, j, TC.yp, T[1*n + j], b.z, py, q);
                    angular<TABLE>(P.max_aib_pow, T, n, j, TC.zp, T[2*n + j], b.w, pz, q);
                }
                m[g] += (TABLE == UNIT_POWERS ? Fm[j] : Fm[j] * ip[j]) * (px * py * pz);
            }
        }
        const V v = warp_sum4(m[0], m[1], m[2], m[3]);
        const int i = i0 + (lane >> 3);
        if ((lane & 7) == 0 && i < aib) mom[ids ? __ldg(ids+i) : i] = v;
    }
}

// ---------------------------------------------------------------------------------------
// Forward kernel
// ---------------------------------------------------------------------------------------
// Workspace (values of type V): mom [0, amc), sed [amc, 2 amc). The tables live at [aib, ...) while
// only the basic moments are live (pass 1), and again in pass 2 after the basic sed have been moved
// to [0, aib).

template <int MAXT, int MINB, bool WSG, class V, PowerMode TABLE = DIRECT_POWERS>
__global__ void __launch_bounds__(MAXT, MINB) train_fwd_kernel(TrainArgs<V> A)
{
    constexpr bool FAST = TABLE == UNIT_POWERS;
    extern __shared__ double dsh[];
    __shared__ double red[32];
    V* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : reinterpret_cast<V*>(dsh);
    V* const part = A.part + blockIdx.x * A.part_stride;
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, C = P.C;
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nt >> 5;
    const int lin = P.Rsize;
    const TabCols TC(P, false, true, TABLE);
    V* const mom = ws;
    V* const sed = ws + amc;
    TT_INIT

    for (int s = blockIdx.x; s < A.nsites; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s];
        V* const T = ws + aib;

        // Only this pass uses values without the power derivatives.
        // The separate Jacobian builder still needs both tables.
        build_tables<V, TABLE, true>(A, TC, T, o, n, tc, false, true, nullptr, nullptr);
        __syncthreads();
        TT(0)

        // ---- pass 1: basic moments ----
        if (FAST && sizeof(V) == 8 && A.tiles) angular_tiles<false>(A, TC, T, n, mom);
        else basic_moments<TABLE>(P, TC, T, n, mom, FAST ? A.trace.ids : nullptr, A.trace.direct);
        __syncthreads();
        if (FAST) mtpr_take_traces(A.trace, mom);
        TT(1)
        for (int m = aib + tid; m < amc; m += nt) mom[m] = V(0.0);
        for (int m = tid; m < amc; m += nt) sed[m] = V(0.0);
        __syncthreads();
        TT(2)

        // ---- chain forward, site energy, chain backward ----
        run_chain<false, TABLE != DIRECT_POWERS>(A.CH, mom, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return (V)e.y * mom[u & 0xFFFF] * mom[u >> 16];
        });
        TT(3)

        // the site energy is summed in FP64 in either precision (the species constants can be large)
        double ep = 0.0;
        for (int i = tid; i < P.alpha_scalar_moments; i += nt) {
            const double c = __ldg(P.coeffs + lin + C + i);
            const int a = __ldg(P.amm + i);
            ep += c * mom[a];
            sed[a] = (V)c;
        }
        if (P.repuls)
            for (int j = tid; j < n; j += nt) {
                const double d = A.dist[o + j];
                if (d < P.rb_min) ep += 10000.0 * (exp(-10.0*(d - 1.0)) - exp(-10.0*(P.rb_min - 1.0)));
            }
        const double energy = block_sum(ep, red) + __ldg(P.coeffs + lin + tc);
        TT(4)

        run_chain<true, TABLE != DIRECT_POWERS>(A.CH, sed, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return sed[u >> 16] * (V)e.y * mom[u & 0xFFFF];
        });
        TT(5)

        if (A.cache) {
            V* cm = A.cache + (size_t)s * 2 * amc;
            for (int m = tid; m < 2 * amc; m += nt) cm[m] = ws[m];
        }
        __syncthreads();
        for (int m = tid; m < aib; m += nt) ws[m] = sed[__ldg(A.bperm + m)];   // basic sed, piece order, to [0, aib)
        __syncthreads();
        const V* const sb = ws;
        TT(6)

        build_tables<V, TABLE>(A, TC, T, o, n, tc, false, true, nullptr, nullptr, !A.horner);
        __syncthreads();
        TT(7)

        // ---- pass 2: derivatives w.r.t. the neighbor vectors, per (piece, tile of 32 neighbors) ----
        const int ntiles = (n + 31) >> 5;
        for (int task = warp; task < A.npieces * ntiles; task += nw) {
            const int p = task / ntiles;
            const int j = (task - p * ntiles) * 32 + lane;
            const bool act = j < n;
            const int jj = act ? j : 0;
            const V x = T[0*n + jj], y = T[1*n + jj], z = T[2*n + jj], id = T[3*n + jj];
            const int mu = __ldg(A.pc_mu + p);
            const V fm = T[(TC.f + mu)*n + jj], gm = T[(TC.g + mu)*n + jj];
            V gx = V(0.0), gy = V(0.0), gz = V(0.0);
            if (FAST && A.horner) {
                // d(F(r) P(u))/dv = u F' P + (F/r) (I - uu^T) grad P
                const int start = __ldg(A.pc_start + p);
                const int h = p - __ldg(A.mu_pc + mu), t = __ldg(A.mu_pc + mu + 1) - p - 1;
                const V ux = x*id, uy = y*id, uz = z*id;
                V value, dx, dy, dz, unused;
                mtpr_horner<false>(sb+start, sb+start, h, t, ux, uy, uz, value, dx, dy, dz, unused);
                const V fd = fm*id, r = gm*value - fd*(dx*ux + dy*uy + dz*uz);
                gx = ux*r + fd*dx;
                gy = uy*r + fd*dy;
                gz = uz*r + fd*dz;
            } else {
                const int m1 = __ldg(A.pc_start + p + 1);
                for (int m = __ldg(A.pc_start + p); m < m1; m++) {
                    const int4 b = __ldg(A.aibp + m);
                    const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                    const V sd = sb[m];
                    const V ipk = FAST ? V(1) : T[(TC.ipk + k)*n + jj];
                    V px, qx, py, qy, pz, qz;
                    angular<TABLE>(P.max_aib_pow, T, n, jj, TC.xp, x, ax, px, qx);
                    angular<TABLE>(P.max_aib_pow, T, n, jj, TC.yp, y, ay, py, qy);
                    angular<TABLE>(P.max_aib_pow, T, n, jj, TC.zp, z, az, pz, qz);
                    const V val = fm * ipk;
                    const V dod = (gm * ipk - k * val * id) * id;
                    const V m0 = px * py * pz * dod;
                    gx += sd * (m0 * x + (FAST || ax ? val * (FAST ? 1 : ax) * qx * py * pz : V(0.0)));
                    gy += sd * (m0 * y + (FAST || ay ? val * (FAST ? 1 : ay) * px * qy * pz : V(0.0)));
                    gz += sd * (m0 * z + (FAST || az ? val * (FAST ? 1 : az) * px * py * qz : V(0.0)));
                }
            }
            if (act) {
                part[(p*3 + 0)*A.nmax + j] = gx;
                part[(p*3 + 1)*A.nmax + j] = gy;
                part[(p*3 + 2)*A.nmax + j] = gz;
            }
        }
        __syncthreads();
        TT(8)

        // ---- per (component, neighbor): sums over the pieces; then the site sums of the derivatives
        // and the virial (the basic sed and the tables are dead: ws[0, 3n) holds the derivatives,
        // ws[3n, 3n + 12 nw) the reduction scratch) ----
        V* const gs = ws;
        V* const rs = ws + 3 * n;
        for (int idx = tid; idx < 3 * n; idx += nt) {
            const int a = idx / n, j = idx - a * n;
            const double d = A.dist[o + j];
            V g = V(0.0);
            if (P.repuls && d < P.rb_min) {
                const double v = a == 0 ? A.vx[o + j] : a == 1 ? A.vy[o + j] : A.vz[o + j];
                g = (V)(-10.0 * 10000.0 * (exp(-10.0*(d - 1.0)) / d) * v);
            }
            for (int p = 0; p < A.npieces; p++) g += part[(p*3 + a)*A.nmax + j];
            gs[a*n + j] = g;
            A.der[3*(size_t)(o + j) + a] = g;
        }
        __syncthreads();
        V acc[12] = {V(0.0)};
        for (int j = tid; j < n; j += nt) {
            const V g[3] = {gs[j], gs[n + j], gs[2*n + j]};
            const V v[3] = {(V)A.vx[o + j], (V)A.vy[o + j], (V)A.vz[o + j]};
            for (int a = 0; a < 3; a++) {
                acc[a] += g[a];
                for (int b = 0; b < 3; b++) acc[3 + a*3 + b] -= g[a] * v[b];
            }
        }
        for (int q = 0; q < 12; q++) acc[q] = warp_sum(acc[q]);
        if (lane == 0)
            for (int q = 0; q < 12; q++) rs[warp*12 + q] = acc[q];
        __syncthreads();
        if (tid < 12) {
            V t = V(0.0);
            for (int w = 0; w < nw; w++) t += rs[w*12 + tid];
            if (tid < 3) A.dsum[(size_t)s*3 + tid] = t;
            else         A.vir[(size_t)s*9 + tid - 3] = t;
        }
        if (tid == 0) A.site_e[s] = energy;
        __syncthreads();
        TT(9)
    }
    TT_FLUSH(0)
}

//! force[a] = sum of dsum over the sites centered on a - sum of der over the entries naming a.
template <class V>
__global__ void train_force_kernel(int natoms, const int* a_site_off, const int* a_site,
                                   const int* a_rev_off, const int* a_rev,
                                   const double* dsum, const V* der, double* force)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= natoms) return;
    double f[3] = {0.0, 0.0, 0.0};
    for (int k = a_site_off[a]; k < a_site_off[a + 1]; k++)
        for (int c = 0; c < 3; c++) f[c] += dsum[3*(size_t)a_site[k] + c];
    for (int k = a_rev_off[a]; k < a_rev_off[a + 1]; k++)
        for (int c = 0; c < 3; c++) f[c] -= der[3*(size_t)a_rev[k] + c];
    for (int c = 0; c < 3; c++) force[3*(size_t)a + c] = f[c];
}

//! Per configuration: energy = sum of site energies, stress = sum of site virials.
__global__ void train_cfg_kernel(int ncfgs, const int* cfg_site_off, const double* site_e,
                                 const double* vir, double* cfg_e, double* cfg_s)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncfgs) return;
    double e = 0.0, w[9] = {0.0};
    for (int s = cfg_site_off[c]; s < cfg_site_off[c + 1]; s++) {
        e += site_e[s];
        for (int q = 0; q < 9; q++) w[q] += vir[9*(size_t)s + q];
    }
    cfg_e[c] = e;
    for (int q = 0; q < 9; q++) cfg_s[9*(size_t)c + q] = w[q];
}

// ---------------------------------------------------------------------------------------
// Gradient kernel
// ---------------------------------------------------------------------------------------
// Workspace (values of type V): ds = dloss_dsenders [0, amc), dm = dloss_dmom [amc, 2 amc), and with MSW
// the moments [2 amc, 3 amc) and their energy derivatives [3 amc, 4 amc). Phase 1 (tables +
// pass 1) keeps the tables at [aib, ...); the last phase (pass 2 + 3) moves dm and sed of the
// basic moments to [f0, f0 + 2 aib) and keeps its tables after them.

template <int MAXT, int MINB, bool WSG, bool MSW, class V, PowerMode TABLE = DIRECT_POWERS>
__global__ void __launch_bounds__(MAXT, MINB) train_grad_kernel(TrainArgs<V> A)
{
    constexpr bool FAST = TABLE == UNIT_POWERS;
    extern __shared__ double dsh[];
    V* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : reinterpret_cast<V*>(dsh);
    V* const part = A.part + blockIdx.x * A.part_stride;
    double* const gp = A.gpart + (size_t)blockIdx.x * A.ncoeff;     // sums over the sites: FP64
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, C = P.C, K = P.K, R = P.R;
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nt >> 5;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const int lin = P.Rsize;
    const TabCols T1C(P, true, true, TABLE);
    const TabCols T2C(P, true, false, TABLE);
    V* const ds = ws;
    V* const dm = ws + amc;
    TT_INIT

    for (int s = blockIdx.x; s < A.nsites; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s], cf = A.scfg[s];
        const V sew = A.dLdE[cf];
        V sw[9], fc[3];
        for (int q = 0; q < 9; q++) sw[q] = A.dLdS[9*(size_t)cf + q];
        const int cen = A.center[s];
        for (int a = 0; a < 3; a++) fc[a] = A.dLdF[3*(size_t)cen + a];

        // ---- phase 1: tables, pass 1 (dloss_dsenders of the basic moments) ----
        V* T = ws + aib;
        build_tables<V, TABLE>(A, T1C, T, o, n, tc, true, true, fc, sw);
        __syncthreads();
        TT(0)

        const int* ids = FAST ? A.trace.ids : nullptr;
        const int count = ids ? A.trace.direct : aib;
        if (FAST && sizeof(V) == 8 && A.tiles) angular_tiles<true>(A, T1C, T, n, ds);
        else for (int i0 = warp * 4; i0 < count; i0 += nw * 4) {
            V sum[4];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                sum[g] = V(0.0);
                if (i0 + g >= count) continue;
                const int4 b = __ldg(aib4 + (ids ? __ldg(ids+i0+g) : i0+g));
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const V* Fm = T + (T1C.f + b.x)*n;
                const V* Gm = T + (T1C.g + b.x)*n;
                const V* ip = T + (T1C.ipk + k)*n;
                for (int j = lane; j < n; j += 32) {
                    const V x = T[0*n + j], y = T[1*n + j], z = T[2*n + j], id = T[3*n + j];
                    V px, qx, py, qy, pz, qz;
                    angular<TABLE>(P.max_aib_pow, T, n, j, T1C.xp, x, ax, px, qx);
                    angular<TABLE>(P.max_aib_pow, T, n, j, T1C.yp, y, ay, py, qy);
                    angular<TABLE>(P.max_aib_pow, T, n, j, T1C.zp, z, az, pz, qz);
                    if (FAST) {
                        const V xy = px*py;
                        const V da = (qx*py + px*qy)*pz + xy*qz;
                        sum[g] += Fm[j]*da + Gm[j]*xy*pz;
                    } else {
                        const V val = Fm[j]*ip[j];
                        const V dod = (Gm[j]*ip[j] - k*val*id)*id;
                        V t = px * py * pz * dod * T[(T1C.w + 3)*n + j];
                        if (ax) t += val * ax * qx * py * pz * T[(T1C.w + 0)*n + j];
                        if (ay) t += val * ay * px * qy * pz * T[(T1C.w + 1)*n + j];
                        if (az) t += val * az * px * py * qz * T[(T1C.w + 2)*n + j];
                        sum[g] += t;
                    }
                }
            }
            const V v = warp_sum4(sum[0], sum[1], sum[2], sum[3]);
            const int i = i0 + (lane >> 3);
            if ((lane & 7) == 0 && i < count) ds[ids ? __ldg(ids+i) : i] = v;
        }
        __syncthreads();
        if (FAST) mtpr_take_traces(A.trace, ds);
        TT(1)

        // ---- phase 2: the chain ----
        const V* const cm = A.cache + (size_t)s * 2 * amc;
        const V* mv = cm;
        const V* sd = cm + amc;
        if (MSW) {
            V* m2 = ws + 2 * amc;
            for (int m = tid; m < 2 * amc; m += nt) m2[m] = cm[m];
            mv = m2; sd = m2 + amc;
        }
        for (int m = aib + tid; m < amc; m += nt) ds[m] = V(0.0);
        for (int m = tid; m < amc; m += nt) dm[m] = (m < aib) ? sew * cm[amc + m] : V(0.0);
        __syncthreads();
        TT(2)

        // dloss_dsenders forward: ds[w] += c * (ds[y] mv[x] + ds[x] mv[y])
        run_chain<false, TABLE != DIRECT_POWERS>(A.CH, ds, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            const int x = u & 0xFFFF, y = u >> 16;
            const V c = e.y;
            return ds[y] * c * mv[x] + ds[x] * c * mv[y];
        });
        TT(3)
        // dloss_dmom backward, with the mixed term: dm[t] += c * (ds[o] sed[w] + dm[w] mv[o])
        run_chain<true, TABLE != DIRECT_POWERS>(A.CH, dm, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            const int oo = u & 0xFFFF, w = u >> 16;
            const V c = e.y;
            return ds[oo] * sd[w] * c + dm[w] * c * mv[oo];
        });
        TT(4)

        // ---- linear coefficients ----
        for (int i = tid; i < P.alpha_scalar_moments; i += nt) {
            const int a = __ldg(P.amm + i);
            gp[lin + C + i] += sew * mv[a] + ds[a];
        }
        if (tid == 0) gp[lin + tc] += sew;
        __syncthreads();
        TT(5)

        // ---- phase 3: pass 2 (contractions per piece and neighbor), pass 3 ----
        V* const dmb = ws + A.f0;
        V* const sdb = dmb + aib;
        for (int m = tid; m < aib; m += nt) {          // piece order
            const int i = __ldg(A.bperm + m);
            dmb[m] = dm[i];
            sdb[m] = sd[i];
        }
        __syncthreads();
        T = sdb + aib;
        build_tables<V, TABLE>(A, T2C, T, o, n, tc, true, false, fc, sw, !A.horner);
        __syncthreads();
        TT(6)

        const int ntiles = (n + 31) >> 5;
        for (int task = warp; task < A.npieces * ntiles; task += nw) {
            const int p = task / ntiles;
            const int j = (task - p * ntiles) * 32 + lane;
            const bool act = j < n;
            const int jj = act ? j : 0;
            const V x = T[0*n + jj], y = T[1*n + jj], z = T[2*n + jj];
            const V wx = T[(T2C.w + 0)*n + jj], wy = T[(T2C.w + 1)*n + jj], wz = T[(T2C.w + 2)*n + jj];
            V a0 = V(0.0), a1 = V(0.0), a2 = V(0.0), a3 = V(0.0);
            if (FAST && A.horner) {
                const int start = __ldg(A.pc_start + p), mu = __ldg(A.pc_mu + p);
                const int h = p - __ldg(A.mu_pc + mu), t = __ldg(A.mu_pc + mu + 1) - p - 1;
                const V id = T[3*n+jj], ux = x*id, uy = y*id, uz = z*id;
                V dx, dy, dz;
                mtpr_horner<true>(sdb+start, dmb+start, h, t, ux, uy, uz, a1, dx, dy, dz, a0);
                // Euler's identity gives sum(k * coefficient * monomial)
                // as u dot grad P, including groups with mixed degrees.
                a2 = dx*ux + dy*uy + dz*uz;
                a3 = id*(dx*wx + dy*wy + dz*wz);
            } else {
                const int m1 = __ldg(A.pc_start + p + 1);
                for (int m = __ldg(A.pc_start + p); m < m1; m++) {
                    const int4 b = __ldg(A.aibp + m);
                    const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                    const V sdi = sdb[m], dmi = dmb[m];
                    const V ipk = FAST ? V(1) : T[(T2C.ipk + k)*n + jj];
                    V px, qx, py, qy, pz, qz;
                    angular<TABLE>(P.max_aib_pow, T, n, jj, T2C.xp, x, ax, px, qx);
                    angular<TABLE>(P.max_aib_pow, T, n, jj, T2C.yp, y, ay, py, qy);
                    angular<TABLE>(P.max_aib_pow, T, n, jj, T2C.zp, z, az, pz, qz);
                    const V Pv = px * py * pz;
                    const V dPx = FAST || ax ? (FAST ? 1 : ax) * qx * py * pz : V(0.0);
                    const V dPy = FAST || ay ? (FAST ? 1 : ay) * px * qy * pz : V(0.0);
                    const V dPz = FAST || az ? (FAST ? 1 : az) * px * py * qz : V(0.0);
                    const V e = ipk * Pv;
                    a0 += dmi * e;
                    a1 += sdi * e;
                    a2 += sdi * k * e;
                    if (TABLE == ORDERED_POWERS) {
                        // With the cached Cartesian powers nvcc can fuse the y
                        // product instead of the x product. Match the ordinary
                        // kernel by rounding the y product before the first add.
                        const V dy = sizeof(V) == 4 ? V(__fmul_rn(wy, dPy)) : V(__dmul_rn(wy, dPy));
                        a3 += sdi * ipk * (dy + wx * dPx + wz * dPz);
                    } else {
                        a3 += sdi * ipk * (wx * dPx + wy * dPy + wz * dPz);
                    }
                }
            }
            if (act) {
                part[(p*4 + 0)*A.nmax + j] = a0;
                part[(p*4 + 1)*A.nmax + j] = a1;
                part[(p*4 + 2)*A.nmax + j] = a2;
                part[(p*4 + 3)*A.nmax + j] = a3;
            }
        }
        __syncthreads();
        TT(7)

        // per (mu, j): the sums over the pieces of mu combined as in pass 3 of the CPU code;
        // per j: the radial basis
        // Horner evaluation leaves the power columns unused.
        V* const AB = T + (FAST && A.horner ? T2C.xp : T2C.ncol) * n;  // [mu][a, b][j]
        V* const RV = AB + 2 * K * n;          // [xi][j]
        V* const RD = RV + R * n;
        for (int idx = tid; idx < K * n; idx += nt) {
            const int mu = idx / n, j = idx - mu * n;
            V a0 = V(0.0), a1 = V(0.0), a2 = V(0.0), a3 = V(0.0);
            for (int p = __ldg(A.mu_pc + mu); p < __ldg(A.mu_pc + mu + 1); p++) {
                a0 += part[(p*4 + 0)*A.nmax + j];
                a1 += part[(p*4 + 1)*A.nmax + j];
                a2 += part[(p*4 + 2)*A.nmax + j];
                a3 += part[(p*4 + 3)*A.nmax + j];
            }
            const V id = T[3*n + j];
            const V wvd = T[(T2C.w + 3)*n + j] * id;
            AB[(mu*2 + 0)*n + j] = a0 + a3 - wvd * id * a2;
            AB[(mu*2 + 1)*n + j] = wvd * a1;
        }
        for (int j = tid; j < n; j += nt)
            radial_basis(P, (V)A.dist[o + j], [&](int xi, V v, V dv) {
                RV[xi*n + j] = v;
                RD[xi*n + j] = dv;
            });
        __syncthreads();
        TT(8)

        // radial coefficients of the species pairs (tc, tj): a warp per (mu, xi), lanes over the neighbors
        for (int task = warp; task < K * R; task += nw) {
            const int mu = task / R, xi = task - mu * R;
            const V* a = AB + (mu*2 + 0)*n;
            const V* b = AB + (mu*2 + 1)*n;
            const V* rv = RV + xi * n;
            const V* rd = RD + xi * n;
            for (int tj = 0; tj < C; tj++) {
                V g = V(0.0);
                for (int j = lane; j < n; j += 32)
                    if (__ldg(A.ntype + o + j) == tj) g += rv[j] * a[j] + rd[j] * b[j];
                g = warp_sum(g);
                if (lane == 0) gp[(tc*C + tj)*K*R + mu*R + xi] += g;
            }
        }
        __syncthreads();
        TT(9)
    }
    TT_FLUSH(1)
}

//! grad[c] = sum over the block slots (fixed order).
__global__ void train_grad_reduce(const double* gpart, int nslots, int ncoeff, double* grad)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncoeff) return;
    double g = 0.0;
    for (int b = 0; b < nslots; b++) g += gpart[(size_t)b * ncoeff + c];
    grad[c] = g;
}


// ---------------------------------------------------------------------------------------
// Least squares for the linear coefficients (MTPR_trainer::AddToSLAE on the device)
// ---------------------------------------------------------------------------------------
// The rows of the SLAE are, per configuration, its energy, the forces on its atoms and its stresses as
// linear functions of the C + alpha_scalar_moments linear coefficients (MLMTPR::CalcEFSComponents):
// species counts and sums of the scalar moments for the energy, sums of their derivatives w.r.t. the
// neighbor vectors for forces and stresses.
//
// train_jac_kernel (one block per site at a time): the moments, then, per neighbor j, the derivatives
// of all moments w.r.t. the three components of j's vector, by forward differentiation through the
// chain (the three-component sweep run_chain3); the scalar moments' derivatives go to jn. Workspace:
// moments [0, amc), derivatives [amc, 4 amc) (also the tables while the moments are computed), then
// neighbor j's values. Then slae_*_rows assemble the rows of a batch of configurations, slae_syrk /
// slae_reduce accumulate sum_r w_r x_r x_r^T and slae_gemv sum_r w_r y_r x_r, all in fixed order.
// With V = float (MLIP_GPU_TRAIN_SLAE_FP32, experimental) the moments and their derivatives are FP32
// and the workspace half as large; the rows are summed, and the system accumulated, in FP64.

template <int MAXT, bool WSG, class V, bool PACKED>
__global__ void __launch_bounds__(MAXT, 1) train_jac_kernel(TrainArgs<V> A)
{
    extern __shared__ double dsh[];
    V* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : reinterpret_cast<V*>(dsh);
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, K = P.K, MP = P.max_aib_pow;
    const int nsc = P.alpha_scalar_moments;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const TabCols TC(P, false, true);
    V* const mom = ws;
    V* const g = ws + amc;                     // [3*m + t]
    V* const nb = ws + 4 * amc;                // x, y, z, 1/d, 1/d^k (MP), F (K), G (K) of neighbor j
    TT_INIT

    for (int s = A.s_begin + blockIdx.x; s < A.s_end; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s];

        // ---- moments ----
        build_tables<V>(A, TC, g, o, n, tc, false, true, nullptr, nullptr);
        __syncthreads();
        basic_moments(P, TC, g, n, mom);
        __syncthreads();
        for (int m = aib + tid; m < amc; m += nt) mom[m] = V(0.0);
        __syncthreads();
        run_chain<false, PACKED>(A.CH, mom, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return (V)e.y * mom[u & 0xFFFF] * mom[u >> 16];
        });
        for (int i = tid; i < nsc; i += nt) A.bval[(size_t)(s - A.s_begin) * nsc + i] = mom[__ldg(P.amm + i)];
        TT(0)

        // ---- derivatives w.r.t. each neighbor's vector ----
        for (int j = 0; j < n; j++) {
            if (tid == 0) {
                const V d = (V)A.dist[o + j];
                nb[0] = (V)A.vx[o + j]; nb[1] = (V)A.vy[o + j]; nb[2] = (V)A.vz[o + j];
                nb[3] = V(1.0) / d;
                V dk = V(1.0);
                nb[4] = V(1.0);
                for (int k = 1; k < MP; k++) { dk *= d; nb[4 + k] = V(1.0) / dk; }
            }
            for (int mu = tid; mu < K; mu += nt) {
                const V* cf = A.coeffs + ((tc * P.C + A.ntype[o + j]) * K + mu) * P.R;
                V f = V(0.0), gg = V(0.0);
                radial_basis(P, (V)A.dist[o + j], [&](int xi, V v, V dv) {
                    const V c = __ldg(cf + xi);
                    f += c * v;
                    gg += c * dv;
                });
                nb[4 + MP + mu] = f;
                nb[4 + MP + K + mu] = gg;
            }
            __syncthreads();
            TT(1)

            // basic moments: the derivative of their term of neighbor j
            const V x = nb[0], y = nb[1], z = nb[2], id = nb[3];
            for (int i = tid; i < aib; i += nt) {
                const int4 b = __ldg(aib4 + i);
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const V ipk = nb[4 + k];
                const V val = nb[4 + MP + b.x] * ipk;
                const V dod = (nb[4 + MP + K + b.x] * ipk - k * val * id) * id;
                V px, qx, py, qy, pz, qz;
                powers(x, ax, px, qx);
                powers(y, ay, py, qy);
                powers(z, az, pz, qz);
                const V m0 = px * py * pz * dod;
                g[3*i + 0] = m0 * x + (ax ? val * ax * qx * py * pz : V(0.0));
                g[3*i + 1] = m0 * y + (ay ? val * ay * px * qy * pz : V(0.0));
                g[3*i + 2] = m0 * z + (az ? val * az * px * py * qz : V(0.0));
            }
            __syncthreads();
            TT(2)

            run_chain3<PACKED>(A.CH, g, [&](int2 e, V& v0, V& v1, V& v2) {
                const unsigned u = (unsigned)e.x;
                const int xm = u & 0xFFFF, ym = u >> 16;
                const V c = e.y, mx = mom[xm], my = mom[ym];
                const V* gx = g + 3 * xm;
                const V* gy = g + 3 * ym;
                v0 += c * (gx[0] * my + mx * gy[0]);
                v1 += c * (gx[1] * my + mx * gy[1]);
                v2 += c * (gx[2] * my + mx * gy[2]);
            });
            TT(3)

            V* out = A.jn + (size_t)(o + j - A.e_begin) * 3 * nsc;
            for (int idx = tid; idx < 3 * nsc; idx += nt) {
                const int a = idx / nsc, i = idx - a * nsc;
                out[idx] = g[3 * __ldg(P.amm + i) + a];
            }
            __syncthreads();
            TT(4)
        }
    }
    TT_FLUSH(2)
}

//! Arguments of the row assembly of a batch of configurations [c0, c1).
template <class V>
struct SlaeRows
{
    int c0, c1, n, C, nsc;
    int s0, e0, a0, r0;             // first site, entry, atom and row of the batch
    const int *cfg_site_off, *cfg_atom_off, *row_off, *atom_cfg, *off, *stype;
    const int *a_site_off, *a_site, *a_rev_off, *a_rev;
    const double *vx, *vy, *vz;
    const V *jn, *bval;
    double* X;                      // [row - r0][n]
};

//! Energy rows: species counts, then the scalar moments summed over the sites.
template <class V>
__global__ void slae_energy_rows(SlaeRows<V> Q)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)(Q.c1 - Q.c0) * Q.n) return;
    const int c = Q.c0 + (int)(idx / Q.n), k = (int)(idx % Q.n);
    double v = 0.0;
    for (int s = Q.cfg_site_off[c]; s < Q.cfg_site_off[c + 1]; s++)
        v += (k < Q.C) ? (Q.stype[s] == k ? 1.0 : 0.0) : Q.bval[(size_t)(s - Q.s0) * Q.nsc + k - Q.C];
    Q.X[(size_t)(Q.row_off[c] - Q.r0) * Q.n + k] = v;
}

//! Force rows, (atom, a): the derivatives of the sites centered on the atom minus those of the
//! entries naming it as a neighbor (as MLMTPR::CalcEFSComponents).
template <class V>
__global__ void slae_force_rows(SlaeRows<V> Q, int natoms_batch)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)natoms_batch * 3 * Q.n) return;
    const int k = (int)(idx % Q.n);
    const int aa = (int)(idx / Q.n);
    const int atom = Q.a0 + aa / 3, a = aa % 3;
    const int c = Q.atom_cfg[atom];
    double v = 0.0;
    if (k >= Q.C) {
        const int i = k - Q.C;
        for (int q = Q.a_site_off[atom]; q < Q.a_site_off[atom + 1]; q++) {
            const int s = Q.a_site[q];
            for (int e = Q.off[s]; e < Q.off[s + 1]; e++)
                v += Q.jn[((size_t)(e - Q.e0) * 3 + a) * Q.nsc + i];
        }
        for (int q = Q.a_rev_off[atom]; q < Q.a_rev_off[atom + 1]; q++)
            v -= Q.jn[((size_t)(Q.a_rev[q] - Q.e0) * 3 + a) * Q.nsc + i];
    }
    const int row = Q.row_off[c] - Q.r0 + 1 + 3 * (atom - Q.cfg_atom_off[c]) + a;
    Q.X[(size_t)row * Q.n + k] = v;
}

//! Stress rows, (a, b): minus the derivatives times the neighbor vectors, summed over the configuration.
template <class V>
__global__ void slae_stress_rows(SlaeRows<V> Q)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)(Q.c1 - Q.c0) * 9 * Q.n) return;
    const int k = (int)(idx % Q.n);
    const int cab = (int)(idx / Q.n);
    const int c = Q.c0 + cab / 9, ab = cab % 9, a = ab / 3, b = ab % 3;
    double v = 0.0;
    if (k >= Q.C) {
        const int i = k - Q.C;
        const double* vb = b == 0 ? Q.vx : b == 1 ? Q.vy : Q.vz;
        for (int e = Q.off[Q.cfg_site_off[c]]; e < Q.off[Q.cfg_site_off[c + 1]]; e++)
            v -= Q.jn[((size_t)(e - Q.e0) * 3 + a) * Q.nsc + i] * vb[e];
    }
    const int natoms = Q.cfg_atom_off[c + 1] - Q.cfg_atom_off[c];
    const int row = Q.row_off[c] - Q.r0 + 1 + 3 * natoms + ab;
    Q.X[(size_t)row * Q.n + k] = v;
}

#define SLAE_TILE 64
#define SLAE_KC 16

//! part[chunk][i][j] = sum over the chunk's rows r of w_r X[r][i] X[r][j], for the 64 x 64 tiles with
//! I <= J (blockIdx.x enumerates them); 256 threads, each 4 x 4 elements.
__global__ void __launch_bounds__(256) slae_syrk(const double* X, const double* w, int rows, int n,
                                                 int chunk_rows, double* part)
{
    __shared__ double As[SLAE_KC][SLAE_TILE], Bs[SLAE_KC][SLAE_TILE];
    const int nt = (n + SLAE_TILE - 1) / SLAE_TILE;
    int p = blockIdx.x, I = 0;
    while (p >= nt - I) { p -= nt - I; I++; }
    const int J = I + p;
    const int r_begin = blockIdx.y * chunk_rows, r_end = min(rows, r_begin + chunk_rows);
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    double acc[4][4] = {{0.0}};
    for (int r0 = r_begin; r0 < r_end; r0 += SLAE_KC) {
        for (int q = threadIdx.x; q < SLAE_KC * SLAE_TILE; q += blockDim.x) {
            const int kk = q / SLAE_TILE, cc = q % SLAE_TILE, r = r0 + kk;
            const int ci = I * SLAE_TILE + cc, cj = J * SLAE_TILE + cc;
            const bool ok = r < r_end;
            As[kk][cc] = (ok && ci < n) ? w[r] * X[(size_t)r * n + ci] : 0.0;
            Bs[kk][cc] = (ok && cj < n) ? X[(size_t)r * n + cj] : 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < SLAE_KC; kk++) {
            double a[4], b[4];
            for (int q = 0; q < 4; q++) { a[q] = As[kk][ty * 4 + q]; b[q] = Bs[kk][tx * 4 + q]; }
            for (int q = 0; q < 4; q++)
                for (int u = 0; u < 4; u++) acc[q][u] += a[q] * b[u];
        }
        __syncthreads();
    }
    double* M = part + (size_t)blockIdx.y * n * n;
    for (int q = 0; q < 4; q++)
        for (int u = 0; u < 4; u++) {
            const int i = I * SLAE_TILE + ty * 4 + q, j = J * SLAE_TILE + tx * 4 + u;
            if (i < n && j < n) M[(size_t)i * n + j] = acc[q][u];
        }
}

//! M[i][j] += sum of the chunks' parts, for j >= i.
__global__ void slae_reduce(const double* part, int nchunks, int n, double* M)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)n * n) return;
    const int i = (int)(idx / n), j = (int)(idx % n);
    if (j < i) return;
    double v = 0.0;
    for (int c = 0; c < nchunks; c++) v += part[(size_t)c * n * n + idx];
    M[idx] += v;
}

//! v[k] += sum_r w_r y_r X[r][k].
__global__ void slae_gemv(const double* X, const double* w, const double* y, int rows, int n, double* v)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    double s = 0.0;
    for (int r = 0; r < rows; r++) s += w[r] * y[r] * X[(size_t)r * n + k];
    v[k] += s;
}

#include "mtpr_cuda_jac.cuh"

// ---------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------

template <class T> static T* dev_alloc(size_t n)
{
    if (n > std::numeric_limits<size_t>::max() / sizeof(T))
        throw std::runtime_error("GPU training allocation size overflow");
    T* p = nullptr;
    TRAIN_CHECK(cudaMalloc(&p, sizeof(T) * (n > 0 ? n : 1)));
    return p;
}

template <class T> static T* dev_upload(const T* h, size_t n)
{
    T* p = dev_alloc<T>(n);
    try {
        if (n > 0) TRAIN_CHECK(cudaMemcpy(p, h, sizeof(T) * n, cudaMemcpyHostToDevice));
    } catch (...) { cudaFree(p); throw; }
    return p;
}

struct MtprCudaTrain
{
    MtprFlatPot Pd;                         // pointers to device memory
    bool f32 = false;                       // FP32 values within a site (the value type V of the kernels is float)
    size_t vs = sizeof(double);             // size of such a value
    int ncoeff = 0;
    double* d_coeffs = nullptr;
    float* d_coeffs_f = nullptr;            // the same as floats (f32)
    std::vector<float> h_f;                 // host scratch for uploads as floats
    int *d_aib = nullptr, *d_ait = nullptr, *d_amm = nullptr;
    TrainChain chain;
    int* d_chain = nullptr;
    TrainChain packed;
    int* d_packed = nullptr;
    PowerMode powers = DIRECT_POWERS;
    bool ordered = false, wide = false, sparse_jac = false;
    MtprJacPlan jac_plan;
    TrainJac jac;
    int fwd_threads = 512, grad_threads = 512;
    int h_ait_target_min = 0;              // smallest product target of the chain
    int npieces = 0;
    bool horner = false;
    MtprTrace trace;
    const int* tiles = nullptr;
    int* d_pieces = nullptr;                // [bperm (aib)] [pc_start (np+1)] [pc_mu (np)] [mu_pc (K+1)]
    int* d_aibp = nullptr;                  // alpha_index_basic in piece order
    std::vector<void*> set_bufs;            // training-set and output buffers

    // training set
    int nsites = 0, nnbrs = 0, natoms = 0, ncfgs = 0, nmax = 0;
    int *d_off = nullptr, *d_center = nullptr, *d_stype = nullptr, *d_scfg = nullptr;
    double *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr, *d_dist = nullptr;
    int *d_ntype = nullptr, *d_natom = nullptr;
    int *d_cfg_site_off = nullptr, *d_a_site_off = nullptr, *d_a_site = nullptr;
    int *d_a_rev_off = nullptr, *d_a_rev = nullptr;
    double *d_site_e = nullptr, *d_dsum = nullptr, *d_vir = nullptr;
    double *d_force = nullptr, *d_cfg_e = nullptr, *d_cfg_s = nullptr;
    double *d_gpart = nullptr, *d_grad = nullptr;
    // arrays of values of the site precision (float with f32, else double)
    void *d_cache = nullptr, *d_der = nullptr;
    void *d_dLdE = nullptr, *d_dLdF = nullptr, *d_dLdS = nullptr;
    void *d_ws_f = nullptr, *d_ws_g = nullptr, *d_part = nullptr;

    // kernel configuration
    int max_shmem = 48 * 1024, nsm = 1, cc_major = 0, cc_minor = 0;
    int tpb = 512, piece = 32;
    int bps_f = 2, bps_g = 0;               // min. resident blocks per SM asked of the compiler (0: by mode)
    int lb_f = 2, lb_g = 2;                 // launch-bounds instantiation (lb_index)
    bool wsg = false, msw = false;
    int grid_f = 1, grid_g = 1;
    size_t ws_f = 0, ws_g = 0;              // workspace values per block
    int f0 = 0;
    char info[512] = {0};

    // least squares
    bool slae_ok = false, slae_wsg = false;
    bool slae_f32 = false;                  // FP32 derivative kernel (needs f32)
    size_t ws_j = 0;                        // derivative kernel workspace, values per block
    int grid_j = 1, nrows = 0, tpb_j = 1024;
    int *d_cfg_atom_off = nullptr, *d_row_off = nullptr, *d_atom_cfg = nullptr;
    std::vector<int> h_cfg_site_off, h_cfg_atom_off, h_row_off, h_site_off;
    std::vector<int> batch;                 // configuration boundaries of the batches
    std::vector<void*> slae_bufs;
    void *d_jn = nullptr, *d_bval = nullptr, *d_ws_j = nullptr;     // values of the derivative kernel (slae_f32)
    double *d_X = nullptr, *d_w = nullptr, *d_y = nullptr;
    double *d_spart = nullptr, *d_M = nullptr, *d_v = nullptr;
    int nchunks = 8;
};

//! Level schedule of the chain as one int array:
//! [f_ent (2 nfe)] [b_ent (2 nbe)] [f_lvl] [f_grp] [f_tgt] [f_es] [b_lvl] [b_grp] [b_tgt] [b_es].
static bool build_train_chain(const MtprFlatPot& Ph, std::vector<int>& buf, int off[10],
                              int* nf, int* nb, std::string& why)
{
    const int n = Ph.ait_count, amc = Ph.alpha_moments_count;
    const int* A = Ph.ait;
    if (amc > 65536) { why = "more than 65536 moments"; return false; }
    std::vector<int> last_write(amc, -1), lvl(amc, 0);
    for (int i = 0; i < n; i++) {
        if (A[4*i] == A[4*i + 3] || A[4*i + 1] == A[4*i + 3]) { why = "chain product overwrites a factor"; return false; }
        last_write[A[4*i + 3]] = i;
    }
    for (int i = 0; i < n; i++) {
        const int x = A[4*i], y = A[4*i + 1], w = A[4*i + 3];
        if (last_write[x] > i || last_write[y] > i) { why = "chain is not in dependency order"; return false; }
        lvl[w] = std::max(lvl[w], 1 + std::max(lvl[x], lvl[y]));
    }
    int maxl = 0;
    for (int m = 0; m < amc; m++) maxl = std::max(maxl, lvl[m]);

    auto pack = [](int a, int b) { return (int)((unsigned)a | ((unsigned)b << 16)); };
    // group size: the largest power of two (<= 32) not above the mean entries per target
    auto group = [](size_t ents, size_t tgts) {
        int g = 1;
        while (g < 32 && (size_t)(2 * g) * tgts <= ents) g *= 2;
        return g;
    };
    // targets of a level, longest entry lists first
    auto order = [&](std::vector<int>& t, const std::vector<std::vector<int>>& lists) {
        std::stable_sort(t.begin(), t.end(), [&](int a, int b) { return lists[a].size() > lists[b].size(); });
    };

    std::vector<std::vector<int>> fw(amc), bw(amc);     // packed (a | b << 16, c) pairs
    for (int i = 0; i < n; i++) {
        const int x = A[4*i], y = A[4*i + 1], c = A[4*i + 2], w = A[4*i + 3];
        fw[w].push_back(pack(x, y)); fw[w].push_back(c);
    }
    for (int i = n - 1; i >= 0; i--) {
        const int x = A[4*i], y = A[4*i + 1], c = A[4*i + 2], w = A[4*i + 3];
        bw[y].push_back(pack(x, w)); bw[y].push_back(c);
        bw[x].push_back(pack(y, w)); bw[x].push_back(c);
    }

    std::vector<int> f_ent, b_ent, f_lvl, f_grp, f_tgt, f_es, b_lvl, b_grp, b_tgt, b_es;
    auto emit = [&](const std::vector<std::vector<int>>& lists, int L, std::vector<int>& ent,
                    std::vector<int>& lv, std::vector<int>& gr, std::vector<int>& tg, std::vector<int>& es) {
        std::vector<int> t;
        size_t ne = 0;
        for (int m = 0; m < amc; m++)
            if (lvl[m] == L && !lists[m].empty()) { t.push_back(m); ne += lists[m].size() / 2; }
        if (t.empty()) return;
        order(t, lists);
        lv.push_back((int)tg.size());
        gr.push_back(group(ne, t.size()));
        for (int m : t) {
            tg.push_back(m);
            es.push_back((int)ent.size() / 2);
            ent.insert(ent.end(), lists[m].begin(), lists[m].end());
        }
    };
    for (int L = 1; L <= maxl; L++) emit(fw, L, f_ent, f_lvl, f_grp, f_tgt, f_es);
    for (int L = maxl - 1; L >= 0; L--) emit(bw, L, b_ent, b_lvl, b_grp, b_tgt, b_es);
    *nf = (int)f_lvl.size();
    *nb = (int)b_lvl.size();
    f_lvl.push_back((int)f_tgt.size()); f_es.push_back((int)f_ent.size() / 2);
    b_lvl.push_back((int)b_tgt.size()); b_es.push_back((int)b_ent.size() / 2);

    const std::vector<int>* parts[10] = {&f_ent, &b_ent, &f_lvl, &f_grp, &f_tgt, &f_es,
                                         &b_lvl, &b_grp, &b_tgt, &b_es};
    buf.clear();
    for (int k = 0; k < 10; k++) {
        off[k] = (int)buf.size();               // the int2 parts come first: 8-byte aligned
        buf.insert(buf.end(), parts[k]->begin(), parts[k]->end());
    }
    return true;
}

// Repack a valid, longest-first train schedule. Consecutive lanes now read
// consecutive products even across targets. Choose a reduction width per
// warp to limit the cost of the longest row in each group.
static void pack_train_chain(MtprCudaTrain* T, const std::vector<int>& src, const int off[10])
{
    std::vector<int> buf;
    int positions[2][4];
    for (int dir = 0; dir < 2; ++dir) {
        const int nlev = dir ? T->chain.nb : T->chain.nf;
        const int* entries = src.data() + off[dir];
        const int* levels = src.data() + off[2 + 4*dir];
        const int* targets = src.data() + off[4 + 4*dir];
        const int* starts = src.data() + off[5 + 4*dir];
        std::vector<int> ent, desc, dst, boundaries;
        size_t remaining = size_t(1) << 23;
        for (int l = 0; l < nlev; ++l) {
            boundaries.push_back(int(desc.size()/2));
            if (!mtpr_warp_rows(levels[l], levels[l+1],
                    [&](int t) { return targets[t]; },
                    [&](int t) { return starts[t+1] - starts[t]; },
                    [&](int t, int i) {
                        const int k = 2*(starts[t]+i);
                        return std::make_pair(entries[k], entries[k+1]);
                    }, 0u, remaining, ent, desc, dst, T->ordered ? src[off[3+4*dir]+l] : 0)) return;
        }
        boundaries.push_back(int(desc.size()/2));
        if (buf.size() & 1) buf.push_back(0);
        positions[dir][0] = int(buf.size());
        buf.insert(buf.end(), ent.begin(), ent.end());
        positions[dir][1] = int(buf.size());
        buf.insert(buf.end(), desc.begin(), desc.end());
        positions[dir][2] = int(buf.size());
        buf.insert(buf.end(), boundaries.begin(), boundaries.end());
        positions[dir][3] = int(buf.size());
        buf.insert(buf.end(), dst.begin(), dst.end());
    }
    int* p = T->d_packed = dev_upload(buf.data(), buf.size());
    TrainChain& c = T->packed;
    c.nf = T->chain.nf; c.nb = T->chain.nb;
    c.f_ent = reinterpret_cast<const int2*>(p + positions[0][0]);
    c.f_es = p + positions[0][1]; c.f_lvl = p + positions[0][2]; c.f_tgt = p + positions[0][3];
    c.b_ent = reinterpret_cast<const int2*>(p + positions[1][0]);
    c.b_es = p + positions[1][1]; c.b_lvl = p + positions[1][2]; c.b_tgt = p + positions[1][3];
}

static void set_why(char* why, int len, const std::string& s)
{
    if (why && len > 0) { std::strncpy(why, s.c_str(), len - 1); why[len - 1] = 0; }
}

MtprCudaTrain* mtpr_train_create(const MtprFlatPot& Ph, char* why, int why_len, bool fp32)
{
    std::string reason;
    {
        std::vector<char> seen(Ph.alpha_moments_count, 0);
        for (int i = 0; i < Ph.alpha_scalar_moments; i++) {
            if (seen[Ph.amm[i]]) { set_why(why, why_len, "alpha_moment_mapping not unique"); return nullptr; }
            seen[Ph.amm[i]] = 1;
        }
    }
    std::vector<int> cbuf;
    int coff[10], nf = 0, nb = 0;
    if (Ph.ait_count > 0 && !build_train_chain(Ph, cbuf, coff, &nf, &nb, reason)) {
        set_why(why, why_len, reason);
        return nullptr;
    }

    std::unique_ptr<MtprCudaTrain, decltype(&mtpr_train_free)> owner(new MtprCudaTrain(), mtpr_train_free);
    MtprCudaTrain* T = owner.get();
    T->Pd = Ph;
    T->f32 = fp32;
    T->vs = fp32 ? sizeof(float) : sizeof(double);
    T->ncoeff = Ph.Rsize + Ph.C + Ph.alpha_scalar_moments;
    T->d_coeffs = dev_upload(Ph.coeffs, T->ncoeff);
    if (fp32) {
        T->h_f.assign(Ph.coeffs, Ph.coeffs + T->ncoeff);
        T->d_coeffs_f = dev_upload(T->h_f.data(), T->ncoeff);
    }
    T->d_aib = dev_upload(Ph.aib, 4 * (size_t)Ph.aib_count);
    T->d_ait = dev_upload(Ph.ait, 4 * (size_t)Ph.ait_count);
    T->d_amm = dev_upload(Ph.amm, (size_t)Ph.alpha_scalar_moments);
    T->Pd.coeffs = T->d_coeffs; T->Pd.aib = T->d_aib; T->Pd.ait = T->d_ait; T->Pd.amm = T->d_amm;
    T->h_ait_target_min = Ph.alpha_moments_count;
    for (int i = 0; i < Ph.ait_count; i++) T->h_ait_target_min = std::min(T->h_ait_target_min, Ph.ait[4*i + 3]);

    if (Ph.ait_count > 0) {
        T->d_chain = dev_upload(cbuf.data(), cbuf.size());
        TrainChain& c = T->chain;
        c.nf = nf; c.nb = nb;
        c.f_ent = reinterpret_cast<const int2*>(T->d_chain + coff[0]);
        c.b_ent = reinterpret_cast<const int2*>(T->d_chain + coff[1]);
        c.f_lvl = T->d_chain + coff[2]; c.f_grp = T->d_chain + coff[3];
        c.f_tgt = T->d_chain + coff[4]; c.f_es = T->d_chain + coff[5];
        c.b_lvl = T->d_chain + coff[6]; c.b_grp = T->d_chain + coff[7];
        c.b_tgt = T->d_chain + coff[8]; c.b_es = T->d_chain + coff[9];
    }

    if (const char* e = std::getenv("MLIP_GPU_TRAIN_PIECE")) T->piece = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_TPB")) {
        const int v = std::atoi(e);
        if (v == 256 || v == 512 || v == 1024) T->tpb = v;
    }
    int dev = 0;
    TRAIN_CHECK(cudaGetDevice(&dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->max_shmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->nsm, cudaDevAttrMultiProcessorCount, dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
    const int minor = T->cc_minor;
    // FP32 values take half the registers and half the shared memory: four blocks of 512 threads per SM
    // (A100, levels 16 and 24 and Pd: 1.2 - 1.5 times faster than two; RTX 4500: no slower;
    // fp32_training_plan.md §7.5). Older devices keep the FP64 settings (not measured).
    if (fp32 && T->cc_major >= 8) { T->bps_f = 4; T->bps_g = 4; }
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_BPS")) {        // "f,g" or "g"
        int a = 0, b = 0;
        if (std::sscanf(e, "%d,%d", &a, &b) == 2) { T->bps_f = a; T->bps_g = b; }
        else if (std::sscanf(e, "%d", &a) == 1) T->bps_g = a;
    }

    // Unset selects the ordered mode, which keeps the original reduction
    // trees. Any value other than "1" or "ordered" restores the original sweeps.
    const char* fast = std::getenv("MLIP_GPU_TRAIN_FAST");
    T->ordered = !fast || std::strcmp(fast, "ordered") == 0;
    const bool opt = fast && std::strcmp(fast, "1") == 0;
    const char* tensor = std::getenv("MLIP_GPU_TRAIN_TENSOR");
    const bool columns = tensor && std::strcmp(tensor, "cuda") == 0;
    T->sparse_jac = T->cc_major >= 8 && (tensor ? columns || std::strcmp(tensor, "1") == 0 : opt);
    if ((opt || T->ordered) && T->cc_major >= 8 && T->tpb == 512 && Ph.ait_count > 0 &&
        !std::getenv("MLIP_GPU_TRAIN_BPS") && !std::getenv("MLIP_GPU_TRAIN_MS"))
        pack_train_chain(T, cbuf, coff);

    const char* slae = std::getenv("MLIP_GPU_TRAIN_SLAE");
    if (T->sparse_jac && Ph.ait_count > 0 && (!slae || std::atoi(slae) != 0)) {
        const char* e32 = std::getenv("MLIP_GPU_TRAIN_SLAE_FP32");
        const bool fp64 = !(fp32 && e32 && std::atoi(e32) != 0);
        const bool ada = T->cc_major == 8 && minor == 9;
        // Avoid padded products on Ada for FP64. An explicit override
        // permits a direct comparison with the MMA path on this GPU.
        if (columns || !fp64 || ada || ((T->cc_major == 8 || T->cc_major == 9) && minor == 0))
            T->jac_plan.build(Ph, columns || (ada && fp64 && !tensor));
    }

    // For complete bases one piece is a polynomial group. The generic
    // path partitions moments by radial channel into fixed-size runs.
    {
        const int aib = Ph.aib_count, K = Ph.K;
        MtprHornerPlan plan;
        auto& bperm = plan.order;
        auto& pc_start = plan.start;
        auto& pc_mu = plan.channel;
        auto& mu_pc = plan.offsets;
        T->horner = opt && T->d_packed && !std::getenv("MLIP_GPU_TRAIN_PIECE") && plan.build(Ph);
        if (!T->horner) {
            plan = MtprHornerPlan();
            bperm.resize(aib);
            for (int i = 0; i < aib; i++) bperm[i] = i;
            std::stable_sort(bperm.begin(), bperm.end(), [&](int a, int b) { return Ph.aib[4*a] < Ph.aib[4*b]; });
            mu_pc.resize(K+1);
            int i = 0;
            for (int mu = 0; mu < K; mu++) {
                mu_pc[mu] = (int)pc_mu.size();
                int i1 = i;
                while (i1 < aib && Ph.aib[4*bperm[i1]] == mu) i1++;
                const int cnt = i1 - i;
                const int np = (cnt + T->piece - 1) / T->piece;
                for (int q = 0; q < np; q++) {          // np pieces of nearly equal size
                    pc_start.push_back(i + (int)((long)cnt * q / np));
                    pc_mu.push_back(mu);
                }
                i = i1;
            }
            mu_pc[K] = (int)pc_mu.size();
            pc_start.push_back(aib);
        }
        T->npieces = (int)pc_mu.size();
        std::vector<int> pbuf(bperm);
        pbuf.insert(pbuf.end(), pc_start.begin(), pc_start.end());
        pbuf.insert(pbuf.end(), pc_mu.begin(), pc_mu.end());
        pbuf.insert(pbuf.end(), mu_pc.begin(), mu_pc.end());
        // Only use FP64 MMA where measured. A lower-architecture PTX
        // image JIT-compiled on an A100 lacks the inline instructions.
        bool mma = T->horner && !fp32 && T->cc_major == 8 && minor == 0 &&
                   (!tensor || std::strcmp(tensor, "1") == 0);
        if (mma) {
            cudaFuncAttributes attr;
            TRAIN_CHECK(cudaFuncGetAttributes(&attr, (train_fwd_kernel<512, 2, false, double, UNIT_POWERS>)));
            mma = attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
        }
        const size_t tile_offset = mma ? plan.append_tiles(pbuf) : 0;
        const size_t trace_offset = T->horner && !mma ? plan.append_traces(Ph, pbuf, T->trace) : 0;
        T->d_pieces = dev_upload(pbuf.data(), pbuf.size());
        if (mma) T->tiles = T->d_pieces + tile_offset;
        if (T->trace.levels) T->trace.ids = T->d_pieces + trace_offset;
        std::vector<int> aibp(4 * (size_t)aib);
        for (int m = 0; m < aib; m++)
            for (int q = 0; q < 4; q++) aibp[4*m + q] = Ph.aib[4*bperm[m] + q];
        T->d_aibp = dev_upload(aibp.data(), aibp.size());
    }

    return owner.release();
}

static void free_set(MtprCudaTrain* T)
{
    for (void* p : T->set_bufs) cudaFree(p);
    T->set_bufs.clear();
    for (void* p : T->slae_bufs) cudaFree(p);
    T->slae_bufs.clear();
    T->batch.clear();
    T->jac = TrainJac();
}

void mtpr_train_free(MtprCudaTrain* T)
{
    if (!T) return;
    free_set(T);
    cudaFree(T->d_coeffs); cudaFree(T->d_coeffs_f); cudaFree(T->d_aib); cudaFree(T->d_ait); cudaFree(T->d_amm);
    if (T->d_chain) cudaFree(T->d_chain);
    if (T->d_packed) cudaFree(T->d_packed);
    cudaFree(T->d_pieces);
    cudaFree(T->d_aibp);
    delete T;
}

static const double* train_coeffs(const MtprCudaTrain* T, double) { return T->d_coeffs; }
static const float*  train_coeffs(const MtprCudaTrain* T, float)  { return T->d_coeffs_f; }

//! Fill the kernel arguments. V must be the site precision of T, except for the least squares,
//! which have their own (slae_f32) and use none of the arrays of the site precision.
template <class V>
static TrainArgs<V> make_args(MtprCudaTrain* T)
{
    TrainArgs<V> A;
    A.P = T->Pd;
    A.coeffs = train_coeffs(T, V());
    A.CH = T->chain;
    const int aib = T->Pd.aib_count;
    A.bperm = T->d_pieces;
    A.pc_start = A.bperm + aib;
    A.pc_mu = A.pc_start + T->npieces + 1;
    A.mu_pc = A.pc_mu + T->npieces;
    A.aibp = reinterpret_cast<const int4*>(T->d_aibp);
    A.npieces = T->npieces;
    A.horner = T->horner && T->powers == UNIT_POWERS;
    if (A.horner) {
        A.trace = T->trace;
        A.tiles = T->tiles;
    }
    A.nsites = T->nsites; A.nmax = T->nmax;
    A.off = T->d_off; A.center = T->d_center; A.stype = T->d_stype; A.scfg = T->d_scfg;
    A.vx = T->d_vx; A.vy = T->d_vy; A.vz = T->d_vz; A.dist = T->d_dist;
    A.ntype = T->d_ntype; A.natom = T->d_natom;
    A.cache = static_cast<V*>(T->d_cache);
    A.der = static_cast<V*>(T->d_der); A.site_e = T->d_site_e; A.dsum = T->d_dsum; A.vir = T->d_vir;
    A.dLdE = static_cast<const V*>(T->d_dLdE); A.dLdF = static_cast<const V*>(T->d_dLdF);
    A.dLdS = static_cast<const V*>(T->d_dLdS);
    A.gpart = T->d_gpart; A.ncoeff = T->ncoeff;
    A.part_stride = (size_t)T->npieces * 4 * std::max(T->nmax, 1);
    A.part = static_cast<V*>(T->d_part);
    A.f0 = T->f0;
    return A;
}

template <class V> using TrainKernel = void (*)(TrainArgs<V>);

// Instantiated launch bounds (block size, min. resident blocks per SM; the register cap is
// 64K / (block size x blocks)): 256x2, 512x1, 512x2, 1024x1, and for the FP32 experiments (a float
// takes one register, not two) 512x4, 256x4, 256x8.
static int lb_index(int tpb, int minb)
{
    if (tpb <= 256) return minb >= 8 ? 6 : (minb >= 4 ? 5 : 0);
    if (tpb <= 512) return minb >= 4 ? 4 : (minb >= 2 ? 2 : 1);
    return 3;
}

template <class V>
static TrainKernel<V> fwd_kernel(int lb, bool wsg, PowerMode powers)
{
    if (powers == UNIT_POWERS && lb == 5) return train_fwd_kernel<256, 4, false, V, UNIT_POWERS>;
    if (powers == UNIT_POWERS) return train_fwd_kernel<512, sizeof(V) == 4 ? 4 : 2, false, V, UNIT_POWERS>;
    if (powers == ORDERED_POWERS) return train_fwd_kernel<512, sizeof(V) == 4 ? 4 : 2, false, V, ORDERED_POWERS>;
    static const TrainKernel<V> k[7][2] = {
        {train_fwd_kernel<256, 2, false, V>,  train_fwd_kernel<256, 2, true, V>},
        {train_fwd_kernel<512, 1, false, V>,  train_fwd_kernel<512, 1, true, V>},
        {train_fwd_kernel<512, 2, false, V>,  train_fwd_kernel<512, 2, true, V>},
        {train_fwd_kernel<1024, 1, false, V>, train_fwd_kernel<1024, 1, true, V>},
        {train_fwd_kernel<512, 4, false, V>,  train_fwd_kernel<512, 4, true, V>},
        {train_fwd_kernel<256, 4, false, V>,  train_fwd_kernel<256, 4, true, V>},
        {train_fwd_kernel<256, 8, false, V>,  train_fwd_kernel<256, 8, true, V>}};
    return k[lb][wsg ? 1 : 0];
}

template <class V>
static TrainKernel<V> grad_kernel(int lb, bool wsg, bool msw, PowerMode powers, bool wide)
{
    if (wide && powers == ORDERED_POWERS) return train_grad_kernel<1024, 1, false, true, V, ORDERED_POWERS>;
    if (wide) return train_grad_kernel<1024, 1, false, true, V, UNIT_POWERS>;
    if (powers == UNIT_POWERS) {
        if (msw) return train_grad_kernel<512, 1, false, true, V, UNIT_POWERS>;
        return train_grad_kernel<512, sizeof(V) == 4 ? 4 : 2, false, false, V, UNIT_POWERS>;
    }
    if (powers == ORDERED_POWERS) {
        if (msw) return train_grad_kernel<512, 1, false, true, V, ORDERED_POWERS>;
        return train_grad_kernel<512, sizeof(V) == 4 ? 4 : 2, false, false, V, ORDERED_POWERS>;
    }
    static const TrainKernel<V> k[7][3] = {
        {train_grad_kernel<256, 2, false, false, V>,  train_grad_kernel<256, 2, false, true, V>,  train_grad_kernel<256, 2, true, false, V>},
        {train_grad_kernel<512, 1, false, false, V>,  train_grad_kernel<512, 1, false, true, V>,  train_grad_kernel<512, 1, true, false, V>},
        {train_grad_kernel<512, 2, false, false, V>,  train_grad_kernel<512, 2, false, true, V>,  train_grad_kernel<512, 2, true, false, V>},
        {train_grad_kernel<1024, 1, false, false, V>, train_grad_kernel<1024, 1, false, true, V>, train_grad_kernel<1024, 1, true, false, V>},
        {train_grad_kernel<512, 4, false, false, V>,  train_grad_kernel<512, 4, false, true, V>,  train_grad_kernel<512, 4, true, false, V>},
        {train_grad_kernel<256, 4, false, false, V>,  train_grad_kernel<256, 4, false, true, V>,  train_grad_kernel<256, 4, true, false, V>},
        {train_grad_kernel<256, 8, false, false, V>,  train_grad_kernel<256, 8, false, true, V>,  train_grad_kernel<256, 8, true, false, V>}};
    return k[lb][wsg ? 2 : (msw ? 1 : 0)];
}

// The kernels of T's site precision, as the CUDA runtime takes them.
static const void* fwd_fn(const MtprCudaTrain* T, int lb, bool wsg)
{
    return T->f32 ? (const void*)fwd_kernel<float>(lb, wsg, T->powers) : (const void*)fwd_kernel<double>(lb, wsg, T->powers);
}

static const void* grad_fn(const MtprCudaTrain* T, int lb, bool wsg, bool msw)
{
    return T->f32 ? (const void*)grad_kernel<float>(lb, wsg, msw, T->powers, T->wide)
                  : (const void*)grad_kernel<double>(lb, wsg, msw, T->powers, T->wide);
}

//! Device array of n floats or doubles.
static void* dev_alloc_vals(bool f32, size_t n)
{
    return f32 ? (void*)dev_alloc<float>(n) : (void*)dev_alloc<double>(n);
}

//! Upload n host doubles into such an array.
static void upload_vals(MtprCudaTrain* T, void* dst, const double* src, size_t n)
{
    if (!T->f32) {
        TRAIN_CHECK(cudaMemcpy(dst, src, sizeof(double) * n, cudaMemcpyHostToDevice));
        return;
    }
    T->h_f.assign(src, src + n);
    TRAIN_CHECK(cudaMemcpy(dst, T->h_f.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
}

//! Static shared memory of a kernel (bytes); false if it cannot be queried (no code for the device).
static bool static_shmem(const void* k, size_t* bytes)
{
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *bytes = a.sharedSizeBytes;
    return true;
}

template <class V, bool PACKED>
static TrainKernel<V> jac_kernel(int tpb, bool wsg)
{
    if (tpb > 512) return wsg ? train_jac_kernel<1024, true, V, PACKED> : train_jac_kernel<1024, false, V, PACKED>;
    return wsg ? train_jac_kernel<512, true, V, PACKED> : train_jac_kernel<512, false, V, PACKED>;
}

template <class V>
static TrainKernel<V> jac_kernel(const MtprCudaTrain* T)
{
    return T->powers == ORDERED_POWERS ? jac_kernel<V, true>(T->tpb_j, T->slae_wsg)
                                       : jac_kernel<V, false>(T->tpb_j, T->slae_wsg);
}

static const void* jac_fn(const MtprCudaTrain* T)
{
    return T->slae_f32 ? (const void*)jac_kernel<float>(T) : (const void*)jac_kernel<double>(T);
}

//! Persistent grid size: resident blocks per SM x SMs (at most one block per site). 0, with the
//! reason in why, if the kernel cannot run with `shmem` bytes of dynamic shared memory.
static int persistent_grid(MtprCudaTrain* T, const void* k, size_t shmem, int threads, std::string& why)
{
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem) != cudaSuccess) {
        why = "a kernel cannot get " + std::to_string(shmem) + " bytes of shared memory (" +
              cudaGetErrorString(cudaGetLastError()) + ")";
        return 0;
    }
    if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
        cudaGetLastError();                 // only a hint; not supported everywhere
    int per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, threads, shmem) != cudaSuccess || per_sm < 1) {
        const cudaError_t e = cudaGetLastError();
        why = "a kernel with " + std::to_string(shmem) + " bytes of shared memory cannot be resident (" +
              (e != cudaSuccess ? cudaGetErrorString(e) : "no block fits on a multiprocessor") + ")";
        return 0;
    }
    return std::max(1, std::min(T->nsites, per_sm * T->nsm));
}

bool mtpr_train_upload_set(MtprCudaTrain* T, const MtprTrainSet& S, char* why, int why_len)
{
    free_set(T);
    const MtprFlatPot& P = T->Pd;
    const int amc = P.alpha_moments_count, aib = P.aib_count, K = P.K, R = P.R, MP = P.max_aib_pow;
    T->nsites = S.nsites; T->nnbrs = S.nnbrs; T->natoms = S.natoms; T->ncfgs = S.ncfgs;
    T->nmax = 0;
    for (int s = 0; s < S.nsites; s++) T->nmax = std::max(T->nmax, S.site_off[s + 1] - S.site_off[s]);
    const size_t nmax = (size_t)T->nmax;

    // workspace sizes (values of the site precision; the least squares' in doubles), see the kernels
    const size_t tf = 4 + MP + 2 * (size_t)K;                   // forward tables
    const size_t t1 = 4 + MP + 4 + 2 * (size_t)K;               // gradient phase 1 tables
    const size_t t2 = 4 + MP + 4 + 2 * (size_t)K + 2 * (size_t)R;   // gradient phase 3: tables, AB, RV, RD
    const int nw = T->tpb / 32;
    T->ws_f = std::max({2 * (size_t)amc, aib + tf * nmax, 3 * nmax + (size_t)12 * nw});
    auto grad_ws = [&](bool msw, int* f0) {
        const size_t main = (msw ? 4 : 2) * (size_t)amc;
        *f0 = (2 * aib <= amc) ? 0 : (int)main;
        return std::max({main, aib + t1 * nmax, *f0 + 2 * (size_t)aib + t2 * nmax});
    };

    const char* ews = std::getenv("MLIP_GPU_TRAIN_WS");
    const char* ems = std::getenv("MLIP_GPU_TRAIN_MS");
    T->wsg = ews && std::strcmp(ews, "global") == 0;
    int f0_ms = 0, f0_g = 0;
    const size_t ws_ms = grad_ws(true, &f0_ms), ws_nm = grad_ws(false, &f0_g);

    T->powers = DIRECT_POWERS;
    T->wide = false;
    T->fwd_threads = T->grad_threads = T->tpb;

    // the kernels' static shared memory counts against the same per-block limit as the workspace
    T->lb_f = lb_index(T->tpb, T->bps_f);
    auto lb_grad = [&](bool msw) { return lb_index(T->tpb, T->bps_g > 0 ? T->bps_g : (msw ? 1 : 2)); };
    size_t st_f = 0, st_ms = 0, st_nm = 0;
    if (!static_shmem(fwd_fn(T, T->lb_f, T->wsg), &st_f) ||
        !static_shmem(grad_fn(T, lb_grad(true), false, true), &st_ms) ||
        !static_shmem(grad_fn(T, lb_grad(false), T->wsg, false), &st_nm)) {
        set_why(why, why_len, "cannot query the GPU training kernels (no code for this device?)");
        return false;
    }
    size_t lim = (size_t)T->max_shmem;
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_SHMEM")) lim = (size_t)std::atol(e);
    if (T->wsg) {
        T->msw = false; T->ws_g = ws_nm; T->f0 = f0_g;
    } else {
        const size_t need_f = T->vs * T->ws_f + st_f, need_g = T->vs * ws_nm + st_nm;
        if (need_f > lim || need_g > lim) {
            set_why(why, why_len, "a site needs " + std::to_string(std::max(need_f, need_g)) +
                    " bytes of shared memory, the device has " + std::to_string(lim) +
                    " (MLIP_GPU_TRAIN_WS=global runs it from global memory)");
            return false;
        }
        // H200: moments read from global memory, gradient 2 blocks per SM, level 24 3.09 -> 2.67 us/atom
        // (gpu_cuda_inference.md §31); on the A100 that variant is slower (§29)
        // (in FP32 the same holds on the A100 and the RTX 4500, fp32_training_plan.md §7.5)
        const bool ms_default = T->f32 ? T->cc_major < 8 : T->cc_major != 9;
        T->msw = (T->vs * ws_ms + st_ms <= lim) && (ems ? std::atoi(ems) != 0 : ms_default);
        T->ws_g = T->msw ? ws_ms : ws_nm;
        T->f0 = T->msw ? f0_ms : f0_g;
    }
    T->lb_g = lb_grad(T->msw);

    // A cached power column for each axis and exponent avoids rebuilding
    // them per moment in the three derivative passes. Preserve the existing
    // layout if the extra columns would make a site too large.
    int ordered_grid = 0;
    if (T->d_packed && !T->wsg) {
        const size_t extra = (T->ordered ? 3 : 5) * size_t(MP) * nmax;
        // Horner pass 2 needs geometry, weights and radial data only.
        // Forward pass 1 needs just the three unit power columns per
        // degree. Gradient pass 1 needs the full set of six.
        const size_t forward = T->horner ? 2 * size_t(MP) * nmax : extra;
        const size_t last = T->horner ? (t2-MP)*nmax : t2*nmax + extra;
        const size_t f = std::max(T->ws_f, aib + tf*nmax + forward);
        const bool large = T->Pd.ait_count >= 16384;
        const size_t wide_ws = std::max({ws_ms, aib + t1*nmax + extra,
                                         f0_ms + 2*size_t(aib) + last});
        // The ordered gradient also reduces one (mu, xi) per warp.
        // On sm_80/89 the wider grid of warps improves latency hiding for
        // large models. Its site assignment stays tied to ordered_grid.
        const bool wider_ordered = T->cc_major == 8 && (T->cc_minor == 0 || T->cc_minor == 9);
        const bool wide = (!T->ordered || wider_ordered) && large && T->vs * wide_ws <= lim;
        const size_t g = wide ? wide_ws :
            std::max({T->ws_g, aib + t1*nmax + extra, T->f0 + 2*size_t(aib) + last});
        size_t sf = 0, sg = 0;
        // The gradient reduction tree depends on how sites are assigned to
        // blocks. Keep the original grid even when the power tables change
        // the occupancy of the packed kernel.
        if (T->ordered) {
            std::string err;
            ordered_grid = persistent_grid(T, grad_fn(T, T->lb_g, false, T->msw),
                                           T->vs*T->ws_g, T->tpb, err);
            if (!err.empty()) { set_why(why, why_len, err); return false; }
        }
        T->powers = T->ordered ? ORDERED_POWERS : UNIT_POWERS;
        T->wide = wide;
        // Fewer warps per small site improve the forward pass. Keep the
        // gradient launch unchanged and recalculate both on every upload.
        const bool small = !T->ordered && T->Pd.ait_count < 4096 && !std::getenv("MLIP_GPU_TRAIN_TPB");
        const int lb_f = small ? lb_index(256, 4) : T->lb_f;
        if (static_shmem(fwd_fn(T, lb_f, false), &sf) &&
            static_shmem(grad_fn(T, T->lb_g, false, wide || T->msw), &sg) &&
            T->vs * f + sf <= lim && T->vs * g + sg <= lim) {
            if (small) {
                T->fwd_threads = 256;
                T->lb_f = lb_f;
            }
            T->ws_f = f;
            T->ws_g = g;
            if (wide) {
                T->msw = true;
                T->f0 = f0_ms;
                T->grad_threads = 1024;
                T->lb_g = lb_index(1024, 1);
            }
        } else {
            T->powers = DIRECT_POWERS;
            T->wide = false;
        }
    }

    const size_t shm_f = T->wsg ? 0 : T->vs * T->ws_f, shm_g = T->wsg ? 0 : T->vs * T->ws_g;
    std::string gwhy;
    T->nsites = std::max(S.nsites, 1);      // for the grid sizes
    T->grid_f = persistent_grid(T, fwd_fn(T, T->lb_f, T->wsg), shm_f, T->fwd_threads, gwhy);
    T->grid_g = gwhy.empty() ? persistent_grid(T, grad_fn(T, T->lb_g, T->wsg, T->msw), shm_g, T->grad_threads, gwhy) : 0;
    T->nsites = S.nsites;
    if (!gwhy.empty()) {
        set_why(why, why_len, gwhy);
        return false;
    }
    if (T->powers == ORDERED_POWERS) T->grid_g = ordered_grid;
    const int gmax = std::max(T->grid_f, T->grid_g);

    // device memory needed (bytes), dominated by the per-site moments
    const size_t vs = T->vs;
    const size_t need = (size_t)S.nsites * (vs * 2 * (size_t)amc + 8 * 14) + (44 + 3 * vs) * (size_t)S.nnbrs
                      + 56 * (size_t)S.natoms + 88 * (size_t)S.ncfgs
                      + 8 * (size_t)T->grid_g * T->ncoeff + vs * (size_t)gmax * T->npieces * 4 * std::max(nmax, (size_t)1)
                      + (T->wsg ? vs * ((size_t)T->grid_f * T->ws_f + (size_t)T->grid_g * T->ws_g) : 0);
    size_t mem_free = 0, mem_total = 0;
    TRAIN_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    if (need + (64u << 20) > mem_free) {
        set_why(why, why_len, "the training set needs " + std::to_string(need >> 20) + " MB of device memory, " +
                std::to_string(mem_free >> 20) + " MB are free");
        return false;
    }

    auto keep = [&](void* p) { T->set_bufs.push_back(p); return p; };
    T->d_off    = (int*)keep(dev_upload(S.site_off, S.nsites + 1));
    T->d_center = (int*)keep(dev_upload(S.site_center, S.nsites));
    T->d_stype  = (int*)keep(dev_upload(S.site_type, S.nsites));
    T->d_scfg   = (int*)keep(dev_upload(S.site_cfg, S.nsites));
    T->d_vx     = (double*)keep(dev_upload(S.vx, S.nnbrs));
    T->d_vy     = (double*)keep(dev_upload(S.vy, S.nnbrs));
    T->d_vz     = (double*)keep(dev_upload(S.vz, S.nnbrs));
    T->d_dist   = (double*)keep(dev_upload(S.dist, S.nnbrs));
    T->d_ntype  = (int*)keep(dev_upload(S.nbr_type, S.nnbrs));
    T->d_natom  = (int*)keep(dev_upload(S.nbr_atom, S.nnbrs));

    // per configuration: its sites (contiguous); per atom: the sites centered on it and the
    // neighbor entries naming it
    {
        std::vector<int> cso(S.ncfgs + 1, 0);
        for (int s = 0; s < S.nsites; s++) cso[S.site_cfg[s] + 1]++;
        for (int c = 0; c < S.ncfgs; c++) cso[c + 1] += cso[c];
        std::vector<int> aso(S.natoms + 1, 0), as(S.nsites), aro(S.natoms + 1, 0), ar(S.nnbrs);
        for (int s = 0; s < S.nsites; s++) aso[S.site_center[s] + 1]++;
        for (int e = 0; e < S.nnbrs; e++) aro[S.nbr_atom[e] + 1]++;
        for (int a = 0; a < S.natoms; a++) { aso[a + 1] += aso[a]; aro[a + 1] += aro[a]; }
        std::vector<int> fs(aso.begin(), aso.end() - 1), fr(aro.begin(), aro.end() - 1);
        for (int s = 0; s < S.nsites; s++) as[fs[S.site_center[s]]++] = s;
        for (int e = 0; e < S.nnbrs; e++) ar[fr[S.nbr_atom[e]]++] = e;
        T->d_cfg_site_off = (int*)keep(dev_upload(cso.data(), cso.size()));
        T->d_a_site_off   = (int*)keep(dev_upload(aso.data(), aso.size()));
        T->d_a_site       = (int*)keep(dev_upload(as.data(), as.size()));
        T->d_a_rev_off    = (int*)keep(dev_upload(aro.data(), aro.size()));
        T->d_a_rev        = (int*)keep(dev_upload(ar.data(), ar.size()));
    }

    T->d_cache  = keep(dev_alloc_vals(T->f32, (size_t)S.nsites * 2 * amc));
    T->d_der    = keep(dev_alloc_vals(T->f32, 3 * (size_t)S.nnbrs));
    T->d_site_e = (double*)keep(dev_alloc<double>(S.nsites));
    T->d_dsum   = (double*)keep(dev_alloc<double>(3 * (size_t)S.nsites));
    T->d_vir    = (double*)keep(dev_alloc<double>(9 * (size_t)S.nsites));
    T->d_force  = (double*)keep(dev_alloc<double>(3 * (size_t)S.natoms));
    T->d_cfg_e  = (double*)keep(dev_alloc<double>(S.ncfgs));
    T->d_cfg_s  = (double*)keep(dev_alloc<double>(9 * (size_t)S.ncfgs));
    T->d_dLdE   = keep(dev_alloc_vals(T->f32, S.ncfgs));
    T->d_dLdF   = keep(dev_alloc_vals(T->f32, 3 * (size_t)S.natoms));
    T->d_dLdS   = keep(dev_alloc_vals(T->f32, 9 * (size_t)S.ncfgs));
    T->d_grad   = (double*)keep(dev_alloc<double>(T->ncoeff));
    T->d_gpart = (double*)keep(dev_alloc<double>((size_t)T->grid_g * T->ncoeff));
    T->d_part  = keep(dev_alloc_vals(T->f32, (size_t)gmax * T->npieces * 4 * std::max(T->nmax, 1)));
    if (T->wsg) {
        T->d_ws_f = keep(dev_alloc_vals(T->f32, (size_t)T->grid_f * T->ws_f));
        T->d_ws_g = keep(dev_alloc_vals(T->f32, (size_t)T->grid_g * T->ws_g));
    }

    // least squares: rows per configuration (energy, 3 per atom, 9 stresses), the derivative kernel's
    // workspace (moments, three-component derivatives of all moments, or the tables, and neighbor j)
    T->slae_ok = false;
    if (S.cfg_atom_off != nullptr) {
        T->h_cfg_site_off.assign(S.ncfgs + 1, 0);
        for (int s = 0; s < S.nsites; s++) T->h_cfg_site_off[S.site_cfg[s] + 1]++;
        for (int c = 0; c < S.ncfgs; c++) T->h_cfg_site_off[c + 1] += T->h_cfg_site_off[c];
        T->h_cfg_atom_off.assign(S.cfg_atom_off, S.cfg_atom_off + S.ncfgs + 1);
        T->h_row_off.assign(S.ncfgs + 1, 0);
        for (int c = 0; c < S.ncfgs; c++)
            T->h_row_off[c + 1] = T->h_row_off[c] + 1 + 3 * (S.cfg_atom_off[c + 1] - S.cfg_atom_off[c]) + 9;
        T->nrows = T->h_row_off[S.ncfgs];
        T->h_site_off.assign(S.site_off, S.site_off + S.nsites + 1);
        std::vector<int> atom_cfg(S.natoms);
        for (int c = 0; c < S.ncfgs; c++)
            for (int a = S.cfg_atom_off[c]; a < S.cfg_atom_off[c + 1]; a++) atom_cfg[a] = c;
        T->d_cfg_atom_off = (int*)keep(dev_upload(S.cfg_atom_off, S.ncfgs + 1));
        T->d_row_off      = (int*)keep(dev_upload(T->h_row_off.data(), T->h_row_off.size()));
        T->d_atom_cfg     = (int*)keep(dev_upload(atom_cfg.data(), atom_cfg.size()));

        T->ws_j = std::max(4 * (size_t)amc, amc + tf * nmax) + 4 + MP + 2 * (size_t)K;
        const char* esl = std::getenv("MLIP_GPU_TRAIN_SLAE");
        size_t st_j = 0;
        const bool targets_ok = T->h_ait_target_min >= aib;    // the derivative sweep sets targets: none may be basic
        T->slae_wsg = T->wsg;
        if (const char* e = std::getenv("MLIP_GPU_TRAIN_JTPB")) T->tpb_j = std::atoi(e) == 512 ? 512 : 1024;
        const char* e32 = std::getenv("MLIP_GPU_TRAIN_SLAE_FP32");
        T->slae_f32 = T->f32 && e32 && std::atoi(e32) != 0;
        const size_t vsj = T->slae_f32 ? sizeof(float) : sizeof(double);
        // The ordinary derivative workspace may not fit even when both
        // nonlinear kernels do. For an eligible sparse plan, keep a global
        // regular kernel available as its fallback. Only this linear step
        // can spill. The rest of the fit keeps its original shared memory.
        if (!T->jac_plan.spans.empty() && vsj * T->ws_j > lim)
            T->slae_wsg = true;
        if ((!esl || std::atoi(esl) != 0) && targets_ok && static_shmem(jac_fn(T), &st_j) &&
            (T->slae_wsg || vsj * T->ws_j + st_j <= lim)) {
            std::string jwhy;
            T->nsites = std::max(S.nsites, 1);
            T->grid_j = persistent_grid(T, jac_fn(T),
                                        T->slae_wsg ? 0 : vsj * T->ws_j, T->tpb_j, jwhy);
            T->nsites = S.nsites;
            T->slae_ok = jwhy.empty();
        }
    }

    std::snprintf(T->info, sizeof(T->info),
                  "%s%s%s%stpb %d, pieces %d, chain levels %d+%d; forward: %s workspace %zu B, %d blocks (bounds %d); "
                  "gradient: %s workspace %zu B (moments %s), %d blocks (bounds %d); least squares: %s",
                  T->f32 ? "FP32 within a site, " : "",
                  T->powers == ORDERED_POWERS ? (T->wide ? "packed chain (ordered), 1024 gradient threads, " : "packed chain (ordered), ") :
                  T->powers == UNIT_POWERS ? (T->wide ? "packed chain (1024 gradient threads), " : "packed chain, ") : "",
                  T->powers == UNIT_POWERS && T->horner ? "Horner derivatives, " : "",
                  T->powers == UNIT_POWERS && T->tiles ? "FP64 MMA moments, " :
                  T->powers == UNIT_POWERS && T->trace.levels ? "traced moments, " : "",
                  T->fwd_threads, T->npieces, T->chain.nf, T->chain.nb,
                  T->wsg ? "global" : "shared", vs * T->ws_f, T->grid_f, T->lb_f,
                  T->wsg ? "global" : "shared", vs * T->ws_g, T->msw ? "copied in" : "global", T->grid_g, T->lb_g,
                  T->slae_ok ? (std::string(T->slae_f32 ? "FP32 derivatives, " : "") +
                                std::to_string((T->slae_f32 ? 4 : 8) * T->ws_j) + " B workspace, " +
                                std::to_string(T->grid_j) + " blocks of " + std::to_string(T->tpb_j)).c_str()
                             : "on the CPU");
    return true;
}

bool mtpr_train_slae_ok(MtprCudaTrain* T)
{
    return T->slae_ok;
}

int mtpr_train_slae_rows(MtprCudaTrain* T)
{
    return T->nrows;
}

// Only dispatch when both the compiled virtual architecture and the device
// support the instruction. A binary containing older PTX can run on a newer
// GPU without having compiled the MMA code.
template <class V>
static size_t plan_sparse_rows(MtprCudaTrain* T, size_t budget)
{
    const MtprJacPlan& h = T->jac_plan;
    if (h.spans.empty() || !T->nsites || !T->nmax || T->wsg) return 0;
    cudaFuncAttributes attr;
    const MtprFlatPot& p = T->Pd;
    TrainJac g;
    g.scalar = h.width == 1;
    if (!g.scalar) {
        TRAIN_CHECK(cudaFuncGetAttributes(&attr, jac_contract<V>));
        if (attr.ptxVersion < 80 || attr.binaryVersion < 80) return 0;
    }
    size_t limit = T->max_shmem;
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_SHMEM"))
        limit = std::min(limit, size_t(std::max(0L, std::atol(e))));
    const size_t tab = (4 + 6*size_t(p.max_aib_pow) + 2*size_t(p.K)) * T->nmax;
    g.smem = sizeof(V) * (p.alpha_moments_count + std::max(size_t(h.scratch), tab));
    TRAIN_CHECK(cudaFuncGetAttributes(&attr, jac_basis<V>));
    if (g.smem + attr.sharedSizeBytes > limit) {
        g.temp_count = std::max(size_t(h.scratch), tab);
        g.smem = sizeof(V)*p.alpha_moments_count;
    }
    if (g.smem + attr.sharedSizeBytes > limit || attr.maxThreadsPerBlock < 512) return 0;
    g.nl = int(h.levels.size()) - 1;
    g.groups = int(h.order.size()/8);
    g.nval = h.width*int(h.basis.size());
    g.leading = (3*T->nmax + 31)/32 * 32;
    const size_t fixed = sizeof(int) * (h.levels.size()+h.offsets.size()+h.order.size()+h.basis.size())
                       + sizeof(int4)*h.spans.size() + sizeof(int2)*h.entries.size();
    const size_t slot = sizeof(V) * (g.temp_count + g.nval + size_t(p.aib_count)*g.leading);
    // Reserve at most a quarter of the ordinary batch budget and at most
    // 1 GiB for these scratch buffers, independent of data set size.
    const size_t cap = std::min(budget/4, size_t(1) << 30);
    if (fixed + slot > cap) return 0;
    g.slots = std::min(std::min(512, T->nsites), int((cap-fixed)/slot));
    TRAIN_CHECK(cudaFuncSetAttribute(jac_basis<V>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(g.smem)));
    T->jac = g;
    return fixed + slot*g.slots;
}

static void upload_sparse_rows(MtprCudaTrain* T, size_t max_atoms)
{
    const MtprJacPlan& h = T->jac_plan;
    TrainJac& g = T->jac;
    auto keep = [&](void* p) { T->slae_bufs.push_back(p); return p; };
    auto ints = [&](const std::vector<int>& v) {
        return static_cast<int*>(keep(dev_upload(v.data(), v.size())));
    };
    static_assert(sizeof(MtprJacPlan::Span) == sizeof(int4), "Jacobian span size");
    static_assert(sizeof(MtprJacPlan::Entry) == sizeof(int2), "Jacobian term size");
    g.levels = ints(h.levels);
    g.offsets = ints(h.offsets);
    g.basis = ints(h.basis);
    g.order = ints(h.order);
    g.spans = static_cast<int4*>(keep(dev_upload(h.spans.data(), h.spans.size())));
    g.entries = static_cast<int2*>(keep(dev_upload(h.entries.data(), h.entries.size())));
    if (g.temp_count) g.temp = keep(dev_alloc_vals(T->slae_f32, size_t(g.slots)*g.temp_count));
    g.weight = keep(dev_alloc_vals(T->slae_f32, size_t(g.slots)*g.nval));
    g.der = keep(dev_alloc_vals(T->slae_f32, size_t(g.slots)*T->Pd.aib_count*g.leading));
    g.atom_vir = static_cast<double*>(keep(dev_alloc<double>(max_atoms*9*T->Pd.alpha_scalar_moments)));
}

//! Batches of whole configurations whose derivatives and rows fit in `budget` bytes; buffers for the
//! largest batch.
static void plan_slae(MtprCudaTrain* T)
{
    const int nsc = T->Pd.alpha_scalar_moments, n = T->Pd.C + nsc;
    size_t mem_free = 0, mem_total = 0;
    TRAIN_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    // The batch boundaries determine the reduction order. With concurrent
    // fits the free memory at this point depends on who allocates first.
    // Let callers request the same plan in serial and concurrent runs.
    // This changes only the grouping, it does not reserve the whole budget.
    size_t budget = std::min(mem_free / 2, size_t(8) << 30);
    if (const char* mib = std::getenv("MLIP_GPU_TRAIN_SLAE_MIB")) {
        const long value = std::strtol(mib, nullptr, 10);
        if (value < 1 || value > 8192 || mib[std::strspn(mib, "0123456789")])
            throw std::runtime_error("MLIP_GPU_TRAIN_SLAE_MIB must be an integer from 1 to 8192");
        budget = size_t(value) << 20;
        std::fprintf(stderr, "GPU training: fixed linear batch budget %ld MiB\n", value);
    }
    T->slae_bufs.reserve(20);
    const size_t extra = T->slae_f32 ? plan_sparse_rows<float>(T, budget)
                                     : plan_sparse_rows<double>(T, budget);
    auto bytes = [&](int c0, int c1) {
        const size_t ent = T->h_site_off[T->h_cfg_site_off[c1]] - T->h_site_off[T->h_cfg_site_off[c0]];
        const size_t sites = T->h_cfg_site_off[c1] - T->h_cfg_site_off[c0];
        const size_t rows = T->h_row_off[c1] - T->h_row_off[c0];
        const size_t atoms = T->h_cfg_atom_off[c1] - T->h_cfg_atom_off[c0];
        const size_t scratch = T->jac.slots ? extra + 8*atoms*9*nsc : 0;
        return scratch + (T->slae_f32 ? 4 : 8) * (ent * 3 * nsc + sites * nsc) + 8 * rows * (size_t)n;
    };
    // Never force a configuration to the CPU because of optional scratch.
    if (T->jac.slots)
        for (int c = 0; c < T->ncfgs; ++c)
            if (bytes(c, c+1) > budget) { T->jac = TrainJac(); break; }
    T->batch.assign(1, 0);
    size_t max_ent = 0, max_sites = 0, max_rows = 0, max_atoms = 0;
    for (int c = 0; c < T->ncfgs; c++) {
        if (bytes(c, c + 1) > budget)
            throw std::runtime_error("one configuration exceeds the GPU least-squares memory budget");
        const int c0 = T->batch.back();
        if (c > c0 && bytes(c0, c + 1) > budget) T->batch.push_back(c);
    }
    T->batch.push_back(T->ncfgs);
    for (size_t b = 0; b + 1 < T->batch.size(); b++) {
        const int c0 = T->batch[b], c1 = T->batch[b + 1];
        if (bytes(c0, c1) > mem_free)
            throw std::runtime_error("insufficient free device memory for the fixed GPU least-squares batch");
        max_ent = std::max(max_ent, (size_t)(T->h_site_off[T->h_cfg_site_off[c1]] - T->h_site_off[T->h_cfg_site_off[c0]]));
        max_sites = std::max(max_sites, (size_t)(T->h_cfg_site_off[c1] - T->h_cfg_site_off[c0]));
        max_atoms = std::max(max_atoms, size_t(T->h_cfg_atom_off[c1] - T->h_cfg_atom_off[c0]));
        max_rows = std::max(max_rows, (size_t)(T->h_row_off[c1] - T->h_row_off[c0]));
    }
    auto keep = [&](void* p) { T->slae_bufs.push_back(p); return p; };
    T->d_jn    = keep(dev_alloc_vals(T->slae_f32, max_ent * 3 * nsc));
    T->d_bval  = keep(dev_alloc_vals(T->slae_f32, max_sites * nsc));
    T->d_X     = (double*)keep(dev_alloc<double>(max_rows * n));
    T->d_w     = (double*)keep(dev_alloc<double>(T->nrows));
    T->d_y     = (double*)keep(dev_alloc<double>(T->nrows));
    T->d_spart = (double*)keep(dev_alloc<double>((size_t)T->nchunks * n * n));
    T->d_M     = (double*)keep(dev_alloc<double>((size_t)n * n));
    T->d_v     = (double*)keep(dev_alloc<double>(n));
    if (T->jac.slots) {
        upload_sparse_rows(T, max_atoms);
        const char* prec = T->jac.scalar ? (T->slae_f32 ? "FP32" : "FP64") :
                                           (T->slae_f32 ? "compensated TF32" : "FP64");
        std::fprintf(stderr, T->jac.scalar ?
                     "GPU training: sparse CUDA derivatives (%s), %d site slots, %zu %s\n" :
                     "GPU training: Tensor Core derivatives (%s), %d site slots, %zu %s\n",
                     prec, T->jac.slots, T->batch.size()-1,
                     T->batch.size() == 2 ? "batch" : "batches");
    } else if (T->sparse_jac) {
        std::fprintf(stderr, "GPU training: using regular derivatives for this model, device or memory budget\n");
    }
    if (T->slae_wsg && !T->jac.slots)
        T->d_ws_j = keep(dev_alloc_vals(T->slae_f32, (size_t)T->grid_j * T->ws_j));
}

//! The rows of the configurations [c0, c1) into d_X: the derivative kernel in the precision V, then the
//! row assembly.
template <class V>
static void launch_slae_rows(MtprCudaTrain* T, int c0, int c1)
{
    const int nsc = T->Pd.alpha_scalar_moments, n = T->Pd.C + nsc;
    const int s0 = T->h_cfg_site_off[c0], s1 = T->h_cfg_site_off[c1];
    const int a0 = T->h_cfg_atom_off[c0], a1 = T->h_cfg_atom_off[c1];
    const size_t shm = T->slae_wsg ? 0 : sizeof(V) * T->ws_j;
    if (s1 > s0) {
        TrainArgs<V> A = make_args<V>(T);
        A.s_begin = s0; A.s_end = s1; A.e_begin = T->h_site_off[s0];
        A.jn = static_cast<V*>(T->d_jn); A.bval = static_cast<V*>(T->d_bval);
        A.gws = static_cast<V*>(T->d_ws_j); A.ws_stride = T->ws_j;
        const TrainJac& g = T->jac;
        if (g.slots) {
            for (int first = s0; first < s1; ) {
                const int blocks = std::min(g.slots, s1-first);
                jac_basis<V><<<blocks, 512, g.smem>>>(A, g, first);
                if (g.scalar)
                    jac_columns<V><<<dim3(g.groups, blocks), 256>>>(A, g, first);
                else
                    jac_contract<V><<<dim3(g.groups, blocks), 32*jac_warps>>>(A, g, first);
                TRAIN_CHECK(cudaGetLastError());
                first += blocks;
            }
        } else {
            if (T->powers == ORDERED_POWERS) A.CH = T->packed;
            jac_kernel<V>(T)<<<std::min(s1 - s0, T->grid_j), T->tpb_j, shm>>>(A);
        }
        TRAIN_CHECK(cudaGetLastError());
    }
    SlaeRows<V> Q;
    Q.c0 = c0; Q.c1 = c1; Q.n = n; Q.C = T->Pd.C; Q.nsc = nsc;
    Q.s0 = s0; Q.e0 = T->h_site_off[s0]; Q.a0 = a0; Q.r0 = T->h_row_off[c0];
    Q.cfg_site_off = T->d_cfg_site_off; Q.cfg_atom_off = T->d_cfg_atom_off; Q.row_off = T->d_row_off;
    Q.atom_cfg = T->d_atom_cfg; Q.off = T->d_off; Q.stype = T->d_stype;
    Q.a_site_off = T->d_a_site_off; Q.a_site = T->d_a_site; Q.a_rev_off = T->d_a_rev_off; Q.a_rev = T->d_a_rev;
    Q.vx = T->d_vx; Q.vy = T->d_vy; Q.vz = T->d_vz;
    Q.jn = static_cast<const V*>(T->d_jn); Q.bval = static_cast<const V*>(T->d_bval); Q.X = T->d_X;
    const long ne = (long)(c1 - c0) * n, nf = (long)(a1 - a0) * 3 * n, ns = (long)(c1 - c0) * 9 * n;
    slae_energy_rows<V><<<(unsigned)((ne + 255) / 256), 256>>>(Q);
    const TrainJac& g = T->jac;
    if (g.slots) {
        const size_t fa = size_t(a1-a0)*nsc, fs = size_t(c1-c0)*9*nsc;
        if (fa) jac_sums<V><<<unsigned((fa+127)/128),128>>>(Q, a1-a0, g.order, g.atom_vir);
        jac_stress<V><<<unsigned((fs+255)/256),256>>>(Q, g.order, g.atom_vir);
    } else {
        if (nf > 0) slae_force_rows<V><<<(unsigned)((nf + 255) / 256), 256>>>(Q, a1 - a0);
        slae_stress_rows<V><<<(unsigned)((ns + 255) / 256), 256>>>(Q);
    }
    TRAIN_CHECK(cudaGetLastError());
}

void mtpr_train_slae(MtprCudaTrain* T, const double* w, const double* y, double* M, double* v)
{
    const int nsc = T->Pd.alpha_scalar_moments, n = T->Pd.C + nsc;
    // Empty MPI groups contribute a zero system without launching zero-block grids.
    if (T->ncfgs == 0) {
        std::fill(M, M + (size_t)n * n, 0.0);
        std::fill(v, v + n, 0.0);
        return;
    }
    if (T->batch.empty()) plan_slae(T);
    TRAIN_CHECK(cudaMemcpy(T->d_w, w, sizeof(double) * T->nrows, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemcpy(T->d_y, y, sizeof(double) * T->nrows, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemset(T->d_M, 0, sizeof(double) * n * n));
    TRAIN_CHECK(cudaMemset(T->d_v, 0, sizeof(double) * n));
    const int ntile = (n + SLAE_TILE - 1) / SLAE_TILE;
    for (size_t b = 0; b + 1 < T->batch.size(); b++) {
        const int c0 = T->batch[b], c1 = T->batch[b + 1];
        const int r0 = T->h_row_off[c0], rows = T->h_row_off[c1] - r0;
        if (T->slae_f32) launch_slae_rows<float>(T, c0, c1);
        else             launch_slae_rows<double>(T, c0, c1);
        const int chunk = (rows + T->nchunks - 1) / T->nchunks;
        slae_syrk<<<dim3(ntile * (ntile + 1) / 2, T->nchunks), 256>>>(T->d_X, T->d_w + r0, rows, n, chunk, T->d_spart);
        slae_reduce<<<(unsigned)(((long)n * n + 255) / 256), 256>>>(T->d_spart, T->nchunks, n, T->d_M);
        if (T->jac.slots) {
            const int parts = std::min(T->nchunks*n, std::min(256, (rows+7)/8));
            jac_rhs_partial<<<dim3((n+31)/32, parts), dim3(32,8)>>>(
                T->d_X, T->d_w+r0, T->d_y+r0, rows, n, T->d_spart);
            jac_rhs_reduce<<<(n+63)/64,64>>>(T->d_spart, parts, n, T->d_v);
        } else {
            slae_gemv<<<(n + 127) / 128, 128>>>(T->d_X, T->d_w + r0, T->d_y + r0, rows, n, T->d_v);
        }
        TRAIN_CHECK(cudaGetLastError());
    }
    TRAIN_CHECK(cudaMemcpy(M, T->d_M, sizeof(double) * n * n, cudaMemcpyDeviceToHost));
    TRAIN_CHECK(cudaMemcpy(v, T->d_v, sizeof(double) * n, cudaMemcpyDeviceToHost));
}

bool mtpr_train_set_coeffs(MtprCudaTrain* T, const MtprFlatPot& Ph)
{
    MtprFlatPot& P = T->Pd;
    if (Ph.Rsize != P.Rsize || Ph.C != P.C || Ph.K != P.K || Ph.R != P.R || Ph.aib_count != P.aib_count ||
        Ph.ait_count != P.ait_count || Ph.alpha_scalar_moments != P.alpha_scalar_moments ||
        Ph.alpha_moments_count != P.alpha_moments_count || Ph.max_aib_pow != P.max_aib_pow || Ph.repuls != P.repuls)
        return false;
    P.scaling = Ph.scaling;
    P.rb_min = Ph.rb_min;
    P.rb_max = Ph.rb_max;
    P.rb_scaling = Ph.rb_scaling;
    TRAIN_CHECK(cudaMemcpy(T->d_coeffs, Ph.coeffs, sizeof(double) * T->ncoeff, cudaMemcpyHostToDevice));
    if (T->f32) upload_vals(T, T->d_coeffs_f, Ph.coeffs, T->ncoeff);
    return true;
}

//! The forward kernel and the forces, in the site precision V.
template <class V>
static void launch_forward(MtprCudaTrain* T)
{
    TrainArgs<V> A = make_args<V>(T);
    if (T->powers != DIRECT_POWERS) A.CH = T->packed;
    A.gws = static_cast<V*>(T->d_ws_f); A.ws_stride = T->ws_f;
    const size_t shm = T->wsg ? 0 : sizeof(V) * T->ws_f;
    if (T->nsites > 0)
        fwd_kernel<V>(T->lb_f, T->wsg, T->powers)<<<T->grid_f, T->fwd_threads, shm>>>(A);
    TRAIN_CHECK(cudaGetLastError());
    if (T->natoms > 0)
        train_force_kernel<V><<<(T->natoms + 127) / 128, 128>>>(T->natoms, T->d_a_site_off, T->d_a_site,
            T->d_a_rev_off, T->d_a_rev, T->d_dsum, static_cast<const V*>(T->d_der), T->d_force);
}

void mtpr_train_forward(MtprCudaTrain* T, double* cfg_energy, double* force, double* cfg_stress)
{
    if (T->f32) launch_forward<float>(T);
    else        launch_forward<double>(T);
    if (T->ncfgs > 0)
        train_cfg_kernel<<<(T->ncfgs + 127) / 128, 128>>>(T->ncfgs, T->d_cfg_site_off, T->d_site_e,
            T->d_vir, T->d_cfg_e, T->d_cfg_s);
    TRAIN_CHECK(cudaGetLastError());
    TRAIN_CHECK(cudaMemcpy(cfg_energy, T->d_cfg_e, sizeof(double) * T->ncfgs, cudaMemcpyDeviceToHost));
    TRAIN_CHECK(cudaMemcpy(force, T->d_force, sizeof(double) * 3 * T->natoms, cudaMemcpyDeviceToHost));
    TRAIN_CHECK(cudaMemcpy(cfg_stress, T->d_cfg_s, sizeof(double) * 9 * T->ncfgs, cudaMemcpyDeviceToHost));
}

void mtpr_train_grad_begin(MtprCudaTrain* T)
{
    TRAIN_CHECK(cudaMemset(T->d_gpart, 0, sizeof(double) * (size_t)T->grid_g * T->ncoeff));
}

template <class V>
static void launch_grad(MtprCudaTrain* T)
{
    TrainArgs<V> A = make_args<V>(T);
    if (T->powers != DIRECT_POWERS) A.CH = T->packed;
    A.gws = static_cast<V*>(T->d_ws_g); A.ws_stride = T->ws_g;
    const size_t shm = T->wsg ? 0 : sizeof(V) * T->ws_g;
    if (T->nsites > 0)
        grad_kernel<V>(T->lb_g, T->wsg, T->msw, T->powers, T->wide)
            <<<T->grid_g, T->grad_threads, shm>>>(A);
    TRAIN_CHECK(cudaGetLastError());
}

void mtpr_train_grad(MtprCudaTrain* T, const double* dLdE, const double* dLdF, const double* dLdS)
{
    upload_vals(T, T->d_dLdE, dLdE, T->ncfgs);
    upload_vals(T, T->d_dLdF, dLdF, 3 * (size_t)T->natoms);
    upload_vals(T, T->d_dLdS, dLdS, 9 * (size_t)T->ncfgs);
    if (T->f32) launch_grad<float>(T);
    else        launch_grad<double>(T);
}

void mtpr_train_grad_end(MtprCudaTrain* T, double* grad)
{
    train_grad_reduce<<<(T->ncoeff + 127) / 128, 128>>>(T->d_gpart, T->grid_g, T->ncoeff, T->d_grad);
    TRAIN_CHECK(cudaGetLastError());
    TRAIN_CHECK(cudaMemcpy(grad, T->d_grad, sizeof(double) * T->ncoeff, cudaMemcpyDeviceToHost));
}

const char* mtpr_train_info(MtprCudaTrain* T)
{
    return T->info;
}

int mtpr_train_timing(double* fwd, double* grad, int reset, double* jac)
{
#ifdef MLIP_TRAIN_TIMING
    unsigned long long h[3][TRAIN_NPHASE];
    TRAIN_CHECK(cudaMemcpyFromSymbol(h, g_train_tt, sizeof(h)));
    for (int q = 0; q < TRAIN_NPHASE; q++) { fwd[q] = (double)h[0][q]; grad[q] = (double)h[1][q]; }
    if (jac) for (int q = 0; q < TRAIN_NPHASE; q++) jac[q] = (double)h[2][q];
    if (reset) {
        std::memset(h, 0, sizeof(h));
        TRAIN_CHECK(cudaMemcpyToSymbol(g_train_tt, h, sizeof(h)));
    }
    return TRAIN_NPHASE;
#else
    (void)fwd; (void)grad; (void)reset; (void)jac;
    return 0;
#endif
}
