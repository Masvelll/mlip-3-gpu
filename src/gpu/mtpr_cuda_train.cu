/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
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
 *   targets; a group of g lanes (g per level, a power of two up to 32) sums the entries of a
 *   target and reduces with shuffles. Each block works in one array ("workspace") of dynamic
 *   shared memory whose regions are reused between phases (see the kernels); the moments and
 *   their energy derivatives are either copied into it (if 4 * alpha_moments_count doubles
 *   fit) or read from the per-site cache in global memory.
 *
 *   The order of the floating-point operations differs from the CPU code (sums in the chain,
 *   neighbor sums, FMA contraction), so results agree with it up to round-off.
 *
 *   Environment overrides (testing / tuning):
 *     MLIP_GPU_TRAIN_TPB=<n>        block size of both kernels: 256, 512 (default) or 1024
 *     MLIP_GPU_TRAIN_BPS=[f,]g      resident blocks per SM the kernels are compiled for (register cap);
 *                                   default forward 2, gradient 1 with the moments in shared memory, else 2
 *     MLIP_GPU_TRAIN_MS=0|1         moments in shared memory: 1 if they fit, 0 never (default: if they
 *                                   fit, except on sm_9x, where 2 blocks per SM without them are faster)
 *     MLIP_GPU_TRAIN_WS=global      workspace in global memory (when shared memory is too small)
 *     MLIP_GPU_TRAIN_PIECE=<n>      basic moments per piece in the position-derivative passes (32)
 *     MLIP_GPU_TRAIN_SHMEM=<bytes>  shared memory per block to assume instead of the device's limit
 *     MLIP_GPU_TRAIN_SLAE=0         least-squares steps on the CPU
 *     MLIP_GPU_TRAIN_JTPB=512       block size of the least-squares derivative kernel (1024 default)
 */
#include "mtpr_cuda_train.h"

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
struct TrainChain
{
    int nf = 0, nb = 0;
    const int  *f_lvl = nullptr, *f_grp = nullptr, *f_tgt = nullptr, *f_es = nullptr;
    const int2 *f_ent = nullptr;
    const int  *b_lvl = nullptr, *b_grp = nullptr, *b_tgt = nullptr, *b_es = nullptr;
    const int2 *b_ent = nullptr;
};

//! Everything a kernel needs (passed by value).
struct TrainArgs
{
    MtprFlatPot P;              // pointers to device memory
    TrainChain CH;
    // basic moments sorted by mu and cut into pieces: piece p is bperm[pc_start[p] .. pc_start[p+1]),
    // all with radial function pc_mu[p]; the pieces of mu are mu_pc[mu] .. mu_pc[mu+1]
    const int *bperm = nullptr, *pc_start = nullptr, *pc_mu = nullptr, *mu_pc = nullptr;
    const int4* aibp = nullptr;     // alpha_index_basic in piece order: aibp[m] = aib[bperm[m]]
    int npieces = 0;
    // training set
    int nsites = 0, nmax = 0;
    const int *off = nullptr, *center = nullptr, *stype = nullptr, *scfg = nullptr;
    const double *vx = nullptr, *vy = nullptr, *vz = nullptr, *dist = nullptr;
    const int *ntype = nullptr, *natom = nullptr;
    // per site: moments and their site-energy derivatives [s][2][amc]
    double* cache = nullptr;
    // forward outputs
    double *der = nullptr;      // [nnbrs][3] derivative of the site energy w.r.t. the neighbor vector
    double *site_e = nullptr;   // [nsites]
    double *dsum = nullptr;     // [nsites][3] sum of der over the site's neighbors
    double *vir = nullptr;      // [nsites][9] -sum der[a] * vec[b]
    // gradient
    const double *dLdE = nullptr, *dLdF = nullptr, *dLdS = nullptr;
    double* gpart = nullptr;    // [gridDim.x][ncoeff]
    int ncoeff = 0;
    // workspaces
    double* gws = nullptr;      // global workspace (if not in shared memory), ws_stride per block
    size_t ws_stride = 0;
    double* part = nullptr;     // partial sums of the position-derivative passes, part_stride per block
    size_t part_stride = 0;
    int f0 = 0;                 // gradient kernel: base of the last phase's region
    // least squares (train_jac_kernel): the sites [s_begin, s_end) of a batch, whose neighbor entries
    // start at e_begin
    int s_begin = 0, s_end = 0, e_begin = 0;
    double* jn = nullptr;       // [entry - e_begin][3][alpha_scalar_moments] derivatives of the scalar
                                // moments w.r.t. the neighbor vector
    double* bval = nullptr;     // [site - s_begin][alpha_scalar_moments] scalar moments
};

// ---------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------

__device__ inline double warp_sum(double v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

//! Sum of v over the block (fixed order); red has >= 32 doubles. Ends synchronized.
__device__ inline double block_sum(double v, double* red)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    double t = 0.0;
    for (int w = 0; w < nw; w++) t += red[w];
    __syncthreads();
    return t;
}

//! Sums over the warp of four per-lane values with 6 shuffles (a butterfly that halves the
//! number of values per lane at the first two steps). Lane l ends with the sum of value l >> 3.
__device__ inline double warp_sum4(double s0, double s1, double s2, double s3)
{
    const int lane = threadIdx.x & 31;
    const bool h16 = lane & 16, h8 = lane & 8;
    double a = h16 ? s0 : s2, b = h16 ? s1 : s3;                // what the partner keeps
    a = __shfl_xor_sync(0xffffffffu, a, 16);
    b = __shfl_xor_sync(0xffffffffu, b, 16);
    const double u0 = (h16 ? s2 : s0) + a, u1 = (h16 ? s3 : s1) + b;
    double c = h8 ? u0 : u1;
    c = __shfl_xor_sync(0xffffffffu, c, 8);
    double v = (h8 ? u1 : u0) + c;
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

//! x^a (as the CPU power tables: 1 * x * x ...) and x^(a-1) (1 if a == 0).
__device__ inline void powers(double x, int a, double& pa, double& pa1)
{
    double q = 1.0;
    for (int i = 1; i < a; i++) q *= x;
    pa1 = q;
    pa = (a > 0) ? q * x : 1.0;
}

//! Level-scheduled sweep over the chain: arr[target] += sum over its entries of f(entry).
//! Every thread of the block must call it; ends synchronized.
template <bool BWD, class F>
__device__ inline void run_chain(const TrainChain& C, double* arr, F f)
{
    const int nlev = BWD ? C.nb : C.nf;
    const int* lvl = BWD ? C.b_lvl : C.f_lvl;
    const int* grp = BWD ? C.b_grp : C.f_grp;
    const int* tgt = BWD ? C.b_tgt : C.f_tgt;
    const int* es  = BWD ? C.b_es : C.f_es;
    const int2* ent = BWD ? C.b_ent : C.f_ent;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int L = 0; L < nlev; L++) {
        const int t0 = __ldg(lvl + L), t1 = __ldg(lvl + L + 1), g = __ldg(grp + L);
        const int gpw = 32 / g, sub = lane / g, gl = lane - sub * g;
        // the loop bound is uniform over the warp, so the shuffles see all 32 lanes
        for (int base = t0 + warp * gpw; base < t1; base += nw * gpw) {
            const int t = base + sub;
            double v = 0.0;
            if (t < t1) {
                const int e1 = __ldg(es + t + 1);
                #pragma unroll 4
                for (int e = __ldg(es + t) + gl; e < e1; e += g) v += f(__ldg(ent + e));
            }
            for (int o = g >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (gl == 0 && t < t1) arr[__ldg(tgt + t)] += v;
        }
        __syncthreads();
    }
}

//! The same sweep (forward schedule only) for gradients with three components, arr[3*m + t]: the
//! target's value is set to the sum of f over its entries (targets start from zero, so no
//! accumulation is needed). f(entry, v0, v1, v2) adds an entry's three terms.
template <class F>
__device__ inline void run_chain3(const TrainChain& C, double* arr, F f)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int L = 0; L < C.nf; L++) {
        const int t0 = __ldg(C.f_lvl + L), t1 = __ldg(C.f_lvl + L + 1), g = __ldg(C.f_grp + L);
        const int gpw = 32 / g, sub = lane / g, gl = lane - sub * g;
        for (int base = t0 + warp * gpw; base < t1; base += nw * gpw) {
            const int t = base + sub;
            double v0 = 0.0, v1 = 0.0, v2 = 0.0;
            if (t < t1) {
                const int e1 = __ldg(C.f_es + t + 1);
                #pragma unroll 4
                for (int e = __ldg(C.f_es + t) + gl; e < e1; e += g) f(__ldg(C.f_ent + e), v0, v1, v2);
            }
            for (int o = g >> 1; o > 0; o >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                v2 += __shfl_xor_sync(0xffffffffu, v2, o);
            }
            if (gl == 0 && t < t1) {
                double* a = arr + 3 * __ldg(C.f_tgt + t);
                a[0] = v0; a[1] = v1; a[2] = v2;
            }
        }
        __syncthreads();
    }
}

// Per-neighbor tables, columns of length n: X, Y, Z, 1/d, 1/d^k (k < max_pow), then optionally
// the weights wx, wy, wz, (w, vec), then optionally the radial functions F[mu] and their
// derivatives G[mu] (scaled, summed with the coefficients of the species pair).
struct TabCols
{
    int ipk, w, f, g, ncol;
    __device__ TabCols(const MtprFlatPot& P, bool with_w, bool with_fg)
    {
        ipk = 4;
        w = ipk + P.max_aib_pow;
        f = w + (with_w ? 4 : 0);
        g = f + P.K;
        ncol = f + (with_fg ? 2 * P.K : 0);
    }
};

//! Radial basis of distance d, times MLMTPR::scaling: calls out(xi, value, derivative) for
//! xi = 0 .. R-1 (the recursion of mtpr_flat_radial, without arrays).
template <class F>
__device__ inline void radial_basis(const MtprFlatPot& P, double d, F out)
{
    const bool frozen = P.repuls && d <= P.rb_min;
    if (frozen) d = P.rb_min;
    const double mult = 2.0 / (P.rb_max - P.rb_min);
    const double ksi  = (2.0 * d - (P.rb_min + P.rb_max)) / (P.rb_max - P.rb_min);
    const double dm   = d - P.rb_max;
    const double s    = P.rb_scaling, sc = P.scaling;
    double v2 = 0.0, v1 = s * (dm * dm), d2 = 0.0, d1 = s * (2.0 * dm);
    out(0, v1 * sc, frozen ? 0.0 : d1 * sc);
    if (P.R > 1) {
        const double v = s * (ksi * dm * dm), dd = s * (mult * dm * dm + 2.0 * ksi * dm);
        out(1, v * sc, frozen ? 0.0 : dd * sc);
        v2 = v1; v1 = v; d2 = d1; d1 = dd;
    }
    for (int xi = 2; xi < P.R; xi++) {
        const double v = 2.0 * ksi * v1 - v2;
        const double dd = 2.0 * (mult * v1 + ksi * d1) - d2;
        out(xi, v * sc, frozen ? 0.0 : dd * sc);
        v2 = v1; v1 = v; d2 = d1; d1 = dd;
    }
}

//! Fill the tables of the site's n neighbors (geometry: a thread per neighbor; radial functions: a
//! thread per (mu, neighbor)). With weights: the derivative weight of neighbor j as in
//! AnyLocalMLIP::AccumulateEFSCombinationGrad, dLdF[center] - dLdF[neighbor] + dLdS * vec.
__device__ inline void build_tables(const TrainArgs& A, const TabCols& TC, double* T, int o, int n,
                                    int tc, bool with_w, bool with_fg, const double* fc, const double* sw)
{
    const MtprFlatPot& P = A.P;
    const int MP = P.max_aib_pow, K = P.K, R = P.R, C = P.C;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const double x = A.vx[o + j], y = A.vy[o + j], z = A.vz[o + j], d = A.dist[o + j];
        T[0*n + j] = x; T[1*n + j] = y; T[2*n + j] = z;
        T[3*n + j] = 1.0 / d;
        double dk = 1.0;
        T[TC.ipk*n + j] = 1.0;
        for (int k = 1; k < MP; k++) {
            dk *= d;
            T[(TC.ipk + k)*n + j] = 1.0 / dk;
        }
        if (with_w) {
            const int nb = A.natom[o + j];
            const double v[3] = {x, y, z};
            double w[3];
            for (int a = 0; a < 3; a++) {
                w[a] = fc[a] - A.dLdF[3*(size_t)nb + a];
                for (int b = 0; b < 3; b++) w[a] += sw[a*3 + b] * v[b];
            }
            T[(TC.w + 0)*n + j] = w[0];
            T[(TC.w + 1)*n + j] = w[1];
            T[(TC.w + 2)*n + j] = w[2];
            T[(TC.w + 3)*n + j] = w[0]*x + w[1]*y + w[2]*z;
        }
    }
    if (with_fg)
        for (int idx = threadIdx.x; idx < K * n; idx += blockDim.x) {
            const int mu = idx / n, j = idx - mu * n;
            const double* cf = P.coeffs + ((tc*C + A.ntype[o + j]) * K + mu) * R;
            double f = 0.0, g = 0.0;
            radial_basis(P, A.dist[o + j], [&](int xi, double v, double dv) {
                const double c = __ldg(cf + xi);
                f += c * v;
                g += c * dv;
            });
            T[(TC.f + mu)*n + j] = f;
            T[(TC.g + mu)*n + j] = g;
        }
}

//! Basic moments of a site from its tables (with radial functions): a warp sums four moments at a
//! time, lanes over the neighbors. Called by every thread of the block; not synchronized.
__device__ inline void basic_moments(const MtprFlatPot& P, const TabCols& TC, const double* T, int n, double* mom)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const int aib = P.aib_count;
    for (int i0 = warp * 4; i0 < aib; i0 += nw * 4) {
        double m[4];
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            m[g] = 0.0;
            if (i0 + g >= aib) continue;
            const int4 b = __ldg(aib4 + i0 + g);
            const int k = b.y + b.z + b.w;
            const double* Fm = T + (TC.f + b.x)*n;
            const double* ip = T + (TC.ipk + k)*n;
            for (int j = lane; j < n; j += 32) {
                double px, py, pz, q;
                powers(T[0*n + j], b.y, px, q);
                powers(T[1*n + j], b.z, py, q);
                powers(T[2*n + j], b.w, pz, q);
                m[g] += (Fm[j] * ip[j]) * (px * py * pz);
            }
        }
        const double v = warp_sum4(m[0], m[1], m[2], m[3]);
        if ((lane & 7) == 0 && i0 + (lane >> 3) < aib) mom[i0 + (lane >> 3)] = v;
    }
}

// ---------------------------------------------------------------------------------------
// Forward kernel
// ---------------------------------------------------------------------------------------
// Workspace (doubles): mom [0, amc), sed [amc, 2 amc). The tables live at [aib, ...) while only
// the basic moments are live (pass 1), and again in pass 2 after the basic sed have been moved
// to [0, aib).

template <int MAXT, int MINB, bool WSG>
__global__ void __launch_bounds__(MAXT, MINB) train_fwd_kernel(TrainArgs A)
{
    extern __shared__ double dsh[];
    __shared__ double red[32];
    double* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : dsh;
    double* const part = A.part + blockIdx.x * A.part_stride;
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, C = P.C;
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nt >> 5;
    const int lin = P.Rsize;
    const TabCols TC(P, false, true);
    double* const mom = ws;
    double* const sed = ws + amc;
    TT_INIT

    for (int s = blockIdx.x; s < A.nsites; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s];
        double* const T = ws + aib;

        build_tables(A, TC, T, o, n, tc, false, true, nullptr, nullptr);
        __syncthreads();
        TT(0)

        // ---- pass 1: basic moments ----
        basic_moments(P, TC, T, n, mom);
        __syncthreads();
        TT(1)
        for (int m = aib + tid; m < amc; m += nt) mom[m] = 0.0;
        for (int m = tid; m < amc; m += nt) sed[m] = 0.0;
        __syncthreads();
        TT(2)

        // ---- chain forward, site energy, chain backward ----
        run_chain<false>(A.CH, mom, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return (double)e.y * mom[u & 0xFFFF] * mom[u >> 16];
        });
        TT(3)

        double ep = 0.0;
        for (int i = tid; i < P.alpha_scalar_moments; i += nt) {
            const double c = __ldg(P.coeffs + lin + C + i);
            const int a = __ldg(P.amm + i);
            ep += c * mom[a];
            sed[a] = c;
        }
        if (P.repuls)
            for (int j = tid; j < n; j += nt) {
                const double d = A.dist[o + j];
                if (d < P.rb_min) ep += 10000.0 * (exp(-10.0*(d - 1.0)) - exp(-10.0*(P.rb_min - 1.0)));
            }
        const double energy = block_sum(ep, red) + __ldg(P.coeffs + lin + tc);
        TT(4)

        run_chain<true>(A.CH, sed, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return sed[u >> 16] * (double)e.y * mom[u & 0xFFFF];
        });
        TT(5)

        if (A.cache) {
            double* cm = A.cache + (size_t)s * 2 * amc;
            for (int m = tid; m < 2 * amc; m += nt) cm[m] = ws[m];
        }
        __syncthreads();
        for (int m = tid; m < aib; m += nt) ws[m] = sed[__ldg(A.bperm + m)];   // basic sed, piece order, to [0, aib)
        __syncthreads();
        const double* const sb = ws;
        TT(6)

        build_tables(A, TC, T, o, n, tc, false, true, nullptr, nullptr);
        __syncthreads();
        TT(7)

        // ---- pass 2: derivatives w.r.t. the neighbor vectors, per (piece, tile of 32 neighbors) ----
        const int ntiles = (n + 31) >> 5;
        for (int task = warp; task < A.npieces * ntiles; task += nw) {
            const int p = task / ntiles;
            const int j = (task - p * ntiles) * 32 + lane;
            const bool act = j < n;
            const int jj = act ? j : 0;
            const double x = T[0*n + jj], y = T[1*n + jj], z = T[2*n + jj], id = T[3*n + jj];
            const int mu = __ldg(A.pc_mu + p);
            const double fm = T[(TC.f + mu)*n + jj], gm = T[(TC.g + mu)*n + jj];
            double gx = 0.0, gy = 0.0, gz = 0.0;
            const int m1 = __ldg(A.pc_start + p + 1);
            for (int m = __ldg(A.pc_start + p); m < m1; m++) {
                const int4 b = __ldg(A.aibp + m);
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const double sd = sb[m];
                const double ipk = T[(TC.ipk + k)*n + jj];
                double px, qx, py, qy, pz, qz;
                powers(x, ax, px, qx);
                powers(y, ay, py, qy);
                powers(z, az, pz, qz);
                const double val = fm * ipk;
                const double dod = (gm * ipk - k * val * id) * id;
                const double m0 = px * py * pz * dod;
                gx += sd * (m0 * x + (ax ? val * ax * qx * py * pz : 0.0));
                gy += sd * (m0 * y + (ay ? val * ay * px * qy * pz : 0.0));
                gz += sd * (m0 * z + (az ? val * az * px * py * qz : 0.0));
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
        double* const gs = ws;
        double* const rs = ws + 3 * n;
        for (int idx = tid; idx < 3 * n; idx += nt) {
            const int a = idx / n, j = idx - a * n;
            const double d = A.dist[o + j];
            double g = 0.0;
            if (P.repuls && d < P.rb_min) {
                const double v = a == 0 ? A.vx[o + j] : a == 1 ? A.vy[o + j] : A.vz[o + j];
                g = -10.0 * 10000.0 * (exp(-10.0*(d - 1.0)) / d) * v;
            }
            for (int p = 0; p < A.npieces; p++) g += part[(p*3 + a)*A.nmax + j];
            gs[a*n + j] = g;
            A.der[3*(size_t)(o + j) + a] = g;
        }
        __syncthreads();
        double acc[12] = {0.0};
        for (int j = tid; j < n; j += nt) {
            const double g[3] = {gs[j], gs[n + j], gs[2*n + j]};
            const double v[3] = {A.vx[o + j], A.vy[o + j], A.vz[o + j]};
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
            double t = 0.0;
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
__global__ void train_force_kernel(int natoms, const int* a_site_off, const int* a_site,
                                   const int* a_rev_off, const int* a_rev,
                                   const double* dsum, const double* der, double* force)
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
// Workspace (doubles): ds = dloss_dsenders [0, amc), dm = dloss_dmom [amc, 2 amc), and with MSW
// the moments [2 amc, 3 amc) and their energy derivatives [3 amc, 4 amc). Phase 1 (tables +
// pass 1) keeps the tables at [aib, ...); the last phase (pass 2 + 3) moves dm and sed of the
// basic moments to [f0, f0 + 2 aib) and keeps its tables after them.

template <int MAXT, int MINB, bool WSG, bool MSW>
__global__ void __launch_bounds__(MAXT, MINB) train_grad_kernel(TrainArgs A)
{
    extern __shared__ double dsh[];
    double* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : dsh;
    double* const part = A.part + blockIdx.x * A.part_stride;
    double* const gp = A.gpart + (size_t)blockIdx.x * A.ncoeff;
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, C = P.C, K = P.K, R = P.R;
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nt >> 5;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const int lin = P.Rsize;
    const TabCols T1C(P, true, true);
    const TabCols T2C(P, true, false);
    double* const ds = ws;
    double* const dm = ws + amc;
    TT_INIT

    for (int s = blockIdx.x; s < A.nsites; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s], cf = A.scfg[s];
        const double sew = A.dLdE[cf];
        double sw[9], fc[3];
        for (int q = 0; q < 9; q++) sw[q] = A.dLdS[9*(size_t)cf + q];
        const int cen = A.center[s];
        for (int a = 0; a < 3; a++) fc[a] = A.dLdF[3*(size_t)cen + a];

        // ---- phase 1: tables, pass 1 (dloss_dsenders of the basic moments) ----
        double* T = ws + aib;
        build_tables(A, T1C, T, o, n, tc, true, true, fc, sw);
        __syncthreads();
        TT(0)

        for (int i0 = warp * 4; i0 < aib; i0 += nw * 4) {
            double sum[4];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                sum[g] = 0.0;
                if (i0 + g >= aib) continue;
                const int4 b = __ldg(aib4 + i0 + g);
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const double* Fm = T + (T1C.f + b.x)*n;
                const double* Gm = T + (T1C.g + b.x)*n;
                const double* ip = T + (T1C.ipk + k)*n;
                for (int j = lane; j < n; j += 32) {
                    const double x = T[0*n + j], y = T[1*n + j], z = T[2*n + j], id = T[3*n + j];
                    double px, qx, py, qy, pz, qz;
                    powers(x, ax, px, qx);
                    powers(y, ay, py, qy);
                    powers(z, az, pz, qz);
                    const double val = Fm[j] * ip[j];
                    const double dod = (Gm[j] * ip[j] - k * val * id) * id;
                    double t = px * py * pz * dod * T[(T1C.w + 3)*n + j];
                    if (ax) t += val * ax * qx * py * pz * T[(T1C.w + 0)*n + j];
                    if (ay) t += val * ay * px * qy * pz * T[(T1C.w + 1)*n + j];
                    if (az) t += val * az * px * py * qz * T[(T1C.w + 2)*n + j];
                    sum[g] += t;
                }
            }
            const double v = warp_sum4(sum[0], sum[1], sum[2], sum[3]);
            if ((lane & 7) == 0 && i0 + (lane >> 3) < aib) ds[i0 + (lane >> 3)] = v;
        }
        __syncthreads();
        TT(1)

        // ---- phase 2: the chain ----
        const double* const cm = A.cache + (size_t)s * 2 * amc;
        const double* mv = cm;
        const double* sd = cm + amc;
        if (MSW) {
            double* m2 = ws + 2 * amc;
            for (int m = tid; m < 2 * amc; m += nt) m2[m] = cm[m];
            mv = m2; sd = m2 + amc;
        }
        for (int m = aib + tid; m < amc; m += nt) ds[m] = 0.0;
        for (int m = tid; m < amc; m += nt) dm[m] = (m < aib) ? sew * cm[amc + m] : 0.0;
        __syncthreads();
        TT(2)

        // dloss_dsenders forward: ds[w] += c * (ds[y] mv[x] + ds[x] mv[y])
        run_chain<false>(A.CH, ds, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            const int x = u & 0xFFFF, y = u >> 16;
            const double c = e.y;
            return ds[y] * c * mv[x] + ds[x] * c * mv[y];
        });
        TT(3)
        // dloss_dmom backward, with the mixed term: dm[t] += c * (ds[o] sed[w] + dm[w] mv[o])
        run_chain<true>(A.CH, dm, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            const int oo = u & 0xFFFF, w = u >> 16;
            const double c = e.y;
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
        double* const dmb = ws + A.f0;
        double* const sdb = dmb + aib;
        for (int m = tid; m < aib; m += nt) {          // piece order
            const int i = __ldg(A.bperm + m);
            dmb[m] = dm[i];
            sdb[m] = sd[i];
        }
        __syncthreads();
        T = sdb + aib;
        build_tables(A, T2C, T, o, n, tc, true, false, fc, sw);
        __syncthreads();
        TT(6)

        const int ntiles = (n + 31) >> 5;
        for (int task = warp; task < A.npieces * ntiles; task += nw) {
            const int p = task / ntiles;
            const int j = (task - p * ntiles) * 32 + lane;
            const bool act = j < n;
            const int jj = act ? j : 0;
            const double x = T[0*n + jj], y = T[1*n + jj], z = T[2*n + jj];
            const double wx = T[(T2C.w + 0)*n + jj], wy = T[(T2C.w + 1)*n + jj], wz = T[(T2C.w + 2)*n + jj];
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            const int m1 = __ldg(A.pc_start + p + 1);
            for (int m = __ldg(A.pc_start + p); m < m1; m++) {
                const int4 b = __ldg(A.aibp + m);
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const double sdi = sdb[m], dmi = dmb[m];
                const double ipk = T[(T2C.ipk + k)*n + jj];
                double px, qx, py, qy, pz, qz;
                powers(x, ax, px, qx);
                powers(y, ay, py, qy);
                powers(z, az, pz, qz);
                const double Pv = px * py * pz;
                const double dPx = ax ? ax * qx * py * pz : 0.0;
                const double dPy = ay ? ay * px * qy * pz : 0.0;
                const double dPz = az ? az * px * py * qz : 0.0;
                const double e = ipk * Pv;
                a0 += dmi * e;
                a1 += sdi * e;
                a2 += sdi * k * e;
                a3 += sdi * ipk * (wx * dPx + wy * dPy + wz * dPz);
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
        double* const AB = T + T2C.ncol * n;        // [mu][a, b][j]
        double* const RV = AB + 2 * K * n;          // [xi][j]
        double* const RD = RV + R * n;
        for (int idx = tid; idx < K * n; idx += nt) {
            const int mu = idx / n, j = idx - mu * n;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int p = __ldg(A.mu_pc + mu); p < __ldg(A.mu_pc + mu + 1); p++) {
                a0 += part[(p*4 + 0)*A.nmax + j];
                a1 += part[(p*4 + 1)*A.nmax + j];
                a2 += part[(p*4 + 2)*A.nmax + j];
                a3 += part[(p*4 + 3)*A.nmax + j];
            }
            const double id = T[3*n + j];
            const double wvd = T[(T2C.w + 3)*n + j] * id;
            AB[(mu*2 + 0)*n + j] = a0 + a3 - wvd * id * a2;
            AB[(mu*2 + 1)*n + j] = wvd * a1;
        }
        for (int j = tid; j < n; j += nt)
            radial_basis(P, A.dist[o + j], [&](int xi, double v, double dv) {
                RV[xi*n + j] = v;
                RD[xi*n + j] = dv;
            });
        __syncthreads();
        TT(8)

        // radial coefficients of the species pairs (tc, tj): a warp per (mu, xi), lanes over the neighbors
        for (int task = warp; task < K * R; task += nw) {
            const int mu = task / R, xi = task - mu * R;
            const double* a = AB + (mu*2 + 0)*n;
            const double* b = AB + (mu*2 + 1)*n;
            const double* rv = RV + xi * n;
            const double* rd = RD + xi * n;
            for (int tj = 0; tj < C; tj++) {
                double g = 0.0;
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

template <int MAXT, bool WSG>
__global__ void __launch_bounds__(MAXT, 1) train_jac_kernel(TrainArgs A)
{
    extern __shared__ double dsh[];
    double* const ws = WSG ? A.gws + blockIdx.x * A.ws_stride : dsh;
    const MtprFlatPot& P = A.P;
    const int amc = P.alpha_moments_count, aib = P.aib_count, K = P.K, MP = P.max_aib_pow;
    const int nsc = P.alpha_scalar_moments;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int4* aib4 = reinterpret_cast<const int4*>(P.aib);
    const TabCols TC(P, false, true);
    double* const mom = ws;
    double* const g = ws + amc;                     // [3*m + t]
    double* const nb = ws + 4 * amc;                // x, y, z, 1/d, 1/d^k (MP), F (K), G (K) of neighbor j
    TT_INIT

    for (int s = A.s_begin + blockIdx.x; s < A.s_end; s += gridDim.x) {
        const int o = A.off[s], n = A.off[s + 1] - o, tc = A.stype[s];

        // ---- moments ----
        build_tables(A, TC, g, o, n, tc, false, true, nullptr, nullptr);
        __syncthreads();
        basic_moments(P, TC, g, n, mom);
        __syncthreads();
        for (int m = aib + tid; m < amc; m += nt) mom[m] = 0.0;
        __syncthreads();
        run_chain<false>(A.CH, mom, [&](int2 e) {
            const unsigned u = (unsigned)e.x;
            return (double)e.y * mom[u & 0xFFFF] * mom[u >> 16];
        });
        for (int i = tid; i < nsc; i += nt) A.bval[(size_t)(s - A.s_begin) * nsc + i] = mom[__ldg(P.amm + i)];
        TT(0)

        // ---- derivatives w.r.t. each neighbor's vector ----
        for (int j = 0; j < n; j++) {
            if (tid == 0) {
                const double d = A.dist[o + j];
                nb[0] = A.vx[o + j]; nb[1] = A.vy[o + j]; nb[2] = A.vz[o + j];
                nb[3] = 1.0 / d;
                double dk = 1.0;
                nb[4] = 1.0;
                for (int k = 1; k < MP; k++) { dk *= d; nb[4 + k] = 1.0 / dk; }
            }
            for (int mu = tid; mu < K; mu += nt) {
                const double* cf = P.coeffs + ((tc * P.C + A.ntype[o + j]) * K + mu) * P.R;
                double f = 0.0, gg = 0.0;
                radial_basis(P, A.dist[o + j], [&](int xi, double v, double dv) {
                    const double c = __ldg(cf + xi);
                    f += c * v;
                    gg += c * dv;
                });
                nb[4 + MP + mu] = f;
                nb[4 + MP + K + mu] = gg;
            }
            __syncthreads();
            TT(1)

            // basic moments: the derivative of their term of neighbor j
            const double x = nb[0], y = nb[1], z = nb[2], id = nb[3];
            for (int i = tid; i < aib; i += nt) {
                const int4 b = __ldg(aib4 + i);
                const int ax = b.y, ay = b.z, az = b.w, k = ax + ay + az;
                const double ipk = nb[4 + k];
                const double val = nb[4 + MP + b.x] * ipk;
                const double dod = (nb[4 + MP + K + b.x] * ipk - k * val * id) * id;
                double px, qx, py, qy, pz, qz;
                powers(x, ax, px, qx);
                powers(y, ay, py, qy);
                powers(z, az, pz, qz);
                const double m0 = px * py * pz * dod;
                g[3*i + 0] = m0 * x + (ax ? val * ax * qx * py * pz : 0.0);
                g[3*i + 1] = m0 * y + (ay ? val * ay * px * qy * pz : 0.0);
                g[3*i + 2] = m0 * z + (az ? val * az * px * py * qz : 0.0);
            }
            __syncthreads();
            TT(2)

            run_chain3(A.CH, g, [&](int2 e, double& v0, double& v1, double& v2) {
                const unsigned u = (unsigned)e.x;
                const int xm = u & 0xFFFF, ym = u >> 16;
                const double c = e.y, mx = mom[xm], my = mom[ym];
                const double* gx = g + 3 * xm;
                const double* gy = g + 3 * ym;
                v0 += c * (gx[0] * my + mx * gy[0]);
                v1 += c * (gx[1] * my + mx * gy[1]);
                v2 += c * (gx[2] * my + mx * gy[2]);
            });
            TT(3)

            double* out = A.jn + (size_t)(o + j - A.e_begin) * 3 * nsc;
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
struct SlaeRows
{
    int c0, c1, n, C, nsc;
    int s0, e0, a0, r0;             // first site, entry, atom and row of the batch
    const int *cfg_site_off, *cfg_atom_off, *row_off, *atom_cfg, *off, *stype;
    const int *a_site_off, *a_site, *a_rev_off, *a_rev;
    const double *vx, *vy, *vz;
    const double *jn, *bval;
    double* X;                      // [row - r0][n]
};

//! Energy rows: species counts, then the scalar moments summed over the sites.
__global__ void slae_energy_rows(SlaeRows Q)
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
__global__ void slae_force_rows(SlaeRows Q, int natoms_batch)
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
__global__ void slae_stress_rows(SlaeRows Q)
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
    int ncoeff = 0;
    double* d_coeffs = nullptr;
    int *d_aib = nullptr, *d_ait = nullptr, *d_amm = nullptr;
    TrainChain chain;
    int* d_chain = nullptr;
    int h_ait_target_min = 0;              // smallest product target of the chain
    int npieces = 0;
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
    double *d_cache = nullptr, *d_der = nullptr, *d_site_e = nullptr, *d_dsum = nullptr, *d_vir = nullptr;
    double *d_force = nullptr, *d_cfg_e = nullptr, *d_cfg_s = nullptr;
    double *d_dLdE = nullptr, *d_dLdF = nullptr, *d_dLdS = nullptr;
    double *d_gpart = nullptr, *d_grad = nullptr;
    double *d_ws_f = nullptr, *d_ws_g = nullptr, *d_part = nullptr;

    // kernel configuration
    int max_shmem = 48 * 1024, nsm = 1, cc_major = 0;
    int tpb = 512, piece = 32;
    int bps_f = 2, bps_g = 0;               // min. resident blocks per SM asked of the compiler (0: by mode)
    int lb_f = 2, lb_g = 2;                 // launch-bounds instantiation (lb_index)
    bool wsg = false, msw = false;
    int grid_f = 1, grid_g = 1;
    size_t ws_f = 0, ws_g = 0;              // workspace doubles per block
    int f0 = 0;
    char info[512] = {0};

    // least squares
    bool slae_ok = false, slae_wsg = false;
    size_t ws_j = 0;                        // derivative kernel workspace, doubles per block
    int grid_j = 1, nrows = 0, tpb_j = 1024;
    int *d_cfg_atom_off = nullptr, *d_row_off = nullptr, *d_atom_cfg = nullptr;
    std::vector<int> h_cfg_site_off, h_cfg_atom_off, h_row_off, h_site_off;
    std::vector<int> batch;                 // configuration boundaries of the batches
    std::vector<void*> slae_bufs;
    double *d_jn = nullptr, *d_bval = nullptr, *d_X = nullptr, *d_w = nullptr, *d_y = nullptr;
    double *d_spart = nullptr, *d_M = nullptr, *d_v = nullptr, *d_ws_j = nullptr;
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

static void set_why(char* why, int len, const std::string& s)
{
    if (why && len > 0) { std::strncpy(why, s.c_str(), len - 1); why[len - 1] = 0; }
}

MtprCudaTrain* mtpr_train_create(const MtprFlatPot& Ph, char* why, int why_len)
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
    T->ncoeff = Ph.Rsize + Ph.C + Ph.alpha_scalar_moments;
    T->d_coeffs = dev_upload(Ph.coeffs, T->ncoeff);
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
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_BPS")) {        // "f,g" or "g"
        int a = 0, b = 0;
        if (std::sscanf(e, "%d,%d", &a, &b) == 2) { T->bps_f = a; T->bps_g = b; }
        else if (std::sscanf(e, "%d", &a) == 1) T->bps_g = a;
    }

    // pieces: basic moments sorted by mu, cut into runs of at most `piece` with the same mu
    {
        const int aib = Ph.aib_count, K = Ph.K;
        std::vector<int> bperm(aib);
        for (int i = 0; i < aib; i++) bperm[i] = i;
        std::stable_sort(bperm.begin(), bperm.end(), [&](int a, int b) { return Ph.aib[4*a] < Ph.aib[4*b]; });
        std::vector<int> pc_start, pc_mu, mu_pc(K + 1, 0);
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
        T->npieces = (int)pc_mu.size();
        pc_start.push_back(aib);
        std::vector<int> pbuf(bperm);
        pbuf.insert(pbuf.end(), pc_start.begin(), pc_start.end());
        pbuf.insert(pbuf.end(), pc_mu.begin(), pc_mu.end());
        pbuf.insert(pbuf.end(), mu_pc.begin(), mu_pc.end());
        T->d_pieces = dev_upload(pbuf.data(), pbuf.size());
        std::vector<int> aibp(4 * (size_t)aib);
        for (int m = 0; m < aib; m++)
            for (int q = 0; q < 4; q++) aibp[4*m + q] = Ph.aib[4*bperm[m] + q];
        T->d_aibp = dev_upload(aibp.data(), aibp.size());
    }

    int dev = 0;
    TRAIN_CHECK(cudaGetDevice(&dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->max_shmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->nsm, cudaDevAttrMultiProcessorCount, dev));
    TRAIN_CHECK(cudaDeviceGetAttribute(&T->cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    return owner.release();
}

static void free_set(MtprCudaTrain* T)
{
    for (void* p : T->set_bufs) cudaFree(p);
    T->set_bufs.clear();
    for (void* p : T->slae_bufs) cudaFree(p);
    T->slae_bufs.clear();
    T->batch.clear();
}

void mtpr_train_free(MtprCudaTrain* T)
{
    if (!T) return;
    free_set(T);
    cudaFree(T->d_coeffs); cudaFree(T->d_aib); cudaFree(T->d_ait); cudaFree(T->d_amm);
    if (T->d_chain) cudaFree(T->d_chain);
    cudaFree(T->d_pieces);
    cudaFree(T->d_aibp);
    delete T;
}

//! Fill the kernel arguments.
static TrainArgs make_args(MtprCudaTrain* T)
{
    TrainArgs A;
    A.P = T->Pd;
    A.CH = T->chain;
    const int aib = T->Pd.aib_count;
    A.bperm = T->d_pieces;
    A.pc_start = A.bperm + aib;
    A.pc_mu = A.pc_start + T->npieces + 1;
    A.mu_pc = A.pc_mu + T->npieces;
    A.aibp = reinterpret_cast<const int4*>(T->d_aibp);
    A.npieces = T->npieces;
    A.nsites = T->nsites; A.nmax = T->nmax;
    A.off = T->d_off; A.center = T->d_center; A.stype = T->d_stype; A.scfg = T->d_scfg;
    A.vx = T->d_vx; A.vy = T->d_vy; A.vz = T->d_vz; A.dist = T->d_dist;
    A.ntype = T->d_ntype; A.natom = T->d_natom;
    A.cache = T->d_cache;
    A.der = T->d_der; A.site_e = T->d_site_e; A.dsum = T->d_dsum; A.vir = T->d_vir;
    A.dLdE = T->d_dLdE; A.dLdF = T->d_dLdF; A.dLdS = T->d_dLdS;
    A.gpart = T->d_gpart; A.ncoeff = T->ncoeff;
    A.part_stride = (size_t)T->npieces * 4 * std::max(T->nmax, 1);
    A.part = T->d_part;
    A.f0 = T->f0;
    return A;
}

typedef void (*TrainKernel)(TrainArgs);

// Instantiated launch bounds (block size, min. resident blocks per SM; the register cap is
// 64K / (block size x blocks)): 256x2, 512x1, 512x2, 1024x1.
static int lb_index(int tpb, int minb)
{
    if (tpb <= 256) return 0;
    if (tpb <= 512) return minb >= 2 ? 2 : 1;
    return 3;
}

static TrainKernel fwd_kernel(int lb, bool wsg)
{
    static const TrainKernel k[4][2] = {
        {train_fwd_kernel<256, 2, false>,  train_fwd_kernel<256, 2, true>},
        {train_fwd_kernel<512, 1, false>,  train_fwd_kernel<512, 1, true>},
        {train_fwd_kernel<512, 2, false>,  train_fwd_kernel<512, 2, true>},
        {train_fwd_kernel<1024, 1, false>, train_fwd_kernel<1024, 1, true>}};
    return k[lb][wsg ? 1 : 0];
}

static TrainKernel grad_kernel(int lb, bool wsg, bool msw)
{
    static const TrainKernel k[4][3] = {
        {train_grad_kernel<256, 2, false, false>,  train_grad_kernel<256, 2, false, true>,  train_grad_kernel<256, 2, true, false>},
        {train_grad_kernel<512, 1, false, false>,  train_grad_kernel<512, 1, false, true>,  train_grad_kernel<512, 1, true, false>},
        {train_grad_kernel<512, 2, false, false>,  train_grad_kernel<512, 2, false, true>,  train_grad_kernel<512, 2, true, false>},
        {train_grad_kernel<1024, 1, false, false>, train_grad_kernel<1024, 1, false, true>, train_grad_kernel<1024, 1, true, false>}};
    return k[lb][wsg ? 2 : (msw ? 1 : 0)];
}

//! Static shared memory of a kernel (bytes); false if it cannot be queried (no code for the device).
static bool static_shmem(TrainKernel k, size_t* bytes)
{
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *bytes = a.sharedSizeBytes;
    return true;
}

static TrainKernel jac_kernel(int tpb, bool wsg)
{
    if (tpb > 512) return wsg ? train_jac_kernel<1024, true> : train_jac_kernel<1024, false>;
    return wsg ? train_jac_kernel<512, true> : train_jac_kernel<512, false>;
}

//! Persistent grid size: resident blocks per SM x SMs (at most one block per site). 0, with the
//! reason in why, if the kernel cannot run with `shmem` bytes of dynamic shared memory.
static int persistent_grid(MtprCudaTrain* T, TrainKernel k, size_t shmem, std::string& why)
{
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem) != cudaSuccess) {
        why = "a kernel cannot get " + std::to_string(shmem) + " bytes of shared memory (" +
              cudaGetErrorString(cudaGetLastError()) + ")";
        return 0;
    }
    if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
        cudaGetLastError();                 // only a hint; not supported everywhere
    int per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, T->tpb, shmem) != cudaSuccess || per_sm < 1) {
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

    // workspace sizes (doubles), see the kernels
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

    // the kernels' static shared memory counts against the same per-block limit as the workspace
    T->lb_f = lb_index(T->tpb, T->bps_f);
    auto lb_grad = [&](bool msw) { return lb_index(T->tpb, T->bps_g > 0 ? T->bps_g : (msw ? 1 : 2)); };
    size_t st_f = 0, st_ms = 0, st_nm = 0;
    if (!static_shmem(fwd_kernel(T->lb_f, T->wsg), &st_f) ||
        !static_shmem(grad_kernel(lb_grad(true), false, true), &st_ms) ||
        !static_shmem(grad_kernel(lb_grad(false), T->wsg, false), &st_nm)) {
        set_why(why, why_len, "cannot query the GPU training kernels (no code for this device?)");
        return false;
    }
    size_t lim = (size_t)T->max_shmem;
    if (const char* e = std::getenv("MLIP_GPU_TRAIN_SHMEM")) lim = (size_t)std::atol(e);
    if (T->wsg) {
        T->msw = false; T->ws_g = ws_nm; T->f0 = f0_g;
    } else {
        const size_t need_f = 8 * T->ws_f + st_f, need_g = 8 * ws_nm + st_nm;
        if (need_f > lim || need_g > lim) {
            set_why(why, why_len, "a site needs " + std::to_string(std::max(need_f, need_g)) +
                    " bytes of shared memory, the device has " + std::to_string(lim) +
                    " (MLIP_GPU_TRAIN_WS=global runs it from global memory)");
            return false;
        }
        // H200: moments read from global memory, gradient 2 blocks per SM, level 24 3.09 -> 2.67 us/atom
        // (gpu_cuda_inference.md §31); on the A100 that variant is slower (§29)
        T->msw = (8 * ws_ms + st_ms <= lim) && (ems ? std::atoi(ems) != 0 : T->cc_major != 9);
        T->ws_g = T->msw ? ws_ms : ws_nm;
        T->f0 = T->msw ? f0_ms : f0_g;
    }
    T->lb_g = lb_grad(T->msw);

    const size_t shm_f = T->wsg ? 0 : 8 * T->ws_f, shm_g = T->wsg ? 0 : 8 * T->ws_g;
    std::string gwhy;
    T->nsites = std::max(S.nsites, 1);      // for the grid sizes
    T->grid_f = persistent_grid(T, fwd_kernel(T->lb_f, T->wsg), shm_f, gwhy);
    T->grid_g = gwhy.empty() ? persistent_grid(T, grad_kernel(T->lb_g, T->wsg, T->msw), shm_g, gwhy) : 0;
    T->nsites = S.nsites;
    if (!gwhy.empty()) {
        set_why(why, why_len, gwhy);
        return false;
    }
    const int gmax = std::max(T->grid_f, T->grid_g);

    // device memory needed (bytes), dominated by the per-site moments
    const size_t need = 8 * (size_t)S.nsites * (2 * (size_t)amc + 14) + 68 * (size_t)S.nnbrs
                      + 56 * (size_t)S.natoms + 88 * (size_t)S.ncfgs
                      + 8 * (size_t)T->grid_g * T->ncoeff + 8 * (size_t)gmax * T->npieces * 4 * std::max(nmax, (size_t)1)
                      + (T->wsg ? 8 * ((size_t)T->grid_f * T->ws_f + (size_t)T->grid_g * T->ws_g) : 0);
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

    T->d_cache  = (double*)keep(dev_alloc<double>((size_t)S.nsites * 2 * amc));
    T->d_der    = (double*)keep(dev_alloc<double>(3 * (size_t)S.nnbrs));
    T->d_site_e = (double*)keep(dev_alloc<double>(S.nsites));
    T->d_dsum   = (double*)keep(dev_alloc<double>(3 * (size_t)S.nsites));
    T->d_vir    = (double*)keep(dev_alloc<double>(9 * (size_t)S.nsites));
    T->d_force  = (double*)keep(dev_alloc<double>(3 * (size_t)S.natoms));
    T->d_cfg_e  = (double*)keep(dev_alloc<double>(S.ncfgs));
    T->d_cfg_s  = (double*)keep(dev_alloc<double>(9 * (size_t)S.ncfgs));
    T->d_dLdE   = (double*)keep(dev_alloc<double>(S.ncfgs));
    T->d_dLdF   = (double*)keep(dev_alloc<double>(3 * (size_t)S.natoms));
    T->d_dLdS   = (double*)keep(dev_alloc<double>(9 * (size_t)S.ncfgs));
    T->d_grad   = (double*)keep(dev_alloc<double>(T->ncoeff));
    T->d_gpart = (double*)keep(dev_alloc<double>((size_t)T->grid_g * T->ncoeff));
    T->d_part  = (double*)keep(dev_alloc<double>((size_t)gmax * T->npieces * 4 * std::max(T->nmax, 1)));
    if (T->wsg) {
        T->d_ws_f = (double*)keep(dev_alloc<double>((size_t)T->grid_f * T->ws_f));
        T->d_ws_g = (double*)keep(dev_alloc<double>((size_t)T->grid_g * T->ws_g));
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
        if ((!esl || std::atoi(esl) != 0) && targets_ok && static_shmem(jac_kernel(T->tpb_j, T->slae_wsg), &st_j) &&
            (T->slae_wsg || 8 * T->ws_j + st_j <= lim)) {
            std::string jwhy;
            T->nsites = std::max(S.nsites, 1);
            const int tpb = T->tpb;
            T->tpb = T->tpb_j;
            T->grid_j = persistent_grid(T, jac_kernel(T->tpb_j, T->slae_wsg), T->slae_wsg ? 0 : 8 * T->ws_j, jwhy);
            T->tpb = tpb;
            T->nsites = S.nsites;
            T->slae_ok = jwhy.empty();
        }
    }

    std::snprintf(T->info, sizeof(T->info),
                  "tpb %d, pieces %d, chain levels %d+%d; forward: %s workspace %zu B, %d blocks (bounds %d); "
                  "gradient: %s workspace %zu B (moments %s), %d blocks (bounds %d); least squares: %s",
                  T->tpb, T->npieces, T->chain.nf, T->chain.nb,
                  T->wsg ? "global" : "shared", 8 * T->ws_f, T->grid_f, T->lb_f,
                  T->wsg ? "global" : "shared", 8 * T->ws_g, T->msw ? "copied in" : "global", T->grid_g, T->lb_g,
                  T->slae_ok ? (std::to_string(8 * T->ws_j) + " B workspace, " + std::to_string(T->grid_j) + " blocks of " +
                                std::to_string(T->tpb_j)).c_str()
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

//! Batches of whole configurations whose derivatives and rows fit in `budget` bytes; buffers for the
//! largest batch.
static void plan_slae(MtprCudaTrain* T)
{
    const int nsc = T->Pd.alpha_scalar_moments, n = T->Pd.C + nsc;
    size_t mem_free = 0, mem_total = 0;
    TRAIN_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
    const size_t budget = std::min(mem_free / 2, (size_t)8 << 30);
    auto bytes = [&](int c0, int c1) {
        const size_t ent = T->h_site_off[T->h_cfg_site_off[c1]] - T->h_site_off[T->h_cfg_site_off[c0]];
        const size_t sites = T->h_cfg_site_off[c1] - T->h_cfg_site_off[c0];
        const size_t rows = T->h_row_off[c1] - T->h_row_off[c0];
        return 8 * (ent * 3 * nsc + sites * nsc + rows * (size_t)n);
    };
    T->batch.assign(1, 0);
    size_t max_ent = 0, max_sites = 0, max_rows = 0;
    for (int c = 0; c < T->ncfgs; c++) {
        if (bytes(c, c + 1) > budget)
            throw std::runtime_error("one configuration exceeds the GPU least-squares memory budget");
        const int c0 = T->batch.back();
        if (c > c0 && bytes(c0, c + 1) > budget) T->batch.push_back(c);
    }
    T->batch.push_back(T->ncfgs);
    for (size_t b = 0; b + 1 < T->batch.size(); b++) {
        const int c0 = T->batch[b], c1 = T->batch[b + 1];
        max_ent = std::max(max_ent, (size_t)(T->h_site_off[T->h_cfg_site_off[c1]] - T->h_site_off[T->h_cfg_site_off[c0]]));
        max_sites = std::max(max_sites, (size_t)(T->h_cfg_site_off[c1] - T->h_cfg_site_off[c0]));
        max_rows = std::max(max_rows, (size_t)(T->h_row_off[c1] - T->h_row_off[c0]));
    }
    auto keep = [&](void* p) { T->slae_bufs.push_back(p); return p; };
    T->d_jn    = (double*)keep(dev_alloc<double>(max_ent * 3 * nsc));
    T->d_bval  = (double*)keep(dev_alloc<double>(max_sites * nsc));
    T->d_X     = (double*)keep(dev_alloc<double>(max_rows * n));
    T->d_w     = (double*)keep(dev_alloc<double>(T->nrows));
    T->d_y     = (double*)keep(dev_alloc<double>(T->nrows));
    T->d_spart = (double*)keep(dev_alloc<double>((size_t)T->nchunks * n * n));
    T->d_M     = (double*)keep(dev_alloc<double>((size_t)n * n));
    T->d_v     = (double*)keep(dev_alloc<double>(n));
    if (T->slae_wsg) T->d_ws_j = (double*)keep(dev_alloc<double>((size_t)T->grid_j * T->ws_j));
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
    const size_t shm = T->slae_wsg ? 0 : 8 * T->ws_j;
    for (size_t b = 0; b + 1 < T->batch.size(); b++) {
        const int c0 = T->batch[b], c1 = T->batch[b + 1];
        const int s0 = T->h_cfg_site_off[c0], s1 = T->h_cfg_site_off[c1];
        const int a0 = T->h_cfg_atom_off[c0], a1 = T->h_cfg_atom_off[c1];
        const int r0 = T->h_row_off[c0], rows = T->h_row_off[c1] - r0;
        if (s1 > s0) {
            TrainArgs A = make_args(T);
            A.s_begin = s0; A.s_end = s1; A.e_begin = T->h_site_off[s0];
            A.jn = T->d_jn; A.bval = T->d_bval;
            A.gws = T->d_ws_j; A.ws_stride = T->ws_j;
            jac_kernel(T->tpb_j, T->slae_wsg)<<<std::min(s1 - s0, T->grid_j), T->tpb_j, shm>>>(A);
            TRAIN_CHECK(cudaGetLastError());
        }
        SlaeRows Q;
        Q.c0 = c0; Q.c1 = c1; Q.n = n; Q.C = T->Pd.C; Q.nsc = nsc;
        Q.s0 = s0; Q.e0 = T->h_site_off[s0]; Q.a0 = a0; Q.r0 = r0;
        Q.cfg_site_off = T->d_cfg_site_off; Q.cfg_atom_off = T->d_cfg_atom_off; Q.row_off = T->d_row_off;
        Q.atom_cfg = T->d_atom_cfg; Q.off = T->d_off; Q.stype = T->d_stype;
        Q.a_site_off = T->d_a_site_off; Q.a_site = T->d_a_site; Q.a_rev_off = T->d_a_rev_off; Q.a_rev = T->d_a_rev;
        Q.vx = T->d_vx; Q.vy = T->d_vy; Q.vz = T->d_vz;
        Q.jn = T->d_jn; Q.bval = T->d_bval; Q.X = T->d_X;
        const long ne = (long)(c1 - c0) * n, nf = (long)(a1 - a0) * 3 * n, ns = (long)(c1 - c0) * 9 * n;
        slae_energy_rows<<<(unsigned)((ne + 255) / 256), 256>>>(Q);
        if (nf > 0) slae_force_rows<<<(unsigned)((nf + 255) / 256), 256>>>(Q, a1 - a0);
        slae_stress_rows<<<(unsigned)((ns + 255) / 256), 256>>>(Q);
        TRAIN_CHECK(cudaGetLastError());
        const int chunk = (rows + T->nchunks - 1) / T->nchunks;
        slae_syrk<<<dim3(ntile * (ntile + 1) / 2, T->nchunks), 256>>>(T->d_X, T->d_w + r0, rows, n, chunk, T->d_spart);
        slae_reduce<<<(unsigned)(((long)n * n + 255) / 256), 256>>>(T->d_spart, T->nchunks, n, T->d_M);
        slae_gemv<<<(n + 127) / 128, 128>>>(T->d_X, T->d_w + r0, T->d_y + r0, rows, n, T->d_v);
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
    return true;
}

void mtpr_train_forward(MtprCudaTrain* T, double* cfg_energy, double* force, double* cfg_stress)
{
    TrainArgs A = make_args(T);
    A.gws = T->d_ws_f; A.ws_stride = T->ws_f;
    const size_t shm = T->wsg ? 0 : 8 * T->ws_f;
    if (T->nsites > 0)
        fwd_kernel(T->lb_f, T->wsg)<<<T->grid_f, T->tpb, shm>>>(A);
    TRAIN_CHECK(cudaGetLastError());
    if (T->natoms > 0)
        train_force_kernel<<<(T->natoms + 127) / 128, 128>>>(T->natoms, T->d_a_site_off, T->d_a_site,
            T->d_a_rev_off, T->d_a_rev, T->d_dsum, T->d_der, T->d_force);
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

void mtpr_train_grad(MtprCudaTrain* T, const double* dLdE, const double* dLdF, const double* dLdS)
{
    TRAIN_CHECK(cudaMemcpy(T->d_dLdE, dLdE, sizeof(double) * T->ncfgs, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemcpy(T->d_dLdF, dLdF, sizeof(double) * 3 * T->natoms, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemcpy(T->d_dLdS, dLdS, sizeof(double) * 9 * T->ncfgs, cudaMemcpyHostToDevice));
    TrainArgs A = make_args(T);
    A.gws = T->d_ws_g; A.ws_stride = T->ws_g;
    const size_t shm = T->wsg ? 0 : 8 * T->ws_g;
    if (T->nsites > 0)
        grad_kernel(T->lb_g, T->wsg, T->msw)<<<T->grid_g, T->tpb, shm>>>(A);
    TRAIN_CHECK(cudaGetLastError());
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
