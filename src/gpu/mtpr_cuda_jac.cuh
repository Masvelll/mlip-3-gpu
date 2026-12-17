/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Optional GPU least-squares derivative path. Included by mtpr_cuda_train.cu.
 *   For each site, form D(scalars)/D(basic moments) once and multiply it
 *   by D(basic moments)/D(neighbor vector). The original derivative kernel
 *   propagates three derivatives through the full chain for each neighbor.
 */
#ifndef MLIP_GPU_MTPR_CUDA_JAC_CUH
#define MLIP_GPU_MTPR_CUDA_JAC_CUH

#include "mtpr_jac_plan.h"

struct TrainJac
{
    const int *levels = nullptr, *basis = nullptr, *offsets = nullptr, *order = nullptr;
    const int4* spans = nullptr;
    const int2* entries = nullptr;
    int nl = 0, groups = 0, nval = 0, leading = 0, slots = 0;
    bool scalar = false;
    size_t smem = 0, temp_count = 0;
    void* temp = nullptr;  // optional global scratch if only the moments fit in shared memory
    void *weight = nullptr, *der = nullptr;
    double* atom_vir = nullptr;
};

// One block per site. The forward moments remain live throughout. The angular
// and radial tables share their storage with the internal adjoints.
template <class V>
__global__ void __launch_bounds__(512) jac_basis(TrainArgs<V> A, TrainJac G, int first)
{
    extern __shared__ double sm[];
    const MtprFlatPot& P = A.P;
    V* const mom = reinterpret_cast<V*>(sm);
    V* const buf = G.temp ? static_cast<V*>(G.temp) + size_t(blockIdx.x)*G.temp_count
                          : mom + P.alpha_moments_count;
    const int s = first + blockIdx.x, o = A.off[s], n = A.off[s+1] - o;
    const int tid = threadIdx.x, nt = blockDim.x;
    const TabCols tc(P, false, true, UNIT_POWERS);
    const int B = P.aib_count, S = P.alpha_scalar_moments;
    V* weight = static_cast<V*>(G.weight) + size_t(blockIdx.x)*G.nval;
    V* der = static_cast<V*>(G.der) + size_t(blockIdx.x)*B*G.leading;

    build_tables<V, UNIT_POWERS>(A, tc, buf, o, n, A.stype[s], false, true, nullptr, nullptr);
    __syncthreads();
    basic_moments<UNIT_POWERS>(P, tc, buf, n, mom);
    for (int i = B + tid; i < P.alpha_moments_count; i += nt) mom[i] = V(0);
    __syncthreads();
    run_chain<false>(A.CH, mom, [&](int2 e) {
        const unsigned u = unsigned(e.x);
        return (V)e.y * mom[u & 65535] * mom[u >> 16];
    });
    for (int i = tid; i < S; i += nt)
        A.bval[size_t(s-A.s_begin)*S+i] = mom[__ldg(P.amm+i)];

    for (int idx = tid; idx < B*n; idx += nt) {
        const int i = idx/n, j = idx-i*n;
        const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib)+i);
        const int ax = b.y, ay = b.z, az = b.w, k = ax+ay+az;
        const V x = buf[j], y = buf[n+j], z = buf[2*n+j], id = buf[3*n+j];
        const V val = buf[(tc.f+b.x)*n+j];
        const V dod = (buf[(tc.g+b.x)*n+j] - k*val*id)*id;
        V px, qx, py, qy, pz, qz;
        angular<UNIT_POWERS>(P.max_aib_pow, buf, n, j, tc.xp, x, ax, px, qx);
        angular<UNIT_POWERS>(P.max_aib_pow, buf, n, j, tc.yp, y, ay, py, qy);
        angular<UNIT_POWERS>(P.max_aib_pow, buf, n, j, tc.zp, z, az, pz, qz);
        const V m = px*py*pz*dod;
        V* d = der + size_t(i)*G.leading + 3*j;
        d[0] = m*x + val*qx*py*pz;
        d[1] = m*y + val*px*qy*pz;
        d[2] = m*z + val*px*py*qz;
    }
    if (!G.scalar)
        for (int i = tid; i < G.nval; i += nt) weight[i] = V(0);
    __syncthreads();
    if (tid == 0) buf[0] = V(1);
    __syncthreads();
    for (int l = 0; l < G.nl; ++l) {
        const int last = __ldg(G.levels+l+1);
        for (int i = __ldg(G.levels+l)+tid; i < last; i += nt) {
            const int4 row = __ldg(G.spans+i);
            V q = row.y == row.z ? V(1) : V(0);
            #pragma unroll 4
            for (int j = row.y; j < row.z; ++j) {
                const int2 e = __ldg(G.entries+j);
                const unsigned u = unsigned(e.x);
                q += V(e.y) * buf[u >> 16] * mom[u & 65535];
            }
            if (l+1 == G.nl) weight[row.x] = q;
            else buf[row.x] = q;
        }
        __syncthreads();
    }
}

// Rows of A are neighbor components, columns of B are scalar moments.
// The inner dimension is a multiple of four. Each warp covers 32 x 8
// outputs using four 8 x 8 FP64 or two 16 x 8 compensated TF32 fragments.
template <class V> struct JacProduct;

template <> struct JacProduct<double>
{
    static constexpr int rows = 8;
    double b;
    __device__ explicit JacProduct(double x) : b(x) {}
    __device__ void add(const double* g, int x, int n, double* d) const
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const double a = x < n ? __ldg(g+x) : 0.;
        asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
            "{%0, %1}, {%2}, {%3}, {%0, %1};"
            : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
#endif
    }
};

template <> struct JacProduct<float>
{
    static constexpr int rows = 16;
    unsigned hi, lo;

    __device__ static unsigned tf(float v)
    {
        unsigned out = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(out) : "f"(v));
#endif
        return out;
    }
    __device__ static void mma(unsigned a, unsigned b, unsigned c, float* d)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a), "r"(b), "r"(c));
#endif
    }
    __device__ explicit JacProduct(float x)
    {
        hi = tf(x);
        lo = tf(x - __uint_as_float(hi));
    }
    __device__ void add(const float* g, int x, int n, float* d) const
    {
        const float a = x < n ? __ldg(g+x) : 0.f;
        const float b = x+8 < n ? __ldg(g+x+8) : 0.f;
        const unsigned ah = tf(a), bh = tf(b);
        // Keep both first-order residual products. This still differs from
        // scalar FP32, hence the separate opt-in for FP32 derivatives.
        mma(tf(a-__uint_as_float(ah)), tf(b-__uint_as_float(bh)), hi, d);
        mma(ah, bh, lo, d);
        mma(ah, bh, hi, d);
    }
};

static constexpr int jac_warps = 9;

template <class V>
__global__ void jac_contract(TrainArgs<V> A, TrainJac G, int first)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int group = blockIdx.x, lane = threadIdx.x%32, warp = threadIdx.x/32;
    const int r = lane/4, t = lane%4;
    const int s = first+blockIdx.y, o = A.off[s], N = 3*(A.off[s+1]-o);
    const int S = A.P.alpha_scalar_moments;
    const V* weight = static_cast<const V*>(G.weight) + size_t(blockIdx.y)*G.nval;
    const V* der = static_cast<const V*>(G.der) + size_t(blockIdx.y)*A.P.aib_count*G.leading;
    V* out = A.jn + size_t(o-A.e_begin)*3*S;
    const int sc = 8*group + 2*t;
    const int start = __ldg(G.offsets+group), stop = __ldg(G.offsets+group+1);
    constexpr int R = JacProduct<V>::rows;
    for (int base = warp*32; base < N; base += jac_warps*32) {
        V acc[32/R][R/4] = {};
        #pragma unroll 2
        for (int j = start; j < stop; j += 4) {
            const int p = j+t;
            const JacProduct<V> product(__ldg(weight+8*p+r));
            const V* g = der + size_t(__ldg(G.basis+p))*G.leading;
            #pragma unroll
            for (int u = 0; u < 32/R; ++u) product.add(g, base+R*u+r, N, acc[u]);
        }
        #pragma unroll
        for (int u = 0; u < 32/R; ++u)
            #pragma unroll
            for (int a = 0; a < R/8; ++a) {
                const int x = base+R*u+r+8*a;
                if (x < N && sc < S) out[size_t(x)*S+sc] = acc[u][2*a];
                if (x < N && sc+1 < S) out[size_t(x)*S+sc+1] = acc[u][2*a+1];
            }
    }
#else
    // Host dispatch checks the compiled virtual architecture as well as the GPU.
    asm("trap;");
#endif
}

// Ordinary CUDA on SM89 for double precision. One warp per scalar, with
// no inner padding or unrelated basic moments. Transpose the eight output
// columns in shared memory so that adjacent threads write adjacent scalars.
template <class V>
__global__ void jac_columns(TrainArgs<V> A, TrainJac G, int first)
{
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = 8*blockIdx.x + warp;
    const int s = first + blockIdx.y, o = A.off[s], n = 3*(A.off[s+1]-o);
    const int S = A.P.alpha_scalar_moments;
    const V* weight = static_cast<const V*>(G.weight) + size_t(blockIdx.y)*G.nval;
    const V* der = static_cast<const V*>(G.der) + size_t(blockIdx.y)*A.P.aib_count*G.leading;
    V* out = A.jn + size_t(o-A.e_begin)*3*S;
    const int start = __ldg(G.offsets+col), stop = __ldg(G.offsets+col+1);
    constexpr int L = 9;
    __shared__ V tile[8][32*L+1];
    for (int base = 0; base < n; base += 32*L) {
        V acc[L] = {};
        #pragma unroll 4
        for (int j = start; j < stop; ++j) {
            const V b = __ldg(weight+j);
            const V* g = der + size_t(__ldg(G.basis+j))*G.leading;
            #pragma unroll
            for (int u = 0; u < L; ++u) {
                const int x = base + 32*u + lane;
                if (x < n) acc[u] += b*__ldg(g+x);
            }
        }
        #pragma unroll
        for (int u = 0; u < L; ++u) tile[warp][32*u+lane] = acc[u];
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < L; ++u) {
            const int k = threadIdx.x/8 + 32*u;
            const int x = base + k, c = blockIdx.x*8 + lane%8;
            if (x < n && c < S) out[size_t(x)*S+c] = tile[lane%8][k];
        }
        __syncthreads();
    }
}

// Each central atom contributes its own force and nine stress components.
// Reading jn once for both cuts the traffic. Neighbors and per-atom stress
// contributions are accumulated in deterministic order in double precision.
template <class V>
__global__ void jac_sums(SlaeRows<V> Q, int natoms, const int* order, double* atom_vir)
{
    const size_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int S = Q.nsc;
    if (idx >= size_t(natoms)*S) return;
    const int local = int(idx/S), k = int(idx%S);
    const int atom = Q.a0+local, c = Q.atom_cfg[atom];
    double acc[12] = {};
    for (int q = Q.a_site_off[atom]; q < Q.a_site_off[atom+1]; ++q) {
        const int s = Q.a_site[q], stop = Q.off[s+1];
        #pragma unroll 4
        for (int e = Q.off[s]; e < stop; ++e) {
            const double xyz[] = {Q.vx[e], Q.vy[e], Q.vz[e]};
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                const double g = Q.jn[(size_t(e-Q.e0)*3+a)*S+k];
                acc[a] += g;
                #pragma unroll
                for (int b = 0; b < 3; ++b) acc[3+3*a+b] -= g*xyz[b];
            }
        }
    }
    const size_t p = size_t(local)*9*S+k;
    #pragma unroll
    for (int j = 0; j < 9; ++j) atom_vir[p+j*S] = acc[3+j];
    const int end = Q.a_rev_off[atom+1];
    #pragma unroll 4
    for (int q = Q.a_rev_off[atom]; q < end; ++q) {
        const int j = Q.a_rev[q]-Q.e0;
        #pragma unroll
        for (int a = 0; a < 3; ++a) acc[a] -= double(Q.jn[(size_t(j)*3+a)*S+k]);
    }
    const int row = Q.row_off[c]-Q.r0+1+3*(atom-Q.cfg_atom_off[c]);
    const int d = order[k];
    for (int a = 0; a < 3; ++a) {
        double* out = Q.X + size_t(row+a)*Q.n;
        for (int i = k; i < Q.C; i += S) out[i] = 0.;
        out[Q.C+d] = acc[a];
    }
}

template <class V>
__global__ void jac_stress(SlaeRows<V> Q, const int* order, const double* atom_vir)
{
    const size_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int S = Q.nsc;
    if (idx >= size_t(Q.c1-Q.c0)*9*S) return;
    const int ca = int(idx/S), k = int(idx%S);
    const int c = Q.c0+ca/9, ab = ca%9;
    double sum = 0.;
    const int start = Q.cfg_atom_off[c], stop = Q.cfg_atom_off[c+1];
    #pragma unroll 4
    for (int i = start; i < stop; ++i) sum += atom_vir[(size_t(i-Q.a0)*9+ab)*S+k];
    const int row = Q.row_off[c]-Q.r0+1+3*(stop-start)+ab;
    double* out = Q.X + size_t(row)*Q.n;
    for (int i = k; i < Q.C; i += S) out[i] = 0.;
    out[Q.C+order[k]] = sum;
}

// Reuse the Gram reduction scratch to parallelize X^T(w*y). Each block
// covers 32 columns of an independent partial vector.
__global__ void jac_rhs_partial(const double* X, const double* w, const double* y, int nr,
                                int n, double* part)
{
    const int k = blockIdx.x*32 + threadIdx.x, lane = threadIdx.y;
    __shared__ double buf[8][32];
    double acc = 0.;
    const int step = gridDim.y*8;
    if (k < n) {
        #pragma unroll 4
        for (int j = blockIdx.y*8+lane; j < nr; j += step) acc += w[j]*y[j]*X[size_t(j)*n+k];
    }
    buf[lane][threadIdx.x] = acc;
    __syncthreads();
    if (lane == 0 && k < n) {
        for (int j = 1; j < 8; ++j) acc += buf[j][threadIdx.x];
        part[size_t(blockIdx.y)*n+k] = acc;
    }
}

__global__ void jac_rhs_reduce(const double* in, int parts, int n, double* v)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) return;
    double sum = 0.;
    #pragma unroll 8
    for (int j = 0; j < parts; ++j) sum += in[j*n+k];
    v[k] += sum;
}

#endif
