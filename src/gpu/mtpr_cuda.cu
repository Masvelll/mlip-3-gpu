/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   CUDA site evaluator (FP64, non-magnetic).
 *
 *   The default path is a block-per-neighborhood kernel (mtpr_block_kernel):
 *     stage 0  threads over neighbors: neighbor vector/distance (rebuilt from atom
 *              positions in positions mode) and radial functions per (mu, j) -> shared
 *     stage 1  threads over basic moments i: moment_vals[i] = sum_j ... (no atomics,
 *              same j order as the CPU code)
 *     stage 2  alpha_index_times chain forward, site energy, chain backward. The chain is
 *              level-scheduled (ChainSched): threads take distinct target moments of one
 *              dependency level and apply that target's terms in the original order, so
 *              results are bit-identical to the sequential chain. Falls back to a serial
 *              chain on thread 0 if the table is not in dependency order.
 *     stage 3  threads over neighbors: recompute the per-(i,j) jacobian on the fly and
 *              contract it with dE/dmoment -> per-neighbor derivatives; in the production
 *              path also scatter forces (atomicAdd, so the force sum order and hence the
 *              last bits can vary run to run) and a per-site virial, which a second kernel
 *              reduces in fixed order.
 *   Recomputing the jacobian in stage 3 avoids an aib_count*count*3 global scratch
 *   (hundreds of MB for large potentials). All buffers are persistent and grow-only.
 *
 *   The kernel comes in variants (bk_variants) that differ only in where the moments live
 *   (shared memory, or a global slot per block of a fixed grid) and in a register cap for
 *   more blocks per SM; occupancy, not arithmetic, limits it. Which is fastest depends on the
 *   level and the GPU, so by default the variants are timed on the first force calls of the
 *   production path and the fastest is kept (one line on stderr); the same potential loaded
 *   again in the process (LAMMPS: every run with setup) reuses that choice. Calls too small to
 *   fill the GPU are not timed: they take the variant that keeps all their blocks resident. The register-capped
 *   variants need 128-thread blocks, so on Kepler (160) auto compares shared and global only.
 *
 *   Production path (mtpr_cuda_host/submit/finish) uses "positions mode": the host sends
 *   atom positions + types once and, per neighbor, only its atom index and a packed
 *   integer lattice shift (8 bytes instead of 40), in chunks that are copied on one
 *   stream and computed on another while the host fills the next chunk. A chunk with a
 *   neighborhood too large for the block kernel is left out and evaluated on finish through
 *   mtpr_cuda_eval (explicit vectors of its kept neighbors); the other chunks still run here.
 *
 *   The Phase 2 thread-per-site kernel (mtpr_site_kernel, which runs the shared
 *   mtpr_flat_site core) is kept as a fallback when a neighborhood is too large for the
 *   block kernel's shared memory (in auto mode: for every variant, global ones included) or
 *   R / max power exceed MTPR_CUDA_MAX_R / MTPR_CUDA_MAX_POW.
 *   Environment overrides (for testing/tuning):
 *     MLIP_GPU_KERNEL=site       force the thread-per-site kernel
 *     MLIP_GPU_VARIANT=<v>       block-kernel variant: auto (default), shared, shared8, shared6,
 *                                global, global8, global6; with precision=fp32 (mtpr_cuda_upload):
 *                                auto, sharedf, shared{8,12,16}f, globalf, global{8,12,16}f,
 *                                sharedtf, shared{8,12,16}tf (stage-1 power tables).
 *                                autof or an FP32 name also switches an FP64 caller to FP32 (tests)
 *     MLIP_GPU_TAB_CAP=<n>       table variants: power tables of n kept neighbors instead of the
 *                                measured bound (sites with more take the loops without tables)
 *     MLIP_GPU_TPB=<n>           block-kernel block size (default 160 on sm < 60, else 128)
 *     MLIP_GPU_SPLIT3=0|1        stage 3 with one thread per neighbor always | several threads
 *                                per neighbor if they are few (default: 1 except on sm_6x/7x)
 *     MLIP_GPU_SERIAL_CHAIN=1    serial stage-2 chain
 *     MLIP_GPU_CHAIN_SORT=0|1    chain targets of a level in moment order | longest first for
 *                                every call (default: longest first for calls too small to time)
 *     MLIP_GPU_SCRATCH_MB=<n>    scratch limit per thread-per-site launch (default: half the
 *                                free device memory); larger batches run in chunks of sites
 */
#include "mtpr_cuda.h"

#include "../mtpr_flat_core_prec.h"   // FP32 thread-per-site kernel

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t _e = (call);                                             \
    if (_e != cudaSuccess) {                                             \
        throw MtprCudaError(std::string(#call) + ": " + cudaGetErrorString(_e)); \
    } } while (0)

//! Max Chebyshev basis size supported by the block kernel (per-thread register array).
#define MTPR_CUDA_MAX_R 32
//! Max 1 + (ax+ay+az) supported by the block kernel (per-thread power tables).
#define MTPR_CUDA_MAX_POW 16

//! Level schedule of the alpha_index_times chain (device pointers).
//! Forward: targets f_tgt[f_lvl[L] .. f_lvl[L+1]) of level L are independent; target t
//! gets f_ent[f_es[t] .. f_es[t+1]) = (x, y, c) in original order: mom[w] += c*x*y.
//! Backward: targets b_tgt[...] grouped by descending level; target t gets
//! b_ent[...] = (other, w, c) in reverse-chain order: sed[t] += sed[w]*c*mom[other].
//! A term is packed into 8 bytes, (x, y, c) = bits 0-23, 24-47, 48-63 (c signed): the tables
//! are read once per site and term, and their size limits the kernel at high levels.
struct ChainSched
{
    int valid = 0;
    int nlev_f = 0, nlev_b = 0;
    const int  *f_lvl = nullptr, *f_tgt = nullptr, *f_es = nullptr;
    const unsigned long long *f_ent = nullptr;
    const int  *b_lvl = nullptr, *b_tgt = nullptr, *b_es = nullptr;
    const unsigned long long *b_ent = nullptr;
};

__host__ __device__ inline int chain_x(unsigned long long a) { return (int)(a & 0xffffffu); }
__host__ __device__ inline int chain_y(unsigned long long a) { return (int)((a >> 24) & 0xffffffu); }
__host__ __device__ inline int chain_c(unsigned long long a) { return (int)((long long)a >> 48); }

//! Device-side view of a batch of sites. Either explicit neighbor vectors (tc, vx..ntype)
//! or positions mode (pos != nullptr: center, nbr, shift, atype, pos, lat).
struct SiteBatch
{
    const int* off = nullptr;               //!< [nsites+1] CSR offsets into neighbor arrays
    // explicit mode
    const int* tc = nullptr;
    const double *vx = nullptr, *vy = nullptr, *vz = nullptr, *dists = nullptr;
    const int* ntype = nullptr;
    // positions mode
    const int* center = nullptr;            //!< [nsites] central atom index
    const int* nbr = nullptr;               //!< [total] neighbor atom index
    const int* shift = nullptr;             //!< [total] packed lattice shift
    const int* atype = nullptr;             //!< [natoms] relative type
    const double* pos = nullptr;            //!< [natoms*3]
    double lat[9];                          //!< lattice vectors in rows
    int    split3 = 1;                      //!< stage 3: several threads per neighbor if few
    double cutoff = 0.0;                    //!< > 0: skip neighbors with dist >= cutoff
                                            //!< (raw LAMMPS lists); then shift == nullptr
                                            //!< and nbr carries LAMMPS flag bits
    const float* coeffs_f = nullptr;        //!< FP32 kernels: the coefficients (MtprFlatPot::coeffs) as floats
    int  tcap = 0;                          //!< table variants: kept neighbors the power tables hold
                                            //!< (a site with more of them evaluates stage 1 without tables)
    int* kmax = nullptr;                    //!< table variants: receives the largest kept count (atomicMax)
};

//! LAMMPS neighbor-list index mask (special-bond bits live above it).
#define MTPR_CUDA_NEIGHMASK 0x3FFFFFFF

//! Grow-only device buffer.
struct DevBuf
{
    void*  p = nullptr;
    size_t cap = 0;
    template <class T> T* get(size_t n)
    {
        if (n > (std::numeric_limits<size_t>::max() - 256) / sizeof(T) / 2)
            throw MtprCudaError("device buffer size exceeds address range");
        const size_t bytes = n * sizeof(T);
        if (bytes > cap) {
            release();
            const size_t next = bytes + bytes / 4 + 256;
            CUDA_CHECK(cudaMalloc(&p, next));
            cap = next;     // publish capacity only after a successful allocation
        }
        return static_cast<T*>(p);
    }
    void release() { if (p) cudaFree(p); p = nullptr; cap = 0; }
};

//! Grow-only pinned host buffer.
struct PinnedBuf
{
    void*  p = nullptr;
    size_t cap = 0;
    void* get(size_t bytes)
    {
        if (bytes > (std::numeric_limits<size_t>::max() - 256) / 2)
            throw MtprCudaError("pinned buffer size exceeds address range");
        if (bytes > cap) {
            release();
            const size_t next = bytes + bytes / 4 + 256;
            CUDA_CHECK(cudaMallocHost(&p, next));
            cap = next;
        }
        return p;
    }
    void release() { if (p) cudaFreeHost(p); p = nullptr; cap = 0; }
};

//! Byte offsets of the arrays inside the input / output slabs (identical on host and
//! device, so a range of an array is copied with one memcpy).
struct SlabLayout
{
    int nsites = 0, total = 0, natoms = 0;
    size_t off, center, nbr, shift, atype, pos, in_bytes;
    size_t site_e, force, kmax, virial, out_bytes;

    void set(int ns, int nt, int na)
    {
        nsites = ns; total = nt; natoms = na;
        size_t b = 0;
        off    = b; b += sizeof(int) * ((size_t)ns + 1);
        center = b; b += sizeof(int) * ns;
        nbr    = b; b += sizeof(int) * nt;
        shift  = b; b += sizeof(int) * nt;
        atype  = b; b += sizeof(int) * na;
        b = (b + 7) & ~(size_t)7;
        pos    = b; b += sizeof(double) * 3 * (size_t)na;
        in_bytes = b;
        b = 0;
        site_e = b; b += sizeof(double) * ns;
        force  = b; b += sizeof(double) * 3 * (size_t)na;
        kmax   = b; b += sizeof(double);        // one int (SiteBatch::kmax), zeroed with the forces
        virial = b; b += sizeof(double) * 9;
        out_bytes = b;
    }
};

template <class T> static T* at(void* base, size_t off)
{
    return reinterpret_cast<T*>(static_cast<char*>(base) + off);
}

typedef void (*BkFn)(MtprFlatPot, ChainSched, SiteBatch, int, int, double*, double*, double*,
                     double*, double*, double*, double*);

//! A block-kernel entry point (see bk_variants).
struct BkVariant
{
    const char* name;
    BkFn fn;
    bool wsg;                 // moments + their derivatives in a global slot per block
    int  minb;                // __launch_bounds__(128, minb), 0: unbounded
    bool f32;                 // FP32 values and arithmetic within the site (auto mode: only with precision=fp32)
    bool tab;                 // per-neighbor power tables for stage 1 in shared memory
};

//! A block-kernel variant as set up on this device, with its timings in auto mode.
struct BkCand
{
    const BkVariant* v = nullptr;
    int    max_shmem = 0;     // dynamic shared memory limit (device opt-in limit minus static)
    int    regs = 0, local = 0, nb = 0;   // registers, local memory bytes, blocks/SM at 128 neighbors
    int    G = 0;             // global variants: blocks per launch (SMs x nb)
    bool   fits = true;       // false once a neighborhood did not fit (then not timed any more)
    int    n = 0;             // timed calls
    double t = 0.0;           // best wall time per site of a timed call [s]
};

//! Persistent device tables + a copy of the scalar potential params + per-call workspace.
struct MtprCudaPot
{
    int device = -1;
    MtprFlatPot Pd;          // same struct, but the pointer members reference device memory
    double* d_coeffs = nullptr;
    float*  d_coeffs_f = nullptr;   // the same as floats, for the FP32 kernels
    int*    d_aib = nullptr;
    int*    d_ait = nullptr;
    int*    d_amm = nullptr;
    // chain schedule with the targets of a level in moment order, and with the longest first:
    // faster for calls that do not fill the GPU (4-9 % at levels 24-28 on an H200), a few
    // per cent slower for those that do. chain_cur: the one of the current call.
    ChainSched chain, chain_sorted;
    const ChainSched* chain_cur = &chain;
    int     chain_sort = -1;  // MLIP_GPU_CHAIN_SORT: 0 never, 1 always, -1 by call size
    int*    d_chain = nullptr;
    int*    d_chain_sorted = nullptr;

    // production path: pinned host slabs mirrored by device slabs, + per-site virials
    SlabLayout L;
    double lat[9];
    double cutoff = 0.0;      // > 0: raw LAMMPS lists (see SiteBatch::cutoff)
    PinnedBuf h_in, h_out;
    // the neighbor list of the last finished batch is still in h_in / d_in (off, center, nbr,
    // shift); list_kept: the current batch reuses it (mtpr_cuda_host with keep_list)
    bool list_valid = false, list_kept = false;
    DevBuf    d_in, d_out, vir_site;
    // mtpr_cuda_eval() path (explicit vectors, per-neighbor derivatives)
    DevBuf count, tc, off, ntype, vx, vy, vz, dists, e, dx, dy, dz;
    // scratch for the fallback thread-per-site kernel
    DevBuf rb_vals, rb_ders, mom, seders, nbr;

    // pipelining: H2D chunks on `cs`; chunk kernels round-robin over the compute streams
    // ks[] so consecutive chunks overlap on the device; ks[0] also does the force memset
    // (other streams wait for it) and, after joining the others, the virial + D2H.
    static const int NKS = 4;
    cudaStream_t cs = nullptr, ks[NKS] = {};
    std::vector<cudaEvent_t> ev;          // per chunk: its H2D copy is done
    cudaEvent_t ev_zero = nullptr;        // force memset done
    cudaEvent_t ev_join[NKS] = {};        // compute stream k done
    int  nsub = 0;            // chunks submitted to the device in the current batch
    int  sub_end = 0;         // sites submitted so far
    std::vector<std::pair<int, int>> host_chunks;   // site ranges the block kernel cannot take:
                                                    // evaluated on finish (eval_host_chunks)

    bool force_site_kernel = false;
    bool f32 = false;         // FP32 within the site: FP32 block variants and thread-per-site kernel
    int  tab_kmax = 0;        // table variants: largest kept neighbor count of the last finished batch
                              // (0: not known yet), the size of the next batch's power tables
    int  tab_cap_env = 0;     // MLIP_GPU_TAB_CAP: fixed size of the power tables (tests of the overflow path)
    int  split3 = -1;         // stage 3 with several threads per neighbor if they are few
                              // (MLIP_GPU_SPLIT3; -1: by device, set on upload)
    int  tpb = 128;
    bool tpb_env = false;     // block size set by MLIP_GPU_TPB
    size_t scratch_limit = 0; // bytes of thread-per-site scratch per launch (MLIP_GPU_SCRATCH_MB;
                              // 0: half the free device memory)

    // Block-kernel variants (bk_variants): the candidates (one if forced), the one launched
    // by this call (cur) and, in auto mode, the global one that takes neighborhoods too large
    // for a shared cur (glob). Auto mode times the candidates on the first production calls
    // (mtpr_cuda_host .. mtpr_cuda_finish) and keeps the fastest.
    std::vector<BkCand> bk;
    int    bk_cur = 0, bk_glob = -1;
    int    bk_best = 0;               // auto mode: variant of the calls that fill the GPU (bk_small: others)
    int    bk_nsm = 0;                // SMs of the device
    int    bk_small_said = -1;        // variant of the last "too small to time" message
    bool   bk_auto = false, bk_tuning = false;
    int    bk_dev = 0;                // key of the choice in bk_choices
    unsigned long long bk_key = 0;
    int    bk_min_sites = 0;  // smaller calls are not timed (they do not fill the GPU)
    int    bk_calls = 0;      // calls seen while tuning (the first one is not timed)
    double bk_t0 = 0.0;       // start of the timed call (0: this call is not timed)
    int    bk_timed = 0;      // timed calls, their wall time and sites
    double bk_tsum = 0.0;
    long   bk_sites = 0;
    size_t gws_region = 0;    // doubles per workspace region: largest G x 2*amc
    DevBuf gws;               // NKS regions (region k: chunks on stream ks[k]; mtpr_cuda_eval: 0)
};

// ---------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------

//! Shared memory needed by mtpr_block_kernel for a neighborhood of `cnt`: the per-neighbor tables and
//! (shared variants) the moments as values of vsize bytes, the 12 block sums as doubles on the next
//! 8-byte boundary, and two ints per neighbor. Table variants: plus the stage-1 power tables of
//! tcnt kept neighbors (4 * max_aib_pow values each).
static size_t block_shmem_bytes(const MtprFlatPot& P, int cnt, bool wsg = false, size_t vsize = sizeof(double),
                                int tcnt = 0)
{
    const size_t nval = (size_t)(4 + 2 * P.K) * cnt + (size_t)4 * P.max_aib_pow * tcnt +
                        (wsg ? 0 : 2 * (size_t)P.alpha_moments_count);
    return sizeof(double) * ((vsize * nval + 7) / 8 + 12) + sizeof(int) * 2 * (size_t)cnt;
}

//! Radial basis of the block kernel in its value type: FP64 is mtpr_flat_radial itself, FP32 the
//! same operations in floats.
__device__ __forceinline__ void bk_radial(const MtprFlatPot& P, double d, double* vals, double* ders)
{
    mtpr_flat_radial(P, d, vals, ders);
}
__device__ __forceinline__ void bk_radial(const MtprFlatPot& P, float d, float* vals, float* ders)
{
    const float rb_min = (float)P.rb_min, rb_max = (float)P.rb_max;
    const bool frozen = P.repuls && d <= rb_min;
    if (frozen) d = rb_min;

    const float mult = 2.0f / (rb_max - rb_min);
    const float ksi  = (2.0f * d - (rb_min + rb_max)) / (rb_max - rb_min);
    const float dm   = d - rb_max;
    const float s    = (float)P.rb_scaling;

    vals[0] = s * (dm * dm);
    if (P.R > 1) vals[1] = s * (ksi * dm * dm);
    for (int i = 2; i < P.R; i++)
        vals[i] = 2.0f * ksi * vals[i - 1] - vals[i - 2];

    ders[0] = s * (2.0f * dm);
    if (P.R > 1) ders[1] = s * (mult * dm * dm + 2.0f * ksi * dm);
    for (int i = 2; i < P.R; i++)
        ders[i] = 2.0f * (mult * vals[i - 1] + ksi * ders[i - 1]) - ders[i - 2];

    if (frozen)
        for (int i = 0; i < P.R; i++) ders[i] = 0.0f;
}

//! Double atomicAdd: native on sm_60+, compare-and-swap loop on older GPUs (Kepler K40).
__device__ inline void atomic_add_f64(double* addr, double v)
{
#if __CUDA_ARCH__ >= 600
    atomicAdd(addr, v);
#else
    unsigned long long* p = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, __double_as_longlong(__longlong_as_double(assumed) + v));
    } while (assumed != old);
#endif
}

//! Neighbor vector from positions: (pos[n] + shift) - pos[c]. With a zero shift this is
//! exactly pos[n] - pos[c] (what the LAMMPS interface computes).
__device__ inline void nbr_vec(const SiteBatch& B, int c, int n, int sh,
                               double& x, double& y, double& z)
{
    const double* pc = B.pos + 3 * (size_t)c;
    const double* pn = B.pos + 3 * (size_t)n;
    if (sh == MTPR_CUDA_SHIFT0) {
        x = pn[0] - pc[0]; y = pn[1] - pc[1]; z = pn[2] - pc[2];
    } else {
        const double i = (sh & 1023) - 512, j = ((sh >> 10) & 1023) - 512, k = ((sh >> 20) & 1023) - 512;
        x = (pn[0] + (i * B.lat[0] + j * B.lat[3] + k * B.lat[6])) - pc[0];
        y = (pn[1] + (i * B.lat[1] + j * B.lat[4] + k * B.lat[7])) - pc[1];
        z = (pn[2] + (i * B.lat[2] + j * B.lat[5] + k * B.lat[8])) - pc[2];
    }
}

__device__ __forceinline__ double bk_exp(double x) { return exp(x); }
__device__ __forceinline__ float  bk_exp(float x)  { return expf(x); }

//! Coefficients in the value type of the block kernel.
__device__ __forceinline__ const double* bk_coeffs(const MtprFlatPot& P, const SiteBatch&, double) { return P.coeffs; }
__device__ __forceinline__ const float*  bk_coeffs(const MtprFlatPot&, const SiteBatch& B, float) { return B.coeffs_f; }

//! Stage 3 for neighbor j (distance d, vector v) when several threads share it: adds to g the
//! derivative of the site energy with respect to the neighbor vector from the basic moments
//! i0, i0 + istep, ... (and, with i0 == 0, from the repulsion). Same terms as the loop of the
//! one-thread-per-neighbor path in mtpr_block_site.
template <class T>
__device__ __forceinline__ void block_nbr_grad(const MtprFlatPot& P, const T* sed, const T* rv,
    const T* rd, int cap, int j, T d, T v0, T v1, T v2, int i0, int istep,
    T& gx, T& gy, T& gz)
{
    if (i0 == 0 && P.repuls && d < (T)P.rb_min) {
        const T f = T(-10.0) * T(10000.0) * (bk_exp(T(-10.0)*(d-T(1.0))) / d);
        gx += f * v0; gy += f * v1; gz += f * v2;
    }

    // per-neighbor power tables, built like the CPU dpow/cpow tables
    T ipk[MTPR_CUDA_MAX_POW], c0[MTPR_CUDA_MAX_POW], c1[MTPR_CUDA_MAX_POW], c2[MTPR_CUDA_MAX_POW];
    {
        T dk = T(1.0);
        ipk[0] = T(1.0); c0[0] = c1[0] = c2[0] = T(1.0);
        for (int q = 1; q < P.max_aib_pow; q++) {
            dk *= d;
            ipk[q] = T(1.0) / dk;
            c0[q] = c0[q-1] * v0; c1[q] = c1[q-1] * v1; c2[q] = c2[q-1] * v2;
        }
    }
    const T inv_d = T(1.0) / d;

    for (int i = i0; i < P.aib_count; i += istep) {
        const T sdi = sed[i];
        const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib) + i);
        const int mu = b.x, ax = b.y, ay = b.z, az = b.w;
        const int k  = ax + ay + az;

        const T p0 = c0[ax], p1 = c1[ay], p2 = c2[az];
        const T val = rv[mu * cap + j] * ipk[k];
        const T der = rd[mu * cap + j] * ipk[k] - k * val * inv_d;

        const T mult0 = p0 * p1 * p2 * (der * inv_d);
        T j0 = mult0 * v0, j1 = mult0 * v1, j2 = mult0 * v2;
        if (ax != 0) j0 += val * ax * c0[ax-1] * p1 * p2;
        if (ay != 0) j1 += val * ay * p0 * c1[ay-1] * p2;
        if (az != 0) j2 += val * az * p0 * p1 * c2[az-1];

        gx += sdi * j0; gy += sdi * j1; gz += sdi * j2;
    }
}

// Kepler: with the body inlined into the kernels, CUDA 11.8 ptxas -O3 code faults intermittently
// on a K40 (illegal address within a few thousand calls; gpu_cuda_inference.md §33). A real call
// avoids it there; newer GPUs keep the inlined body.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 500
#define MTPR_SITE_INLINE __noinline__
#else
#define MTPR_SITE_INLINE __forceinline__
#endif

//! One block == one site. Writes per-neighbor derivatives if out_derx != nullptr and
//! scatters forces / per-site virials if force != nullptr (positions mode only).
//! T is the type of the values and of the arithmetic within the site. double: the default
//! kernel. float (precision=fp32, the P32e variant of fp32_inference_plan.md): tables, moments, chain
//! and per-neighbor derivatives in FP32; FP64 stay the differences of the positions, the site energy
//! sum, the scatter of the forces and the sums over the blocks of an atom (sums over a block's
//! threads are FP32). The distance is taken from the rounded neighbor vector.
//! TAB: stage 0b also fills per-neighbor tables of 1/d^q and of the coordinate powers in shared
//! memory, and stage 1 multiplies table entries instead of recomputing the powers (and a division)
//! for every moment and neighbor: the same operations, so the same moments. The tables hold B.tcap
//! kept neighbors; a site with more of them takes the loops without tables.
template <bool WSG, class T, bool TAB = false>
__device__ MTPR_SITE_INLINE void mtpr_block_site(const MtprFlatPot& P, const ChainSched& CS,
    const SiteBatch& B, const int s,
    double* out_energy, double* out_derx, double* out_dery, double* out_derz,
    double* force, double* vir_site, double* sh, int* warp_tot, double* gmom)
{
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int off = B.off[s];
    const int cap = B.off[s + 1] - off;      // neighbors in the list (>= kept neighbors)
    const bool posmode = B.pos != nullptr;
    const int cen  = posmode ? B.center[s] : -1;
    const int tcen = posmode ? B.atype[cen] : B.tc[s];
    const int K = P.K, R = P.R, C = P.C;
    const int aib_count = P.aib_count;
    const int amc = P.alpha_moments_count;

    // shared layout (SoA over neighbors, stride cap)
    T* sd  = reinterpret_cast<T*>(sh);   // [cap] distance
    T* sx  = sd + cap;                 // [cap]
    T* sy  = sx + cap;
    T* sz  = sy + cap;
    T* rv  = sz + cap;                 // [K][cap] scaled radial function values
    T* rd  = rv + K * cap;             // [K][cap] scaled radial function derivatives
    const int MP = P.max_aib_pow;
    const int tcap = TAB ? B.tcap : 0;
    T* ipw = rd + K * cap;             // TAB: [MP][tcap] 1 / d^q
    T* cxw = ipw + MP * tcap;          //      [MP][tcap] x^q, then y^q, z^q
    T* cyw = cxw + MP * tcap;
    T* czw = cyw + MP * tcap;
    T* tend = czw + MP * tcap;         // == rd + K * cap without TAB
    T* mom = WSG ? reinterpret_cast<T*>(gmom) : tend;   // [amc] moment values (global slot with WSG)
    T* sed = mom + amc;                             // [amc] d(site energy)/d(moment)
    // [12] block sums: central-atom force (3) + virial (9), doubles on the next 8-byte boundary
    double* red = sh + ((size_t)((WSG ? tend : sed + amc) - sd) * sizeof(T) + 7) / 8;
    int*    sn  = reinterpret_cast<int*>(red + 12);   // [cap] neighbor atom index
    int*    stn = sn + cap;                           // [cap] neighbor relative type

    // ---- stage 0a: neighbor geometry; with a cutoff, keep d < cutoff preserving order ----
    int cnt = 0;                       // kept neighbors (uniform across the block)
    for (int base = 0; base < cap; base += nt) {
        const int j = base + tid;
        double x = 0.0, y = 0.0, z = 0.0, d = 0.0;
        int n = -1, tn = 0;
        bool keep = false;
        if (j < cap) {
            if (posmode) {
                n = B.nbr[off + j] & MTPR_CUDA_NEIGHMASK;
                nbr_vec(B, cen, n, B.shift ? B.shift[off + j] : MTPR_CUDA_SHIFT0, x, y, z);
                if (sizeof(T) == sizeof(double))
                    // no FMA contraction, to reproduce the host's sqrt(x*x + y*y + z*z)
                    d = sqrt(__dadd_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(y, y)), __dmul_rn(z, z)));
                else {
                    const float xf = (float)x, yf = (float)y, zf = (float)z;
                    d = sqrtf(xf * xf + yf * yf + zf * zf);
                }
                tn = B.atype[n];
            } else {
                x = B.vx[off + j]; y = B.vy[off + j]; z = B.vz[off + j];
                d = B.dists[off + j];
                tn = B.ntype[off + j];
            }
            keep = !(B.cutoff > 0.0) || d < B.cutoff;
        }
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) warp_tot[warp] = __popc(bal);
        __syncthreads();
        int pos_ = cnt + __popc(bal & ((1u << lane) - 1u));
        int tile = 0;
        for (int w = 0; w < (nt >> 5); w++) {
            if (w < warp) pos_ += warp_tot[w];
            tile += warp_tot[w];
        }
        if (keep) {
            sd[pos_] = (T)d; sx[pos_] = (T)x; sy[pos_] = (T)y; sz[pos_] = (T)z;
            sn[pos_] = n; stn[pos_] = tn;
        }
        cnt += tile;
        __syncthreads();
    }

    const bool tab = TAB && cnt <= tcap;           // uniform across the block
    if (TAB && tid == 0 && B.kmax) atomicMax(B.kmax, cnt);

    // ---- stage 0b: radial functions per (mu, j) ----
    const T* const coef = bk_coeffs(P, B, T());
    for (int j = tid; j < cnt; j += nt) {
        T rbv[MTPR_CUDA_MAX_R], rbd[MTPR_CUDA_MAX_R];
        bk_radial(P, sd[j], rbv, rbd);
        const T scal = (T)P.scaling;
        for (int xi = 0; xi < R; xi++) { rbv[xi] *= scal; rbd[xi] *= scal; }

        const int pair_base = (tcen * C + stn[j]) * K * R;
        for (int mu = 0; mu < K; mu++) {
            const T* c = coef + pair_base + mu * R;
            T v = T(0.0), dv = T(0.0);
            for (int xi = 0; xi < R; xi++) {
                const T cc = __ldg(c + xi);
                v  += cc * rbv[xi];
                dv += cc * rbd[xi];
            }
            rv[mu * cap + j] = v;
            rd[mu * cap + j] = dv;
        }
        if (tab) {                     // the powers stage 1 needs, built as its loops build them
            const T d = sd[j], v0 = sx[j], v1 = sy[j], v2 = sz[j];
            T dk = T(1.0), p0 = T(1.0), p1 = T(1.0), p2 = T(1.0);
            ipw[j] = cxw[j] = cyw[j] = czw[j] = T(1.0);
            for (int q = 1; q < MP; q++) {
                dk *= d; p0 *= v0; p1 *= v1; p2 *= v2;
                ipw[q * tcap + j] = T(1.0) / dk;
                cxw[q * tcap + j] = p0; cyw[q * tcap + j] = p1; czw[q * tcap + j] = p2;
            }
        }
    }
    for (int m = aib_count + tid; m < amc; m += nt) mom[m] = T(0.0);
    for (int m = tid; m < amc; m += nt) sed[m] = T(0.0);
    if (tid < 12) red[tid] = 0.0;
    __syncthreads();

    // ---- stage 1: basic moments, one thread per moment, summing neighbors in order ----
    for (int i = tid; i < aib_count; i += nt) {
        const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib) + i);
        const int mu = b.x, ax = b.y, ay = b.z, az = b.w;
        const int k  = ax + ay + az;
        const T* rvm = rv + mu * cap;
        T m = T(0.0);
        if (tab) {
            const T* ik = ipw + k * tcap;
            const T* px = cxw + ax * tcap;
            const T* py = cyw + ay * tcap;
            const T* pz = czw + az * tcap;
            for (int j = 0; j < cnt; j++) {
                const T val = rvm[j] * ik[j];
                m += val * (px[j] * py[j] * pz[j]);
            }
        } else
        for (int j = 0; j < cnt; j++) {
            const T d = sd[j], v0 = sx[j], v1 = sy[j], v2 = sz[j];
            T dk = T(1.0), p0 = T(1.0), p1 = T(1.0), p2 = T(1.0);
            for (int q = 0; q < k;  q++) dk *= d;
            for (int q = 0; q < ax; q++) p0 *= v0;
            for (int q = 0; q < ay; q++) p1 *= v1;
            for (int q = 0; q < az; q++) p2 *= v2;
            const T val = rvm[j] * (T(1.0) / dk);
            m += val * (p0 * p1 * p2);
        }
        mom[i] = m;
    }
    __syncthreads();

    // ---- stage 2: times chain (order-dependent), energy, backprop ----
    if (CS.valid) {
        for (int L = 0; L < CS.nlev_f; L++) {
            for (int t = CS.f_lvl[L] + tid; t < CS.f_lvl[L + 1]; t += nt) {
                const int w = CS.f_tgt[t];
                T m = mom[w];
                for (int e = CS.f_es[t]; e < CS.f_es[t + 1]; e++) {
                    const unsigned long long a = CS.f_ent[e];
                    m += chain_c(a) * mom[chain_x(a)] * mom[chain_y(a)];
                }
                mom[w] = m;
            }
            __syncthreads();
        }
    } else if (tid == 0) {
        for (int i = 0; i < P.ait_count; i++) {
            const int4 a = reinterpret_cast<const int4*>(P.ait)[i];
            mom[a.w] += a.z * mom[a.x] * mom[a.y];
        }
    }

    if (tid == 0) {
        double site_energy = 0.0;
        if (P.repuls) {
            for (int j = 0; j < cnt; j++) {
                const T d = sd[j];
                if (d < (T)P.rb_min)
                    site_energy += T(10000.0) * (bk_exp(T(-10.0)*(d-T(1.0))) - bk_exp(T(-10.0)*((T)P.rb_min-T(1.0))));
            }
        }
        const int lin = P.Rsize;
        site_energy += __ldg(P.coeffs + lin + tcen);
        for (int i = 0; i < P.alpha_scalar_moments; i++) {
            const T c = __ldg(coef + lin + C + i);
            const int    a = __ldg(P.amm + i);
            site_energy += c * mom[a];
            sed[a] = c;
        }
        out_energy[s] = site_energy;

        if (!CS.valid)
            for (int i = P.ait_count - 1; i >= 0; i--) {
                const int4 a = reinterpret_cast<const int4*>(P.ait)[i];
                const T g = sed[a.w] * a.z;
                sed[a.y] += g * mom[a.x];
                sed[a.x] += g * mom[a.y];
            }
    }
    __syncthreads();

    if (CS.valid) {
        for (int L = 0; L < CS.nlev_b; L++) {
            for (int t = CS.b_lvl[L] + tid; t < CS.b_lvl[L + 1]; t += nt) {
                const int x = CS.b_tgt[t];
                T g = sed[x];
                for (int e = CS.b_es[t]; e < CS.b_es[t + 1]; e++) {
                    const unsigned long long a = CS.b_ent[e];
                    g += sed[chain_y(a)] * chain_c(a) * mom[chain_x(a)];
                }
                sed[x] = g;
            }
            __syncthreads();
        }
    }

    // ---- stage 3: per-neighbor derivatives (jacobian recomputed, contracted with sed) ----
    // One thread per neighbor walks all basic moments. With few neighbors most of the block
    // would idle meanwhile, so then nper threads (a power of two, adjacent lanes of a warp)
    // share a neighbor, each taking every nper-th moment, and add up their parts by shuffles:
    // the same terms in another order (derivatives equal to round-off).
    T acc[12] = {T(0.0)};              // central force (3) + virial (9) from this thread
    // Kepler: not in the global variants, which the extra registers cost a block per SM
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 500
    const bool split3 = !WSG && B.split3;
#else
    const bool split3 = B.split3 != 0;
#endif
    int nper = 1;
    if (split3) while (nper < 32 && 2 * nper * cnt <= nt) nper *= 2;
    if (nper == 1) {
        for (int j = tid; j < cnt; j += nt) {
            const T d = sd[j], v0 = sx[j], v1 = sy[j], v2 = sz[j];
            T gx = T(0.0), gy = T(0.0), gz = T(0.0);

            if (P.repuls && d < (T)P.rb_min) {
                const T f = T(-10.0) * T(10000.0) * (bk_exp(T(-10.0)*(d-T(1.0))) / d);
                gx += f * v0; gy += f * v1; gz += f * v2;
            }

            // per-neighbor power tables, built like the CPU dpow/cpow tables
            T ipk[MTPR_CUDA_MAX_POW], c0[MTPR_CUDA_MAX_POW], c1[MTPR_CUDA_MAX_POW], c2[MTPR_CUDA_MAX_POW];
            {
                T dk = T(1.0);
                ipk[0] = T(1.0); c0[0] = c1[0] = c2[0] = T(1.0);
                for (int q = 1; q < P.max_aib_pow; q++) {
                    dk *= d;
                    ipk[q] = T(1.0) / dk;
                    c0[q] = c0[q-1] * v0; c1[q] = c1[q-1] * v1; c2[q] = c2[q-1] * v2;
                }
            }
            const T inv_d = T(1.0) / d;

            for (int i = 0; i < aib_count; i++) {
                const T sdi = sed[i];
                const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib) + i);
                const int mu = b.x, ax = b.y, ay = b.z, az = b.w;
                const int k  = ax + ay + az;

                const T p0 = c0[ax], p1 = c1[ay], p2 = c2[az];
                const T val = rv[mu * cap + j] * ipk[k];
                const T der = rd[mu * cap + j] * ipk[k] - k * val * inv_d;

                const T mult0 = p0 * p1 * p2 * (der * inv_d);
                T j0 = mult0 * v0, j1 = mult0 * v1, j2 = mult0 * v2;
                if (ax != 0) j0 += val * ax * c0[ax-1] * p1 * p2;
                if (ay != 0) j1 += val * ay * p0 * c1[ay-1] * p2;
                if (az != 0) j2 += val * az * p0 * p1 * c2[az-1];

                gx += sdi * j0; gy += sdi * j1; gz += sdi * j2;
            }
            if (out_derx) {                // explicit mode: no filtering, kept index == list index
                out_derx[off + j] = gx;
                out_dery[off + j] = gy;
                out_derz[off + j] = gz;
            }
            if (force) {
                const int n = sn[j];
                atomic_add_f64(force + 3*n + 0, -gx);
                atomic_add_f64(force + 3*n + 1, -gy);
                atomic_add_f64(force + 3*n + 2, -gz);
                const T g[3] = {gx, gy, gz}, v[3] = {v0, v1, v2};
                acc[0] += gx; acc[1] += gy; acc[2] += gz;
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        acc[3 + a*3 + b] -= g[a] * v[b];
            }
        }
    } else {
        // nper * cnt <= nt: thread tid is part r of neighbor j, whose first thread gets the sum
        const int j = tid / nper, r = tid % nper;
        T gx = T(0.0), gy = T(0.0), gz = T(0.0);
        if (j < cnt)
            block_nbr_grad(P, sed, rv, rd, cap, j, sd[j], sx[j], sy[j], sz[j], r, nper, gx, gy, gz);
        for (int o = nper >> 1; o > 0; o >>= 1) {
            gx += __shfl_xor_sync(0xffffffffu, gx, o);
            gy += __shfl_xor_sync(0xffffffffu, gy, o);
            gz += __shfl_xor_sync(0xffffffffu, gz, o);
        }
        if (j < cnt && r == 0) {
            if (out_derx) {
                out_derx[off + j] = gx;
                out_dery[off + j] = gy;
                out_derz[off + j] = gz;
            }
            if (force) {
                const int n = sn[j];
                atomic_add_f64(force + 3*n + 0, -gx);
                atomic_add_f64(force + 3*n + 1, -gy);
                atomic_add_f64(force + 3*n + 2, -gz);
                const T g[3] = {gx, gy, gz}, v[3] = {sx[j], sy[j], sz[j]};
                acc[0] += gx; acc[1] += gy; acc[2] += gz;
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        acc[3 + a*3 + b] -= g[a] * v[b];
            }
        }
    }

    if (force) {                       // uniform across the block
        for (int q = 0; q < 12; q++)
            for (int o = 16; o > 0; o >>= 1)
                acc[q] += __shfl_down_sync(0xffffffffu, acc[q], o);
        if ((tid & 31) == 0)
            for (int q = 0; q < 12; q++) atomic_add_f64(red + q, acc[q]);
        __syncthreads();
        if (tid < 3)
            atomic_add_f64(force + 3*cen + tid, red[tid]);
        else if (tid < 12)
            vir_site[(size_t)s*9 + tid - 3] = red[tid];
    }
}

// Entry points. Shared: one block per site, all its data in shared memory. Global: a fixed
// grid whose blocks loop over the sites and keep the moments and their derivatives (2*amc
// doubles, most of the shared memory from level 22 on) in slot blockIdx.x of the workspace
// gws, so high levels fit and more blocks share an SM. _lb / _glb cap the registers so that
// MINB blocks of 128 threads fit an SM (a few spills).
#define MTPR_BK_ARGS MtprFlatPot P, ChainSched CS, SiteBatch B, int s0, int n, double* out_energy, \
    double* out_derx, double* out_dery, double* out_derz, double* force, double* vir_site, double* gws
#define MTPR_BK_SHARED(T, TAB) \
    extern __shared__ double sh[]; __shared__ int warp_tot[32]; \
    mtpr_block_site<false, T, TAB>(P, CS, B, s0 + blockIdx.x, out_energy, out_derx, out_dery, out_derz, \
                                   force, vir_site, sh, warp_tot, nullptr);
#define MTPR_BK_GLOBAL(T) \
    extern __shared__ double sh[]; __shared__ int warp_tot[32]; \
    double* slot = reinterpret_cast<double*>(reinterpret_cast<T*>(gws) + (size_t)blockIdx.x * 2 * P.alpha_moments_count); \
    for (int s = s0 + blockIdx.x; s < s0 + n; s += gridDim.x) { \
        mtpr_block_site<true, T>(P, CS, B, s, out_energy, out_derx, out_dery, out_derz, \
                                 force, vir_site, sh, warp_tot, slot); \
        __syncthreads(); \
    }
__global__ void mtpr_block_kernel(MTPR_BK_ARGS) { MTPR_BK_SHARED(double, false) }
template <int MINB> __global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lb(MTPR_BK_ARGS) { MTPR_BK_SHARED(double, false) }
__global__ void mtpr_block_kernel_g(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(double) }
template <int MINB> __global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_glb(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(double) }
// FP32 within the site (mtpr_block_site with T = float)
__global__ void mtpr_block_kernel_f(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, false) }
template <int MINB> __global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lbf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, false) }
__global__ void mtpr_block_kernel_gf(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(float) }
template <int MINB> __global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_glbf(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(float) }
// FP32 with the stage-1 power tables (mtpr_block_site with TAB): shared variants only, the tables pay
// at low levels, where the shared variants are the fast ones
__global__ void mtpr_block_kernel_tf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, true) }
template <int MINB> __global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lbtf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, true) }

//! Block-kernel variants (MLIP_GPU_VARIANT), in the order auto mode times them. None is
//! fastest everywhere (V100/A100/H200, levels 16-26): shared8 wins at level 16, global8 (V100:
//! global6 or global) from level 22. Before tuning, auto mode runs the first one (the original
//! kernel) and global for what it cannot take; calls too small to be timed: see bk_small.
static const BkVariant bk_variants[] = {
    {"shared",  mtpr_block_kernel,        false, 0, false, false},
    {"shared8", mtpr_block_kernel_lb<8>,  false, 8, false, false},
    {"shared6", mtpr_block_kernel_lb<6>,  false, 6, false, false},
    {"global",  mtpr_block_kernel_g,      true,  0, false, false},
    {"global8", mtpr_block_kernel_glb<8>, true,  8, false, false},
    {"global6", mtpr_block_kernel_glb<6>, true,  6, false, false},
    // FP32: the candidates of auto mode with precision=fp32 (mtpr_cuda_upload)
    {"sharedf",   mtpr_block_kernel_f,         false, 0,  true, false},
    {"shared8f",  mtpr_block_kernel_lbf<8>,    false, 8,  true, false},
    {"shared12f", mtpr_block_kernel_lbf<12>,   false, 12, true, false},
    {"shared16f", mtpr_block_kernel_lbf<16>,   false, 16, true, false},
    {"globalf",   mtpr_block_kernel_gf,        true,  0,  true, false},
    {"global8f",  mtpr_block_kernel_glbf<8>,   true,  8,  true, false},
    {"global12f", mtpr_block_kernel_glbf<12>,  true,  12, true, false},
    {"global16f", mtpr_block_kernel_glbf<16>,  true,  16, true, false},
    // FP32 with stage-1 power tables: candidates of auto mode with precision=fp32 too
    {"sharedtf",   mtpr_block_kernel_tf,        false, 0,  true, true},
    {"shared8tf",  mtpr_block_kernel_lbtf<8>,   false, 8,  true, true},
    {"shared12tf", mtpr_block_kernel_lbtf<12>,  false, 12, true, true},
    {"shared16tf", mtpr_block_kernel_lbtf<16>,  false, 16, true, true},
};

//! Variants chosen in this process per device, block size and potential (bk_potential_key):
//! LAMMPS re-creates the potential on every run with setup, and later runs reuse the choice
//! instead of tuning again (inside the run).
struct BkChoice { int dev, tpb; unsigned long long key; const BkVariant *cur, *glob; };
static std::vector<BkChoice> bk_choices;

//! FNV-1a hash of the potential's sizes and coefficients.
static unsigned long long bk_potential_key(const MtprFlatPot& Ph, int coeff_count)
{
    unsigned long long h = 14695981039346656037ull;
    auto add = [&h](const void* p, size_t n) {
        for (size_t i = 0; i < n; i++) { h ^= static_cast<const unsigned char*>(p)[i]; h *= 1099511628211ull; }
    };
    const int dims[] = {Ph.K, Ph.R, Ph.C, Ph.Rsize, Ph.aib_count, Ph.ait_count, Ph.alpha_moments_count,
                        Ph.alpha_scalar_moments};
    add(dims, sizeof(dims));
    add(Ph.coeffs, sizeof(double) * coeff_count);
    return h;
}

//! Fixed-order reduction of per-site virials: block b sums component b.
__global__ void mtpr_virial_reduce(const double* vir_site, int nsites, double* virial)
{
    __shared__ double buf[256];
    const int c = blockIdx.x, tid = threadIdx.x;
    double v = 0.0;
    for (int s = tid; s < nsites; s += blockDim.x) v += vir_site[(size_t)s*9 + c];
    buf[tid] = v;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (tid < w) buf[tid] += buf[tid + w];
        __syncthreads();
    }
    if (tid == 0) virial[c] = buf[0];
}

//! One thread == one site (Phase 2 kernel; fallback), for sites s0 .. s0+nsites-1. The scratch
//! holds only these sites (per-neighbor scratch counted from site_off[s0]).
__global__ void mtpr_site_kernel(
    MtprFlatPot P, int s0, int nsites,
    const int* count, const int* type_central, const int* site_off,
    const double* vx, const double* vy, const double* vz,
    const double* dists, const int* ntype,
    double* out_energy, double* out_derx, double* out_dery, double* out_derz,
    // per-site scratch bases (pre-sized to chunk maxima)
    double* g_rb_vals, double* g_rb_ders, double* g_mom, double* g_seders, double* g_nbr,
    int R, int amc)
{
    const int ls = blockIdx.x * blockDim.x + threadIdx.x;    // site within the chunk
    if (ls >= nsites) return;
    const int s = s0 + ls;

    const int off = site_off[s];
    const int cnt = count[s];

    MtprFlatScratch S;
    S.rb_vals     = g_rb_vals + (size_t)ls * R;
    S.rb_ders     = g_rb_ders + (size_t)ls * R;
    S.moment_vals = g_mom     + (size_t)ls * amc;
    S.se_ders     = g_seders  + (size_t)ls * amc;
    S.nbr         = g_nbr     + (size_t)mtpr_flat_nbr_scratch(P) * (off - site_off[s0]);   // this site's slice

    double energy = 0.0;
    mtpr_flat_site(P, S, cnt, type_central[s],
                   vx + off, vy + off, vz + off, dists + off, ntype + off,
                   &energy,
                   out_derx + off, out_dery + off, out_derz + off);
    out_energy[s] = energy;
}

//! mtpr_site_kernel in FP32 within the site (the P32e variant of mtpr_flat_core_prec.h), the fallback
//! in FP32 mode. Its scratch is that of mtpr_site_kernel read as floats: per site 2*R (g_rb_vals) and
//! 3*amc (g_mom: moments and their energy derivatives, g_seders: chain sums) values, per neighbor
//! mtpr_prec_nbr_scratch(P) of g_nbr (at most twice mtpr_flat_nbr_scratch(P)); g_rb_ders is unused.
__global__ void mtpr_site_kernel_f(
    MtprFlatPot P, int s0, int nsites,
    const int* count, const int* type_central, const int* site_off,
    const double* vx, const double* vy, const double* vz,
    const double* dists, const int* ntype,
    double* out_energy, double* out_derx, double* out_dery, double* out_derz,
    double* g_rb_vals, double* g_rb_ders, double* g_mom, double* g_seders, double* g_nbr,
    int R, int amc)
{
    const int ls = blockIdx.x * blockDim.x + threadIdx.x;    // site within the chunk
    if (ls >= nsites) return;
    const int s = s0 + ls;

    const int off = site_off[s];
    const size_t n = count[s];
    const size_t mp = P.max_aib_pow, K = P.K;

    float* const rb = reinterpret_cast<float*>(g_rb_vals) + (size_t)ls * 2 * R;
    float* const mo = reinterpret_cast<float*>(g_mom) + (size_t)ls * 2 * amc;
    float* const nb = reinterpret_cast<float*>(g_nbr) + (size_t)mtpr_prec_nbr_scratch(P) * (off - site_off[s0]);
    MtprPrecView<MtprPrecP32e> V;
    V.rb_vals = rb; V.rb_ders = rb + R;
    V.mom = mo; V.sed = mo + amc;
    V.acc = reinterpret_cast<float*>(g_seders) + (size_t)ls * 2 * amc;
    V.vx = nb; V.vy = V.vx + n; V.vz = V.vy + n; V.d = V.vz + n;
    V.cpow = V.d + n; V.rad = V.cpow + 3 * mp * n; V.rsum = V.rad + 2 * K * mp * n;
    V.dk = V.rsum + 2 * K * n; V.ipk = V.dk + n;
    V.gx = V.ipk + n; V.gy = V.gx + n; V.gz = V.gy + n;

    double energy = 0.0;
    mtpr_flat_site_prec_core<MtprPrecP32e>(P, V, (int)n, type_central[s],
                   vx + off, vy + off, vz + off, dists + off, ntype + off,
                   &energy,
                   out_derx + off, out_dery + off, out_derz + off);
    out_energy[s] = energy;
}

// ---------------------------------------------------------------------------------------
// Potential upload
// ---------------------------------------------------------------------------------------

//! Build the level schedule of the chain (see ChainSched) as one int array:
//! [f_ent (4*nf)] [b_ent (4*nb)] [f_lvl] [f_tgt] [f_es] [b_lvl] [b_tgt] [b_es].
//! Returns false unless every moment is fully written before it is first read (then the
//! level order reproduces the sequential chain exactly).
static bool build_chain_sched(const MtprFlatPot& Ph, bool by_length, std::vector<int>& buf, int off[8],
                              int* nlev)
{
    // Targets of a level, longest first (or in moment order): the threads of a warp take 32
    // consecutive targets and the warp runs for as long as the longest of them takes, so
    // targets of similar length belong together. The order of a target's terms is not touched.
    auto level_targets = [by_length](const std::vector<int>& lvl, int L, const std::vector<std::vector<int>>& ent,
                                     int per_entry) {
        std::vector<int> t;
        for (int m = 0; m < (int)lvl.size(); m++)
            if (lvl[m] == L && !ent[m].empty()) t.push_back(m);
        if (by_length)
            std::stable_sort(t.begin(), t.end(), [&](int a, int b) {
                return ent[a].size() / per_entry > ent[b].size() / per_entry; });
        return t;
    };

    const int n = Ph.ait_count, amc = Ph.alpha_moments_count;
    const int* A = Ph.ait;
    std::vector<int> last_write(amc, -1), lvl(amc, 0);
    if (amc > (1 << 24)) return false;
    for (int i = 0; i < n; i++) {
        if (A[4*i] == A[4*i+3] || A[4*i+1] == A[4*i+3]) return false;
        if (A[4*i+2] < -32768 || A[4*i+2] > 32767) return false;      // does not fit a packed term
        last_write[A[4*i+3]] = i;
    }
    // a packed term as two ints of the buffer (little endian)
    auto push_term = [](std::vector<int>& v, int x, int y, int c) {
        const unsigned long long a = (unsigned long long)x | ((unsigned long long)y << 24) |
                                     ((unsigned long long)(unsigned short)c << 48);
        v.push_back((int)(unsigned)(a & 0xffffffffu));
        v.push_back((int)(unsigned)(a >> 32));
    };
    for (int i = 0; i < n; i++) {
        const int x = A[4*i], y = A[4*i+1], w = A[4*i+3];
        if (last_write[x] > i || last_write[y] > i) return false;
        lvl[w] = std::max(lvl[w], 1 + std::max(lvl[x], lvl[y]));
    }
    int maxl = 0;
    for (int m = 0; m < amc; m++) maxl = std::max(maxl, lvl[m]);

    // forward: per target, entries in ascending order; targets grouped by level 1..maxl
    std::vector<std::vector<int>> fw(amc);
    for (int i = 0; i < n; i++) fw[A[4*i+3]].push_back(i);
    std::vector<int> f_lvl, f_tgt, f_es, f_ent;
    for (int L = 1; L <= maxl; L++) {
        f_lvl.push_back((int)f_tgt.size());
        for (int m : level_targets(lvl, L, fw, 1)) {
            f_tgt.push_back(m);
            f_es.push_back((int)f_ent.size() / 2);
            for (int i : fw[m]) push_term(f_ent, A[4*i], A[4*i+1], A[4*i+2]);
        }
    }
    f_lvl.push_back((int)f_tgt.size());
    f_es.push_back((int)f_ent.size() / 2);

    // backward: contributions to sed[t] in reverse-chain order (y before x per entry,
    // as in the sequential code); targets grouped by descending level
    std::vector<std::vector<int>> bw(amc);      // packed (other, w, c) triples
    for (int i = n - 1; i >= 0; i--) {
        const int x = A[4*i], y = A[4*i+1], c = A[4*i+2], w = A[4*i+3];
        bw[y].insert(bw[y].end(), {x, w, c});
        bw[x].insert(bw[x].end(), {y, w, c});
    }
    std::vector<int> b_lvl, b_tgt, b_es, b_ent;
    for (int L = maxl - 1; L >= 0; L--) {
        b_lvl.push_back((int)b_tgt.size());
        for (int m : level_targets(lvl, L, bw, 3)) {
            b_tgt.push_back(m);
            b_es.push_back((int)b_ent.size() / 2);
            for (size_t k = 0; k < bw[m].size(); k += 3) push_term(b_ent, bw[m][k], bw[m][k+1], bw[m][k+2]);
        }
    }
    b_lvl.push_back((int)b_tgt.size());
    b_es.push_back((int)b_ent.size() / 2);

    const std::vector<int>* parts[8] = {&f_ent, &b_ent, &f_lvl, &f_tgt, &f_es, &b_lvl, &b_tgt, &b_es};
    buf.clear();
    for (int k = 0; k < 8; k++) {
        off[k] = (int)buf.size();               // the 8-byte terms come first -> aligned
        buf.insert(buf.end(), parts[k]->begin(), parts[k]->end());
    }
    *nlev = maxl;
    return true;
}

MtprCudaPot* mtpr_cuda_upload(const MtprFlatPot& Ph, bool fp32)
{
    std::unique_ptr<MtprCudaPot, void (*)(MtprCudaPot*)> owner(new MtprCudaPot(), mtpr_cuda_free);
    MtprCudaPot* P = owner.get();
    CUDA_CHECK(cudaGetDevice(&P->device));
    P->Pd = Ph;              // copies scalar fields; pointers overwritten below

    const int coeff_count = Ph.Rsize + Ph.C + Ph.alpha_scalar_moments; // radial + linear
    CUDA_CHECK(cudaMalloc(&P->d_coeffs, sizeof(double) * coeff_count));
    CUDA_CHECK(cudaMalloc(&P->d_aib,    sizeof(int) * 4 * Ph.aib_count));
    CUDA_CHECK(cudaMalloc(&P->d_ait,    sizeof(int) * 4 * (Ph.ait_count > 0 ? Ph.ait_count : 1)));
    CUDA_CHECK(cudaMalloc(&P->d_amm,    sizeof(int) * Ph.alpha_scalar_moments));

    CUDA_CHECK(cudaMemcpy(P->d_coeffs, Ph.coeffs, sizeof(double)*coeff_count, cudaMemcpyHostToDevice));
    {
        std::vector<float> cf(Ph.coeffs, Ph.coeffs + coeff_count);
        CUDA_CHECK(cudaMalloc(&P->d_coeffs_f, sizeof(float) * coeff_count));
        CUDA_CHECK(cudaMemcpy(P->d_coeffs_f, cf.data(), sizeof(float)*coeff_count, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(P->d_aib, Ph.aib, sizeof(int)*4*Ph.aib_count, cudaMemcpyHostToDevice));
    if (Ph.ait_count > 0)
        CUDA_CHECK(cudaMemcpy(P->d_ait, Ph.ait, sizeof(int)*4*Ph.ait_count, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(P->d_amm, Ph.amm, sizeof(int)*Ph.alpha_scalar_moments, cudaMemcpyHostToDevice));

    P->Pd.coeffs = P->d_coeffs;
    P->Pd.aib = P->d_aib;
    P->Pd.ait = P->d_ait;
    P->Pd.amm = P->d_amm;

    const char* sc = std::getenv("MLIP_GPU_SERIAL_CHAIN");
    if (const char* so = std::getenv("MLIP_GPU_CHAIN_SORT")) P->chain_sort = std::atoi(so) != 0;
    if (Ph.ait_count > 0 && !(sc && std::atoi(sc) != 0))
        for (int by_length = 0; by_length < 2; by_length++) {
            std::vector<int> cbuf;
            int coff[8], nlev = 0;
            if (!build_chain_sched(Ph, by_length != 0, cbuf, coff, &nlev)) break;
            int*& d = by_length ? P->d_chain_sorted : P->d_chain;
            CUDA_CHECK(cudaMalloc(&d, sizeof(int) * cbuf.size()));
            CUDA_CHECK(cudaMemcpy(d, cbuf.data(), sizeof(int) * cbuf.size(), cudaMemcpyHostToDevice));
            ChainSched& c = by_length ? P->chain_sorted : P->chain;
            c.valid = 1; c.nlev_f = nlev; c.nlev_b = nlev;
            c.f_ent = reinterpret_cast<const unsigned long long*>(d + coff[0]);
            c.b_ent = reinterpret_cast<const unsigned long long*>(d + coff[1]);
            c.f_lvl = d + coff[2]; c.f_tgt = d + coff[3]; c.f_es = d + coff[4];
            c.b_lvl = d + coff[5]; c.b_tgt = d + coff[6]; c.b_es = d + coff[7];
        }

    const char* k = std::getenv("MLIP_GPU_KERNEL");
    P->force_site_kernel = (k && std::strcmp(k, "site") == 0) || Ph.R > MTPR_CUDA_MAX_R ||
                           Ph.max_aib_pow > MTPR_CUDA_MAX_POW;
    if (const char* sp = std::getenv("MLIP_GPU_SPLIT3")) P->split3 = std::atoi(sp) != 0;
    if (const char* tc = std::getenv("MLIP_GPU_TAB_CAP")) P->tab_cap_env = std::max(0, std::atoi(tc));
    const char* t = std::getenv("MLIP_GPU_TPB");
    if (t) {
        const int v = std::atoi(t);
        if (v >= 32 && v <= 1024 && v % 32 == 0) { P->tpb = v; P->tpb_env = true; }
    }
    if (const char* m = std::getenv("MLIP_GPU_SCRATCH_MB"))
        P->scratch_limit = (size_t)std::max(0, std::atoi(m)) << 20;

    CUDA_CHECK(cudaStreamCreate(&P->cs));
    for (int k = 0; k < MtprCudaPot::NKS; k++) {
        CUDA_CHECK(cudaStreamCreate(&P->ks[k]));
        CUDA_CHECK(cudaEventCreateWithFlags(&P->ev_join[k], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&P->ev_zero, cudaEventDisableTiming));

    int dev = 0, cc_major = 0, optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    // The precision is the caller's (fp32); MLIP_GPU_VARIANT picks a variant of that precision. For
    // tests, an FP32 variant named there (or autof) also switches an FP64 caller to FP32.
    const char* vv = std::getenv("MLIP_GPU_VARIANT");
    std::string want = vv ? vv : "auto";
    for (const BkVariant& v : bk_variants)
        if (want == v.name) {
            if (fp32 && !v.f32) {
                std::fprintf(stderr, "mtpr_cuda: MLIP_GPU_VARIANT=%s is an FP64 variant: ignored with "
                             "precision=fp32, using auto\n", want.c_str());
                want = "auto";
            } else
                P->bk.push_back(BkCand{&v});
        }
    if (P->bk.empty()) {
        P->f32 = fp32 || want == "autof";
        if (want != "auto" && want != "autof")
            std::fprintf(stderr, "mtpr_cuda: unknown MLIP_GPU_VARIANT=%s (auto, shared, shared8, shared6, "
                         "global, global8, global6; FP32: autof, sharedf, shared{8,12,16}f, globalf, "
                         "global{8,12,16}f, sharedtf, shared{8,12,16}tf), using auto\n", want.c_str());
        P->bk_auto = true;
        for (const BkVariant& v : bk_variants)
            if (v.f32 == P->f32) P->bk.push_back(BkCand{&v});
    } else
        P->f32 = P->bk[0].v->f32;
    // Block size tuned with a level-16 MTP in LAMMPS: Kepler (16 blocks/SM cap) prefers
    // larger blocks (K40: 160 is 1.8x faster than 64), Ampere 128 (A100: ~7% over 64).
    if (!P->tpb_env) P->tpb = cc_major < 6 ? 160 : 128;
    // Several threads per neighbor in stage 3: K (8 neighbors) 1.2-1.4x on A100 / H200 / K40 and
    // 5-19 % for 30-60 neighbors, but on a V100 between +8 % and -6 % with no gain for K.
    if (P->split3 < 0) P->split3 = cc_major != 6 && cc_major != 7;
    // the register caps are sized for (and cannot launch more than) 128 threads per block
    if (P->bk_auto && P->tpb != 128)
        P->bk.erase(std::remove_if(P->bk.begin(), P->bk.end(), [](const BkCand& c) { return c.v->minb != 0; }),
                    P->bk.end());
    // Static + dynamic shared memory must fit the opt-in limit. A kernel's dynamic limit
    // (default 48 KB minus its static part, warp_tot) is a per-device setting shared by all
    // potentials, so raise it once to the device maximum: every potential on the device sets
    // the same value, and none can lower it under another.
    int max_tpb = 1024;
    for (BkCand& c : P->bk) {
        cudaFuncAttributes fa;
        CUDA_CHECK(cudaFuncGetAttributes(&fa, c.v->fn));
        c.max_shmem = optin - (int)fa.sharedSizeBytes;
        if (c.max_shmem > fa.maxDynamicSharedSizeBytes)
            CUDA_CHECK(cudaFuncSetAttribute(c.v->fn, cudaFuncAttributeMaxDynamicSharedMemorySize, c.max_shmem));
        c.regs = fa.numRegs;
        c.local = (int)fa.localSizeBytes;
        max_tpb = std::min(max_tpb, fa.maxThreadsPerBlock);
    }
    // registers cap the block size; a larger one would fail to launch
    if (P->tpb > max_tpb) {
        const int v = max_tpb / 32 * 32;
        std::fprintf(stderr, "mtpr_cuda: block size %d exceeds the block kernel limit %d, using %d\n",
                     P->tpb, max_tpb, v);
        P->tpb = v;
    }
    // occupancy at 128 neighbors -> grid of the global variants (all of whose blocks are resident)
    int nsm = 0, max_G = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    std::string line;
    for (size_t i = 0; i < P->bk.size(); i++) {
        BkCand& c = P->bk[i];
        const size_t sh = block_shmem_bytes(Ph, 128, c.v->wsg, c.v->f32 ? sizeof(float) : sizeof(double),
                                            c.v->tab ? 128 : 0);
        if (sh <= (size_t)c.max_shmem)
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&c.nb, c.v->fn, P->tpb, sh));
        if (c.v->wsg) {
            c.G = nsm * std::max(1, c.nb);
            max_G = std::max(max_G, c.G);
            if (P->bk_auto && P->bk_glob < 0) P->bk_glob = (int)i;
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s %s (%d regs, %d B local, %d blocks/SM)", i ? "," : "",
                      c.v->name, c.regs, c.local, c.nb);
        line += buf;
    }
    P->bk_tuning = P->bk_auto && P->bk.size() > 1;
    P->bk_min_sites = 8 * nsm;
    P->bk_nsm = nsm;
    const char* earlier = nullptr;
    if (P->bk_tuning) {
        P->bk_dev = dev;
        P->bk_key = bk_potential_key(Ph, coeff_count);
        for (const BkChoice& ch : bk_choices)
            if (ch.dev == dev && ch.tpb == P->tpb && ch.key == P->bk_key && ch.cur->f32 == P->bk[0].v->f32) {
                for (size_t i = 0; i < P->bk.size(); i++) {
                    if (P->bk[i].v == ch.cur)  P->bk_cur = P->bk_best = (int)i;
                    if (P->bk[i].v == ch.glob) P->bk_glob = (int)i;
                }
                P->bk_tuning = false;
                earlier = ch.cur->name;
            }
    }
    P->gws_region = (size_t)max_G * 2 * Ph.alpha_moments_count;
    if (max_G > 0 && (P->bk_tuning || P->bk[P->bk_cur].v->wsg))
        P->gws.get<double>(MtprCudaPot::NKS * P->gws_region);
    std::fprintf(stderr, "mtpr_cuda: block kernel %s:%s; workspace %.0f MB%s%s\n",
                 !P->bk_auto ? "forced" : P->f32 ? "auto (FP32)" : "auto",
                 line.c_str(), P->gws.cap / 1048576.0, earlier ? "; chosen earlier in this process: " : "",
                 earlier ? earlier : "");
    return owner.release();
}

void mtpr_cuda_free(MtprCudaPot* P)
{
    if (!P) return;
    int previous = -1;
    cudaGetDevice(&previous);
    if (P->device >= 0) {
        cudaSetDevice(P->device);
        cudaDeviceSynchronize();  // staging arrays may still be used by an interrupted batch
    }
    cudaFree(P->d_coeffs); cudaFree(P->d_coeffs_f); cudaFree(P->d_aib); cudaFree(P->d_ait); cudaFree(P->d_amm);
    if (P->d_chain) cudaFree(P->d_chain);
    if (P->d_chain_sorted) cudaFree(P->d_chain_sorted);
    for (cudaEvent_t e : P->ev) cudaEventDestroy(e);
    if (P->cs) cudaStreamDestroy(P->cs);
    for (int k = 0; k < MtprCudaPot::NKS; k++) {
        if (P->ks[k]) cudaStreamDestroy(P->ks[k]);
        if (P->ev_join[k]) cudaEventDestroy(P->ev_join[k]);
    }
    if (P->ev_zero) cudaEventDestroy(P->ev_zero);
    DevBuf* bufs[] = { &P->count, &P->tc, &P->off, &P->ntype, &P->vx, &P->vy, &P->vz,
                       &P->dists, &P->e, &P->dx, &P->dy, &P->dz,
                       &P->rb_vals, &P->rb_ders, &P->mom,
                       &P->seders, &P->nbr, &P->d_in, &P->d_out, &P->vir_site, &P->gws };
    for (DevBuf* b : bufs) b->release();
    P->h_in.release(); P->h_out.release();
    delete P;
    if (previous >= 0) cudaSetDevice(previous);
}

//! Block-kernel variant for sites with these CSR offsets (off[0..n]), setting *shmem, or
//! nullptr if none can run them (thread-per-site path). A neighborhood too large for the
//! current shared variant goes to the global fallback (auto mode only), and the shared one is
//! no longer timed.
//! *tcap: the size of the power tables of a table variant (0 otherwise): the largest list, or with
//! raw lists (filtered on the device) the largest kept count of the last batch plus a margin.
static const BkCand* pick_block_kernel(MtprCudaPot* P, const int* off, int n, size_t* shmem, int* tcap,
                                       bool raw_lists = false)
{
    *tcap = 0;
    if (P->force_site_kernel) return nullptr;
    int max_cnt = 0;
    for (int s = 0; s < n; s++) max_cnt = std::max(max_cnt, off[s + 1] - off[s]);
    BkCand* c = &P->bk[P->bk_cur];
    const size_t vsize = c->v->f32 ? sizeof(float) : sizeof(double);
    if (c->v->tab)
        *tcap = raw_lists && P->tab_kmax > 0 ? std::min(max_cnt, P->tab_kmax + std::max(8, P->tab_kmax / 8))
                                             : max_cnt;
    if (c->v->tab && P->tab_cap_env > 0) *tcap = std::min(max_cnt, P->tab_cap_env);
    *shmem = block_shmem_bytes(P->Pd, max_cnt, c->v->wsg, vsize, *tcap);
    if (*shmem <= (size_t)c->max_shmem) return c;
    *tcap = 0;
    c->fits = false;
    if (c->v->wsg || P->bk_glob < 0) return nullptr;
    c = &P->bk[P->bk_glob];
    *shmem = block_shmem_bytes(P->Pd, max_cnt, true, vsize);
    return *shmem <= (size_t)c->max_shmem ? c : nullptr;
}

//! Launch variant c on sites s0 .. s0+n-1 (global variants: workspace region `reg`).
static void launch_block_kernel(MtprCudaPot* P, const BkCand* c, cudaStream_t st, size_t shmem,
    const SiteBatch& B, int s0, int n, int reg, double* out_energy,
    double* out_derx, double* out_dery, double* out_derz, double* force, double* vir_site)
{
    // the workspace is freed when a shared variant is chosen; a fallback allocates it again
    double* ws = c->v->wsg ? P->gws.get<double>(MtprCudaPot::NKS * P->gws_region) + reg * P->gws_region
                           : nullptr;
    c->v->fn<<<c->v->wsg ? std::min(n, c->G) : n, P->tpb, shmem, st>>>(P->Pd, *P->chain_cur, B, s0, n,
        out_energy, out_derx, out_dery, out_derz, force, vir_site, ws);
}

// ---------------------------------------------------------------------------------------
// Auto mode: time the variants on the first production calls, keep the fastest
// ---------------------------------------------------------------------------------------

//! Timed calls per variant; a second one only for variants within kBkPrune of the best. The table
//! variants (last in bk_variants) are not timed at all if the shared variants without tables are
//! beyond kBkTabPrune of the best: the tables speed up stage 1 only, which cannot make up for that
//! (levels 22 and up, where a global variant wins and a table variant costs 3 times its call).
static const int    kBkReps  = 2;
static const double kBkPrune = 1.25;
static const double kBkTabPrune = 1.5;

static double wall_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//! Next variant to time: fewest timed calls, then table order; -1 when done.
static int bk_next(const MtprCudaPot* P)
{
    double best = 0.0, shared = 0.0;          // fastest timed variant; fastest shared one without tables
    for (const BkCand& c : P->bk) {
        if (!c.fits || c.n == 0) continue;
        if (best == 0.0 || c.t < best) best = c.t;
        if (!c.v->wsg && !c.v->tab && (shared == 0.0 || c.t < shared)) shared = c.t;
    }
    int next = -1;
    for (size_t i = 0; i < P->bk.size(); i++) {
        const BkCand& c = P->bk[i];
        if (!c.fits || c.n >= kBkReps || (c.n > 0 && c.t > kBkPrune * best)) continue;
        if (c.v->tab && c.n == 0 && shared > kBkTabPrune * best) continue;
        if (next < 0 || c.n < P->bk[next].n) next = (int)i;
    }
    return next;
}

//! Keep the fastest timed variant (and the fastest global one as the fallback).
static void bk_choose(MtprCudaPot* P)
{
    P->bk_tuning = false;
    int best = -1, glob = -1;
    for (size_t i = 0; i < P->bk.size(); i++) {
        const BkCand& c = P->bk[i];
        if (!c.fits || c.n == 0) continue;
        if (best < 0 || c.t < P->bk[best].t) best = (int)i;
        if (c.v->wsg && (glob < 0 || c.t < P->bk[glob].t)) glob = (int)i;
    }
    if (best < 0) return;                     // nothing could be timed: keep the current one
    P->bk_cur = P->bk_best = best;
    if (glob >= 0) P->bk_glob = glob;
    if (!P->bk[best].v->wsg) P->gws.release();
    bk_choices.push_back({P->bk_dev, P->tpb, P->bk_key, P->bk[best].v, glob >= 0 ? P->bk[glob].v : nullptr});

    std::string line;
    for (const BkCand& c : P->bk) {
        char buf[64];
        if (c.n > 0 && c.fits) std::snprintf(buf, sizeof(buf), " %s %.4g", c.v->name, 1e6 * c.t);
        else                   std::snprintf(buf, sizeof(buf), " %s %s", c.v->name, c.fits ? "-" : "(too large)");
        line += buf;
    }
    std::fprintf(stderr, "mtpr_cuda: block kernel %s chosen; us/site per call:%s; tuning %d calls, %.3f s "
                 "(%.3f s more than %s)\n", P->bk[best].v->name, line.c_str(), P->bk_timed, P->bk_tsum,
                 P->bk_tsum - P->bk[best].t * P->bk_sites, P->bk[best].v->name);
}

//! Auto mode, call too small to be timed: the variant that keeps a block of every site resident
//! (blocks per SM x SMs >= nsites) with the least intrusion - shared before global, then the
//! weakest register cap - or else the one with the most resident blocks. Without this a small
//! cell at a high level (e.g. one of several GPUs' share) ran `shared` at 1 block per SM.
static int bk_small(const MtprCudaPot* P, int nsites)
{
    // (among equals the table variant: it does less work in stage 1)
    auto rank = [](const BkCand& c) { return 2 * ((c.v->wsg ? 100 : 0) + c.v->minb) - (c.v->tab ? 1 : 0); };
    int hold = -1, most = -1;
    for (size_t i = 0; i < P->bk.size(); i++) {
        const BkCand& c = P->bk[i];
        if (!c.fits || c.nb <= 0) continue;
        if ((long)c.nb * P->bk_nsm >= nsites) {
            if (hold < 0 || rank(c) < rank(P->bk[hold])) hold = (int)i;
        } else if (most < 0 || c.nb > P->bk[most].nb ||
                   (c.nb == P->bk[most].nb && rank(c) < rank(P->bk[most])))
            most = (int)i;
    }
    return hold >= 0 ? hold : most >= 0 ? most : P->bk_best;
}

//! Variant of a call of `nsites` sites in auto mode, outside the timed calls, and its chain
//! schedule (both give the same results: a target's terms keep their order).
static void bk_set_variant(MtprCudaPot* P, int nsites)
{
    const bool sorted = P->chain_sort < 0 ? nsites < P->bk_min_sites : P->chain_sort != 0;
    P->chain_cur = sorted && P->chain_sorted.valid ? &P->chain_sorted : &P->chain;
    if (!P->bk_auto) return;
    if (nsites >= P->bk_min_sites) { P->bk_cur = P->bk_best; return; }
    P->bk_cur = bk_small(P, nsites);
    if (P->bk_cur != P->bk_small_said) {
        P->bk_small_said = P->bk_cur;
        std::fprintf(stderr, "mtpr_cuda: block kernel %s for calls too small to time (%d sites)\n",
                     P->bk[P->bk_cur].v->name, nsites);
    }
}

//! Start of a production call of `nsites` sites: time it with the next variant if tuning
//! (not the first call, which allocates the buffers, nor calls too small to fill the GPU).
static void bk_call_begin(MtprCudaPot* P, int nsites)
{
    bk_set_variant(P, nsites);
    if (!P->bk_tuning || nsites < P->bk_min_sites || P->bk_calls++ == 0) return;
    const int next = bk_next(P);              // -1 if mtpr_cuda_eval found the rest too small
    if (next < 0) { bk_choose(P); return; }
    P->bk_cur = next;
    P->bk_t0 = wall_seconds();
}

//! End of a production call (outputs ready): record its time.
static void bk_call_end(MtprCudaPot* P)
{
    if (P->bk_t0 == 0.0) return;
    const double dt = wall_seconds() - P->bk_t0;
    P->bk_t0 = 0.0;
    P->bk_timed++;
    P->bk_tsum += dt;
    P->bk_sites += P->L.nsites;
    BkCand& c = P->bk[P->bk_cur];
    if (c.fits) {                             // else part of the call ran with the fallback
        const double t = dt / P->L.nsites;
        c.t = c.n++ ? std::min(c.t, t) : t;
    }
    if (bk_next(P) < 0) bk_choose(P);
}

// ---------------------------------------------------------------------------------------
// Explicit-vector path (per-neighbor derivatives)
// ---------------------------------------------------------------------------------------

void mtpr_cuda_eval(MtprCudaPot* P,
                    int nsites, int total_nbrs,
                    const int* count, const int* type_central, const int* site_off,
                    const double* vx, const double* vy, const double* vz,
                    const double* dists, const int* ntype,
                    double* out_energy,
                    double* out_derx, double* out_dery, double* out_derz)
{
    if (nsites <= 0) return;
    if (P->bk_t0 == 0.0) bk_set_variant(P, nsites);   // not inside a timed call (eval_host_chunks)
    const MtprFlatPot& Ph = P->Pd;
    const int R = Ph.R, amc = Ph.alpha_moments_count;
    const size_t nn = total_nbrs > 0 ? (size_t)total_nbrs : 1;

    int*    d_count = P->count.get<int>(nsites);
    int*    d_tc    = P->tc.get<int>(nsites);
    int*    d_off   = P->off.get<int>(nsites + 1);
    int*    d_ntype = P->ntype.get<int>(nn);
    double* d_vx    = P->vx.get<double>(nn);
    double* d_vy    = P->vy.get<double>(nn);
    double* d_vz    = P->vz.get<double>(nn);
    double* d_dists = P->dists.get<double>(nn);
    double* d_e     = P->e.get<double>(nsites);
    double* d_dx    = P->dx.get<double>(nn);
    double* d_dy    = P->dy.get<double>(nn);
    double* d_dz    = P->dz.get<double>(nn);

    CUDA_CHECK(cudaMemcpy(d_count, count, sizeof(int)*nsites, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tc, type_central, sizeof(int)*nsites, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, site_off, sizeof(int)*(nsites+1), cudaMemcpyHostToDevice));
    if (total_nbrs > 0) {
        CUDA_CHECK(cudaMemcpy(d_ntype, ntype, sizeof(int)*total_nbrs, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vx, vx, sizeof(double)*total_nbrs, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vy, vy, sizeof(double)*total_nbrs, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vz, vz, sizeof(double)*total_nbrs, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dists, dists, sizeof(double)*total_nbrs, cudaMemcpyHostToDevice));
    }

    size_t shmem = 0;
    int tcap = 0;
    if (const BkCand* c = pick_block_kernel(P, site_off, nsites, &shmem, &tcap)) {
        SiteBatch B;
        B.split3 = P->split3;
        B.coeffs_f = P->d_coeffs_f;
        B.tcap = tcap;
        B.off = d_off; B.tc = d_tc; B.ntype = d_ntype;
        B.vx = d_vx; B.vy = d_vy; B.vz = d_vz; B.dists = d_dists;
        launch_block_kernel(P, c, 0, shmem, B, 0, nsites, 0, d_e, d_dx, d_dy, d_dz, nullptr, nullptr);
    } else {
        // The thread-per-site scratch (per site 2*(R + amc) doubles, per neighbor
        // mtpr_flat_nbr_scratch doubles: ~205 KiB per site at level 24 with 90 neighbors) is
        // bounded by running the sites in chunks; sites are independent, so the results do not
        // depend on the chunking. Default limit: half the free memory, counting the scratch
        // already held (it is freed when it grows).
        const size_t per_site = sizeof(double) * 2 * ((size_t)R + amc);
        const size_t per_nbr  = sizeof(double) * mtpr_flat_nbr_scratch(Ph);
        size_t limit = P->scratch_limit;
        if (limit == 0) {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            limit = (free_b + P->rb_vals.cap + P->rb_ders.cap + P->mom.cap + P->seders.cap + P->nbr.cap) / 2;
        }
        std::vector<int> cut(1, 0);           // chunk c = sites cut[c] .. cut[c+1]-1, at least one
        size_t bytes = 0, max_sites = 0, max_nbrs = 1;
        for (int s = 0; s < nsites; s++) {
            const size_t b = per_site + per_nbr * count[s];
            if (s > cut.back() && bytes + b > limit) { cut.push_back(s); bytes = 0; }
            bytes += b;
        }
        cut.push_back(nsites);
        for (size_t c = 0; c + 1 < cut.size(); c++) {
            max_sites = std::max(max_sites, (size_t)(cut[c + 1] - cut[c]));
            max_nbrs  = std::max(max_nbrs, (size_t)(site_off[cut[c + 1]] - site_off[cut[c]]));
        }
        double* g_rb_vals = P->rb_vals.get<double>(max_sites * R);
        double* g_rb_ders = P->rb_ders.get<double>(max_sites * R);
        double* g_mom     = P->mom.get<double>(max_sites * amc);
        double* g_seders  = P->seders.get<double>(max_sites * amc);
        double* g_nbr     = P->nbr.get<double>((size_t)mtpr_flat_nbr_scratch(Ph) * max_nbrs);
        const int TPB = 128;
        const auto site_kernel = P->f32 ? mtpr_site_kernel_f : mtpr_site_kernel;
        for (size_t c = 0; c + 1 < cut.size(); c++) {      // same stream: chunks reuse the scratch
            const int n = cut[c + 1] - cut[c];
            site_kernel<<<(n + TPB - 1) / TPB, TPB>>>(
                Ph, cut[c], n, d_count, d_tc, d_off, d_vx, d_vy, d_vz, d_dists, d_ntype,
                d_e, d_dx, d_dy, d_dz,
                g_rb_vals, g_rb_ders, g_mom, g_seders, g_nbr,
                R, amc);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    // blocking copies on the default stream also synchronize with the kernel
    CUDA_CHECK(cudaMemcpy(out_energy, d_e, sizeof(double)*nsites, cudaMemcpyDeviceToHost));
    if (total_nbrs > 0) {
        CUDA_CHECK(cudaMemcpy(out_derx, d_dx, sizeof(double)*total_nbrs, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_dery, d_dy, sizeof(double)*total_nbrs, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_derz, d_dz, sizeof(double)*total_nbrs, cudaMemcpyDeviceToHost));
    }
}

// ---------------------------------------------------------------------------------------
// Production path (positions mode, pipelined, device scatter)
// ---------------------------------------------------------------------------------------

MtprCudaHost mtpr_cuda_host(MtprCudaPot* P, int nsites, int total_nbrs, int natoms,
                            const double lattice[9], double filter_cutoff, bool keep_list)
{
    bk_call_begin(P, nsites);
    SlabLayout& L = P->L;
    // same sizes and list kind as the batch that left its list in the buffers
    P->list_kept = keep_list && P->list_valid && L.nsites == nsites && L.total == total_nbrs &&
                   L.natoms == natoms && (P->cutoff > 0.0) == (filter_cutoff > 0.0);
    P->list_valid = false;
    L.set(nsites, total_nbrs, natoms);
    std::memcpy(P->lat, lattice, sizeof(P->lat));
    P->cutoff = filter_cutoff;
    void* in  = P->h_in.get(L.in_bytes);
    void* out = P->h_out.get(L.out_bytes);
    // size device buffers now so submits never reallocate while work is in flight
    P->d_in.get<char>(L.in_bytes);
    P->d_out.get<char>(L.out_bytes);
    P->vir_site.get<double>((size_t)std::max(nsites, 1) * 9);
    P->nsub = 0;
    P->sub_end = 0;
    P->host_chunks.clear();

    MtprCudaHost H;
    H.off    = at<int>(in, L.off);
    H.center = at<int>(in, L.center);
    H.nbr    = at<int>(in, L.nbr);
    H.shift  = at<int>(in, L.shift);
    H.atype  = at<int>(in, L.atype);
    H.pos    = at<double>(in, L.pos);
    H.site_e = at<double>(out, L.site_e);
    H.force  = at<double>(out, L.force);
    H.virial = at<double>(out, L.virial);
    H.list_kept = P->list_kept;
    return H;
}

void mtpr_cuda_submit(MtprCudaPot* P, int b, int e)
{
    const SlabLayout& L = P->L;
    if (e <= b) return;
    if (b != P->sub_end || e > L.nsites) {
        throw MtprCudaError("sites must be submitted in order");
    }
    P->sub_end = e;

    char* h_in  = static_cast<char*>(P->h_in.p);
    char* d_in  = static_cast<char*>(P->d_in.p);
    char* d_out = static_cast<char*>(P->d_out.p);
    const int* off = at<int>(h_in, L.off);

    size_t shmem = 0;
    int tcap = 0;
    const BkCand* c = pick_block_kernel(P, off + b, e - b, &shmem, &tcap, P->cutoff > 0.0);
    if (!c) {
        P->host_chunks.emplace_back(b, e);
        return;
    }

    auto copy = [&](size_t base, size_t elem, size_t first, size_t n) {
        if (n == 0) return;
        const size_t o = base + elem * first;
        CUDA_CHECK(cudaMemcpyAsync(d_in + o, h_in + o, elem * n, cudaMemcpyHostToDevice, P->cs));
    };
    if (P->nsub == 0) {
        // the forces and, behind them, the kept-count slot
        CUDA_CHECK(cudaMemsetAsync(d_out + L.force, 0, sizeof(double) * (3 * (size_t)L.natoms + 1), P->ks[0]));
        CUDA_CHECK(cudaEventRecord(P->ev_zero, P->ks[0]));
        for (int k = 1; k < MtprCudaPot::NKS; k++)
            CUDA_CHECK(cudaStreamWaitEvent(P->ks[k], P->ev_zero, 0));
        copy(L.atype, sizeof(int), 0, L.natoms);
        copy(L.pos, sizeof(double), 0, 3 * (size_t)L.natoms);
    }
    if (!P->list_kept) {
        const size_t nb0 = off[b], nn = off[e] - off[b];
        copy(L.off,    sizeof(int), b, e - b + 1);
        copy(L.center, sizeof(int), b, e - b);
        copy(L.nbr,    sizeof(int), nb0, nn);
        if (P->cutoff <= 0.0)
            copy(L.shift, sizeof(int), nb0, nn);
    }

    if ((int)P->ev.size() <= P->nsub) {
        P->ev.push_back(nullptr);
        CUDA_CHECK(cudaEventCreateWithFlags(&P->ev.back(), cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(P->ev[P->nsub], P->cs));
    cudaStream_t ks = P->ks[P->nsub % MtprCudaPot::NKS];
    CUDA_CHECK(cudaStreamWaitEvent(ks, P->ev[P->nsub], 0));
    P->nsub++;

    SiteBatch B;
    B.split3 = P->split3;
    B.coeffs_f = P->d_coeffs_f;
    B.tcap = tcap;
    B.kmax = at<int>(d_out, L.kmax);
    B.off = at<int>(d_in, L.off);
    B.center = at<int>(d_in, L.center);
    B.nbr = at<int>(d_in, L.nbr);
    B.shift = P->cutoff > 0.0 ? nullptr : at<int>(d_in, L.shift);
    B.atype = at<int>(d_in, L.atype);
    B.pos = at<double>(d_in, L.pos);
    std::memcpy(B.lat, P->lat, sizeof(B.lat));
    B.cutoff = P->cutoff;
    launch_block_kernel(P, c, ks, shmem, B, b, e - b, (P->nsub - 1) % MtprCudaPot::NKS,
        at<double>(d_out, L.site_e), nullptr, nullptr, nullptr,
        at<double>(d_out, L.force), static_cast<double*>(P->vir_site.p));
    CUDA_CHECK(cudaGetLastError());
}

//! Sites of the chunks the block kernel cannot take (P->host_chunks), for mtpr_cuda_finish:
//! rebuild explicit vectors of their kept neighbors from the staging slab, evaluate them with
//! mtpr_cuda_eval (block kernel on the cutoff-filtered lists if they fit, else the
//! thread-per-site kernel) and add them to the outputs, which hold the device chunks' results
//! (or zeros).
static void eval_host_chunks(MtprCudaPot* P)
{
    const SlabLayout& L = P->L;
    void* h_in  = P->h_in.p;
    void* h_out = P->h_out.p;
    const int* off    = at<int>(h_in, L.off);
    const int* center = at<int>(h_in, L.center);
    const int* nbr    = at<int>(h_in, L.nbr);
    const int* shift  = at<int>(h_in, L.shift);
    const int* atype  = at<int>(h_in, L.atype);
    const double* pos = at<double>(h_in, L.pos);
    const double* lat = P->lat;
    const bool raw = P->cutoff > 0.0;

    std::vector<int> site;                    // batch site of each evaluated site
    for (const auto& r : P->host_chunks)
        for (int s = r.first; s < r.second; s++) site.push_back(s);
    const int ns = (int)site.size();

    // explicit neighbor vectors of the kept neighbors
    std::vector<int> count(ns), tc(ns), eoff(ns + 1, 0), ntype, enbr;
    std::vector<double> vx, vy, vz, dists;
    for (int i = 0; i < ns; i++) {
        const int s = site[i];
        tc[i] = atype[center[s]];
        const double* pc = pos + 3 * (size_t)center[s];
        for (int k = off[s]; k < off[s + 1]; k++) {
            const int n = raw ? (nbr[k] & MTPR_CUDA_NEIGHMASK) : nbr[k];
            const double* pn = pos + 3 * (size_t)n;
            double v[3];
            if (raw || shift[k] == MTPR_CUDA_SHIFT0) {
                for (int a = 0; a < 3; a++) v[a] = pn[a] - pc[a];
            } else {
                const int sh = shift[k];
                const double i0 = (sh & 1023) - 512, i1 = ((sh >> 10) & 1023) - 512, i2 = ((sh >> 20) & 1023) - 512;
                for (int a = 0; a < 3; a++)
                    v[a] = (pn[a] + (i0 * lat[a] + i1 * lat[3 + a] + i2 * lat[6 + a])) - pc[a];
            }
            const double d = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            if (raw && !(d < P->cutoff)) continue;
            vx.push_back(v[0]); vy.push_back(v[1]); vz.push_back(v[2]);
            dists.push_back(d);
            ntype.push_back(atype[n]);
            enbr.push_back(n);
        }
        eoff[i + 1] = (int)vx.size();
        count[i] = eoff[i + 1] - eoff[i];
    }
    const int nt = eoff[ns];
    std::vector<double> se(ns), dx(nt), dy(nt), dz(nt);
    mtpr_cuda_eval(P, ns, nt, count.data(), tc.data(), eoff.data(), vx.data(), vy.data(), vz.data(),
                   dists.data(), ntype.data(), se.data(), dx.data(), dy.data(), dz.data());

    double* site_e = at<double>(h_out, L.site_e);
    double* f = at<double>(h_out, L.force);
    double* w = at<double>(h_out, L.virial);
    for (int i = 0; i < ns; i++) {
        const int s = site[i];
        site_e[s] = se[i];
        for (int k = eoff[i]; k < eoff[i + 1]; k++) {
            const double g[3] = {dx[k], dy[k], dz[k]}, v[3] = {vx[k], vy[k], vz[k]};
            for (int a = 0; a < 3; a++) {
                f[3*center[s] + a] += g[a];
                f[3*enbr[k] + a]   -= g[a];
                for (int b = 0; b < 3; b++) w[a*3 + b] -= g[a] * v[b];
            }
        }
    }
}

static void sync_all(MtprCudaPot* P)
{
    CUDA_CHECK(cudaStreamSynchronize(P->cs));
    for (int k = 0; k < MtprCudaPot::NKS; k++)
        CUDA_CHECK(cudaStreamSynchronize(P->ks[k]));
}

void mtpr_cuda_cancel(MtprCudaPot* P)
{
    sync_all(P);
    P->nsub = 0;
    P->sub_end = 0;
    P->host_chunks.clear();
    P->bk_t0 = 0.0;                           // not timed
}

void mtpr_cuda_finish(MtprCudaPot* P)
{
    const SlabLayout& L = P->L;
    const int ns = L.nsites;
    if (ns <= 0) {
        std::memset(P->h_out.p, 0, L.out_bytes);
        return;
    }
    if (P->sub_end < ns) mtpr_cuda_submit(P, P->sub_end, ns);

    if (P->nsub == 0) {                       // no chunk ran on the device
        std::memset(P->h_out.p, 0, L.out_bytes);
    } else {
        char* d_out = static_cast<char*>(P->d_out.p);
        double* vir_site = static_cast<double*>(P->vir_site.p);
        for (int k = 1; k < MtprCudaPot::NKS; k++) {
            CUDA_CHECK(cudaEventRecord(P->ev_join[k], P->ks[k]));
            CUDA_CHECK(cudaStreamWaitEvent(P->ks[0], P->ev_join[k], 0));
        }
        // host-chunk sites have no device virial: zero their slots (stale from earlier batches)
        for (const auto& r : P->host_chunks)
            CUDA_CHECK(cudaMemsetAsync(vir_site + 9 * (size_t)r.first, 0,
                                       sizeof(double) * 9 * (size_t)(r.second - r.first), P->ks[0]));
        mtpr_virial_reduce<<<9, 256, 0, P->ks[0]>>>(vir_site, ns, at<double>(d_out, L.virial));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(P->h_out.p, d_out, L.out_bytes, cudaMemcpyDeviceToHost, P->ks[0]));
        CUDA_CHECK(cudaStreamSynchronize(P->ks[0]));
        if (const int km = *at<int>(P->h_out.p, L.kmax)) P->tab_kmax = km;   // written by table variants only
    }
    if (!P->host_chunks.empty())
        eval_host_chunks(P);
    P->list_valid = true;
    bk_call_end(P);
}
