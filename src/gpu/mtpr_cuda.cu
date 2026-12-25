/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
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
 *     MLIP_GPU_GRAPH=auto|0|1    compare eligible MD paths after release tuning (default),
 *                                use release only, or force cooperative reverse sums
 *     MLIP_GPU_VARIANT=basic12f|basic12tf|basic16f|basic16tf|basic16
 *                                canonical model specializations, sm_80+ only
 *     MLIP_GPU_TAB_CAP=<n>       table variants: power tables of n kept neighbors instead of the
 *                                measured bound (sites with more take the loops without tables)
 *     MLIP_GPU_TPB=<n>           block-kernel block size (default 160 on sm < 60, else 128)
 *     MLIP_GPU_SPLIT3=0|1        stage 3 with one thread per neighbor always | several threads
 *                                per neighbor if they are few (default: 1 except on sm_6x/7x)
 *     MLIP_GPU_INFER_FAST=0|1    block kernels on sm_80+: normalized coordinate powers,
 *                                tensor traces and Horner derivatives on complete bases, warp reductions
 *                                in both tiled graph sweeps and the site energy.
 *                                Changes the order of floating-point operations.
 *                                Default: 1. Always off with active grading.
 *     MLIP_GPU_SERIAL_CHAIN=1    serial stage-2 chain
 *     MLIP_GPU_CHAIN_SORT=0|1    chain targets of a level in moment order | longest first for
 *                                every call (default: longest first for small calls, tiled chains,
 *                                and FP64 on sm_89 at >= 32768 terms)
 *     MLIP_GPU_CHAIN_TILE=0|1    ordinary rows | interleave 16 targets in each direction
 *                                (default: FP32 on sm_80+ at >= 4096 terms, FP64 on sm_80 or sm_90
 *                                at >= 32768 terms). SORT=0 disables it.
 *     MLIP_GPU_SCRATCH_MB=<n>    scratch limit per thread-per-site launch (default: half the
 *                                free device memory); larger batches run in chunks of sites
 */
#include "mtpr_cuda.h"
#include "mtpr_chain.h"
#include "mtpr_bins.h"
#include "mtpr_horner.h"
#include "mtpr_grade.cuh"
#include "basic_moments.cuh"
#include "mtpr_graph_dispatch.h"

#include "../mtpr_flat_core_prec.h"   // FP32 thread-per-site kernel

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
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

//! Device-side view of a batch of sites. Either explicit neighbor vectors (tc, vx..ntype)
//! or positions mode (pos != nullptr: center, nbr, shift, atype, pos, lat).
struct SiteBatch
{
    double* grade_rows = nullptr;          //!< first row of the current graded tile
    int grade_first = 0;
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

enum BlockLayout { ORDINARY_ROWS, TILED_ROWS, FAST_ROWS, FAST_TILED_ROWS, WARP_ROWS, SPLIT_ROWS, FAST_SPLIT_ROWS, LAYOUT_COUNT };

//! A block-kernel entry point (see bk_variants).
struct BkVariant
{
    const char* name;
    BkFn fn[LAYOUT_COUNT];               // indexed by BlockLayout
    bool wsg;                 // moments + their derivatives in a global slot per block
    int  minb;                // __launch_bounds__(128, minb), 0: unbounded
    bool f32;                 // FP32 values and arithmetic within the site (auto mode: only with precision=fp32)
    bool tab;                 // per-neighbor power tables for stage 1 in shared memory
};

//! A block-kernel variant as set up on this device, with its timings in auto mode.
struct BkCand
{
    const BkVariant* v = nullptr;
    mtpr_dispatch::Path path = mtpr_dispatch::Release;
    BkFn grade_fn = nullptr;
    BkFn fn = nullptr;        // selected once when the potential is uploaded
    int    max_shmem = 0;     // dynamic shared memory limit (device opt-in limit minus static)
    int    regs = 0, local = 0, nb = 0;   // registers, local memory bytes, blocks/SM at 128 neighbors
    int    G = 0;             // global variants: blocks per launch (SMs x nb)
    bool   fits = true;       // false once a neighborhood did not fit (then not timed any more)
    int    n = 0;             // timed calls
    double t = 0.0;           // best wall time per site of a timed call [s]
};

// Keep separate decisions for force-only steps, calls requesting the
// full observables, and different neighbor-list sources.
struct GraphChoice
{
    mtpr_dispatch::Key key{};
    unsigned revision = 0;
    unsigned seen = 0;
    int sample = 0;
    bool ready = false;
    BkCand winner;
};

// Own all host data until a schedule is bound. The sorted copy can be
// uploaded after allocating the permanent transfer buffers.
struct ChainUpload
{
    std::vector<int> data;
    int offsets[8] = {};
    size_t poly_offset = 0, trace_offset = 0;
    void finish(ChainSched& c, int*& device);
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
    // Tiled chains always use one sorted schedule. Ordinary chains may have both orders:
    // longest first is faster for calls that do not fill the GPU, a few
    // per cent slower for those that do. chain_cur: the one of the current call.
    ChainSched chain, chain_sorted, graph_warp;
    ChainUpload pending_sorted;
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
    double build_cutoff_sq = 0.0;
    bool forces_only = false;
    int list_reported = 0; // 1 device list, -1 LAMMPS
    MtprBins bins;
    DevBuf d_bins, d_neighbors;
    DevBuf    d_in, d_out, vir_site;
    DevBuf grade_rows, grade_inverse, grade_sums, grade_result;
    MtprCudaGrade grade{};
    int grade_tile = 0, grade_groups = 0;
    bool sampling = false;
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
    bool fast = false;        // normalized powers and warp reductions in tiled block kernels
    bool fp64_tab = false;    // enable power tables with either workspace for FP64
    bool global_tab = false;  // optional shared power tables with a global moment workspace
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
    bool graph_auto = false, graph_basic12 = false, retry_tables = false;
    bool plain_warp = false;  // plain FP32 may also try warp sums
    bool basic12_64 = false;
    mtpr_dispatch::Path tiled_trial = mtpr_dispatch::Release;
    bool small_tiled_only = false;
    int tiled_max_sites = std::numeric_limits<int>::max();
    int warp_max_sites = std::numeric_limits<int>::max();
    int basic12_max_sites = std::numeric_limits<int>::max();
    int graph_optin = 0;
    GraphChoice graph_choice[3][2];
    GraphChoice* trial = nullptr;   // non-null only during a calibration batch
    const BkCand* selected = nullptr;
    size_t gws_region = 0;    // doubles per workspace region: largest G x 2*amc
    DevBuf gws;               // NKS regions (region k: chunks on stream ks[k]; mtpr_cuda_eval: 0)
};

// ---------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------

//! Shared memory needed by mtpr_block_kernel for a neighborhood of `cnt`: the per-neighbor tables and
//! (shared variants) the moments as values of vsize bytes, the 12 block sums as doubles on the next
//! 8-byte boundary, and two ints per neighbor. Table variants: plus the stage-1 power tables of
//! tcnt kept neighbors (4 * max_aib_pow values each). Fast mode uses a
//! reciprocal per input neighbor and just three columns per power. The
//! final derivative pass can reuse the power table space for coefficients.
static size_t block_shmem_bytes(const MtprFlatPot& P, int cnt, bool wsg = false, size_t vsize = sizeof(double),
                                int tcnt = 0, bool fast = false, bool grade = false)
{
    const int extra = grade ? std::max(0, P.K-3) : 0;
    const size_t nval = (size_t)(4 + extra + fast + 2 * P.K) * cnt + (size_t)(4 - fast) * P.max_aib_pow * tcnt +
                        (wsg ? 0 : 2 * (size_t)P.alpha_moments_count);
    return sizeof(double) * ((vsize * nval + 7) / 8 + 12) + sizeof(int) * 2 * (size_t)cnt;
}

//! Keep the two scalar recurrences separate on device. Interleaving values
//! and derivatives as in the CPU SIMD loop extends register lifetimes in
//! the fused grade kernel and can reduce the number of resident blocks.
template<class T>
__device__ __forceinline__ void bk_radial(const MtprFlatPot& P, T d, T* vals, T* ders)
{
    const T rb_min = T(P.rb_min), rb_max = T(P.rb_max);
    const bool frozen = P.repuls && d <= rb_min;
    if (frozen) d = rb_min;

    const T mult = T(2) / (rb_max - rb_min);
    const T ksi  = (T(2) * d - (rb_min + rb_max)) / (rb_max - rb_min);
    const T dm   = d - rb_max;
    const T s    = T(P.rb_scaling);

    vals[0] = s * (dm * dm);
    if (P.R > 1) vals[1] = s * (ksi * dm * dm);
    for (int i = 2; i < P.R; i++)
        vals[i] = T(2) * ksi * vals[i - 1] - vals[i - 2];

    ders[0] = s * (T(2) * dm);
    if (P.R > 1) ders[1] = s * (mult * dm * dm + T(2) * ksi * dm);
    for (int i = 2; i < P.R; i++)
        ders[i] = T(2) * (mult * vals[i - 1] + ksi * ders[i - 1]) - ders[i - 2];

    if (frozen)
        for (int i = 0; i < P.R; i++) ders[i] = T(0);
}

//! With eight basis functions the two small arrays and the contraction
//! can stay in registers. Keep the generic loop for all other sizes.
template <int FIXED, class T>
__device__ __forceinline__ void block_radial(const MtprFlatPot& P, T d, int pair, const T* coef,
                                              int cap, int j, T* rv, T* rd)
{
    constexpr int N = FIXED ? FIXED : MTPR_CUDA_MAX_R;
    MtprFlatPot pot = P;
    if (FIXED) pot.R = FIXED;
    const int R = pot.R, K = pot.K;
    T rbv[N], rbd[N];
    bk_radial(pot, d, rbv, rbd);
    const T scal = (T)pot.scaling;
    for (int xi = 0; xi < R; xi++) { rbv[xi] *= scal; rbd[xi] *= scal; }

    const int pair_base = pair * K * R;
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

//! Stage 3 on complete bases. Each piece represents F_mu(r) times a
//! polynomial P of the unit bond vector u. Its Cartesian derivative is
//! F'_mu P u + (F_mu / r) (I - uu^T) grad P.
template <class T>
__device__ __forceinline__ void poly_nbr_grad(const ChainSched& cs, const T* coeff,
    const T* rv, const T* rd, int cap, int j, T id, T x, T y, T z,
    int i0, int istep, T& gx, T& gy, T& gz)
{
    const T ux = x*id, uy = y*id, uz = z*id;
    for (int i = i0; i < cs.pieces; i += istep) {
        const unsigned op = __ldg(cs.poly+i);
        const int start = op & 65535, mu = (op >> 16) & 255;
        const int h = (op >> 24) & 15, t = op >> 28;
        T value, dx, dy, dz, unused;
        mtpr_horner<false>(coeff+start, coeff+start, h, t, ux, uy, uz, value, dx, dy, dz, unused);
        const T fd = rv[mu*cap+j]*id, r = rd[mu*cap+j]*value - fd*(ux*dx + uy*dy + uz*dz);
        gx += r*ux + fd*dx;
        gy += r*uy + fd*dy;
        gz += r*uz + fd*dz;
    }
}

//! Position each power column at this neighbor's first value. Local powers
//! have unit stride. Shared powers have one entry per neighbor per degree.
template <bool FAST, bool GRADE, class T>
__device__ __forceinline__ void power_nbr_grad(const MtprFlatPot& P, const T* sed,
    const T* rv, const T* rd, int cap, int j, T inv_d, T v0, T v1, T v2, int i0, int istep,
    const T* ipk, const T* c0, const T* c1, const T* c2, int stride, T& gx, T& gy, T& gz, T* angular)
{
    if (GRADE)
        for (int mu = 0; mu < P.K; ++mu) angular[mu*cap+j] = 0;
    for (int i = i0; i < P.aib_count; i += istep) {
        const T sdi = sed[i];
        const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib) + i);
        const int mu = b.x, ax = b.y, ay = b.z, az = b.w;
        const int k  = ax + ay + az;

        const T p0 = c0[ax*stride], p1 = c1[ay*stride], p2 = c2[az*stride];
        if (GRADE)
            angular[mu*cap+j] += sdi * (ipk[k*stride] * (p0*p1*p2));
        const T val = rv[mu * cap + j] * (FAST ? inv_d : ipk[k*stride]);
        const T der = FAST ? rd[mu * cap + j] - k * val
                           : rd[mu * cap + j] * ipk[k*stride] - k * val * inv_d;

        const T mult0 = p0 * p1 * p2 * (der * inv_d);
        T j0 = mult0 * v0, j1 = mult0 * v1, j2 = mult0 * v2;
        if (ax != 0) j0 += val * ax * c0[(ax-1)*stride] * p1 * p2;
        if (ay != 0) j1 += val * ay * p0 * c1[(ay-1)*stride] * p2;
        if (az != 0) j2 += val * az * p0 * p1 * c2[(az-1)*stride];

        gx += sdi * j0; gy += sdi * j1; gz += sdi * j2;
    }
}

//! Stage 3 for neighbor j (distance d, vector v) when several threads share it: adds to g the
//! derivative of the site energy with respect to the neighbor vector from the basic moments
//! i0, i0 + istep, ... (and, with i0 == 0, from the repulsion).
//! FAST differentiates the monomial of the unit bond vector u = v/d.
//! Its radial part uses F' - k*F/d and its angular part uses F/d.
template <bool FAST, bool GRADE = false, class T>
__device__ __forceinline__ void block_nbr_grad(const MtprFlatPot& P, const ChainSched& cs,
    const T* coeff, const T* sed, const T* rv,
    const T* rd, int cap, int j, T d, T v0, T v1, T v2, int i0, int istep,
    const T* powers, int stride, T& gx, T& gy, T& gz, T* angular = nullptr)
{
    if (i0 == 0 && P.repuls && d < (T)P.rb_min) {
        const T f = T(-10.0) * T(10000.0) * (bk_exp(T(-10.0)*(d-T(1.0))) / d);
        gx += f * v0; gy += f * v1; gz += f * v2;
    }

    const T inv_d = T(1.0) / d;
    if (FAST && cs.pieces) {
        poly_nbr_grad(cs, coeff, rv, rd, cap, j, inv_d, v0, v1, v2, i0, istep, gx, gy, gz);
        return;
    }
    if (!FAST && stride) {
        const int span = P.max_aib_pow * stride;
        const T* inv = powers + j;
        power_nbr_grad<false, GRADE>(P, sed, rv, rd, cap, j, inv_d, v0, v1, v2, i0, istep,
                              inv, inv + span, inv + 2*span, inv + 3*span, stride, gx, gy, gz, angular);
        return;
    }
    const T u0 = FAST ? v0*inv_d : v0, u1 = FAST ? v1*inv_d : v1, u2 = FAST ? v2*inv_d : v2;
    T ipk[MTPR_CUDA_MAX_POW], c0[MTPR_CUDA_MAX_POW], c1[MTPR_CUDA_MAX_POW], c2[MTPR_CUDA_MAX_POW];
    {
        T dk = T(1.0);
        ipk[0] = T(1.0); c0[0] = c1[0] = c2[0] = T(1.0);
        for (int q = 1; q < P.max_aib_pow; q++) {
            if (!FAST) { dk *= d; ipk[q] = T(1.0) / dk; }
            c0[q] = c0[q-1] * u0; c1[q] = c1[q-1] * u1; c2[q] = c2[q-1] * u2;
        }
    }

    power_nbr_grad<FAST, GRADE>(P, sed, rv, rd, cap, j, inv_d, v0, v1, v2, i0, istep,
                         ipk, c0, c1, c2, 1, gx, gy, gz, angular);
}

// A warp reads one column of 32 products at a time. Short rows share a
// warp. All lanes participate in the reduction, including the zero padding.
// The first factor comes from a moment in the forward pass and the energy
// derivative of the parent in the reverse pass.
template <bool BACKWARD, class T>
__device__ __forceinline__ void warp_chain_level(const ChainSched& cs, int level, T* dst, const T* mom)
{
    const int* levels = BACKWARD ? cs.b_lvl : cs.f_lvl;
    const int* desc = BACKWARD ? cs.b_es : cs.f_es;
    const int* targets = BACKWARD ? cs.b_tgt : cs.f_tgt;
    const unsigned long long* terms = BACKWARD ? cs.b_ent : cs.f_ent;
    const int lane = threadIdx.x & 31;
    for (int w = levels[level] + threadIdx.x/32; w < levels[level+1]; w += blockDim.x/32) {
        const int d = desc[2*w+1], width = 1 << (unsigned(d) >> 16);
        const int count = d & 65535, target = targets[32*w+lane];
        int k = 0, pos = desc[2*w] + lane;
        constexpr int U = sizeof(T) == sizeof(float) ? 8 : 4;
        T g = T(0);
        for (; k+U <= count; k += U, pos += 32*U) {
            unsigned long long a[U];
            T mult[U], val[U];
            #pragma unroll
            for (int q = 0; q < U; ++q) a[q] = terms[pos+32*q];
            #pragma unroll
            for (int q = 0; q < U; ++q) {
                mult[q] = dst[BACKWARD ? chain_y(a[q]) : chain_x(a[q])] * chain_c(a[q]);
                val[q] = mom[BACKWARD ? chain_x(a[q]) : chain_y(a[q])];
            }
            #pragma unroll
            for (int q = 0; q < U; ++q) g += mult[q] * val[q];
        }
        #pragma unroll 3
        for (; k < count; ++k, pos += 32) {
            const unsigned long long a = terms[pos];
            g += dst[BACKWARD ? chain_y(a) : chain_x(a)] * chain_c(a) *
                 mom[BACKWARD ? chain_x(a) : chain_y(a)];
        }
        for (int o = width >> 1; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o);
        if (target >= 0) dst[target] += g;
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
//! TAB, FP64 and selected global kernels can keep per-neighbor tables of 1/d^q and powers in shared
//! memory, and stage 1 multiplies table entries instead of recomputing the powers (and a division)
//! for every moment and neighbor: the same operations, so the same moments. The tables hold B.tcap
//! kept neighbors; a site with more of them takes the loops without tables.
template <bool WSG, class T, bool TAB, BlockLayout LAYOUT, bool GRADE = false, int BasicK = 0>
__device__ MTPR_SITE_INLINE void mtpr_block_site(const MtprFlatPot& P, const ChainSched& CS,
    const SiteBatch& B, const int s,
    double* out_energy, double* out_derx, double* out_dery, double* out_derz,
    double* force, double* vir_site, double* sh, int* warp_tot, double* gmom)
{
    constexpr bool FAST = LAYOUT == FAST_ROWS || LAYOUT == FAST_TILED_ROWS || LAYOUT == FAST_SPLIT_ROWS;
    constexpr bool split_rows = LAYOUT == SPLIT_ROWS || LAYOUT == FAST_SPLIT_ROWS;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int off = B.off[s];
    const int cap = B.off[s + 1] - off;      // neighbors in the list (>= kept neighbors)
    const bool posmode = B.pos != nullptr;
    const int cen  = posmode ? B.center[s] : -1;
    const int tcen = posmode ? B.atype[cen] : B.tc[s];
    const int K = BasicK ? BasicK : P.K, R = BasicK ? 8 : P.R, C = P.C;
    const int aib_count = P.aib_count;
    const int amc = P.alpha_moments_count;

    // shared layout (SoA over neighbors, stride cap)
    T* sd  = reinterpret_cast<T*>(sh);   // [cap] distance
    T* sx  = sd + cap;                 // [cap]
    T* sy  = sx + cap;
    T* sz  = sy + cap;
    // With grading one thread owns all derivatives for a neighbor.
    // Once loaded into registers, its three position columns can be
    // overwritten by dE/d(radial function), one column per mu.
    T* rv  = sz + cap + (GRADE && K > 3 ? (K-3)*cap : 0);                 // [K][cap] scaled radial function values
    T* rd  = rv + K * cap;             // [K][cap] scaled radial function derivatives
    const int MP = P.max_aib_pow;
    constexpr bool tables = TAB || sizeof(T) == 8 || (WSG && LAYOUT == FAST_TILED_ROWS);
    int tcap = tables ? B.tcap : 0;
    T* ipw = rd + K * cap;             // FAST: [cap] 1/d, otherwise TAB: [MP][tcap] 1/d^q
    T* cxw = ipw + (FAST ? cap : MP * tcap);  // TAB: x^q, y^q, z^q (unit vector in FAST)
    T* cyw = cxw + MP * tcap;
    T* czw = cyw + MP * tcap;
    T* tend = czw + MP * tcap;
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

    // Until the basic moments have been computed, only mom[0..aib_count)
    // is live. A shared kernel can borrow the remaining space for unit
    // vector powers without changing its launch size or occupancy.
    const bool borrow = FAST && !WSG && !TAB && MP > 0 && cnt <= (2*amc-aib_count)/(3*MP);
    if (borrow) {
        tcap = cnt;
        cxw = mom + aib_count;
        cyw = cxw + MP*tcap;
        czw = cyw + MP*tcap;
    }
    const bool tab = borrow || (tables && cnt <= tcap);
    if (tables && tcap && tid == 0 && B.kmax) atomicMax(B.kmax, cnt);

    // ---- stage 0b: radial functions per (mu, j) ----
    const T* const coef = bk_coeffs(P, B, T());
    for (int j = tid; j < cnt; j += nt) {
        const int pair = tcen * C + stn[j];
        if (R == 8) block_radial<8>(P, sd[j], pair, coef, cap, j, rv, rd);
        else        block_radial<0>(P, sd[j], pair, coef, cap, j, rv, rd);
        if (FAST) ipw[j] = T(1) / sd[j];
        if (FAST && tab) {
            const T u0 = sx[j]*ipw[j], u1 = sy[j]*ipw[j], u2 = sz[j]*ipw[j];
            T p0 = T(1), p1 = T(1), p2 = T(1);
            for (int q = 0; q < MP; ++q) {
                cxw[q*tcap+j] = p0; cyw[q*tcap+j] = p1; czw[q*tcap+j] = p2;
                p0 *= u0; p1 *= u1; p2 *= u2;
            }
        } else if (tab) {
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
    if (!borrow) {
        for (int m = aib_count + tid; m < amc; m += nt) mom[m] = T(0.0);
        for (int m = tid; m < amc; m += nt) sed[m] = T(0.0);
    }
    if (tid < 12) red[tid] = 0.0;
    __syncthreads();

    // ---- stage 1: one thread per direct moment, summing neighbors in order ----
    const int* ids = FAST ? CS.trace.ids : nullptr;
    const int direct = ids ? CS.trace.direct : aib_count;
    // Keep the release table and tensor-trace paths where they apply.
    // Without either, the canonical layout has a fixed one-pass evaluator.
    if (BasicK && !ids && !tab) {
        basic_moments<BasicK>(P, tid, nt, cnt, cap, ipw, sx, sy, sz, rv, mom);
    } else for (int u = tid; u < direct; u += nt) {
        const int i = ids ? __ldg(ids+u) : u;
        const int4 b = __ldg(reinterpret_cast<const int4*>(P.aib) + i);
        const int mu = b.x, ax = b.y, ay = b.z, az = b.w;
        const int k  = ax + ay + az;
        const T* rvm = rv + mu * cap;
        T m = T(0.0);
        if (tab) {
            const T* ik = FAST ? nullptr : ipw + k * tcap;
            const T* px = cxw + ax * tcap;
            const T* py = cyw + ay * tcap;
            const T* pz = czw + az * tcap;
            for (int j = 0; j < cnt; j++) {
                const T val = FAST ? rvm[j] : rvm[j] * ik[j];
                m += val * (px[j] * py[j] * pz[j]);
            }
        } else
        for (int j = 0; j < cnt; j++) {
            const T v0 = FAST ? sx[j]*ipw[j] : sx[j];
            const T v1 = FAST ? sy[j]*ipw[j] : sy[j];
            const T v2 = FAST ? sz[j]*ipw[j] : sz[j];
            T dk = T(1.0), p0 = T(1.0), p1 = T(1.0), p2 = T(1.0);
            if (!FAST) for (int q = 0; q < k; q++) dk *= sd[j];
            for (int q = 0; q < ax; q++) p0 *= v0;
            for (int q = 0; q < ay; q++) p1 *= v1;
            for (int q = 0; q < az; q++) p2 *= v2;
            const T val = FAST ? rvm[j] : rvm[j] * (T(1.0) / dk);
            m += val * (p0 * p1 * p2);
        }
        mom[i] = m;
    }
    __syncthreads();
    if (FAST) mtpr_take_traces(CS.trace, mom);
    if (borrow) {
        for (int m = aib_count + tid; m < amc; m += nt) mom[m] = T(0.0);
        for (int m = tid; m < amc; m += nt) sed[m] = T(0.0);
        __syncthreads();
    }

    // ---- stage 2: times chain (order-dependent), energy, backprop ----
    // Keep the stride constant to let nvcc pipeline the two dependent loads.
    // Use the release warp format for both sweeps of a tiled graph,
    // independently of the arithmetic mode used by the radial kernels.
    constexpr bool warp_rows = LAYOUT == FAST_TILED_ROWS || LAYOUT == WARP_ROWS;
    constexpr bool tiled = LAYOUT == TILED_ROWS || warp_rows;
    constexpr int stride = tiled ? ChainSched::tile_width : 1;
    constexpr int pitch = tiled ? 2 : 1;
    if (CS.stride) {
        for (int L = 0; L < CS.nlev_f; L++) {
            if (warp_rows) {
                warp_chain_level<false>(CS, L, mom, mom);
            } else
            for (int t = CS.f_lvl[L] + tid; t < CS.f_lvl[L + 1]; t += nt) {
                const int w = CS.f_tgt[t];
                T m = mom[w];
                for (int e = CS.f_es[pitch*t]; e < CS.f_es[pitch*t + 1]; e += stride) {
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

    const bool cooperative = (FAST || warp_rows || split_rows || (tiled && WSG && P.alpha_scalar_moments > 256)) && CS.parallel_seeds;
    // A force-only call needs the seeds, but can skip the scalar sum.
    // parallel_seeds certifies unique destinations. A serial backward sweep
    // (stride zero) must still follow the seeds in the same thread.
    if (!out_energy && CS.parallel_seeds && CS.stride) {
        for (int i = tid; i < P.alpha_scalar_moments; i += nt)
            sed[__ldg(P.amm+i)] = __ldg(coef + P.Rsize + C + i);
    } else if (tid < (cooperative ? 32 : 1)) {
        double site_energy = 0.0;
        if (P.repuls && tid == 0) {
            for (int j = 0; j < cnt; j++) {
                const T d = sd[j];
                if (d < (T)P.rb_min)
                    site_energy += T(10000.0) * (bk_exp(T(-10.0)*(d-T(1.0))) - bk_exp(T(-10.0)*((T)P.rb_min-T(1.0))));
            }
        }
        const int lin = P.Rsize;
        if (tid == 0) site_energy += __ldg(P.coeffs + lin + tcen);
        if ((FAST || warp_rows || split_rows) && cooperative) {
            // The mapping has no duplicate seeds. Only lane zero has the
            // species and repulsion terms, which must be added once.
            for (int i = tid; i < P.alpha_scalar_moments; i += 32) {
                const T c = __ldg(coef + lin + C + i);
                const int a = __ldg(P.amm + i);
                site_energy += c * mom[a];
                sed[a] = c;
            }
            #pragma unroll
            for (int i = 16; i > 0; i >>= 1)
                site_energy += __shfl_down_sync(0xffffffffu, site_energy, i);
        } else if (cooperative) {
            // Warp 0 loads and seeds 32 distinct moments at once. Preserve lane
            // 0's ordered FP64 sum. For FP32 broadcast the rounded products.
            // For FP64 broadcast both operands so the original multiply-add can
            // still contract. All lanes shuffle, even in a partial last group.
            for (int i = 0; i < P.alpha_scalar_moments; i += 32) {
                T c = 0, m = 0;
                if (i + tid < P.alpha_scalar_moments) {
                    c = __ldg(coef + lin + C + i + tid);
                    const int a = __ldg(P.amm + i + tid);
                    m = mom[a];
                    sed[a] = c;
                }
                if (sizeof(T) == sizeof(float)) {
                    const float v = c * m;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j)
                        site_energy += __shfl_sync(0xffffffffu, v, j);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const double x = __shfl_sync(0xffffffffu, c, j);
                        const double y = __shfl_sync(0xffffffffu, m, j);
                        if (tid == 0) site_energy += x * y;
                    }
                }
            }
        } else {
            for (int i = 0; i < P.alpha_scalar_moments; i++) {
                const T c = __ldg(coef + lin + C + i);
                const int    a = __ldg(P.amm + i);
                site_energy += c * mom[a];
                sed[a] = c;
            }
        }
        if (tid == 0 && out_energy) out_energy[s] = site_energy;

        if (!CS.stride)
            for (int i = P.ait_count - 1; i >= 0; i--) {
                const int4 a = reinterpret_cast<const int4*>(P.ait)[i];
                const T g = sed[a.w] * a.z;
                sed[a.y] += g * mom[a.x];
                sed[a.x] += g * mom[a.y];
            }
    }
    __syncthreads();

    if (CS.stride) {
        for (int L = 0; L < CS.nlev_b; L++) {
            if (warp_rows) {
                warp_chain_level<true>(CS, L, sed, mom);
            } else {
                const int begin = CS.b_lvl[L];
                // Only the two split layouts carry a second array after b_lvl.
                const int split = split_rows ? CS.b_lvl[CS.nlev_b + 1 + L] : begin;
                for (int t = begin + (tid >> 5); split_rows && t < split; t += nt >> 5) {
                    T part = 0;
                    for (int e = CS.b_es[pitch*t] + (tid & 31)*stride;
                         e < CS.b_es[pitch*t + 1]; e += 32*stride) {
                        const unsigned long long a = CS.b_ent[e];
                        part += sed[chain_y(a)] * chain_c(a) * mom[chain_x(a)];
                    }
                    for (int delta = 16; delta; delta >>= 1)
                        part += __shfl_down_sync(0xffffffffu, part, delta);
                    if ((tid & 31) == 0) sed[CS.b_tgt[t]] += part;
                }
                for (int t = split + tid; t < CS.b_lvl[L + 1]; t += nt) {
                    const int x = CS.b_tgt[t];
                    T g = sed[x];
                    int e = CS.b_es[pitch*t];
                    const int end = CS.b_es[pitch*t + 1];
                    // The final backward level contains the longest rows. Fetch a
                    // group of independent operand pairs before the dependent sum.
                    // Keep the original grouping of each product and the sum order.
                    constexpr int U = sizeof(T) == sizeof(float) ? 12 : 6;
                    if (LAYOUT == TILED_ROWS && WSG && L == CS.nlev_b - 1) {
                        for (; end - e >= U * stride; e += U * stride) {
                            unsigned long long a[U];
                            T mult[U], val[U];
                            #pragma unroll
                            for (int q = 0; q < U; ++q) a[q] = CS.b_ent[e + stride*q];
                            #pragma unroll
                            for (int q = 0; q < U; ++q) {
                                mult[q] = sed[chain_y(a[q])] * chain_c(a[q]);
                                val[q] = mom[chain_x(a[q])];
                            }
                            #pragma unroll
                            for (int q = 0; q < U; ++q)
                                g += mult[q] * val[q];
                        }
                    }
                    for (; e < end; e += stride) {
                        const unsigned long long a = CS.b_ent[e];
                        g += sed[chain_y(a)] * chain_c(a) * mom[chain_x(a)];
                    }
                    sed[x] = g;
                }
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
    // The fast derivative no longer needs the tables, so it can reuse
    // them to permute coefficients. Ordinary derivatives still read them.
    T* const perm = WSG && 3*MP*tcap >= aib_count ? cxw : mom;
    if (!BasicK && FAST && CS.pieces) {
        for (int i = tid; i < aib_count; i += nt) perm[i] = sed[__ldg(CS.poly + CS.pieces + i)];
        __syncthreads();
    }
    const int grad_stride = !FAST && tab ? tcap : 0;
    int nper = 1;
    if (!BasicK && !GRADE && split3) while (nper < 32 && 2 * nper * cnt <= nt) nper *= 2;
    if (nper == 1) {
        for (int j = tid; j < cnt; j += nt) {
            const T d = sd[j], v0 = sx[j], v1 = sy[j], v2 = sz[j];
            T gx = T(0.0), gy = T(0.0), gz = T(0.0);

            if (BasicK)
                basic_grad<BasicK>(sed, rv, rd, cap, j, ipw[j], v0, v1, v2, gx, gy, gz);
            else
                block_nbr_grad<FAST, GRADE>(P, CS, perm, sed, rv, rd, cap, j, d, v0, v1, v2, 0, 1,
                                 ipw, grad_stride, gx, gy, gz, sx);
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
                if (vir_site)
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
            block_nbr_grad<FAST>(P, CS, perm, sed, rv, rd, cap, j, sd[j], sx[j], sy[j], sz[j], r, nper,
                                 ipw, grad_stride, gx, gy, gz);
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
                if (vir_site)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            acc[3 + a*3 + b] -= g[a] * v[b];
            }
        }
    }

    if (force) {                       // uniform across the block
        for (int q = 0; q < 3; q++)
            for (int o = 16; o > 0; o >>= 1)
                acc[q] += __shfl_down_sync(0xffffffffu, acc[q], o);
        if ((tid & 31) == 0)
            for (int q = 0; q < 3; q++) atomic_add_f64(red + q, acc[q]);
        if (vir_site) {
            for (int q = 3; q < 12; q++)
                for (int o = 16; o > 0; o >>= 1)
                    acc[q] += __shfl_down_sync(0xffffffffu, acc[q], o);
            if ((tid & 31) == 0)
                for (int q = 3; q < 12; q++) atomic_add_f64(red + q, acc[q]);
        }
        __syncthreads();
        if (tid < 3)
            atomic_add_f64(force + 3*cen + tid, red[tid]);
        else if (tid < 12 && vir_site)
            vir_site[(size_t)s*9 + tid - 3] = red[tid];
    }
    if (GRADE) {
        static_assert(!GRADE || !FAST, "Grading requires the FP64 power derivative");
        __syncthreads();
        const int width = P.Rsize+C+P.alpha_scalar_moments;
        mtpr_grade_row(P, tcen, stn, cnt, cap, sd, sx, rv, mom,
                       B.grade_rows + size_t(s-B.grade_first)*width);
    }
}

// Entry points. Shared: one block per site, all its data in shared memory. Global: a fixed
// grid whose blocks loop over the sites and keep the moments and their derivatives (2*amc
// doubles, most of the shared memory from level 22 on) in slot blockIdx.x of the workspace
// gws, so high levels fit and more blocks share an SM. _lb / _glb cap the registers so that
// MINB blocks of 128 threads fit an SM (a few spills).
#define MTPR_BK_ARGS MtprFlatPot P, ChainSched CS, SiteBatch B, int s0, int n, double* out_energy, \
    double* out_derx, double* out_dery, double* out_derz, double* force, double* vir_site, double* gws
#define MTPR_BK_SHARED_IMPL(T, TAB, LAYOUT, GRADE) \
    extern __shared__ double sh[]; __shared__ int warp_tot[32]; \
    mtpr_block_site<false, T, TAB, LAYOUT, GRADE>(P, CS, B, s0 + blockIdx.x, out_energy, out_derx, out_dery, out_derz, \
                                   force, vir_site, sh, warp_tot, nullptr);
#define MTPR_BK_GLOBAL_IMPL(T, LAYOUT, GRADE) \
    extern __shared__ double sh[]; __shared__ int warp_tot[32]; \
    double* slot = reinterpret_cast<double*>(reinterpret_cast<T*>(gws) + (size_t)blockIdx.x * 2 * P.alpha_moments_count); \
    for (int s = s0 + blockIdx.x; s < s0 + n; s += gridDim.x) { \
        mtpr_block_site<true, T, false, LAYOUT, GRADE>(P, CS, B, s, out_energy, out_derx, out_dery, out_derz, \
                                 force, vir_site, sh, warp_tot, slot); \
        __syncthreads(); \
    }
#define MTPR_BK_SHARED(T, TAB, LAYOUT) MTPR_BK_SHARED_IMPL(T, TAB, LAYOUT, false)
#define MTPR_BK_GLOBAL(T, LAYOUT) MTPR_BK_GLOBAL_IMPL(T, LAYOUT, false)
template <BlockLayout LAYOUT>
__global__ void mtpr_grade_shared(MTPR_BK_ARGS) { MTPR_BK_SHARED_IMPL(double, false, LAYOUT, true) }
template <BlockLayout LAYOUT>
__global__ void mtpr_grade_global(MTPR_BK_ARGS) { MTPR_BK_GLOBAL_IMPL(double, LAYOUT, true) }
template <BlockLayout LAYOUT>
__global__ void mtpr_block_kernel(MTPR_BK_ARGS) { MTPR_BK_SHARED(double, false, LAYOUT) }
template <int MINB, BlockLayout LAYOUT>
__global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lb(MTPR_BK_ARGS) { MTPR_BK_SHARED(double, false, LAYOUT) }
template <BlockLayout LAYOUT>
__global__ void mtpr_block_kernel_g(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(double, LAYOUT) }
template <int MINB, BlockLayout LAYOUT>
__global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_glb(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(double, LAYOUT) }
// FP32 within the site (mtpr_block_site with T = float)
template <BlockLayout LAYOUT>
__global__ void mtpr_block_kernel_f(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, false, LAYOUT) }
template <int MINB, BlockLayout LAYOUT>
__global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lbf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, false, LAYOUT) }
template <BlockLayout LAYOUT>
__global__ void mtpr_block_kernel_gf(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(float, LAYOUT) }
template <int MINB, BlockLayout LAYOUT>
__global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_glbf(MTPR_BK_ARGS) { MTPR_BK_GLOBAL(float, LAYOUT) }
// FP32 with explicit stage-1 power tables (mtpr_block_site with TAB). The tables pay
// at low levels, where the shared variants are the fast ones
template <BlockLayout LAYOUT>
__global__ void mtpr_block_kernel_tf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, true, LAYOUT) }
template <int MINB, BlockLayout LAYOUT>
__global__ void __launch_bounds__(128, MINB) mtpr_block_kernel_lbtf(MTPR_BK_ARGS) { MTPR_BK_SHARED(float, true, LAYOUT) }

// Only explicitly requested models reach these kernels. All normal kernels,
// including the release's fast tiled schedule, stay available to the tuner.
template <class T, int K, bool TAB, BlockLayout LAYOUT>
__global__ void mtpr_basic_kernel(MTPR_BK_ARGS)
{
    extern __shared__ double sh[];
    __shared__ int warp_tot[32];
    mtpr_block_site<false, T, TAB, LAYOUT, false, K>(P, CS, B, s0 + blockIdx.x, out_energy,
        out_derx, out_dery, out_derz, force, vir_site, sh, warp_tot, nullptr);
}

#define BASIC_KERNELS(T, K, TAB) {nullptr, nullptr, mtpr_basic_kernel<T, K, TAB, FAST_ROWS>, \
    mtpr_basic_kernel<T, K, TAB, FAST_TILED_ROWS>, nullptr, nullptr, mtpr_basic_kernel<T, K, TAB, FAST_SPLIT_ROWS>}
static const BkVariant basic_variants[] = {
    {"basic12f",  BASIC_KERNELS(float, 3, false), false, 0, true, false},
    {"basic12tf", BASIC_KERNELS(float, 3, true),  false, 0, true, true},
    {"basic16f",  BASIC_KERNELS(float, 4, false), false, 0, true, false},
    {"basic16tf", BASIC_KERNELS(float, 4, true),  false, 0, true, true},
    {"basic16",   BASIC_KERNELS(double, 4, false),false, 0, false,false},
};
#undef BASIC_KERNELS

//! Block-kernel variants (MLIP_GPU_VARIANT), in the order auto mode times them. None is
//! fastest everywhere (V100/A100/H200, levels 16-26): shared8 wins at level 16, global8 (V100:
//! global6 or global) from level 22. Before tuning, auto mode runs the first one (the original
//! kernel) and global for what it cannot take; calls too small to be timed: see bk_small.
#define BK_ENTRIES(k) {k<ORDINARY_ROWS>, k<TILED_ROWS>, k<FAST_ROWS>, k<FAST_TILED_ROWS>, k<WARP_ROWS>, k<SPLIT_ROWS>, k<FAST_SPLIT_ROWS>}
#define BK_BOUNDED(k, n) {k<n, ORDINARY_ROWS>, k<n, TILED_ROWS>, k<n, FAST_ROWS>, k<n, FAST_TILED_ROWS>, k<n, WARP_ROWS>, k<n, SPLIT_ROWS>, k<n, FAST_SPLIT_ROWS>}
static const BkVariant bk_variants[] = {
    {"shared",      BK_ENTRIES(mtpr_block_kernel),           false, 0, false, false},
    {"shared8",     BK_BOUNDED(mtpr_block_kernel_lb, 8),     false, 8, false, false},
    {"shared6",     BK_BOUNDED(mtpr_block_kernel_lb, 6),     false, 6, false, false},
    {"global",      BK_ENTRIES(mtpr_block_kernel_g),         true,  0, false, false},
    {"global8",     BK_BOUNDED(mtpr_block_kernel_glb, 8),    true,  8, false, false},
    {"global6",     BK_BOUNDED(mtpr_block_kernel_glb, 6),    true,  6, false, false},
    // FP32: the candidates of auto mode with precision=fp32 (mtpr_cuda_upload)
    {"sharedf",     BK_ENTRIES(mtpr_block_kernel_f),         false, 0,  true, false},
    {"shared8f",    BK_BOUNDED(mtpr_block_kernel_lbf, 8),    false, 8,  true, false},
    {"shared12f",   BK_BOUNDED(mtpr_block_kernel_lbf, 12),   false, 12, true, false},
    {"shared16f",   BK_BOUNDED(mtpr_block_kernel_lbf, 16),   false, 16, true, false},
    {"globalf",     BK_ENTRIES(mtpr_block_kernel_gf),        true,  0,  true, false},
    {"global8f",    BK_BOUNDED(mtpr_block_kernel_glbf, 8),   true,  8,  true, false},
    {"global12f",   BK_BOUNDED(mtpr_block_kernel_glbf, 12),  true,  12, true, false},
    {"global16f",   BK_BOUNDED(mtpr_block_kernel_glbf, 16),  true,  16, true, false},
    // FP32 with stage-1 power tables: candidates of auto mode with precision=fp32 too
    {"sharedtf",    BK_ENTRIES(mtpr_block_kernel_tf),        false, 0,  true, true},
    {"shared8tf",   BK_BOUNDED(mtpr_block_kernel_lbtf, 8),   false, 8,  true, true},
    {"shared12tf",  BK_BOUNDED(mtpr_block_kernel_lbtf, 12),  false, 12, true, true},
    {"shared16tf",  BK_BOUNDED(mtpr_block_kernel_lbtf, 16),  false, 16, true, true},
};
#undef BK_ENTRIES
#undef BK_BOUNDED

//! Variants chosen in this process per device, block size and potential (bk_potential_key):
//! LAMMPS re-creates the potential on every run with setup, and later runs reuse the choice
//! instead of tuning again (inside the run).
struct BkChoice { int dev, tpb; unsigned long long key; const BkVariant *cur, *glob; };
static std::vector<BkChoice> bk_choices;
static std::mutex bk_mutex;
static mtpr_dispatch::Cache graph_cache;

//! FNV-1a hash of the potential, including the actual graph. Equal dimensions
//! and coefficients do not imply identical rows, seed order or radial basis.
static unsigned long long bk_potential_key(const MtprFlatPot& Ph, int coeff_count)
{
    unsigned long long h = 14695981039346656037ull;
    auto add = [&h](const void* p, size_t n) {
        for (size_t i = 0; i < n; i++) { h ^= static_cast<const unsigned char*>(p)[i]; h *= 1099511628211ull; }
    };
    const int dims[] = {Ph.K, Ph.R, Ph.C, Ph.Rsize, Ph.aib_count, Ph.ait_count, Ph.alpha_moments_count,
                        Ph.alpha_scalar_moments, Ph.max_aib_pow, Ph.repuls};
    const double radial[] = {Ph.scaling, Ph.rb_min, Ph.rb_max, Ph.rb_scaling};
    add(dims, sizeof(dims));
    add(radial, sizeof(radial));
    add(Ph.aib, 4 * sizeof(int) * Ph.aib_count);
    add(Ph.ait, 4 * sizeof(int) * Ph.ait_count);
    add(Ph.amm, sizeof(int) * Ph.alpha_scalar_moments);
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

static void bind_chain(ChainSched& c, int* d, const int off[8])
{
    c.f_ent = reinterpret_cast<const unsigned long long*>(d + off[0]);
    c.b_ent = reinterpret_cast<const unsigned long long*>(d + off[1]);
    c.f_lvl = d + off[2]; c.f_tgt = d + off[3]; c.f_es = d + off[4];
    c.b_lvl = d + off[5]; c.b_tgt = d + off[6]; c.b_es = d + off[7];
}

void ChainUpload::finish(ChainSched& c, int*& device)
{
    if (data.empty()) return;
    const size_t bytes = sizeof(int) * data.size();
    if (!device) CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaMemcpy(device, data.data(), bytes, cudaMemcpyHostToDevice));
    if (c.pieces) c.poly = device + poly_offset;
    if (c.trace.levels) c.trace.ids = device + trace_offset;
    bind_chain(c, device, offsets);
    std::vector<int>().swap(data);
}

MtprCudaPot* mtpr_cuda_upload(const MtprFlatPot& Ph, bool fp32, bool sampling)
{
    std::unique_ptr<MtprCudaPot, void (*)(MtprCudaPot*)> owner(new MtprCudaPot(), mtpr_cuda_free);
    MtprCudaPot* P = owner.get();
    CUDA_CHECK(cudaGetDevice(&P->device));
    P->sampling = sampling;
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

    int dev = 0, cc_major = 0, cc_minor = 0, optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
    // The precision is the caller's (fp32); MLIP_GPU_VARIANT picks a variant of that precision. For
    // tests, an FP32 variant named there (or autof) also switches an FP64 caller to FP32.
    const char* vv = std::getenv("MLIP_GPU_VARIANT");
    std::string want = vv ? vv : "auto";
    const char* fast = std::getenv("MLIP_GPU_INFER_FAST");
    for (const BkVariant& v : basic_variants) {
        if (want != v.name) continue;
        const bool level12 = want == "basic12f" || want == "basic12tf";
        if (!sampling && cc_major >= 8 && (!fast || std::atoi(fast) == 1) &&
            fp32 == v.f32 && (level12 ? matches_basic<3>(Ph) : matches_basic<4>(Ph))) {
            P->bk.push_back(BkCand{&v});
        } else {
            std::fprintf(stderr, "mtpr_cuda: %s requires the canonical %s basic layout, sm_80+ "
                         "and fast inference without grading, using auto\n", v.name, v.f32 ? "FP32" : "FP64");
            want = "auto";
        }
    }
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

    if (sampling && P->f32)
        throw MtprCudaError("active grading requires an FP64 GPU variant");
    const char* sc = std::getenv("MLIP_GPU_SERIAL_CHAIN");
    bool tile = P->f32 && cc_major >= 8 && Ph.ait_count >= 4096;
    if (!P->f32 && Ph.ait_count >= 32768 && (cc_major == 8 || cc_major == 9)) {
        if (cc_minor == 0) tile = true;
        if (cc_major == 8 && cc_minor == 9) P->chain_sort = 1;
    }
    // The fast arithmetic is the default on sm_80+. MLIP_GPU_INFER_FAST=0
    // keeps the original arithmetic ("plain"); FP32 can then still try the
    // plain trials below. MLIP_GPU_GRAPH=0 also restores the release blocks.
    const bool want_fast = !fast || std::atoi(fast) == 1;
    P->fast = !sampling && cc_major >= 8 && want_fast;
    if (P->fast && Ph.ait_count >= 32768) tile = true;
    if (const char* so = std::getenv("MLIP_GPU_CHAIN_SORT")) P->chain_sort = std::atoi(so) != 0;
    if (const char* ti = std::getenv("MLIP_GPU_CHAIN_TILE")) tile = std::atoi(ti) != 0;
    const char* graph = std::getenv("MLIP_GPU_GRAPH");
    const bool hybrid = graph && std::atoi(graph) == 1 && !sampling && !Ph.repuls;
    // Only offer paths in the requested arithmetic mode. Fast tiled kernels
    // already use warp reductions. Explicit kernel/layout overrides take priority.
    const bool automatic = (!graph || std::strcmp(graph, "auto") == 0) &&
        !sampling && cc_major >= 8 && P->bk_auto &&
        (!vv || std::strcmp(vv, "auto") == 0 || std::strcmp(vv, "autof") == 0) &&
        !Ph.repuls && !P->force_site_kernel && !P->tpb_env && !sc &&
        !std::getenv("MLIP_GPU_CHAIN_SORT") && !std::getenv("MLIP_GPU_CHAIN_TILE") &&
        !std::getenv("MLIP_GPU_SPLIT3") && !std::getenv("MLIP_GPU_TAB_CAP");
    if (hybrid) P->chain_sort = 1;
    if (P->chain_sort == 0) tile = false;
    MtprHornerPlan plan;
    const bool ampere = cc_major == 8 && cc_minor == 0;
    const bool ada = cc_major == 8 && cc_minor == 9;
    const bool horner = P->fast && plan.build(Ph);
    if (Ph.ait_count > 0 && !(sc && std::atoi(sc) != 0))
        for (int extra = 0; extra < 2; extra++) {
            ChainUpload upload;
            auto& cbuf = upload.data;
            auto& coff = upload.offsets;
            ChainSched& c = extra ? P->chain_sorted : P->chain;
            const bool by_length = extra || P->chain_sort == 1;
            if (tile && !build_chain_sched(Ph, true, true, cbuf, coff, c, P->fast || hybrid)) tile = false;
            if (!tile && !build_chain_sched(Ph, by_length, false, cbuf, coff, c, P->fast)) break;
            // The 64-term split applies only to contiguous rows. Splitting
            // interleaved rows across a warp would stride through 16 rows.
            if ((hybrid || (automatic && P->fast && extra)) && c.parallel_seeds && !tile) {
                // Add one split per level after the nlev_b+1 level offsets.
                // Keep the release launch descriptor and its default kernels intact.
                std::vector<int> splits;
                int long_rows = 0;
                for (int L = 0; L < c.nlev_b; ++L) {
                    int t = cbuf[coff[5] + L];
                    const int end = cbuf[coff[5] + L + 1];
                    while (t < end && cbuf[coff[7]+t+1] - cbuf[coff[7]+t] >= 64) ++t;
                    long_rows += t - cbuf[coff[5] + L];
                    splits.push_back(t);
                }
                // Few long rows leave most warps idle. The canonical L12
                // polynomial can win independently of the reverse sums.
                P->graph_basic12 = automatic && P->f32 && matches_basic<3>(Ph);
                P->basic12_64 = P->graph_basic12 && cc_major == 9 && cc_minor == 0;
                P->basic12_max_sites = mtpr_dispatch::basic12_max_sites(10*cc_major + cc_minor);
                P->graph_auto = automatic && (long_rows >= 8 || P->graph_basic12);
                if (hybrid || P->graph_auto) {
                    cbuf.insert(cbuf.begin() + coff[6], splits.begin(), splits.end());
                    coff[6] += c.nlev_b;
                    coff[7] += c.nlev_b;
                }
            }
            upload.poly_offset = cbuf.size();
            if (horner) {
                // Lanes sharing a neighbor make similar numbers of trips
                // through the two Horner loops when t and h agree.
                c.pieces = int(plan.channel.size());
                for (int p = 0; p < c.pieces; ++p) cbuf.push_back(int(plan.descriptor(p)));
                std::stable_sort(cbuf.begin() + upload.poly_offset, cbuf.end(), [](unsigned a, unsigned b) {
                    return (a >> 24) > (b >> 24);
                });
                cbuf.insert(cbuf.end(), plan.order.begin(), plan.order.end());
            }
            // On small bases the per-degree barriers cost more than the saved sums.
            const bool trace = horner && Ph.aib_count >= (P->f32 ? 256 : 128);
            if (trace) upload.trace_offset = plan.append_traces(Ph, cbuf, c.trace);
            // On sm_80 the extra L12 schedule shifted the output buffer
            // and cost 5% on 990C even with identical kernel launches.
            if (extra && ampere && P->graph_basic12)
                P->pending_sorted = std::move(upload);
            else
                upload.finish(c, extra ? P->d_chain_sorted : P->d_chain);
            if (tile || P->chain_sort >= 0) break;  // only automatic row order needs both
        }

    // Block size tuned with a level-16 MTP in LAMMPS: Kepler (16 blocks/SM cap) prefers
    // larger blocks (K40: 160 is 1.8x faster than 64), Ampere 128 (A100: ~7% over 64).
    if (!P->tpb_env) P->tpb = cc_major < 6 ? 160 : 128;
    // Measured on large graphs with the opt-in warp sweeps. More
    // warps cooperate on each site's long rows. For the smaller of these
    // graphs, shared angular tables also pay off with global moments.
    const bool tiled = P->chain.stride == ChainSched::tile_width;
    // Plain FP32 can use warp sums without the normalized powers/Horner.
    // Larger graphs (TaVCrW L28) exceeded the per-site
    // virial tolerance on later frames even after passing calibration.
    if (automatic && !P->fast && P->f32 && tiled && P->chain.parallel_seeds &&
        Ph.ait_count <= 65536 && Ph.alpha_moments_count <= 8192) {
        P->graph_auto = P->plain_warp = true;
        P->warp_max_sites = mtpr_dispatch::warp_max_sites(10*cc_major + cc_minor, Ph.ait_count);
    }
    // At L16 the first few whole-frame timings can leave a non-table
    // variant ahead even when power tables win on resident chunks. Keep
    // native row order and arithmetic for this second measurement.
    if (automatic && !P->graph_auto && P->fast && P->f32 && P->chain.stride == 1 &&
        P->chain.parallel_seeds && matches_basic<4>(Ph))
        P->graph_auto = P->retry_tables = true;
    // Keep the entire release sweep at its original block size. Once it
    // finishes, time a larger block on the same tiled schedule. Up to L26
    // the block size changed plain FP32 results only by rounding. Its
    // warp sums stay a candidate.
    const bool plain = !P->fast && P->f32;
    if (automatic && (P->fast || plain) && tiled && P->chain.parallel_seeds) {
        const int sm = 10*cc_major + cc_minor;
        auto trial = [&](bool small) {
            return mtpr_dispatch::tiled_trial(sm, P->f32, Ph.ait_count, Ph.alpha_moments_count, small);
        };
        P->tiled_trial = P->fast ? trial(true) : mtpr_dispatch::plain_trial(sm, Ph.ait_count, Ph.alpha_moments_count);
        if (P->tiled_trial != mtpr_dispatch::Release) {
            P->graph_auto = true;
            P->small_tiled_only = P->fast && trial(false) == mtpr_dispatch::Release;
            P->tiled_max_sites = mtpr_dispatch::tiled_max_sites(sm, P->f32, plain, Ph.ait_count);
        }
    }
    // FP64 reciprocal powers are expensive. On Ampere, favor occupancy
    // on large graphs. The tiled fast kernel can use a separate buffer.
    P->fp64_tab = !P->f32 && (ampere || ada) && (P->fast ? !tiled : (ada || Ph.ait_count < 65536));
    if (P->fast && tiled && (ampere || ada)) {
        const int n = Ph.ait_count;
        P->global_tab = !P->f32 || (n >= 32768 && n < (ada ? 131072 : 65536));
        if (P->bk_auto && !P->tpb_env) {
            if (P->f32 && ada && n >= 12288) P->tpb = n < 65536 ? 384 : 448;
            if (P->f32 && ampere && n >= 32768) P->tpb = n < 131072 ? 384 : 1024;
            if (!P->f32 && ampere && n >= 32768) P->tpb = 768;
        }
    }
    // Several threads per neighbor in stage 3: K (8 neighbors) 1.2-1.4x on A100 / H200 / K40 and
    // 5-19 % for 30-60 neighbors, but on a V100 between +8 % and -6 % with no gain for K.
    if (P->split3 < 0) P->split3 = cc_major != 6 && cc_major != 7;
    // the register caps are sized for (and cannot launch more than) 128 threads per block
    if (P->bk_auto && (P->tpb != 128 || sampling))
        P->bk.erase(std::remove_if(P->bk.begin(), P->bk.end(), [](const BkCand& c) { return c.v->minb != 0; }),
                    P->bk.end());
    // Static + dynamic shared memory must fit the opt-in limit. A kernel's dynamic limit
    // (default 48 KB minus its static part, warp_tot) is a per-device setting shared by all
    // potentials, so raise it once to the device maximum: every potential on the device sets
    // the same value, and none can lower it under another.
    int max_tpb = 1024;
    const bool split_rows = hybrid && P->chain.stride == 1 && P->chain.parallel_seeds;
    BlockLayout layout = P->fast ? FAST_ROWS : ORDINARY_ROWS;
    if (tiled) layout = P->fast ? FAST_TILED_ROWS : (hybrid ? WARP_ROWS : TILED_ROWS);
    else if (split_rows) layout = P->fast ? FAST_SPLIT_ROWS : SPLIT_ROWS;
    for (BkCand& c : P->bk) {
        c.fn = c.v->fn[layout];
        cudaFuncAttributes fa;
        CUDA_CHECK(cudaFuncGetAttributes(&fa, c.fn));
        c.max_shmem = optin - (int)fa.sharedSizeBytes;
        if (c.max_shmem > fa.maxDynamicSharedSizeBytes)
            CUDA_CHECK(cudaFuncSetAttribute(c.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, c.max_shmem));
        max_tpb = std::min(max_tpb, fa.maxThreadsPerBlock);
        if (sampling) {
            c.grade_fn = c.v->wsg ? (tiled ? mtpr_grade_global<TILED_ROWS> : mtpr_grade_global<ORDINARY_ROWS>)
                                  : (tiled ? mtpr_grade_shared<TILED_ROWS> : mtpr_grade_shared<ORDINARY_ROWS>);
            CUDA_CHECK(cudaFuncGetAttributes(&fa, c.grade_fn));
            c.max_shmem = std::min(c.max_shmem, optin - (int)fa.sharedSizeBytes);
            if (c.max_shmem > fa.maxDynamicSharedSizeBytes)
                CUDA_CHECK(cudaFuncSetAttribute(c.grade_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, c.max_shmem));
            max_tpb = std::min(max_tpb, fa.maxThreadsPerBlock);
        }
        // Report the same kernel that the occupancy calculation below uses.
        c.regs = fa.numRegs;
        c.local = (int)fa.localSizeBytes;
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
                                            c.v->tab ? 128 : 0, P->fast, sampling);
        if (sh <= (size_t)c.max_shmem)
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&c.nb, sampling ? c.grade_fn : c.fn, P->tpb, sh));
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
    P->graph_optin = optin;
    const char* earlier = nullptr;
    if (P->bk_tuning) {
        P->bk_dev = dev;
        P->bk_key = bk_potential_key(Ph, coeff_count) ^ (unsigned)P->chain.stride ^ (P->fast ? 32u : 0u) ^ (sampling ? 64u : 0u);
        if (split_rows || layout == WARP_ROWS) P->bk_key ^= 128u;
        std::lock_guard<std::mutex> guard(bk_mutex);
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
    if (hybrid && (split_rows || tiled))
        std::fprintf(stderr, "mtpr_cuda: cooperative graph, %s\n",
                     split_rows ? "64-term threshold" : "native tiled warp sweeps");
    if (P->fast)
        std::fprintf(stderr, "mtpr_cuda: normalized powers%s%s, %d threads per block%s\n",
                     tiled ? ", warp backward and forward" : "",
                     P->chain.pieces ? ", Horner derivatives" : "", P->tpb,
                     P->global_tab ? ", global variant can use shared power tables" : "");
    const char* order = "auto";
    if (!P->chain.stride) order = "serial";
    else if (P->chain.stride == ChainSched::tile_width || P->chain_sort == 1) order = "longest first";
    else if (P->chain_sort == 0) order = "moment";
    std::fprintf(stderr, "mtpr_cuda: block kernel %s:%s; workspace %.0f MB%s%s, chain stride %d, order %s\n",
                 !P->bk_auto ? "forced" : P->f32 ? "auto (FP32)" : "auto",
                 line.c_str(), P->gws.cap / 1048576.0, earlier ? "; chosen earlier in this process: " : "",
                 earlier ? earlier : "", P->chain.stride, order);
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
                       &P->grade_rows, &P->grade_inverse, &P->grade_sums, &P->grade_result,
                       &P->seders, &P->nbr, &P->d_in, &P->d_out, &P->vir_site, &P->gws,
                       &P->d_bins, &P->d_neighbors };
    for (DevBuf* b : bufs) b->release();
    P->h_in.release(); P->h_out.release();
    delete P;
    if (previous >= 0) cudaSetDevice(previous);
}

//! Pure launch sizing shared by live calls and same-frame calibration.
static bool block_fits(const MtprCudaPot* P, const BkCand* c, int max_cnt, bool raw_lists,
                       size_t* shmem, int* tcap)
{
    *tcap = 0;
    const size_t vsize = c->v->f32 ? sizeof(float) : sizeof(double);
    const bool optional = P->fp64_tab || (P->global_tab && c->v->wsg);
    const bool tables = optional || c->v->tab;
    if (tables)
        *tcap = raw_lists && P->tab_kmax > 0 ? std::min(max_cnt, P->tab_kmax + std::max(8, P->tab_kmax / 8))
                                             : max_cnt;
    if (tables && P->tab_cap_env > 0) *tcap = std::min(max_cnt, P->tab_cap_env);
    const bool grade = P->grade.result != nullptr;
    *shmem = block_shmem_bytes(P->Pd, max_cnt, c->v->wsg, vsize, *tcap, P->fast, grade);
    if (*shmem <= (size_t)c->max_shmem) return true;
    *tcap = 0;
    if (optional) {
        // Drop just the tables on overflow. A shared moment workspace
        // still needs both arrays even when the table capacity is zero.
        *shmem = block_shmem_bytes(P->Pd, max_cnt, c->v->wsg, vsize, 0, P->fast, grade);
        if (*shmem <= (size_t)c->max_shmem) return true;
    }
    return false;
}

//! Block-kernel variant for sites with these CSR offsets (off[0..n]), setting *shmem, or
//! nullptr if none can run them (thread-per-site path). A neighborhood too large for the
//! current shared variant goes to the global fallback (auto mode only), and the shared one is
//! no longer timed.
//! *tcap: the size of the power tables of a table variant (0 otherwise): the largest list, or with
//! raw lists (filtered on the device) the largest kept count of the last batch plus a margin.
static const BkCand* pick_block_kernel(MtprCudaPot* P, const int* off, int n, size_t* shmem, int* tcap,
                                       bool raw_lists = false, const BkCand* selected = nullptr)
{
    *tcap = 0;
    if (P->force_site_kernel) return nullptr;
    int max_cnt = 0;
    for (int s = 0; s < n; s++) max_cnt = std::max(max_cnt, off[s + 1] - off[s]);
    if (selected && block_fits(P, selected, max_cnt, raw_lists, shmem, tcap)) return selected;
    BkCand* c = &P->bk[P->bk_cur];
    if (block_fits(P, c, max_cnt, raw_lists, shmem, tcap)) return c;
    const size_t vsize = c->v->f32 ? sizeof(float) : sizeof(double);
    const bool grade = P->grade.result != nullptr;
    c->fits = false;
    if (c->v->wsg || P->bk_glob < 0) return nullptr;
    c = &P->bk[P->bk_glob];
    *shmem = block_shmem_bytes(P->Pd, max_cnt, true, vsize, 0, P->fast, grade);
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
    const BkFn kernel = B.grade_rows ? c->grade_fn : c->fn;
    const int tiled = mtpr_dispatch::tiled_threads(c->path);
    const int threads = tiled ? tiled : c->path == mtpr_dispatch::Basic12Table64 ? 64 : P->tpb;
    const ChainSched& chain = (c->path == mtpr_dispatch::Release || tiled || mtpr_dispatch::native_table(c->path))
                              ? *P->chain_cur :
                              P->fast ? P->chain_sorted : P->graph_warp;
    kernel<<<c->v->wsg ? std::min(n, c->G) : n, threads, shmem, st>>>(P->Pd, chain, B, s0, n,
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
    {
        std::lock_guard<std::mutex> guard(bk_mutex);
        if (bk_choices.size() == 128) bk_choices.erase(bk_choices.begin());
        bk_choices.push_back({P->bk_dev, P->tpb, P->bk_key, P->bk[best].v, glob >= 0 ? P->bk[glob].v : nullptr});
    }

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
    P->chain_cur = sorted && P->chain_sorted.stride ? &P->chain_sorted : &P->chain;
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
    P->pending_sorted.finish(P->chain_sorted, P->d_chain_sorted);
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
                            const double lattice[9], double filter_cutoff, bool keep_list,
                            double build_cutoff_sq, bool forces_only, const MtprCudaGrade* grade)
{
    P->grade = grade ? *grade : MtprCudaGrade{};
    if (grade && nsites > 0) {
        if (!P->sampling) throw MtprCudaError("CUDA potential not initialized for grading");
        const int width = P->Pd.Rsize + P->Pd.C + P->Pd.alpha_scalar_moments;
        // The inverse belongs to an immutable sampler and is uploaded once.
        if (grade->inverse && !P->grade_inverse.p) {
            const size_t size = size_t(width)*width;
            CUDA_CHECK(cudaMemcpy(P->grade_inverse.get<double>(size), grade->inverse,
                                  size*sizeof(double), cudaMemcpyHostToDevice));
        }
        // Each stream recycles its own row tile as soon as the projection
        // or sum finishes. Bound dense temporary rows to 32 MiB per stream.
        P->grade_tile = std::min(nsites, std::max(1, (4<<20)/width));
        P->grade_rows.get<double>(size_t(MtprCudaPot::NKS)*P->grade_tile*width);
        P->grade_result.get<double>((grade->inverse ? size_t(nsites) : 0) + (grade->energy ? width : 0));
        if (grade->energy) {
            P->grade_groups = std::min(64, 4*((nsites-1)/128+1));
            P->grade_sums.get<double>(size_t(MtprCudaPot::NKS)*P->grade_groups*width);
        }
    }
    bk_call_begin(P, nsites);
    P->trial = nullptr;
    P->selected = nullptr;
    SlabLayout& L = P->L;
    // same sizes and list kind as the batch that left its list in the buffers
    P->list_kept = keep_list && P->list_valid && L.nsites == nsites && L.total == total_nbrs &&
                   L.natoms == natoms && (P->cutoff > 0.0) == (filter_cutoff > 0.0) &&
                   P->build_cutoff_sq == build_cutoff_sq;
    P->forces_only = forces_only;
    P->build_cutoff_sq = build_cutoff_sq;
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
    P->pending_sorted.finish(P->chain_sorted, P->d_chain_sorted);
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

static SiteBatch position_batch(const MtprCudaPot* P, int tcap)
{
    const SlabLayout& L = P->L;
    void* d_in = P->d_in.p;
    void* d_out = P->d_out.p;
    SiteBatch B;
    B.split3 = P->split3;
    B.coeffs_f = P->d_coeffs_f;
    B.tcap = tcap;
    B.kmax = at<int>(d_out, L.kmax);
    B.off = at<int>(d_in, L.off);
    B.center = at<int>(d_in, L.center);
    B.nbr = P->build_cutoff_sq > 0.0 ? static_cast<int*>(P->d_neighbors.p) : at<int>(d_in, L.nbr);
    B.shift = P->cutoff > 0.0 ? nullptr : at<int>(d_in, L.shift);
    B.atype = at<int>(d_in, L.atype);
    B.pos = at<double>(d_in, L.pos);
    std::memcpy(B.lat, P->lat, sizeof(B.lat));
    B.cutoff = P->cutoff;
    return B;
}

static bool graph_resource(cudaError_t status)
{
    if (status == cudaSuccess) return true;
    // A failed opt-in or event allocation must not disable CUDA inference.
    // Unrelated asynchronous errors still follow the normal CUDA error path.
    if (status != cudaErrorInvalidValue && status != cudaErrorInvalidDeviceFunction &&
        status != cudaErrorMemoryAllocation && status != cudaErrorNotSupported)
        CUDA_CHECK(status);
    const cudaError_t pending = cudaGetLastError();
    if (pending != status) CUDA_CHECK(pending);
    return false;
}

// Tiled FP32 with the original radial arithmetic requires another encoding
// of the rows. Build it only after repeated calls or a positive cache hit.
// The device copy is immutable. No caller-owned pointers survive upload.
static bool graph_warp_schedule(MtprCudaPot* P)
{
    if (P->graph_warp.stride) return true;
    if (P->chain.stride != ChainSched::tile_width || P->d_chain_sorted) return false;
    try {
        MtprFlatPot ph = P->Pd;
        std::vector<int> terms(4*ph.ait_count), seeds(ph.alpha_scalar_moments), buf;
        CUDA_CHECK(cudaMemcpy(terms.data(), P->d_ait, terms.size()*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(seeds.data(), P->d_amm, seeds.size()*sizeof(int), cudaMemcpyDeviceToHost));
        ph.ait = terms.data();
        ph.amm = seeds.data();
        ChainSched c;
        int off[8];
        if (!build_chain_sched(ph, true, true, buf, off, c, true) || !c.parallel_seeds) return false;
        const size_t bytes = buf.size()*sizeof(int);
        if (!graph_resource(cudaMalloc(&P->d_chain_sorted, bytes))) return false;
        CUDA_CHECK(cudaMemcpy(P->d_chain_sorted, buf.data(), bytes, cudaMemcpyHostToDevice));
        bind_chain(c, P->d_chain_sorted, off);
        P->graph_warp = c;
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

// Keep the release workspace, register cap and block size for the graph.
// Both basic variants use shared memory and need no global workspace.
static bool graph_candidate(MtprCudaPot* P, mtpr_dispatch::Path path, BkCand& out)
{
    using namespace mtpr_dispatch;
    if (const int threads = tiled_threads(path)) {
        if (path != P->tiled_trial) return false;
        // Never exceed a register-capped variant's 128-thread launch
        // bound. Only use global scratch if the release already uses it.
        const bool global = path == Global512 || path == Global384;
        if (global && !P->bk[P->bk_cur].v->wsg) return false;
        // Plain FP32 kernels with power tables ran 1.4 to 2.1 times as
        // fast as those without at 256 and 512 threads on H200. The fast
        // arithmetic, and any table kernel that cannot launch, use the other.
        for (const bool tab : {!P->fast, false}) {
            for (const auto& c : P->bk) {
                if (c.v->wsg != global || c.v->minb || c.v->tab != tab || !c.fits) continue;
                cudaFuncAttributes fa;
                int blocks = 0;
                const size_t sh = global ? block_shmem_bytes(P->Pd, 128, true, sizeof(double), 0, true, false) : 0;
                if (!graph_resource(cudaFuncGetAttributes(&fa, c.fn)) ||
                    threads > fa.maxThreadsPerBlock ||
                    !graph_resource(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, c.fn, threads, sh)) ||
                    !blocks) break;
                out = c;
                out.path = path;
                // G slots belong to each compute stream. Keep the existing
                // allocation and use at most one slot per resident block.
                if (global) out.G = std::min(c.G, P->bk_nsm * blocks);
                return true;
            }
            if (!tab) break;
        }
        return false;
    }
    if (native_table(path)) {
        if (!P->retry_tables) return false;
        const int minb = path == Shared8Table ? 8 : 0;
        for (const auto& candidate : P->bk) {
            if (candidate.v->tab && candidate.v->minb == minb && candidate.fits) {
                out = candidate;
                out.path = path;
                return true;
            }
        }
        return false;
    }
    if (path == Graph) {
        if (!P->fast && !graph_warp_schedule(P)) return false;
        out = P->bk[P->bk_cur];
    } else {
        if (!P->graph_basic12 || (path != Basic12 && path != Basic12Table &&
                                  !(path == Basic12Table64 && P->basic12_64))) return false;
        out = BkCand{&basic_variants[path == Basic12 ? 0 : 1]};
    }
    out.fn = out.v->fn[P->fast ? FAST_SPLIT_ROWS : WARP_ROWS];
    out.path = path;
    cudaFuncAttributes fa;
    if (!graph_resource(cudaFuncGetAttributes(&fa, out.fn))) return false;
    if (fa.maxThreadsPerBlock < (path == Basic12Table64 ? 64 : P->tpb)) return false;
    out.max_shmem = P->graph_optin - (int)fa.sharedSizeBytes;
    if (out.max_shmem <= 0) return false;
    if (out.max_shmem > fa.maxDynamicSharedSizeBytes &&
        !graph_resource(cudaFuncSetAttribute(out.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, out.max_shmem)))
        return false;
    return true;
}

// Called once per batch, after the first chunk's CSR offsets become available
// (also true for lists built on the GPU). Do not disturb release tuning.
static void graph_begin(MtprCudaPot* P, const int* off, int first)
{
    using namespace mtpr_dispatch;
    const int ns = P->L.nsites;
    // A100 still benefits at 108 sites/chunk for L20, and H200 tiled
    // kernels at 115 to 128 sites/chunk. Avoid very small samples.
    if ((P->bk_tuning && ns >= P->bk_min_sites) || P->bk_t0 ||
        first < minimum_sample(P->bk_nsm, P->tiled_trial) ||
        !P->bk[P->bk_cur].fits || P->grade.result) return;
    const BkVariant* base = P->bk[P->bk_cur].v;
    if (P->retry_tables && (ns < P->bk_min_sites || base->tab || base->wsg)) return;
    // Where the warp sums have a cap, they are the only candidate.
    if ((P->small_tiled_only && ns >= P->bk_min_sites) || (ns > P->tiled_max_sites && !P->plain_warp) ||
        ns > P->warp_max_sites || (P->graph_basic12 && ns > P->basic12_max_sites))
        return;
    const int avg = (off[first] - off[0]) / first;
    const Key key{P->bk_key, P->device, P->tpb, P->bk_cur, (ns-1)/256, (first-1)/64,
                  int((avg+16LL)/32),
                  P->f32, P->cutoff > 0.0, P->build_cutoff_sq > 0.0, P->forces_only,
                  P->chain_cur == &P->chain_sorted};
    GraphChoice& slot = P->graph_choice[key.device_list ? 2 : key.raw ? 1 : 0][P->forces_only];
    const unsigned revision = graph_cache.revision();
    if (slot.revision != revision || !(slot.key == key)) {
        slot = GraphChoice{};
        slot.key = key;
        slot.revision = revision;
        Path path;
        bool first = false;
        if (graph_cache.find(key, path, &first)) {
            if (path != Release && !graph_candidate(P, path, slot.winner)) slot.winner = BkCand{};
            slot.ready = true;
            // Workloads near a bucket boundary switch keys often. Name each
            // decision once per process.
            if (first)
                std::fprintf(stderr, "mtpr_cuda: adaptive %s cached, %s, %d sites, %s\n",
                             name(slot.winner.path), P->bk[P->bk_cur].v->name, ns,
                             P->forces_only ? "forces" : "full");
        }
    }
    if (slot.ready) {
        if (slot.winner.path != Release) P->selected = &slot.winner;
    } else if (++slot.seen >= 8) {
        slot.sample = std::min(first, 2048);
        P->trial = &slot;
    }
}

struct GraphTimer {
    cudaEvent_t start = nullptr, stop = nullptr;
    ~GraphTimer() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

// Replay a bounded prefix of one real chunk, only after all streams have
// joined and the unmodified production result is in h_out. Neither the input
// nor the cached neighbor list is touched. d_out and vir_site are scratch
// until the next submit, which clears the forces and kmax as usual.
static void graph_measure(MtprCudaPot* P, GraphChoice& slot)
{
    using namespace mtpr_dispatch;
    const double t0 = wall_seconds();
    const SlabLayout& L = P->L;
    const int n = slot.sample;
    const int* off = at<int>(P->h_in.p, L.off);
    int max_cnt = 0;
    for (int i = 0; i < n; ++i) max_cnt = std::max(max_cnt, off[i+1] - off[i]);
    struct Probe {
        BkCand kernel;
        size_t shmem;
        int tcap;
        Times time{};
    } probes[4];
    int count = 0;
    auto add = [&](Path path) {
        Probe& p = probes[count];
        if (path == Release) p.kernel = P->bk[P->bk_cur];
        else if (!graph_candidate(P, path, p.kernel)) return false;
        if (!block_fits(P, &p.kernel, max_cnt, P->cutoff > 0.0, &p.shmem, &p.tcap)) return false;
        ++count;
        return true;
    };
    // Setup or resource failures leave this model on the release path.
    // Only successful calibration results are shared with other instances.
    slot.ready = true;
    if (!add(Release)) return;
    if (P->tiled_trial != Release) {
        if (L.nsites <= P->tiled_max_sites) add(P->tiled_trial);
        // Plain FP32 warp sums keep their own minimum sample.
        if (P->plain_warp && n >= P->bk_nsm) add(Graph);
    } else if (P->retry_tables) {
        add(SharedTable);
        add(Shared8Table);
    } else if (P->graph_basic12) {
        add(Basic12);
        add(Basic12Table);
        if (P->basic12_64) add(Basic12Table64);
    } else add(Graph);
    if (count < 2) return;

    cudaStream_t st = P->ks[0];
    GraphTimer timer;
    if (!graph_resource(cudaEventCreate(&timer.start)) ||
        !graph_resource(cudaEventCreate(&timer.stop))) return;
    double* site = at<double>(P->d_out.p, L.site_e);
    double* force = at<double>(P->d_out.p, L.force);
    double* vir = static_cast<double*>(P->vir_site.p);
    auto replay = [&](const Probe& p, bool check) {
        const SiteBatch B = position_batch(P, p.tcap);
        const bool full = check || !P->forces_only;
        CUDA_CHECK(cudaMemsetAsync(force, 0, (3 * size_t(L.natoms) + 1) * sizeof(double), st));
        if (!check) CUDA_CHECK(cudaEventRecord(timer.start, st));
        launch_block_kernel(P, &p.kernel, st, p.shmem, B, 0, n, 0, full ? site : nullptr,
                            nullptr, nullptr, nullptr, force, full ? vir : nullptr);
        CUDA_CHECK(cudaGetLastError());
        float ms = 0;
        if (!check) {
            CUDA_CHECK(cudaEventRecord(timer.stop, st));
            CUDA_CHECK(cudaEventSynchronize(timer.stop));
            CUDA_CHECK(cudaEventElapsedTime(&ms, timer.start, timer.stop));
        } else CUDA_CHECK(cudaStreamSynchronize(st));
        return ms;
    };

    // Validate all energies and virials in the replay and bound the host
    // transfer of the scattered forces for very large (or ghost-heavy) cells.
    const int nf = 3 * std::min(8192, L.natoms);
    std::vector<double> ref(10*n+nf), test(ref.size());
    for (int i = 0; i < count; ++i) {
        replay(probes[i], true);
        double* out = i ? test.data() : ref.data();
        CUDA_CHECK(cudaMemcpy(out, site, n*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out+n, vir, 9*n*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out+10*n, force, nf*sizeof(double), cudaMemcpyDeviceToHost));
        size_t bad = 0;
        if (i && !agrees(ref.data(), out, ref.size(), P->f32, &bad)) {
            // Never reuse a previous force-only win after a failure on a
            // different frame or output type, even after LAMMPS setup.
            P->graph_auto = false;
            graph_cache.reject(slot.key);
            const char* field = bad < size_t(n) ? "energy" : bad < size_t(10*n) ? "virial" : "force";
            std::fprintf(stderr, "mtpr_cuda: adaptive validation failed for %s, %s %.12g vs %.12g, "
                         "keeping release for this model\n", name(probes[i].kernel.path), field,
                         ref[bad], out[bad]);
            return;
        }
    }
    // Rotate the order so one implementation does not always go first.
    for (int r = 0; r < int(probes[0].time.size()); ++r)
        for (int j = 0; j < count; ++j) {
            Probe& p = probes[(r+j)%count];
            p.time[r] = replay(p, false);
        }
    int best = 0;
    std::string line;
    for (int i = 0; i < count; ++i) {
        const Probe& p = probes[i];
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %s=%.3f", name(p.kernel.path), 1000*median(p.time));
        line += buf;
        if (i && wins(probes[0].time, p.time) && median(p.time) < median(probes[best].time)) best = i;
    }
    slot.winner = probes[best].kernel;
    graph_cache.save(slot.key, slot.winner.path);
    std::fprintf(stderr, "mtpr_cuda: adaptive %s chosen, %s, %d sites, %s, %d sampled, median us:%s, %.3f ms tuning\n",
                 name(slot.winner.path), probes[0].kernel.v->name, L.nsites, P->forces_only ? "forces" : "full",
                 n, line.c_str(), 1000*(wall_seconds()-t0));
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
    if (b == 0 && P->graph_auto) graph_begin(P, off, e);
    const BkCand* c = pick_block_kernel(P, off + b, e - b, &shmem, &tcap, P->cutoff > 0.0, P->selected);
    if (!c) {
        if (P->grade.result)
            throw MtprCudaError("neighborhood does not fit the active grade kernel");
        P->host_chunks.emplace_back(b, e);
        return;
    }

    auto copy = [&](size_t base, size_t elem, size_t first, size_t n) {
        if (n == 0) return;
        const size_t o = base + elem * first;
        CUDA_CHECK(cudaMemcpyAsync(d_in + o, h_in + o, elem * n, cudaMemcpyHostToDevice, P->cs));
    };
    if (P->nsub == 0) {
        if (P->grade.result) {
            const int width = P->Pd.Rsize + P->Pd.C + P->Pd.alpha_scalar_moments;
            if (P->grade.inverse)
                CUDA_CHECK(cudaMemsetAsync(P->grade_result.p, 0, L.nsites*sizeof(double), P->ks[0]));
            if (P->grade.energy)
                CUDA_CHECK(cudaMemsetAsync(P->grade_sums.p, 0,
                           size_t(MtprCudaPot::NKS)*P->grade_groups*width*sizeof(double), P->ks[0]));
        }
        // the forces and, behind them, the kept-count slot
        CUDA_CHECK(cudaMemsetAsync(d_out + L.force, 0, sizeof(double) * (3 * (size_t)L.natoms + 1), P->ks[0]));
        if (e < L.nsites) CUDA_CHECK(cudaEventRecord(P->ev_zero, P->ks[0]));
        // A retained device list needs just types and positions. They
        // occupy the tail of the pinned slab with at most one int of
        // alignment padding. One DMA avoids a second small transfer.
        if (P->build_cutoff_sq == 0.0 || P->list_kept)
            copy(L.atype, 1, 0, L.in_bytes - L.atype);
        else
            copy(L.atype, sizeof(int), 0, L.natoms);
    }
    if (!P->list_kept && P->build_cutoff_sq == 0.0) {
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
    if (P->nsub > 0 && P->nsub < MtprCudaPot::NKS)       // first chunk on this stream
        CUDA_CHECK(cudaStreamWaitEvent(ks, P->ev_zero, 0));
    P->nsub++;

    SiteBatch B = position_batch(P, tcap);
    const int stream = (P->nsub-1) % MtprCudaPot::NKS;
    const int width = P->Pd.Rsize + P->Pd.C + P->Pd.alpha_scalar_moments;
    if (P->grade.result)
        B.grade_rows = static_cast<double*>(P->grade_rows.p) + size_t(stream)*P->grade_tile*width;
    while (b < e) {
        const int n = B.grade_rows ? std::min(e-b, P->grade_tile) : e-b;
        B.grade_first = b;
        launch_block_kernel(P, c, ks, shmem, B, b, n, stream,
            P->forces_only ? nullptr : at<double>(d_out, L.site_e), nullptr, nullptr, nullptr,
            at<double>(d_out, L.force), P->forces_only ? nullptr : static_cast<double*>(P->vir_site.p));
        CUDA_CHECK(cudaGetLastError());
        if (B.grade_rows) {
            if (P->grade.inverse) {
                const dim3 grid((n+31)/32, (width+63)/64);
                mtpr_grade_project<<<grid, dim3(16,8), 0, ks>>>(B.grade_rows,
                    static_cast<double*>(P->grade_inverse.p), n, width,
                    static_cast<double*>(P->grade_result.p)+b);
            }
            if (P->grade.energy) {
                const dim3 grid((width+31)/32, P->grade_groups/4);
                mtpr_grade_sum<false><<<grid, dim3(32,4), 0, ks>>>(B.grade_rows, n, width,
                    static_cast<double*>(P->grade_sums.p)+size_t(stream)*P->grade_groups*width);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        b += n;
    }
}

//! One warp counts (then, with identical predicates, writes) the full
//! neighbor list of each local center. Preserve the deterministic order
//! within each bin. Ghost images are distinct LAMMPS atom indices.
template<bool FILL>
__global__ static void build_full_list(int ns, int na, double radius_sq, const double* pos,
                                       const int* bins, int nx, int plane, int cells,
                                       int* off, int* center, int* neighbors)
{
    const int lane = threadIdx.x % 32;
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= ns) return;
    const int* head = bins + na;
    const int* order = head + cells + 1;
    const double x = pos[3*i], y = pos[3*i+1], z = pos[3*i+2];
    int cursor = FILL ? off[i] : 0;
    for (int c = -1; c <= 1; ++c)
        for (int b = -1; b <= 1; ++b) {
            const int k = bins[i] + b*nx + c*plane;
            const int end = head[k+2];
            for (int a = head[k-1]; a < end; a += 32) {
                const int j = a + lane < end ? order[a + lane] : i;
                const double dx = pos[3*j] - x, dy = pos[3*j+1] - y, dz = pos[3*j+2] - z;
                const double d2 = __dmul_rn(dx, dx) + __dmul_rn(dy, dy) + __dmul_rn(dz, dz);
                const bool keep = j != i && d2 <= radius_sq;
                const unsigned mask = __ballot_sync(0xffffffffu, keep);
                if (FILL && keep)
                    neighbors[cursor + __popc(mask & ((1u << lane) - 1u))] = j;
                cursor += __popc(mask);
            }
        }
    if (!FILL && lane == 0) {
        center[i] = i;
        off[i+1] = cursor;
    }
}

static bool prepare_full_list(MtprCudaPot* P)
{
    const SlabLayout& L = P->L;
    const int ns = L.nsites, na = L.natoms;
    MtprBins& bins = P->bins;
    const double* pos = at<double>(P->h_in.p, L.pos);
    if (ns <= 0 || ns > na || P->build_cutoff_sq < P->cutoff * P->cutoff) return false;
    int* off = at<int>(P->h_in.p, L.off);
    double* dpos = at<double>(P->d_in.p, L.pos);
    int* doff = at<int>(P->d_in.p, L.off);
    int* center = at<int>(P->d_in.p, L.center);
    CUDA_CHECK(cudaMemcpyAsync(dpos, pos, 3*sizeof(double)*na, cudaMemcpyHostToDevice, P->cs));
    if (!bins.build(pos, na, P->build_cutoff_sq)) return false;
    int* table = P->d_bins.get<int>(bins.data.size());
    CUDA_CHECK(cudaMemcpyAsync(table, bins.data.data(), sizeof(int)*bins.data.size(),
                               cudaMemcpyHostToDevice, P->cs));
    const int blocks = (ns + 3) / 4;
    build_full_list<false><<<blocks,128,0,P->cs>>>(ns, na, P->build_cutoff_sq, dpos,
                              table, bins.nx, bins.plane, bins.cells, doff, center, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(off+1, doff+1, sizeof(int)*ns, cudaMemcpyDeviceToHost, P->cs));
    CUDA_CHECK(cudaStreamSynchronize(P->cs));
    // The block-kernel selector needs host counts even on subsequent calls.
    off[0] = 0;
    for (int i = 0; i < ns; ++i) {
        if (off[i+1] > INT_MAX - off[i]) return false;
        off[i+1] += off[i];
    }
    int* nbr = P->d_neighbors.get<int>(std::max(1, off[ns]));
    CUDA_CHECK(cudaMemcpyAsync(doff, off, sizeof(int)*(ns+1), cudaMemcpyHostToDevice, P->cs));
    build_full_list<true><<<blocks,128,0,P->cs>>>(ns, na, P->build_cutoff_sq, dpos,
                              table, bins.nx, bins.plane, bins.cells, doff, center, nbr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool mtpr_cuda_submit_list(MtprCudaPot* P, int chunks)
{
    if (!P->force_site_kernel && (P->list_kept || prepare_full_list(P))) {
        int start = 0;
        for (int k = 1; k <= chunks; ++k) {
            const int end = int((long long)P->L.nsites * k / chunks);
            mtpr_cuda_submit(P, start, end);
            if (!P->host_chunks.empty()) break;
            start = end;
        }
        // The thread-per-site path would need neighbors on the host.
        if (P->host_chunks.empty()) {
            if (P->list_reported != 1)
                std::fprintf(stderr, "mtpr_cuda: device neighbor list enabled\n");
            P->list_reported = 1;
            return true;
        }
    }
    if (P->list_reported != -1)
        std::fprintf(stderr, "mtpr_cuda: device neighbor list fallback to LAMMPS\n");
    P->list_reported = -1;
    mtpr_cuda_cancel(P);
    return false;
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
    if (P->forces_only) std::fill(w, w+9, 0.0);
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
    P->trial = nullptr;
    P->selected = nullptr;
    P->nsub = 0;
    P->sub_end = 0;
    P->host_chunks.clear();
    P->grade = {};
    P->bk_t0 = 0.0;                           // not timed
}

void mtpr_cuda_finish(MtprCudaPot* P)
{
    const SlabLayout& L = P->L;
    const int ns = L.nsites;
    if (ns <= 0) {
        P->grade = {};
        std::memset(P->h_out.p, 0, L.out_bytes);
        return;
    }
    if (P->sub_end < ns) mtpr_cuda_submit(P, P->sub_end, ns);

    if (P->nsub == 0) {                       // no chunk ran on the device
        std::memset(P->h_out.p, 0, L.out_bytes);
    } else {
        char* d_out = static_cast<char*>(P->d_out.p);
        double* vir_site = static_cast<double*>(P->vir_site.p);
        for (int k = 1; k < std::min(MtprCudaPot::NKS + 0, P->nsub); k++) {
            CUDA_CHECK(cudaEventRecord(P->ev_join[k], P->ks[k]));
            CUDA_CHECK(cudaStreamWaitEvent(P->ks[0], P->ev_join[k], 0));
        }
        if (!P->forces_only) {
            // Host chunks have no device virial. Clear their stale slots.
            for (const auto& r : P->host_chunks)
                CUDA_CHECK(cudaMemsetAsync(vir_site + 9 * (size_t)r.first, 0,
                                           sizeof(double) * 9 * (size_t)(r.second - r.first), P->ks[0]));
            mtpr_virial_reduce<<<9, 256, 0, P->ks[0]>>>(vir_site, ns, at<double>(d_out, L.virial));
            CUDA_CHECK(cudaGetLastError());
        }
        if (P->grade.result) {
            const int width = P->Pd.Rsize + P->Pd.C + P->Pd.alpha_scalar_moments;
            const size_t sites = P->grade.inverse ? ns : 0;
            if (P->grade.energy) {
                mtpr_grade_sum<true><<<(width+127)/128, 128, 0, P->ks[0]>>>(
                    static_cast<double*>(P->grade_sums.p), MtprCudaPot::NKS*P->grade_groups,
                    width, static_cast<double*>(P->grade_result.p)+sites);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaMemcpyAsync(P->grade.result, P->grade_result.p,
                       sizeof(double)*(sites + (P->grade.energy ? width : 0)), cudaMemcpyDeviceToHost, P->ks[0]));
        }
        // The range [force, virial) also includes the retained count kmax.
        const size_t begin = P->forces_only ? L.force : 0;
        const size_t end = P->forces_only ? L.virial : L.out_bytes;
        CUDA_CHECK(cudaMemcpyAsync(at<char>(P->h_out.p, begin), d_out + begin, end - begin,
                                   cudaMemcpyDeviceToHost, P->ks[0]));
        CUDA_CHECK(cudaStreamSynchronize(P->ks[0]));
        if (const int km = *at<int>(P->h_out.p, L.kmax)) P->tab_kmax = km;   // written by table variants only
    }
    if (!P->host_chunks.empty())
        eval_host_chunks(P);
    P->grade = {};
    P->list_valid = true;
    bk_call_end(P);
    if (P->trial && P->host_chunks.empty() && P->bk[P->bk_cur].fits) {
        try {
            graph_measure(P, *P->trial);
        } catch (const std::bad_alloc&) {
            P->trial->ready = true;
            P->trial->winner = BkCand{};
        }
    }
}
