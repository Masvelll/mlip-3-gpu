/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Core of the per-neighborhood MLMTPR site-energy/derivative evaluation for
 *   non-magnetic potentials (plain MTP, M=1), flattened to SoA / raw pointers so the
 *   exact same source is used on the CPU (MLMTPR::CalcSiteEnergyDers, mtpr.cpp) and
 *   compiles as a CUDA __device__ routine (gpu/mtpr_cuda.cu).
 */
#ifndef MLIP_MTPR_FLAT_CORE_H
#define MLIP_MTPR_FLAT_CORE_H

// Compile as CUDA when __CUDACC__ is defined; otherwise these expand to nothing
// and the routine is ordinary host code.
#ifdef __CUDACC__
  #define MLIP_HD __host__ __device__
#else
  #define MLIP_HD
#endif

#include <cmath>
#include <stdint.h>

//! Read-only, per-potential flat data. All pointers reference contiguous host or
//! device memory. Nothing here changes between compute() calls.
struct MtprFlatPot
{
    const double* coeffs;   //!< regression_coeffs: [0, Rsize) radial block, then linear block
    const int*    aib;      //!< alpha_index_basic  flattened, 4 ints per entry
    const int*    ait;      //!< alpha_index_times  flattened, 4 ints per entry
    const int*    amm;      //!< alpha_moment_mapping, alpha_scalar_moments ints

    int Rsize;              //!< size of radial coeff block = R*C*C*K (mbasis=1)
    int C;                  //!< species_count
    int K;                  //!< radial_func_count
    int R;                  //!< p_RadialBasis->size (# Chebyshev polynomials)
    int aib_count;          //!< alpha_index_basic_count
    int ait_count;          //!< alpha_index_times_count
    int alpha_scalar_moments;
    int alpha_moments_count;
    int max_aib_pow;        //!< 1 + max over basic moments of (ax+ay+az); size of power tables

    double scaling;         //!< MLMTPR::scaling (applied to radial vals/ders)
    double rb_min;          //!< radial basis min_val (== max_dist? no: min_dist)
    double rb_max;          //!< radial basis max_val (cutoff)
    double rb_scaling;      //!< AnyBasis::scaling (normally 1.0)
    int    repuls;          //!< 1 if RBChebyshev_repuls (adds repulsive term below min_val)
};

//! Per-neighborhood scratch (no allocation in the hot path).
//! rb_vals and rb_ders each hold R doubles (mtpr_flat_radial_width * R
//! with a host plan). moment_vals and se_ders hold alpha_moments_count
//! doubles each, or just aib_count when the chain runs across sites.
//! nbr holds mtpr_flat_nbr_scratch(P, plan) columns, plus grading columns.
struct MtprFlatScratch
{
    double* rb_vals;
    double* rb_ders;
    double* moment_vals;
    double* se_ders;    // site_energy_ders_wrt_moments
    double* nbr;        // tables stored as columns over the neighbors, see mtpr_flat_site
};

//! One term of a times chain in gather form: indices p | q << 16 and the multiplicity c (an
//! integer, exact in a float).
struct MtprChainTerm
{
    uint32_t pq;
    float c;
};

//! One direction of the times chain in gather form (MLMTPR::BuildFlatChain, mtpr_flat_gather):
//! each destination x sums its terms in the order of the loops over alpha_index_times,
//! D[x] = (((D[x] + t1) + t2) + ...) with t = (A[p] * c) * B[q]. The destinations are arranged by
//! dependency level, and within a level in groups of up to 4 that are summed in lockstep.
//! The terms are stored either as MtprChainTerm (8 bytes) or, more compactly (5 bytes, less cache
//! when many processes share it), as indices pq plus the multiplicity as an index into ctab.
struct MtprFlatGather
{
    const int* grp;               //!< per group: lanes (1..4) | steps << 3
    const int* dst;               //!< per group: the destination of each lane
    const MtprChainTerm* term;    //!< per group: steps x lanes terms, lane index fastest; null: compact form
    const uint32_t* pq;           //!< compact form: the terms' p | q << 16, same order
    const uint8_t* ci;            //!< compact form: the terms' multiplicities, as indices into ctab
    const double* ctab;
    int ngrp;
};

//! The times chain of mtpr_flat_site in gather form: forward D = A = B = moment_vals, (p, q) = (i0, i1)
//! of the entries of x = i3 ((c*a0)*a1 = (a0*c)*a1); backward D = A = se_ders, B = moment_vals, terms
//! of x = i1 (p = i3, q = i0) and x = i0 (p = i3, q = i1) in the backward order, the i1 term first.
struct MtprFlatChain
{
    MtprFlatGather fw, bw;
};

//! Column stride of the per-neighbor tables of mtpr_flat_site (MtprFlatScratch::nbr). In host code the neighbor count
//! rounded up to a multiple of 4, so that with a 32-byte aligned nbr every column is aligned for AVX whatever the heap
//! placement of the buffer; in device code the count (the GPU scratch is sized by it).
MLIP_HD inline size_t mtpr_flat_stride(int count)
{
#ifdef __CUDA_ARCH__
    return (size_t)count;
#else
    return ((size_t)count + 3) & ~(size_t)3;
#endif
}

//! Host layout of the radial columns. A slot identifies one (mu, total degree)
//! used by at least one basic moment. The device keeps its dense layout.
struct MtprFlatPlan
{
    const int* offsets;  // [max_aib_pow + 1], start of each degree
    const int* mus;      // [offsets[max_aib_pow]], radial functions in that degree
    const int* slots;    // [aib_count], slot of each basic moment
};

MLIP_HD inline int mtpr_flat_radial_count(const MtprFlatPot& P, const MtprFlatPlan* plan)
{
    return plan ? plan->offsets[P.max_aib_pow] : P.K * P.max_aib_pow;
}

//! Doubles per neighbor. Grading additionally keeps R basis values and
//! max_aib_pow inverse distance powers for the second pass.
MLIP_HD inline int mtpr_flat_nbr_scratch(const MtprFlatPot& P, const MtprFlatPlan* plan = nullptr)
{
    return 3 * P.max_aib_pow + 2 * mtpr_flat_radial_count(P, plan) + 2 * P.K + 2;
}

template<bool Aligned = true, size_t Boundary = 32, class T>
MLIP_HD inline T* mtpr_flat_aligned(T* p)
{
#if !defined(__CUDACC__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5))
    if (Aligned) return static_cast<T*>(__builtin_assume_aligned(p, Boundary));
#endif
    return p;
}

//! Non-owning arguments shared by the two passes. The host can keep
//! several prepared sites alive while evaluating their product chains.
struct MtprFlatSite
{
    int count, center;
    const double *vx, *vy, *vz, *dists;
    const int* types;
    double *gx, *gy, *gz;
};

// Compile just the numeric functions in a separate namespace for the
// optional AVX target. POD arguments and the scratch layout stay shared.
#ifdef MLIP_BUILD_AVX_KERNELS
#pragma GCC push_options
#pragma GCC target("avx")
namespace mlip_avx {
#endif

//! Sum B independent basic moments in neighbor order. Keep the sums in
//! registers, without storing and rereading a column of terms per moment.
template<int B, bool Aligned>
MLIP_HD inline void mtpr_flat_basic(const MtprFlatPot& P, const MtprFlatPlan* plan,
                                    int first, const double* rad, const double* cpow,
                                    size_t n, int count, double* moments)
{
    const double *val[B], *px[B], *py[B], *pz[B];
    const int m = P.max_aib_pow;
    for (int b = 0; b < B; ++b) {
        const int* a = P.aib + 4*(first+b);
        const int slot = plan ? plan->slots[first+b] : a[0]*m + a[1]+a[2]+a[3];
        val[b] = mtpr_flat_aligned<Aligned>(rad + 2*slot*n);
        px[b] = mtpr_flat_aligned<Aligned>(cpow + a[1]*n);
        py[b] = mtpr_flat_aligned<Aligned>(cpow + (m+a[2])*n);
        pz[b] = mtpr_flat_aligned<Aligned>(cpow + (2*m+a[3])*n);
    }
    double sums[B] = {};
    for (int j = 0; j < count; ++j)
        for (int b = 0; b < B; ++b)
            sums[b] += val[b][j] * (px[b][j] * py[b][j] * pz[b][j]);
    for (int b = 0; b < B; ++b)
        moments[first+b] = sums[b];
}

//! Pass 2 of mtpr_flat_site for one basic moment, with the zero coordinate powers (X, Y, Z:
//! ax, ay, az != 0) resolved at compile time; the same expressions as separate loops.
template <bool X, bool Y, bool Z, bool GRADE, bool Aligned>
MLIP_HD inline void mtpr_flat_pass2_loop(int count, double sd, int ax, int ay, int az,
                                         const double* __restrict__ val, const double* __restrict__ dod,
                                         const double* __restrict__ p0, const double* __restrict__ p1,
                                         const double* __restrict__ p2, const double* __restrict__ qx,
                                         const double* __restrict__ qy, const double* __restrict__ qz,
                                         const double* __restrict__ vx, const double* __restrict__ vy,
                                         const double* __restrict__ vz,
                                         double* __restrict__ gx, double* __restrict__ gy, double* __restrict__ gz,
                                         const double* __restrict__ pk, double* __restrict__ angular)
{
    if (Aligned) {
        val = mtpr_flat_aligned(val);
        dod = mtpr_flat_aligned(dod);
        p0 = mtpr_flat_aligned(p0);
        p1 = mtpr_flat_aligned(p1);
        p2 = mtpr_flat_aligned(p2);
        qx = mtpr_flat_aligned(qx);
        qy = mtpr_flat_aligned(qy);
        qz = mtpr_flat_aligned(qz);
        vx = mtpr_flat_aligned(vx);
        vy = mtpr_flat_aligned(vy);
        vz = mtpr_flat_aligned(vz);
        gx = mtpr_flat_aligned(gx);
        gy = mtpr_flat_aligned(gy);
        gz = mtpr_flat_aligned(gz);
        if (GRADE) {
            pk = mtpr_flat_aligned(pk);
            angular = mtpr_flat_aligned(angular);
        }
    }
    for (int j = 0; j < count; j++) {
        const double px = X ? p0[j] : 1.0;
        const double py = Y ? p1[j] : 1.0;
        const double pz = Z ? p2[j] : 1.0;
        const double xyz = px * py * pz;
        const double m0 = xyz * dod[j];
        if (GRADE) angular[j] += sd * (pk[j] * xyz);
        if (X) gx[j] += sd * (m0 * vx[j] + val[j] * ax * qx[j] * py * pz);
        else   gx[j] += sd * (m0 * vx[j]);
        if (Y) gy[j] += sd * (m0 * vy[j] + val[j] * ay * px * qy[j] * pz);
        else   gy[j] += sd * (m0 * vy[j]);
        if (Z) gz[j] += sd * (m0 * vz[j] + val[j] * az * px * py * qz[j]);
        else   gz[j] += sd * (m0 * vz[j]);
    }
}

//! In the host gather, the value for each moment is either a double
//! or one row of a group of independent sites (see mtpr_batch.cpp).
struct MtprFlatScalar
{
    using Word = double;
    static const int width = 1;
    static Word load(const double* p) { return *p; }
    static void store(double* p, Word v) { *p = v; }
};

//! L independent destinations of one group, n terms per destination.
//! Each word contains one or more independent sites. They share indices
//! and coefficients but every site's additions remain in the original order.
template<int L, class Block, bool Compact>
inline void mtpr_flat_gather_lanes(const MtprFlatGather& G, const int* x, int n, int off,
                                   double* D, const double* A, const double* B)
{
    using Word = typename Block::Word;
    const int width = Block::width, step = sizeof(Word) / sizeof(double);
    static_assert(width % step == 0, "Inconsistent gather width");
    Word acc[L][width/step];
    for (int l = 0; l < L; ++l)
        for (int w = 0; w < width/step; ++w)
            acc[l][w] = Block::load(D + width*x[l] + w*step);
    for (int k = 0; k < n; ++k, off += L)
        for (int l = 0; l < L; ++l) {
            const uint32_t pq = Compact ? G.pq[off+l] : G.term[off+l].pq;
            const double c = Compact ? G.ctab[G.ci[off+l]] : G.term[off+l].c;
            const unsigned p = (pq & 0xffff)*width, q = (pq >> 16)*width;
            for (int w = 0; w < width/step; ++w) {
                const Word a = Block::load(A + p + w*step);
                const Word b = Block::load(B + q + w*step);
                acc[l][w] += (a*c)*b;
            }
        }
    for (int l = 0; l < L; ++l)
        for (int w = 0; w < width/step; ++w)
            Block::store(D + width*x[l] + w*step, acc[l][w]);
}

template<class Block, bool Compact>
inline void mtpr_flat_gather_groups(const MtprFlatGather& G, double* D, const double* A, const double* B)
{
    const int* x = G.dst;
    int off = 0;
    for (int g = 0; g < G.ngrp; ++g) {
        const int L = G.grp[g] & 7, n = G.grp[g] >> 3;
        switch (L) {
            case 4:  mtpr_flat_gather_lanes<4, Block, Compact>(G, x, n, off, D, A, B); break;
            case 3:  mtpr_flat_gather_lanes<3, Block, Compact>(G, x, n, off, D, A, B); break;
            case 2:  mtpr_flat_gather_lanes<2, Block, Compact>(G, x, n, off, D, A, B); break;
            default: mtpr_flat_gather_lanes<1, Block, Compact>(G, x, n, off, D, A, B); break;
        }
        off += L*n;
        x += L;
    }
}

template<class Block = MtprFlatScalar>
inline void mtpr_flat_gather(const MtprFlatGather& G, double* D, const double* A, const double* B)
{
    if (G.term) mtpr_flat_gather_groups<Block, false>(G, D, A, B);
    else        mtpr_flat_gather_groups<Block, true>(G, D, A, B);
}

//! Chebyshev recurrence from RB_Chebyshev[_repuls]::CalcDers, in L
//! independent lanes. Storage is [basis function][lane]. The device and
//! callers with arbitrary alignment use the single-lane version. Standalone
//! grading needs the radial values but no derivatives with respect to r.
template<int L, bool Forces = true>
MLIP_HD inline void mtpr_flat_radials(const MtprFlatPot& P, const double* dists,
                                      double* __restrict__ vals, double* __restrict__ ders)
{
    const double mult = 2.0 / (P.rb_max - P.rb_min);
    const double s = P.rb_scaling;
    double ksi[L];
    for (int l = 0; l < L; ++l) {
        const double r = dists[l];
        const double d = P.repuls && r <= P.rb_min ? P.rb_min : r;
        ksi[l] = (2.0*d - (P.rb_min + P.rb_max)) / (P.rb_max - P.rb_min);
        const double dm = d - P.rb_max;
        vals[l] = s * (dm * dm);
        if (Forces) ders[l] = s * (2.0 * dm);
        if (P.R > 1) {
            vals[L+l] = s * (ksi[l] * dm * dm);
            if (Forces) ders[L+l] = s * (mult * dm * dm + 2.0 * ksi[l] * dm);
        }
    }
    for (int i = 2; i < P.R; ++i)
        for (int l = 0; l < L; ++l) {
            const int k = i*L+l;
            vals[k] = 2.0 * ksi[l] * vals[k-L] - vals[k-2*L];
            if (Forces) ders[k] = 2.0 * (mult * vals[k-L] + ksi[l] * ders[k-L]) - ders[k-2*L];
        }
    if (Forces && P.repuls)
        for (int l = 0; l < L; ++l)
            if (dists[l] <= P.rb_min)
                for (int i = 0; i < P.R; ++i) ders[i*L+l] = 0.0;
}

MLIP_HD inline void mtpr_flat_radial(const MtprFlatPot& P, double d, double* vals, double* ders)
{
    mtpr_flat_radials<1>(P, &d, vals, ders);
}

//! Contract M radial functions at a time. Two independent dot products
//! can share each load of the basis without reordering either sum.
template<int L, int M, bool Forces>
MLIP_HD inline void mtpr_flat_contract(const MtprFlatPot& P, int mu, const int* pair,
                                        const double* vals, const double* ders,
                                        double* __restrict__ rsum, size_t n)
{
    double v[M][L] = {}, dv[M][L] = {};
    for (int i = 0; i < P.R; ++i)
        for (int m = 0; m < M; ++m)
            for (int l = 0; l < L; ++l) {
                const double c = P.coeffs[pair[l]+(mu+m)*P.R+i];
                v[m][l] += c * vals[i*L+l];
                if (Forces) dv[m][l] += c * ders[i*L+l];
            }
    for (int m = 0; m < M; ++m)
        for (int l = 0; l < L; ++l) {
            rsum[(2*(mu+m))*n+l] = v[m][l];
            if (Forces) rsum[(2*(mu+m)+1)*n+l] = dv[m][l];
        }
}

//! Combine the basis values and derivatives with each neighbor's own
//! pair coefficients. No assumptions about the order of species.
template<int L, bool GRADE, bool Forces>
MLIP_HD inline void mtpr_flat_radial_block(const MtprFlatPot& P, const double* dists,
                                            const int* types, int center,
                                            double* __restrict__ vals, double* __restrict__ ders,
                                            double* __restrict__ rsum, size_t n, double* __restrict__ basis)
{
    const int R = P.R, K = P.K;
    if (L > 1) {
        vals = mtpr_flat_aligned(vals);
        ders = mtpr_flat_aligned(ders);
        if (L == 4) rsum = mtpr_flat_aligned(rsum);
    }
    mtpr_flat_radials<L, Forces>(P, dists, vals, ders);
    for (int i = 0; i < L*R; ++i) {
        vals[i] *= P.scaling;
        if (Forces) ders[i] *= P.scaling;
    }
    int pair[L];
    for (int l = 0; l < L; ++l) {
        pair[l] = (center*P.C + types[l])*K*R;
        if (GRADE)
            for (int i = 0; i < R; ++i) basis[l*R+i] = vals[i*L+l];
    }
    int mu = 0;
    if (L > 1)
        for (; mu + 2 <= K; mu += 2)
            mtpr_flat_contract<L, 2, Forces>(P, mu, pair, vals, ders, rsum, n);
    for (; mu < K; ++mu)
        mtpr_flat_contract<L, 1, Forces>(P, mu, pair, vals, ders, rsum, n);
}

// Compute independent columns in complete SIMD blocks. Reductions,
// repulsion, force scatter and gradient contractions only visit real
// neighbors. BindFlatSite fills the last block from a valid neighbor.
#if defined(__AVX__) || defined(MLIP_BUILD_AVX_KERNELS)
const int mtpr_flat_radial_width = 4;
#else
const int mtpr_flat_radial_width = 2;
#endif

template<bool Aligned>
MLIP_HD inline int mtpr_flat_work_count(int count)
{
    const int L = Aligned ? mtpr_flat_radial_width : 1;
    return (count + L - 1) & ~(L - 1);
}

//! Fill the per-neighbor tables and the basic moments, returning the
//! repulsive part of the site energy. With a plan, host columns (including
//! xyz, gradients, and the radial work arrays) are 32-byte aligned.
template<bool GRADE, bool Aligned, bool Forces = true>
MLIP_HD inline double mtpr_flat_prepare(const MtprFlatPot& P, const MtprFlatScratch& S,
                                         const MtprFlatSite& site, const MtprFlatPlan* plan)
{
    const int K = P.K, R = P.R, max_pow = P.max_aib_pow;
    const int count = mtpr_flat_work_count<Aligned>(site.count);
    const size_t n = mtpr_flat_stride(count);
    double* const cpow = S.nbr;
    double* const rad  = cpow + 3 * max_pow * n;
    double* const rsum = rad + 2 * mtpr_flat_radial_count(P, plan) * n;
    double* const tmp  = rsum + 2 * K * n;
    double* const basis = GRADE ? tmp + 2*n : nullptr;
    double* const invpow = GRADE ? basis + R*n : nullptr;
    const double* __restrict__ dists = mtpr_flat_aligned<Aligned>(site.dists);

    double site_energy = 0.0;
    if (Forces)
        for (int j = 0; j < count; ++j) site.gx[j] = site.gy[j] = site.gz[j] = 0.0;
    // The short-range repulsion is independent of the model coefficients.
    // Its effect on the basis argument is still applied in mtpr_flat_radials.
    if (Forces && P.repuls)
        for (int j = 0; j < site.count; ++j) {
            const double d = dists[j];
            if (d < P.rb_min) {
                const double m = 10000.0;
                site_energy += m * (exp(-10.0*(d-1.0)) - exp(-10.0*(P.rb_min-1.0)));
                const double f = -10.0 * m * (exp(-10.0*(d-1.0)) / d);
                site.gx[j] += f * site.vx[j];
                site.gy[j] += f * site.vy[j];
                site.gz[j] += f * site.vz[j];
            }
        }

    for (int a = 0; a < 3; ++a) {
        const double* __restrict__ v = mtpr_flat_aligned<Aligned>(a == 0 ? site.vx : a == 1 ? site.vy : site.vz);
        double* __restrict__ col = mtpr_flat_aligned<Aligned>(cpow + a*max_pow*n);
        for (int j = 0; j < count; ++j) col[j] = 1.0;
        for (int k = 1; k < max_pow; ++k) {
            for (int j = 0; j < count; ++j) col[n+j] = col[j] * v[j];
            col += n;
        }
    }

    const int L = Aligned ? mtpr_flat_radial_width : 1;
    for (int start = 0; start < count; start += L)
        mtpr_flat_radial_block<L, GRADE, Forces>(P, dists+start, site.types+start, site.center,
            S.rb_vals, S.rb_ders, rsum+start, n, GRADE ? basis+start*R : nullptr);

    // Per-degree distance powers are shared by all radial functions.
    double* __restrict__ dk = mtpr_flat_aligned<Aligned>(tmp);
    for (int j = 0; j < count; ++j) dk[j] = dists[j];
    for (int k = 0; k < max_pow; ++k) {
        double* __restrict__ ipk = mtpr_flat_aligned<Aligned>(GRADE ? invpow + k*n : tmp + n);
        if (k > 1) for (int j = 0; j < count; ++j) dk[j] *= dists[j];
        if (k > 0) for (int j = 0; j < count; ++j) ipk[j] = 1.0 / dk[j];
        else if (GRADE) for (int j = 0; j < count; ++j) ipk[j] = 1.0;
        const int first = plan ? plan->offsets[k] : 0;
        const int last = plan ? plan->offsets[k+1] : K;
        for (int u = first; u < last; ++u) {
            const int mu = plan ? plan->mus[u] : u;
            const int slot = plan ? u : mu*max_pow + k;
            const double* __restrict__ v  = mtpr_flat_aligned<Aligned>(rsum + 2*mu*n);
            const double* __restrict__ dv = mtpr_flat_aligned<Aligned>(v + n);
            double* __restrict__ val = mtpr_flat_aligned<Aligned>(rad + 2*slot*n);
            double* __restrict__ dod = mtpr_flat_aligned<Aligned>(val + n);
            if (k == 0) {
                for (int j = 0; j < count; ++j) {
                    val[j] = v[j];
                    if (Forces) dod[j] = dv[j] / dists[j];
                }
            } else {
                for (int j = 0; j < count; ++j) {
                    const double vl = v[j] * ipk[j];
                    val[j] = vl;
                    if (Forces) {
                        const double der = dv[j] * ipk[j] - k * vl / dists[j];
                        dod[j] = der / dists[j];
                    }
                }
            }
        }
    }

    int ib = 0;
    for (; ib + 4 <= P.aib_count; ib += 4)
        mtpr_flat_basic<4, Aligned>(P, plan, ib, rad, cpow, n, site.count, S.moment_vals);
    for (; ib < P.aib_count; ++ib)
        mtpr_flat_basic<1, Aligned>(P, plan, ib, rad, cpow, n, site.count, S.moment_vals);
    return site_energy;
}

//! Accumulate forces and/or the radial coefficient gradient. The caller
//! has already written the scalar moments to the linear tail. Standalone
//! grading adds directly into pre-zeroed rows in neighbor order. A mixed
//! state can request a site row and a frame sum in the same pass.
template<bool GRADE, bool Aligned, bool Forces = true>
MLIP_HD inline void mtpr_flat_finish(const MtprFlatPot& P, const MtprFlatScratch& S,
                                       const MtprFlatSite& site, const MtprFlatPlan* plan,
                                       double* __restrict__ gradient, double* __restrict__ frame = nullptr)
{
    static_assert(GRADE || Forces, "No requested derivatives");
    const int C = P.C, K = P.K, R = P.R, max_pow = P.max_aib_pow;
    const int count = mtpr_flat_work_count<Aligned>(site.count);
    const size_t n = mtpr_flat_stride(count);
    const double* const cpow = S.nbr;
    const double* const rad  = cpow + 3 * max_pow * n;
    double* const rsum = S.nbr + (3 * max_pow + 2 * mtpr_flat_radial_count(P, plan)) * n;
    const double* const basis = GRADE ? rsum + (2*K+2)*n : nullptr;
    const double* const invpow = GRADE ? basis + R*n : nullptr;
    if (GRADE) {
        if (Forces) {
            for (int i = 0; i < P.Rsize + C; ++i) gradient[i] = 0.0;
            gradient[P.Rsize + site.center] = 1.0;
        } else {
            gradient[P.Rsize + site.center] += 1.0;
            if (frame) frame[P.Rsize + site.center] += 1.0;
        }
        for (size_t j = 0; j < K*n; ++j) rsum[j] = 0.0;
    }

    // ---- Pass 2: derivatives w.r.t. each neighbor, one basic moment at a time ----
    for (int i = 0; i < P.aib_count; i++) {
        const int mu = P.aib[i*4 + 0];
        const int ax = P.aib[i*4 + 1];
        const int ay = P.aib[i*4 + 2];
        const int az = P.aib[i*4 + 3];
        const double sd = S.se_ders[i];
        const int slot = plan ? plan->slots[i] : mu*max_pow + ax + ay + az;
        const double* __restrict__ val = rad + 2*slot*n;
        const double* __restrict__ dod = val + n;
        const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
        const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
        const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;
        const double* qx = (ax != 0) ? cpow + (0*max_pow + ax - 1)*n : p0;
        const double* qy = (ay != 0) ? cpow + (1*max_pow + ay - 1)*n : p0;
        const double* qz = (az != 0) ? cpow + (2*max_pow + az - 1)*n : p0;

        // Combine dE/d(radial function) with the force loop. Both need
        // the same product of powers of the three position components.
        double* angular = GRADE ? rsum + mu*n : nullptr;
        const double* pk = GRADE ? invpow + (ax+ay+az)*n : nullptr;
        if (!Forces) {
            for (int j = 0; j < count; ++j)
                angular[j] += sd * (pk[j] * (p0[j] * p1[j] * p2[j]));
            continue;
        }
        switch (4*(ax != 0) + 2*(ay != 0) + (az != 0)) {
#define MLIP_FLAT_PASS2(X, Y, Z) mtpr_flat_pass2_loop<X, Y, Z, GRADE, Aligned>(count, sd, ax, ay, az, val, dod, p0, p1, p2, \
                                     qx, qy, qz, site.vx, site.vy, site.vz, site.gx, site.gy, site.gz, pk, angular); break
            case 0: MLIP_FLAT_PASS2(false, false, false);
            case 1: MLIP_FLAT_PASS2(false, false, true);
            case 2: MLIP_FLAT_PASS2(false, true,  false);
            case 3: MLIP_FLAT_PASS2(false, true,  true);
            case 4: MLIP_FLAT_PASS2(true,  false, false);
            case 5: MLIP_FLAT_PASS2(true,  false, true);
            case 6: MLIP_FLAT_PASS2(true,  true,  false);
            default: MLIP_FLAT_PASS2(true, true,  true);
#undef MLIP_FLAT_PASS2
        }
    }
    if (GRADE) {
        for (int j = 0; j < site.count; ++j) {
            const int offset = (site.center*C + site.types[j])*K*R;
            double* __restrict__ g = gradient + offset;
            for (int mu = 0; mu < K; ++mu) {
                const double a = rsum[mu*n+j];
                for (int xi = 0; xi < R; ++xi) {
                    const double term = a * basis[j*R+xi];
                    g[mu*R+xi] += term;
                    if (!Forces && frame) frame[offset+mu*R+xi] += term;
                }
            }
        }
    }
}

//! Compute one neighborhood's site energy and its derivatives w.r.t. each neighbor.
//! Keeps the order of the FP64 sums in the general loop of MLMTPR::CalcSiteEnergyDers
//! (M=1). Compiler options such as FMA contraction can affect the last bits.
//! Per-neighbor quantities are kept as columns. The basic moments are the outer loop and the
//! neighbors the inner one, so the inner loops run over contiguous arrays and vectorize.
//! The derivatives are accumulated in a second pass after the backpropagation through
//! the chain, so the moment Jacobian is never stored.
//! Inputs are SoA arrays for the `count` neighbors.  Outputs: *out_energy (scalar) and
//! out_der{x,y,z}[j] (derivative of the site energy w.r.t. neighbor j's position vec).
//! With CH, the times chain runs in gather form (mtpr_flat_gather), otherwise as loops over
//! alpha_index_times. The device code keeps the loops and ignores CH.
//! Set Aligned only for the 32-byte-aligned buffers from BindFlatSite.
template<bool GRADE = false, bool Aligned = false>
MLIP_HD inline void mtpr_flat_site(
    const MtprFlatPot& P,
    const MtprFlatScratch& S,
    int count,
    int type_central,          // relative type (0..C-1)
    const double* vx, const double* vy, const double* vz,
    const double* dists,
    const int* nbr_type,       // relative types of neighbors
    double* out_energy,
    double* out_derx, double* out_dery, double* out_derz,
    const MtprFlatChain* CH = nullptr, double* gradient = nullptr, const MtprFlatPlan* plan = nullptr)
{
    const int C = P.C;
    const MtprFlatSite site{count, type_central, vx, vy, vz, dists, nbr_type, out_derx, out_dery, out_derz};
    double site_energy = mtpr_flat_prepare<GRADE, Aligned>(P, S, site, plan);
    for (int m = P.aib_count; m < P.alpha_moments_count; ++m) S.moment_vals[m] = 0.0;

    // ---- Non-elementary moments (times chain forward) ----
#ifndef __CUDA_ARCH__
    if (CH) mtpr_flat_gather(CH->fw, S.moment_vals, S.moment_vals, S.moment_vals);
    else
#endif
    for (int i = 0; i < P.ait_count; i++) {
        const double a0 = S.moment_vals[P.ait[i*4 + 0]];
        const double a1 = S.moment_vals[P.ait[i*4 + 1]];
        const int    c2 = P.ait[i*4 + 2];
        S.moment_vals[P.ait[i*4 + 3]] += c2 * a0 * a1;
    }

    // ---- Site energy ----
    const int lin = P.Rsize;                    // linear block base
    site_energy += P.coeffs[lin + type_central];
    for (int i = 0; i < P.alpha_scalar_moments; i++)
        site_energy += P.coeffs[lin + C + i] * S.moment_vals[P.amm[i]];
    *out_energy = site_energy;

    // ---- Backprop ----
    for (int m = 0; m < P.alpha_moments_count; m++) S.se_ders[m] = 0.0;
    for (int i = 0; i < P.alpha_scalar_moments; i++)
        S.se_ders[P.amm[i]] = P.coeffs[lin + C + i];

#ifndef __CUDA_ARCH__
    if (CH) mtpr_flat_gather(CH->bw, S.se_ders, S.se_ders, S.moment_vals);
    else
#endif
    for (int i = P.ait_count - 1; i >= 0; i--) {
        const int i0 = P.ait[i*4 + 0], i1 = P.ait[i*4 + 1];
        const int c2 = P.ait[i*4 + 2],  i3 = P.ait[i*4 + 3];
        const double a0 = S.moment_vals[i0];
        const double a1 = S.moment_vals[i1];
        S.se_ders[i1] += S.se_ders[i3] * c2 * a0;
        S.se_ders[i0] += S.se_ders[i3] * c2 * a1;
    }

    if (GRADE)
        for (int i = 0; i < P.alpha_scalar_moments; ++i)
            gradient[lin + C + i] = S.moment_vals[P.amm[i]];
    mtpr_flat_finish<GRADE, Aligned>(P, S, site, plan, gradient);
}

#ifdef MLIP_BUILD_AVX_KERNELS
} // namespace mlip_avx
#pragma GCC pop_options
#endif

#endif // MLIP_MTPR_FLAT_CORE_H
