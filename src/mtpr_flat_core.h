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
//! Sizes: rb_vals/rb_ders [R]; moment_vals/se_ders [alpha_moments_count];
//! nbr [mtpr_flat_nbr_scratch(P) * mtpr_flat_stride(count)].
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

//! Number of doubles of MtprFlatScratch::nbr needed per neighbor.
MLIP_HD inline int mtpr_flat_nbr_scratch(const MtprFlatPot& P)
{
    return 3 * P.max_aib_pow + 2 * P.K * P.max_aib_pow + 2 * P.K + 4;
}

//! Contribution of each neighbor to basic moment i: t[j] = val * (x^ax y^ay z^az), over the
//! column tables of mtpr_flat_site.
MLIP_HD inline void mtpr_flat_moment_terms(const MtprFlatPot& P, int i, const double* rad,
                                           const double* cpow, size_t n, int count, double* __restrict__ t)
{
    const int max_pow = P.max_aib_pow;
    const int mu = P.aib[i*4 + 0];
    const int ax = P.aib[i*4 + 1];
    const int ay = P.aib[i*4 + 2];
    const int az = P.aib[i*4 + 3];
    const double* __restrict__ val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
    const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
    const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
    const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;
    for (int j = 0; j < count; j++)
        t[j] = val[j] * (p0[j] * p1[j] * p2[j]);
}

//! Pass 2 of mtpr_flat_site for one basic moment, with the zero coordinate powers (X, Y, Z:
//! ax, ay, az != 0) resolved at compile time; the same expressions as separate loops.
template <bool X, bool Y, bool Z>
MLIP_HD inline void mtpr_flat_pass2_loop(int count, double sd, int ax, int ay, int az,
                                         const double* __restrict__ val, const double* __restrict__ dod,
                                         const double* __restrict__ p0, const double* __restrict__ p1,
                                         const double* __restrict__ p2, const double* __restrict__ qx,
                                         const double* __restrict__ qy, const double* __restrict__ qz,
                                         const double* __restrict__ vx, const double* __restrict__ vy,
                                         const double* __restrict__ vz,
                                         double* __restrict__ gx, double* __restrict__ gy, double* __restrict__ gz)
{
    for (int j = 0; j < count; j++) {
        const double m0 = p0[j] * p1[j] * p2[j] * dod[j];
        if (X) gx[j] += sd * (m0 * vx[j] + val[j] * ax * qx[j] * p1[j] * p2[j]);
        else   gx[j] += sd * (m0 * vx[j]);
        if (Y) gy[j] += sd * (m0 * vy[j] + val[j] * ay * p0[j] * qy[j] * p2[j]);
        else   gy[j] += sd * (m0 * vy[j]);
        if (Z) gz[j] += sd * (m0 * vz[j] + val[j] * az * p0[j] * p1[j] * qz[j]);
        else   gz[j] += sd * (m0 * vz[j]);
    }
}

//! L destinations of one group of mtpr_flat_gather, n terms each: the L sums are independent, so
//! they overlap instead of waiting on each other's additions.
template <int L>
MLIP_HD inline const MtprChainTerm* mtpr_flat_gather_lanes(double* D, const double* A, const double* B,
                                                           const int* x, const MtprChainTerm* t, int n)
{
    double acc[L];
    for (int l = 0; l < L; l++) acc[l] = D[x[l]];
    for (int k = 0; k < n; k++, t += L)
        for (int l = 0; l < L; l++)
            acc[l] += (A[t[l].pq & 0xffff] * (double)t[l].c) * B[t[l].pq >> 16];
    for (int l = 0; l < L; l++) D[x[l]] = acc[l];
    return t;
}

//! mtpr_flat_gather_lanes for the compact form of the terms.
template <int L>
MLIP_HD inline void mtpr_flat_gather_lanes_compact(double* D, const double* A, const double* B, const int* x,
                                                   const uint32_t*& pq, const uint8_t*& ci, const double* ctab, int n)
{
    double acc[L];
    for (int l = 0; l < L; l++) acc[l] = D[x[l]];
    for (int k = 0; k < n; k++, pq += L, ci += L)
        for (int l = 0; l < L; l++)
            acc[l] += (A[pq[l] & 0xffff] * ctab[ci[l]]) * B[pq[l] >> 16];
    for (int l = 0; l < L; l++) D[x[l]] = acc[l];
}

//! One direction of the times chain in gather form (MtprFlatGather). Each sum is kept in a register
//! and stored once, whereas the loops over alpha_index_times wait for every addition to go through
//! memory; the sums and their order are the same. (A build with FMA, e.g. -march=znver4, may fuse
//! the loops' additions but not these: last-bit differences there; configure's builds have no FMA.)
MLIP_HD inline void mtpr_flat_gather(const MtprFlatGather& G, double* D, const double* A, const double* B)
{
    const int* x = G.dst;
    if (G.term != nullptr) {
        const MtprChainTerm* t = G.term;
        for (int g = 0; g < G.ngrp; g++) {
            const int L = G.grp[g] & 7, n = G.grp[g] >> 3;
            switch (L) {
                case 4:  t = mtpr_flat_gather_lanes<4>(D, A, B, x, t, n); break;
                case 3:  t = mtpr_flat_gather_lanes<3>(D, A, B, x, t, n); break;
                case 2:  t = mtpr_flat_gather_lanes<2>(D, A, B, x, t, n); break;
                default: t = mtpr_flat_gather_lanes<1>(D, A, B, x, t, n); break;
            }
            x += L;
        }
    }
    else {
        const uint32_t* pq = G.pq;
        const uint8_t* ci = G.ci;
        for (int g = 0; g < G.ngrp; g++) {
            const int L = G.grp[g] & 7, n = G.grp[g] >> 3;
            switch (L) {
                case 4:  mtpr_flat_gather_lanes_compact<4>(D, A, B, x, pq, ci, G.ctab, n); break;
                case 3:  mtpr_flat_gather_lanes_compact<3>(D, A, B, x, pq, ci, G.ctab, n); break;
                case 2:  mtpr_flat_gather_lanes_compact<2>(D, A, B, x, pq, ci, G.ctab, n); break;
                default: mtpr_flat_gather_lanes_compact<1>(D, A, B, x, pq, ci, G.ctab, n); break;
            }
            x += L;
        }
    }
}

//! Reproduces RB_Chebyshev::CalcDers / RB_Chebyshev_repuls::CalcDers exactly
//! (src/basis.cpp), writing R values.
MLIP_HD inline void mtpr_flat_radial(const MtprFlatPot& P, double d,
                                     double* vals, double* ders)
{
    // the repulsive basis is frozen at min_val below it: values clamped, zero derivatives
    const bool frozen = P.repuls && d <= P.rb_min;
    if (frozen) d = P.rb_min;

    const double mult = 2.0 / (P.rb_max - P.rb_min);
    const double ksi  = (2.0 * d - (P.rb_min + P.rb_max)) / (P.rb_max - P.rb_min);
    const double dm   = d - P.rb_max;
    const double s    = P.rb_scaling;

    vals[0] = s * (dm * dm);
    if (P.R > 1) vals[1] = s * (ksi * dm * dm);
    for (int i = 2; i < P.R; i++)
        vals[i] = 2.0 * ksi * vals[i - 1] - vals[i - 2];

    ders[0] = s * (2.0 * dm);
    if (P.R > 1) ders[1] = s * (mult * dm * dm + 2.0 * ksi * dm);
    for (int i = 2; i < P.R; i++)
        ders[i] = 2.0 * (mult * vals[i - 1] + ksi * ders[i - 1]) - ders[i - 2];

    if (frozen)
        for (int i = 0; i < P.R; i++) ders[i] = 0.0;
}

//! Compute one neighborhood's site energy and its derivatives w.r.t. each neighbor.
//! Gives the same result, bit for bit, as the general loop of MLMTPR::CalcSiteEnergyDers
//! (mtpr.cpp) with magnetics off (M=1): every value is obtained by the same operations in
//! the same order. The work is arranged differently, though. All per-neighbor quantities
//! are kept as columns over the neighbors, the basic moments are the outer loop and the
//! neighbors the inner one, so the inner loops run over contiguous arrays and vectorize.
//! The derivatives are accumulated in a second pass after the backpropagation through
//! the chain, so the moment Jacobian is never stored.
//! Inputs are SoA arrays for the `count` neighbors.  Outputs: *out_energy (scalar) and
//! out_der{x,y,z}[j] (derivative of the site energy w.r.t. neighbor j's position vec).
//! With CH, the times chain runs in gather form (mtpr_flat_gather), otherwise as loops over
//! alpha_index_times. Host code only: the device code keeps the loops and ignores CH.
template<bool GRADE = false>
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
    const MtprFlatChain* CH = nullptr, double* gradient = nullptr)
{
    const int C = P.C, K = P.K, R = P.R;
    const int aib_count = P.aib_count;
    const int max_pow = P.max_aib_pow;

    double site_energy = 0.0;

    // zero outputs and moment accumulators
    for (int j = 0; j < count; j++) { out_derx[j] = out_dery[j] = out_derz[j] = 0.0; }
    for (int m = 0; m < P.alpha_moments_count; m++) S.moment_vals[m] = 0.0;

    // ---- Pass 1: tables stored as columns over the neighbors, then moments ----
    const size_t n = mtpr_flat_stride(count);
    double* const cpow = S.nbr;                       // [(a*max_pow + k)*n + j] = v_a^k of neighbor j
    double* const rad  = cpow + 3 * max_pow * n;      // [((mu*max_pow + k)*2 + {0: val, 1: der/d})*n + j]
    double* const rsum = rad + 2 * K * max_pow * n;   // [(mu*2 + {0: val, 1: der})*n + j] radial functions
    double* const tmp  = rsum + 2 * K * n;            // [4*n]
    // A site energy gradient needs the Chebyshev values and the inverse
    // distance powers already computed below. Reuse rsum after pass 1.
    double* const basis = GRADE ? tmp + 4*n : nullptr;
    double* const invpow = GRADE ? basis + R*n : nullptr;
    for (int j = 0; j < count; j++) {
        const double d = dists[j];
        const double v0 = vx[j], v1 = vy[j], v2 = vz[j];

        mtpr_flat_radial(P, d, S.rb_vals, S.rb_ders);
        for (int xi = 0; xi < R; xi++) { S.rb_vals[xi] *= P.scaling; S.rb_ders[xi] *= P.scaling; }

        if (GRADE)
            for (int xi = 0; xi < R; ++xi) basis[j*R + xi] = S.rb_vals[xi];

        double c0 = 1.0, c1 = 1.0, c2 = 1.0;
        cpow[(0*max_pow)*n + j] = 1.0; cpow[(1*max_pow)*n + j] = 1.0; cpow[(2*max_pow)*n + j] = 1.0;
        for (int k = 1; k < max_pow; k++) {
            c0 *= v0; c1 *= v1; c2 *= v2;
            cpow[(0*max_pow + k)*n + j] = c0;
            cpow[(1*max_pow + k)*n + j] = c1;
            cpow[(2*max_pow + k)*n + j] = c2;
        }

        const int type_outer = nbr_type[j];
        const int coeff_pair_base = (type_central * C + type_outer) * K * R;

        // radial functions and their derivatives
        for (int mu = 0; mu < K; mu++) {
            double v = 0.0, dv = 0.0;
            const int cbase = coeff_pair_base + mu * R;
            for (int xi = 0; xi < R; xi++) {
                const double c = P.coeffs[cbase + xi];
                v += c * S.rb_vals[xi];
                dv += c * S.rb_ders[xi];
            }
            rsum[(mu*2 + 0)*n + j] = v;
            rsum[(mu*2 + 1)*n + j] = dv;
        }

        // Repulsive term, only for RBChebyshev_repuls basis
        if (P.repuls && d < P.rb_min) {
            const double m = 10000.0;
            site_energy += m * (exp(-10.0*(d-1.0)) - exp(-10.0*(P.rb_min-1.0)));
            const double f = -10.0 * m * (exp(-10.0*(d-1.0)) / d);
            out_derx[j] += f * v0; out_dery[j] += f * v1; out_derz[j] += f * v2;
        }
    }

    // radial part per (mu, k), a column over the neighbors at a time
    {
        double* __restrict__ dk = tmp;            // d^k
        double* __restrict__ ipk = tmp + n;       // 1 / d^k
        for (int j = 0; j < count; j++) dk[j] = 1.0;
        for (int k = 0; k < max_pow; k++) {
            if (k > 0) for (int j = 0; j < count; j++) dk[j] *= dists[j];
            if (k > 0) for (int j = 0; j < count; j++) ipk[j] = 1.0 / dk[j];
            else       for (int j = 0; j < count; j++) ipk[j] = 1.0;
            if (GRADE)
                for (int j = 0; j < count; ++j) invpow[k*n+j] = ipk[j];
            for (int mu = 0; mu < K; mu++) {
                const double* __restrict__ v  = rsum + (mu*2 + 0)*n;
                const double* __restrict__ dv = rsum + (mu*2 + 1)*n;
                double* __restrict__ val = rad + ((mu*max_pow + k)*2 + 0)*n;
                double* __restrict__ dod = rad + ((mu*max_pow + k)*2 + 1)*n;
                for (int j = 0; j < count; j++) {
                    const double vl = v[j] * ipk[j];
                    const double der = dv[j] * ipk[j] - k * vl / dists[j];
                    val[j] = vl;
                    dod[j] = der / dists[j];
                }
            }
        }
    }

    // Basic moments, summed in neighbor order as the reference does. Four at a time, so that
    // the four sequential sums overlap.
    int ib = 0;
    for (; ib + 4 <= aib_count; ib += 4) {
        for (int b = 0; b < 4; b++)
            mtpr_flat_moment_terms(P, ib + b, rad, cpow, n, count, tmp + b*n);
        const double* __restrict__ t0 = tmp;
        const double* __restrict__ t1 = tmp + n;
        const double* __restrict__ t2 = tmp + 2*n;
        const double* __restrict__ t3 = tmp + 3*n;
        double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
        for (int j = 0; j < count; j++) {
            m0 += t0[j]; m1 += t1[j]; m2 += t2[j]; m3 += t3[j];
        }
        S.moment_vals[ib] = m0; S.moment_vals[ib + 1] = m1;
        S.moment_vals[ib + 2] = m2; S.moment_vals[ib + 3] = m3;
    }
    for (; ib < aib_count; ib++) {
        mtpr_flat_moment_terms(P, ib, rad, cpow, n, count, tmp);
        double m = 0.0;
        for (int j = 0; j < count; j++) m += tmp[j];
        S.moment_vals[ib] = m;
    }

    // ---- Non-elementary moments (times chain forward, mtpr.cpp:987-992) ----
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

    // ---- Site energy (mtpr.cpp:995-998) ----
    const int lin = P.Rsize;                    // linear block base
    site_energy += P.coeffs[lin + type_central];
    for (int i = 0; i < P.alpha_scalar_moments; i++)
        site_energy += P.coeffs[lin + C + i] * S.moment_vals[P.amm[i]];
    *out_energy = site_energy;

    // ---- Backprop (mtpr.cpp:1004-1032) ----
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

    if (GRADE) {
        for (int i = 0; i < lin + C; ++i) gradient[i] = 0;
        gradient[lin + type_central] = 1;
        for (int i = 0; i < P.alpha_scalar_moments; ++i)
            gradient[lin + C + i] = S.moment_vals[P.amm[i]];
        for (size_t j = 0; j < K*n; ++j) rsum[j] = 0;
    }

    // ---- Pass 2: derivatives w.r.t. each neighbor, one basic moment at a time ----
    for (int i = 0; i < aib_count; i++) {
        const int mu = P.aib[i*4 + 0];
        const int ax = P.aib[i*4 + 1];
        const int ay = P.aib[i*4 + 2];
        const int az = P.aib[i*4 + 3];
        const double sd = S.se_ders[i];
        const double* __restrict__ val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
        const double* __restrict__ dod = val + n;
        const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
        const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
        const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;
        const double* qx = (ax != 0) ? cpow + (0*max_pow + ax - 1)*n : p0;
        const double* qy = (ay != 0) ? cpow + (1*max_pow + ay - 1)*n : p0;
        const double* qz = (az != 0) ? cpow + (2*max_pow + az - 1)*n : p0;

        if (GRADE) {
            // dE / d(radial function mu) for each neighbor. Contract
            // with the basis once per mu, not once per basic moment.
            double* __restrict__ angular = rsum + mu*n;
            const double* __restrict__ pk = invpow + (ax+ay+az)*n;
            for (int j = 0; j < count; ++j)
                angular[j] += sd * (pk[j] * (p0[j]*p1[j]*p2[j]));
        }
        switch (4*(ax != 0) + 2*(ay != 0) + (az != 0)) {
#define MLIP_FLAT_PASS2(X, Y, Z) mtpr_flat_pass2_loop<X, Y, Z>(count, sd, ax, ay, az, val, dod, p0, p1, p2, \
                                     qx, qy, qz, vx, vy, vz, out_derx, out_dery, out_derz); break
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
        for (int j = 0; j < count; ++j) {
            double* __restrict__ g = gradient + (type_central*C + nbr_type[j])*K*R;
            for (int mu = 0; mu < K; ++mu) {
                const double a = rsum[mu*n+j];
                for (int xi = 0; xi < R; ++xi)
                    g[mu*R+xi] += a * basis[j*R+xi];
            }
        }
    }
}

#endif // MLIP_MTPR_FLAT_CORE_H
