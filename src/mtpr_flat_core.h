/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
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
//! nbr [mtpr_flat_nbr_scratch(P) * count].
struct MtprFlatScratch
{
    double* rb_vals;
    double* rb_ders;
    double* moment_vals;
    double* se_ders;    // site_energy_ders_wrt_moments
    double* nbr;        // tables stored as columns over the neighbors, see mtpr_flat_site
};

//! Number of doubles of MtprFlatScratch::nbr needed per neighbor.
MLIP_HD inline int mtpr_flat_nbr_scratch(const MtprFlatPot& P)
{
    return 3 * P.max_aib_pow + 2 * P.K * P.max_aib_pow + 2 * P.K + 2;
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
MLIP_HD inline void mtpr_flat_site(
    const MtprFlatPot& P,
    const MtprFlatScratch& S,
    int count,
    int type_central,          // relative type (0..C-1)
    const double* vx, const double* vy, const double* vz,
    const double* dists,
    const int* nbr_type,       // relative types of neighbors
    double* out_energy,
    double* out_derx, double* out_dery, double* out_derz)
{
    const int C = P.C, K = P.K, R = P.R;
    const int aib_count = P.aib_count;
    const int max_pow = P.max_aib_pow;

    double site_energy = 0.0;

    // zero outputs and moment accumulators
    for (int j = 0; j < count; j++) { out_derx[j] = out_dery[j] = out_derz[j] = 0.0; }
    for (int m = 0; m < P.alpha_moments_count; m++) S.moment_vals[m] = 0.0;

    // ---- Pass 1: tables stored as columns over the neighbors, then moments ----
    const size_t n = (size_t)count;
    double* const cpow = S.nbr;                       // [(a*max_pow + k)*n + j] = v_a^k of neighbor j
    double* const rad  = cpow + 3 * max_pow * n;      // [((mu*max_pow + k)*2 + {0: val, 1: der/d})*n + j]
    double* const rsum = rad + 2 * K * max_pow * n;   // [(mu*2 + {0: val, 1: der})*n + j] radial functions
    double* const tmp  = rsum + 2 * K * n;            // [2*n]
    for (int j = 0; j < count; j++) {
        const double d = dists[j];
        const double v0 = vx[j], v1 = vy[j], v2 = vz[j];

        mtpr_flat_radial(P, d, S.rb_vals, S.rb_ders);
        for (int xi = 0; xi < R; xi++) { S.rb_vals[xi] *= P.scaling; S.rb_ders[xi] *= P.scaling; }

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

    for (int i = 0; i < aib_count; i++) {
        const int mu = P.aib[i*4 + 0];
        const int ax = P.aib[i*4 + 1];
        const int ay = P.aib[i*4 + 2];
        const int az = P.aib[i*4 + 3];
        const double* __restrict__ val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
        const double* __restrict__ p0 = cpow + (0*max_pow + ax)*n;
        const double* __restrict__ p1 = cpow + (1*max_pow + ay)*n;
        const double* __restrict__ p2 = cpow + (2*max_pow + az)*n;
        double* __restrict__ t = tmp;
        for (int j = 0; j < count; j++)
            t[j] = val[j] * (p0[j] * p1[j] * p2[j]);
        double m = 0.0;                         // summed in neighbor order, as the reference does
        for (int j = 0; j < count; j++) m += t[j];
        S.moment_vals[i] = m;
    }

    // ---- Non-elementary moments (times chain forward, mtpr.cpp:987-992) ----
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

    for (int i = P.ait_count - 1; i >= 0; i--) {
        const int i0 = P.ait[i*4 + 0], i1 = P.ait[i*4 + 1];
        const int c2 = P.ait[i*4 + 2],  i3 = P.ait[i*4 + 3];
        const double a0 = S.moment_vals[i0];
        const double a1 = S.moment_vals[i1];
        S.se_ders[i1] += S.se_ders[i3] * c2 * a0;
        S.se_ders[i0] += S.se_ders[i3] * c2 * a1;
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
        double* __restrict__ m0 = tmp;
        double* __restrict__ gx = out_derx;
        double* __restrict__ gy = out_dery;
        double* __restrict__ gz = out_derz;

        for (int j = 0; j < count; j++)
            m0[j] = p0[j] * p1[j] * p2[j] * dod[j];

        if (ax != 0) {
            const double* __restrict__ q = cpow + (0*max_pow + ax - 1)*n;
            for (int j = 0; j < count; j++)
                gx[j] += sd * (m0[j] * vx[j] + val[j] * ax * q[j] * p1[j] * p2[j]);
        } else
            for (int j = 0; j < count; j++) gx[j] += sd * (m0[j] * vx[j]);

        if (ay != 0) {
            const double* __restrict__ q = cpow + (1*max_pow + ay - 1)*n;
            for (int j = 0; j < count; j++)
                gy[j] += sd * (m0[j] * vy[j] + val[j] * ay * p0[j] * q[j] * p2[j]);
        } else
            for (int j = 0; j < count; j++) gy[j] += sd * (m0[j] * vy[j]);

        if (az != 0) {
            const double* __restrict__ q = cpow + (2*max_pow + az - 1)*n;
            for (int j = 0; j < count; j++)
                gz[j] += sd * (m0[j] * vz[j] + val[j] * az * p0[j] * p1[j] * q[j]);
        } else
            for (int j = 0; j < count; j++) gz[j] += sd * (m0[j] * vz[j]);
    }
}

#endif // MLIP_MTPR_FLAT_CORE_H
