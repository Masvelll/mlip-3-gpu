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

//! Per-neighborhood scratch, pre-sized to config maxima (no allocation in the hot path).
//! Sizes: rb_vals/rb_ders [R]; dpow [max_aib_pow]; cpow [3*max_aib_pow];
//! rad [2 * K * max_aib_pow]; moment_vals/se_ders [alpha_moments_count];
//! jac [aib_count * count * 3].
struct MtprFlatScratch
{
    double* rb_vals;
    double* rb_ders;
    double* dpow;       // 1 / d^k
    double* cpow;       // laid out [k*3 + a]
    double* rad;        // radial part per (mu, k): [(mu*max_aib_pow + k)*2 + {val, der/d}]
    double* moment_vals;
    double* se_ders;    // site_energy_ders_wrt_moments
    double* jac;        // [(i*count + j)*3 + a]
};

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
//! Mirrors the general loop of MLMTPR::CalcSiteEnergyDers (mtpr.cpp) with magnetics off (M=1).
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

    // zero outputs and moment accumulators (the Jacobian is fully overwritten below)
    for (int j = 0; j < count; j++) { out_derx[j] = out_dery[j] = out_derz[j] = 0.0; }
    for (int m = 0; m < P.alpha_moments_count; m++) S.moment_vals[m] = 0.0;

    // ---- Moment accumulation (mtpr.cpp:873-984) ----
    for (int j = 0; j < count; j++) {
        const double d = dists[j];
        const double v0 = vx[j], v1 = vy[j], v2 = vz[j];

        mtpr_flat_radial(P, d, S.rb_vals, S.rb_ders);
        for (int xi = 0; xi < R; xi++) { S.rb_vals[xi] *= P.scaling; S.rb_ders[xi] *= P.scaling; }

        // power tables
        double dk = 1.0;
        S.dpow[0] = 1.0;
        S.cpow[0] = 1.0; S.cpow[1] = 1.0; S.cpow[2] = 1.0;
        for (int k = 1; k < max_pow; k++) {
            dk *= d;
            S.dpow[k] = 1.0 / dk;
            S.cpow[k*3 + 0] = S.cpow[(k-1)*3 + 0] * v0;
            S.cpow[k*3 + 1] = S.cpow[(k-1)*3 + 1] * v1;
            S.cpow[k*3 + 2] = S.cpow[(k-1)*3 + 2] * v2;
        }

        const int type_outer = nbr_type[j];
        const int coeff_pair_base = (type_central * C + type_outer) * K * R;

        // The radial part of a basic moment depends only on (mu, k = ax+ay+az), so it is
        // evaluated once per pair instead of once per basic moment. Same operations in
        // the same order as the reference loop, hence bit-identical results.
        for (int mu = 0; mu < K; mu++) {
            double v = 0.0, dv = 0.0;
            const int cbase = coeff_pair_base + mu * R;
            for (int xi = 0; xi < R; xi++) {
                const double c = P.coeffs[cbase + xi];
                v += c * S.rb_vals[xi];
                dv += c * S.rb_ders[xi];
            }
            double* rt = &S.rad[mu * max_pow * 2];
            for (int k = 0; k < max_pow; k++) {
                const double powk = S.dpow[k];
                const double val = v * powk;
                const double der = dv * powk - k * val / d;
                rt[k*2 + 0] = val;
                rt[k*2 + 1] = der / d;
            }
        }

        for (int i = 0; i < aib_count; i++) {
            const int mu = P.aib[i*4 + 0];
            const int ax = P.aib[i*4 + 1];
            const int ay = P.aib[i*4 + 2];
            const int az = P.aib[i*4 + 3];

            const double* rt = &S.rad[(mu * max_pow + ax + ay + az) * 2];
            const double val = rt[0];

            const double pow0 = S.cpow[ax*3 + 0];
            const double pow1 = S.cpow[ay*3 + 1];
            const double pow2 = S.cpow[az*3 + 2];
            double mult0 = pow0 * pow1 * pow2;

            S.moment_vals[i] += val * mult0;

            double* jr = &S.jac[(i*count + j)*3];
            mult0 *= rt[1];
            jr[0] = mult0 * v0;     // every (i, j) entry is written here exactly once: no zeroing pass
            jr[1] = mult0 * v1;
            jr[2] = mult0 * v2;

            if (ax != 0) jr[0] += val * ax * S.cpow[(ax-1)*3 + 0] * pow1 * pow2;
            if (ay != 0) jr[1] += val * ay * pow0 * S.cpow[(ay-1)*3 + 1] * pow2;
            if (az != 0) jr[2] += val * az * pow0 * pow1 * S.cpow[(az-1)*3 + 2];
        }

        // Repulsive term (mtpr.cpp:976-983), only for RBChebyshev_repuls basis
        if (P.repuls && d < P.rb_min) {
            const double m = 10000.0;
            site_energy += m * (exp(-10.0*(d-1.0)) - exp(-10.0*(P.rb_min-1.0)));
            const double f = -10.0 * m * (exp(-10.0*(d-1.0)) / d);
            out_derx[j] += f * v0; out_dery[j] += f * v1; out_derz[j] += f * v2;
        }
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

    for (int i = 0; i < aib_count; i++) {
        const double sd = S.se_ders[i];
        for (int j = 0; j < count; j++) {
            const double* jr = &S.jac[(i*count + j)*3];
            out_derx[j] += sd * jr[0];
            out_dery[j] += sd * jr[1];
            out_derz[j] += sd * jr[2];
        }
    }
}

#endif // MLIP_MTPR_FLAT_CORE_H
