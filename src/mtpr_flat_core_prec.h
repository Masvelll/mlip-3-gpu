/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 *   Precision study (fp32_inference_plan.md, stage 1): a copy of mtpr_flat_site (mtpr_flat_core.h)
 *   with the value and accumulation types as template parameters, host code only. It performs the
 *   operations of mtpr_flat_site in the same order, with the times chain in loop form; with every
 *   type double it gives the production result up to the last bits. The FP64 production header stays
 *   untouched. Stage 3 also uses this core for opt-in CPU inference in MLMTPR, and the CUDA code for
 *   the FP32 thread-per-site kernel: mtpr_flat_site_prec_core works on raw pointers (MtprPrecView)
 *   and compiles as a device routine; mtpr_flat_site_prec is its host wrapper with resizable scratch.
 */
#ifndef MLIP_MTPR_FLAT_CORE_PREC_H
#define MLIP_MTPR_FLAT_CORE_PREC_H

#include "mtpr_flat_core.h"
#include <vector>
#include <cmath>

//! Types of mtpr_flat_site_prec, one per stage of the evaluation (fp32_inference_plan.md, §3):
//! Tab: the per-neighbor tables and their arithmetic (S1, and the terms of S2 and S6);
//! Mom: the moments and their energy derivatives as stored, and the chain products (S3, S5);
//! AccMom: the sums of the basic moments over the neighbors (S2);
//! AccChain: the sums of the chain destinations (S3, S5);
//! AccE: the site energy sum (S4);
//! AccDer: the sums over the basic moments of the derivatives w.r.t. each neighbor (S6).
template <class Tab_, class Mom_, class AccMom_, class AccChain_, class AccE_, class AccDer_>
struct MtprPrec
{
    typedef Tab_ Tab;
    typedef Mom_ Mom;
    typedef AccMom_ AccMom;
    typedef AccChain_ AccChain;
    typedef AccE_ AccE;
    typedef AccDer_ AccDer;
};

typedef MtprPrec<double, double, double, double, double, double> MtprPrecP64;  //!< reference
typedef MtprPrec<float,  float,  float,  float,  float,  float>  MtprPrecP32;  //!< FP32 everywhere in the site
typedef MtprPrec<float,  float,  double, float,  double, double> MtprPrecM1;   //!< FP32, FP64 sums in S2, S4, S6
typedef MtprPrec<float,  float,  double, double, double, double> MtprPrecM2;   //!< M1 plus FP64 chain sums
typedef MtprPrec<float,  double, double, double, double, double> MtprPrecTab32;   //!< only the per-neighbor part in FP32
typedef MtprPrec<double, float,  double, float,  double, double> MtprPrecChain32; //!< only the moments and chain in FP32
typedef MtprPrec<float,  float,  float,  float,  double, float>  MtprPrecP32e;    //!< P32 with the site energy sum in FP64

//! Per-site diagnostics of the reference evaluation.
struct MtprPrecDiag
{
    double abs_terms;   //!< sum over the scalar moments of |c_i B_i|
    double max_mom;     //!< max |moment|
    double max_sed;     //!< max |dE/dmoment|
};

//! Scratch of mtpr_flat_site_prec, resized on demand.
template <class PR>
struct MtprPrecScratch
{
    typedef typename PR::Tab Tab;
    typedef typename PR::Mom Mom;
    std::vector<Tab> rb_vals, rb_ders, vx, vy, vz, d, cpow, rad, rsum, dk, ipk;
    std::vector<Mom> mom, sed;
    std::vector<typename PR::AccChain> acc;
    std::vector<typename PR::AccDer> gx, gy, gz;
};

//! Work arrays of mtpr_flat_site_prec_core for a neighborhood of n neighbors, zeroed by the core where
//! needed. Per site: rb_vals, rb_ders [R]; mom, sed, acc [alpha_moments_count]. Per neighbor: vx, vy,
//! vz, d, dk, ipk, gx, gy, gz [n]; cpow [3 * max_aib_pow * n]; rad [2 * K * max_aib_pow * n]; rsum [2 * K * n].
template <class PR>
struct MtprPrecView
{
    typename PR::Tab *rb_vals, *rb_ders, *vx, *vy, *vz, *d, *cpow, *rad, *rsum, *dk, *ipk;
    typename PR::Mom *mom, *sed;
    typename PR::AccChain *acc;
    typename PR::AccDer *gx, *gy, *gz;
};

//! Number of per-neighbor values of MtprPrecView (if all its per-neighbor types have one size).
MLIP_HD inline int mtpr_prec_nbr_scratch(const MtprFlatPot& P)
{
    return 9 + 3 * P.max_aib_pow + 2 * P.K * P.max_aib_pow + 2 * P.K;
}

MLIP_HD inline double mtpr_prec_exp(double x) { return exp(x); }
MLIP_HD inline float  mtpr_prec_exp(float x)  { return expf(x); }

template <class T>
MLIP_HD inline void mtpr_prec_radial(const MtprFlatPot& P, T d, T* vals, T* ders)
{
    const bool frozen = P.repuls && d <= (T)P.rb_min;
    if (frozen) d = (T)P.rb_min;

    const T rb_min = (T)P.rb_min, rb_max = (T)P.rb_max;
    const T mult = (T)2.0 / (rb_max - rb_min);
    const T ksi  = ((T)2.0 * d - (rb_min + rb_max)) / (rb_max - rb_min);
    const T dm   = d - rb_max;
    const T s    = (T)P.rb_scaling;

    vals[0] = s * (dm * dm);
    if (P.R > 1) vals[1] = s * (ksi * dm * dm);
    for (int i = 2; i < P.R; i++)
        vals[i] = (T)2.0 * ksi * vals[i - 1] - vals[i - 2];

    ders[0] = s * ((T)2.0 * dm);
    if (P.R > 1) ders[1] = s * (mult * dm * dm + (T)2.0 * ksi * dm);
    for (int i = 2; i < P.R; i++)
        ders[i] = (T)2.0 * (mult * vals[i - 1] + ksi * ders[i - 1]) - ders[i - 2];

    if (frozen)
        for (int i = 0; i < P.R; i++) ders[i] = (T)0.0;
}

//! mtpr_flat_site in the precision PR. Inputs and outputs are double, as from and to the caller's
//! sums over the sites (S7); the neighbor vectors and distances are rounded to PR::Tab on entry.
//! diag (optional) receives the per-site diagnostics, computed in PR's types.
template <class PR>
MLIP_HD inline void mtpr_flat_site_prec_core(const MtprFlatPot& P, const MtprPrecView<PR>& S, int count, int type_central,
                         const double* vx_in, const double* vy_in, const double* vz_in, const double* dists_in,
                         const int* nbr_type, double* out_energy,
                         double* out_derx, double* out_dery, double* out_derz, MtprPrecDiag* diag = nullptr)
{
    typedef typename PR::Tab Tab;
    typedef typename PR::Mom Mom;
    typedef typename PR::AccMom AccMom;
    typedef typename PR::AccChain AccChain;
    typedef typename PR::AccE AccE;
    typedef typename PR::AccDer AccDer;

    const int C = P.C, K = P.K, R = P.R;
    const int max_pow = P.max_aib_pow;
    const size_t n = count;

    for (int m = 0; m < P.alpha_moments_count; m++) { S.mom[m] = (Mom)0; S.sed[m] = (Mom)0; S.acc[m] = (AccChain)0; }
    for (int j = 0; j < count; j++) { S.gx[j] = (AccDer)0; S.gy[j] = (AccDer)0; S.gz[j] = (AccDer)0; }

    Tab* const vx = S.vx; Tab* const vy = S.vy; Tab* const vz = S.vz;
    Tab* const dists = S.d;
    Tab* const cpow = S.cpow;
    Tab* const rad = S.rad;
    Tab* const rsum = S.rsum;
    for (int j = 0; j < count; j++) {
        vx[j] = (Tab)vx_in[j]; vy[j] = (Tab)vy_in[j]; vz[j] = (Tab)vz_in[j]; dists[j] = (Tab)dists_in[j];
    }

    AccE site_energy = 0;

    // ---- S1: tables per neighbor ----
    for (int j = 0; j < count; j++) {
        const Tab d = dists[j];
        const Tab v0 = vx[j], v1 = vy[j], v2 = vz[j];

        mtpr_prec_radial<Tab>(P, d, S.rb_vals, S.rb_ders);
        for (int xi = 0; xi < R; xi++) { S.rb_vals[xi] *= (Tab)P.scaling; S.rb_ders[xi] *= (Tab)P.scaling; }

        Tab c0 = 1, c1 = 1, c2 = 1;
        cpow[(0*max_pow)*n + j] = 1; cpow[(1*max_pow)*n + j] = 1; cpow[(2*max_pow)*n + j] = 1;
        for (int k = 1; k < max_pow; k++) {
            c0 *= v0; c1 *= v1; c2 *= v2;
            cpow[(0*max_pow + k)*n + j] = c0;
            cpow[(1*max_pow + k)*n + j] = c1;
            cpow[(2*max_pow + k)*n + j] = c2;
        }

        const int coeff_pair_base = (type_central * C + nbr_type[j]) * K * R;
        for (int mu = 0; mu < K; mu++) {
            Tab v = 0, dv = 0;
            const int cbase = coeff_pair_base + mu * R;
            for (int xi = 0; xi < R; xi++) {
                const Tab c = (Tab)P.coeffs[cbase + xi];
                v += c * S.rb_vals[xi];
                dv += c * S.rb_ders[xi];
            }
            rsum[(mu*2 + 0)*n + j] = v;
            rsum[(mu*2 + 1)*n + j] = dv;
        }

        if (P.repuls && d < (Tab)P.rb_min) {
            const Tab m = 10000;
            site_energy += (AccE)(m * (mtpr_prec_exp((Tab)-10 * (d - 1)) - mtpr_prec_exp((Tab)-10 * ((Tab)P.rb_min - 1))));
            const Tab f = (Tab)-10 * m * (mtpr_prec_exp((Tab)-10 * (d - 1)) / d);
            S.gx[j] += (AccDer)(f * v0); S.gy[j] += (AccDer)(f * v1); S.gz[j] += (AccDer)(f * v2);
        }
    }

    {
        Tab* const dk = S.dk;
        Tab* const ipk = S.ipk;
        for (int j = 0; j < count; j++) dk[j] = 1;
        for (int k = 0; k < max_pow; k++) {
            if (k > 0) for (int j = 0; j < count; j++) dk[j] *= dists[j];
            if (k > 0) for (int j = 0; j < count; j++) ipk[j] = (Tab)1 / dk[j];
            else       for (int j = 0; j < count; j++) ipk[j] = 1;
            for (int mu = 0; mu < K; mu++) {
                const Tab* v  = rsum + (mu*2 + 0)*n;
                const Tab* dv = rsum + (mu*2 + 1)*n;
                Tab* val = rad + ((mu*max_pow + k)*2 + 0)*n;
                Tab* dod = rad + ((mu*max_pow + k)*2 + 1)*n;
                for (int j = 0; j < count; j++) {
                    const Tab vl = v[j] * ipk[j];
                    const Tab der = dv[j] * ipk[j] - (Tab)k * vl / dists[j];
                    val[j] = vl;
                    dod[j] = der / dists[j];
                }
            }
        }
    }

    // ---- S2: basic moments ----
    for (int i = 0; i < P.aib_count; i++) {
        const int mu = P.aib[i*4 + 0], ax = P.aib[i*4 + 1], ay = P.aib[i*4 + 2], az = P.aib[i*4 + 3];
        const Tab* val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
        const Tab* p0 = cpow + (0*max_pow + ax)*n;
        const Tab* p1 = cpow + (1*max_pow + ay)*n;
        const Tab* p2 = cpow + (2*max_pow + az)*n;
        AccMom m = 0;
        for (int j = 0; j < count; j++)
            m += (AccMom)(val[j] * (p0[j] * p1[j] * p2[j]));
        S.mom[i] = (Mom)m;
        S.acc[i] = (AccChain)S.mom[i];
    }

    // ---- S3: times chain forward. Each destination sums in AccChain and is stored as Mom ----
    for (int i = 0; i < P.ait_count; i++) {
        const Mom a0 = S.mom[P.ait[i*4 + 0]];
        const Mom a1 = S.mom[P.ait[i*4 + 1]];
        const Mom c2 = (Mom)P.ait[i*4 + 2];
        const int x = P.ait[i*4 + 3];
        S.acc[x] += (AccChain)(c2 * a0 * a1);
        S.mom[x] = (Mom)S.acc[x];
    }

    // ---- S4: site energy ----
    const int lin = P.Rsize;
    site_energy += (AccE)P.coeffs[lin + type_central];
    double abs_terms = 0.0;
    for (int i = 0; i < P.alpha_scalar_moments; i++) {
        const Mom t = (Mom)P.coeffs[lin + C + i] * S.mom[P.amm[i]];
        site_energy += (AccE)t;
        abs_terms += (double)t < 0.0 ? -(double)t : (double)t;
    }
    *out_energy = (double)site_energy;

    // ---- S5: times chain backward ----
    for (int m = 0; m < P.alpha_moments_count; m++) S.acc[m] = 0;
    for (int i = 0; i < P.alpha_scalar_moments; i++) {
        S.sed[P.amm[i]] = (Mom)P.coeffs[lin + C + i];
        S.acc[P.amm[i]] = (AccChain)S.sed[P.amm[i]];
    }
    for (int i = P.ait_count - 1; i >= 0; i--) {
        const int i0 = P.ait[i*4 + 0], i1 = P.ait[i*4 + 1];
        const Mom c2 = (Mom)P.ait[i*4 + 2];
        const int i3 = P.ait[i*4 + 3];
        const Mom a0 = S.mom[i0], a1 = S.mom[i1];
        S.acc[i1] += (AccChain)(S.sed[i3] * c2 * a0);
        S.sed[i1] = (Mom)S.acc[i1];
        S.acc[i0] += (AccChain)(S.sed[i3] * c2 * a1);
        S.sed[i0] = (Mom)S.acc[i0];
    }

    if (diag) {
        diag->abs_terms = abs_terms;
        diag->max_mom = diag->max_sed = 0.0;
        for (int m = 0; m < P.alpha_moments_count; m++) {
            const double am = (double)S.mom[m] < 0.0 ? -(double)S.mom[m] : (double)S.mom[m];
            const double as = (double)S.sed[m] < 0.0 ? -(double)S.sed[m] : (double)S.sed[m];
            if (am > diag->max_mom) diag->max_mom = am;
            if (as > diag->max_sed) diag->max_sed = as;
        }
    }

    // ---- S6: derivatives w.r.t. each neighbor ----
    for (int i = 0; i < P.aib_count; i++) {
        const int mu = P.aib[i*4 + 0], ax = P.aib[i*4 + 1], ay = P.aib[i*4 + 2], az = P.aib[i*4 + 3];
        const Tab sd = (Tab)S.sed[i];
        const Tab* val = rad + ((mu*max_pow + ax + ay + az)*2)*n;
        const Tab* dod = val + n;
        const Tab* p0 = cpow + (0*max_pow + ax)*n;
        const Tab* p1 = cpow + (1*max_pow + ay)*n;
        const Tab* p2 = cpow + (2*max_pow + az)*n;
        const Tab* qx = (ax != 0) ? cpow + (0*max_pow + ax - 1)*n : p0;
        const Tab* qy = (ay != 0) ? cpow + (1*max_pow + ay - 1)*n : p0;
        const Tab* qz = (az != 0) ? cpow + (2*max_pow + az - 1)*n : p0;
        for (int j = 0; j < count; j++) {
            const Tab m0 = p0[j] * p1[j] * p2[j] * dod[j];
            Tab tx = m0 * vx[j], ty = m0 * vy[j], tz = m0 * vz[j];
            if (ax != 0) tx += val[j] * (Tab)ax * qx[j] * p1[j] * p2[j];
            if (ay != 0) ty += val[j] * (Tab)ay * p0[j] * qy[j] * p2[j];
            if (az != 0) tz += val[j] * (Tab)az * p0[j] * p1[j] * qz[j];
            S.gx[j] += (AccDer)(sd * tx);
            S.gy[j] += (AccDer)(sd * ty);
            S.gz[j] += (AccDer)(sd * tz);
        }
    }
    for (int j = 0; j < count; j++) {
        out_derx[j] = (double)S.gx[j];
        out_dery[j] = (double)S.gy[j];
        out_derz[j] = (double)S.gz[j];
    }
}

//! Host form of mtpr_flat_site_prec_core: sizes the scratch for the neighborhood and runs the core.
template <class PR>
void mtpr_flat_site_prec(const MtprFlatPot& P, MtprPrecScratch<PR>& S, int count, int type_central,
                         const double* vx_in, const double* vy_in, const double* vz_in, const double* dists_in,
                         const int* nbr_type, double* out_energy,
                         double* out_derx, double* out_dery, double* out_derz, MtprPrecDiag* diag = nullptr)
{
    const size_t n = count > 0 ? count : 1;
    const size_t mp = P.max_aib_pow, K = P.K, amc = P.alpha_moments_count;
    S.rb_vals.resize(P.R); S.rb_ders.resize(P.R);
    S.vx.resize(n); S.vy.resize(n); S.vz.resize(n); S.d.resize(n);
    S.cpow.resize(3 * mp * n); S.rad.resize(2 * K * mp * n); S.rsum.resize(2 * K * n);
    S.dk.resize(n); S.ipk.resize(n);
    S.mom.resize(amc); S.sed.resize(amc); S.acc.resize(amc);
    S.gx.resize(n); S.gy.resize(n); S.gz.resize(n);
    const MtprPrecView<PR> V = { S.rb_vals.data(), S.rb_ders.data(), S.vx.data(), S.vy.data(), S.vz.data(), S.d.data(),
                                 S.cpow.data(), S.rad.data(), S.rsum.data(), S.dk.data(), S.ipk.data(),
                                 S.mom.data(), S.sed.data(), S.acc.data(), S.gx.data(), S.gy.data(), S.gz.data() };
    mtpr_flat_site_prec_core<PR>(P, V, count, type_central, vx_in, vy_in, vz_in, dists_in, nbr_type,
                                 out_energy, out_derx, out_dery, out_derz, diag);
}

#endif // MLIP_MTPR_FLAT_CORE_PREC_H
