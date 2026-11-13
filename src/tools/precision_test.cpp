/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   Precision study (fp32_inference_plan.md, stage 1): evaluates every configuration of a set with the
 *   production CPU path (FP64) and with mtpr_flat_site_prec in each precision variant, and reports the
 *   errors against FP64 next to the potential's own error against the reference data of the set.
 *
 *   Usage:  precision_test <potential.mtp> <configs.cfg> [max_cfgs]
 *
 *   Variants (mtpr_flat_core_prec.h): P64 (the templated copy in FP64: checks it against the
 *   production path), P32, M1, M2, Tab32 (per-neighbor part only), Chain32 (moments and chain only).
 *   Per variant: energy error per atom (max, RMS, mean), force component error (max, RMS, RMS relative
 *   to the RMS force), stress error (max, GPa). Per site, from the FP64 run: the cancellation factor
 *   kappa = sum_i |c_i B_i| / |sum_i c_i B_i| and the scale sum_i |c_i B_i|.
 */
#include "../mtpr.h"
#include "../mtpr_flat_core_prec.h"
#include "../configuration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

class MLMTPR_prec : public MLMTPR
{
public:
    int variant = -1;                       //!< -1: production path, otherwise an index into kVariants
    std::vector<MtprPrecDiag> diags;        //!< per site of the last CalcEFS, when collect_diag
    std::vector<double> lin_energy;         //!< per site: sum_i c_i B_i (site energy minus the type constant)
    bool collect_diag = false;

    explicit MLMTPR_prec(const std::string& fnm) : MLMTPR(fnm)
    {
        if (!GetFlatPot(P_, aib_, ait_, amm_))
            ERROR("precision_test supports only non-magnetic potentials with the RBChebyshev[_repuls] basis");
    }

protected:
    void CalcSiteEnergyDers(const Neighborhood& nbh) override
    {
        if (variant < 0) { MLMTPR::CalcSiteEnergyDers(nbh); return; }
        const int count = nbh.count;
        vx_.resize(count); vy_.resize(count); vz_.resize(count); types_.resize(count);
        dx_.resize(count); dy_.resize(count); dz_.resize(count);
        for (int j = 0; j < count; j++) {
            vx_[j] = nbh.vecs[j][0]; vy_[j] = nbh.vecs[j][1]; vz_[j] = nbh.vecs[j][2];
            types_[j] = type_from_atomic_number(nbh.types[j]);
        }
        const int tc = type_from_atomic_number(nbh.my_type);
        MtprPrecDiag dg;
        MtprPrecDiag* pd = collect_diag ? &dg : nullptr;
        double e = 0.0;
#define MLIP_PREC_CALL(PR, S) mtpr_flat_site_prec<PR>(P_, S, count, tc, vx_.data(), vy_.data(), vz_.data(), \
            nbh.dists.data(), types_.data(), &e, dx_.data(), dy_.data(), dz_.data(), pd); break
        switch (variant) {
            case 0: MLIP_PREC_CALL(MtprPrecP64, s64_);
            case 1: MLIP_PREC_CALL(MtprPrecP32, s32_);
            case 2: MLIP_PREC_CALL(MtprPrecM1, sm1_);
            case 3: MLIP_PREC_CALL(MtprPrecM2, sm2_);
            case 4: MLIP_PREC_CALL(MtprPrecTab32, st_);
            default: MLIP_PREC_CALL(MtprPrecChain32, sc_);
        }
#undef MLIP_PREC_CALL
        buff_site_energy_ = e;
        buff_site_energy_ders_.resize(count);
        for (int j = 0; j < count; j++)
            buff_site_energy_ders_[j] = Vector3(dx_[j], dy_[j], dz_[j]);
        buff_se_ders_wrt_magmom_neigh_.assign(count, 0.0);
        buff_se_ders_wrt_magmom_central_ = 0;
        if (collect_diag) {
            diags.push_back(dg);
            lin_energy.push_back(e - regression_coeffs[Rsize() + tc]);
        }
    }

private:
    MtprFlatPot P_{};
    std::vector<int> aib_, ait_, amm_;
    std::vector<double> vx_, vy_, vz_, dx_, dy_, dz_;
    std::vector<int> types_;
    MtprPrecScratch<MtprPrecP64> s64_;
    MtprPrecScratch<MtprPrecP32> s32_;
    MtprPrecScratch<MtprPrecM1> sm1_;
    MtprPrecScratch<MtprPrecM2> sm2_;
    MtprPrecScratch<MtprPrecTab32> st_;
    MtprPrecScratch<MtprPrecChain32> sc_;
};

static const char* kVariants[] = { "P64", "P32", "M1", "M2", "Tab32", "Chain32" };
static const int kNumVariants = 6;

struct ErrStats
{
    double e_max = 0, e_sq = 0, e_sum = 0;     // per atom
    double f_max = 0, f_sq = 0;                 // per component
    double s_max = 0;                           // GPa
    long n_cfg = 0, n_f = 0, n_s = 0;
    void add_e(double d) { e_max = std::max(e_max, std::fabs(d)); e_sq += d * d; e_sum += d; n_cfg++; }
    void add_f(double d) { f_max = std::max(f_max, std::fabs(d)); f_sq += d * d; n_f++; }
    void add_s(double d) { s_max = std::max(s_max, std::fabs(d)); n_s++; }
    double e_rms() const { return n_cfg ? std::sqrt(e_sq / n_cfg) : 0; }
    double f_rms() const { return n_f ? std::sqrt(f_sq / n_f) : 0; }
};

static double percentile(std::vector<double> v, double q)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5))];
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::printf("usage: %s <potential> <configs> [max_cfgs]\n", argv[0]);
        return 2;
    }
    const std::string pot_fnm = argv[1];
    const std::string cfg_fnm = argv[2];
    const size_t max_cfgs = (argc > 3) ? std::stoul(argv[3]) : (size_t)-1;
    const double eVA3_to_GPa = 160.21766208;

    MLMTPR_prec pot(pot_fnm);
    std::vector<Configuration> cfgs = LoadCfgs(cfg_fnm);
    if (cfgs.size() > max_cfgs) cfgs.resize(max_cfgs);
    long n_atoms = 0;
    for (auto& c : cfgs) n_atoms += c.size();
    std::printf("potential %s: %d basis functions\n", pot_fnm.c_str(), pot.alpha_count);
    std::printf("set %s: %zu configurations, %ld atoms\n", cfg_fnm.c_str(), cfgs.size(), n_atoms);

    ErrStats fit, err[kNumVariants];
    double f_ref_sq = 0; long f_ref_n = 0;
    std::vector<double> kappa, scale;
    double max_mom = 0, max_sed = 0;

    for (size_t ic = 0; ic < cfgs.size(); ic++) {
        const Configuration& orig = cfgs[ic];
        const int N = orig.size();
        const double vol = std::fabs(orig.lattice.det());

        Configuration ref = orig;
        pot.variant = -1;
        pot.CalcEFS(ref);

        if (orig.has_energy() && orig.has_forces()) {
            fit.add_e((ref.energy - orig.energy) / N);
            for (int i = 0; i < N; i++)
                for (int k = 0; k < 3; k++) fit.add_f(ref.force(i, k) - orig.force(i, k));
        }
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 3; k++) { f_ref_sq += ref.force(i, k) * ref.force(i, k); f_ref_n++; }

        for (int v = 0; v < kNumVariants; v++) {
            Configuration c = orig;
            pot.variant = v;
            pot.collect_diag = (v == 0);
            pot.diags.clear(); pot.lin_energy.clear();
            pot.CalcEFS(c);
            err[v].add_e((c.energy - ref.energy) / N);
            for (int i = 0; i < N; i++)
                for (int k = 0; k < 3; k++) err[v].add_f(c.force(i, k) - ref.force(i, k));
            if (vol > 0)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        err[v].add_s((c.stresses[a][b] - ref.stresses[a][b]) / vol * eVA3_to_GPa);
            if (v == 0)
                for (size_t s = 0; s < pot.diags.size(); s++) {
                    scale.push_back(pot.diags[s].abs_terms);
                    kappa.push_back(pot.diags[s].abs_terms / std::max(std::fabs(pot.lin_energy[s]), 1e-300));
                    max_mom = std::max(max_mom, pot.diags[s].max_mom);
                    max_sed = std::max(max_sed, pot.diags[s].max_sed);
                }
        }
        pot.collect_diag = false;
    }
    const double f_ref_rms = std::sqrt(f_ref_sq / std::max(f_ref_n, 1L));

    std::printf("\nper site (FP64): kappa median %.3g, p99 %.3g, max %.3g;  sum|c_i B_i| median %.3g eV, max %.3g eV\n",
                percentile(kappa, 0.5), percentile(kappa, 0.99), percentile(kappa, 1.0),
                percentile(scale, 0.5), percentile(scale, 1.0));
    std::printf("                 max |moment| %.3g, max |dE/dmoment| %.3g\n", max_mom, max_sed);
    std::printf("RMS force (FP64) %.4f eV/A\n", f_ref_rms);
    if (fit.n_cfg)
        std::printf("fit vs data:     E RMS %8.3f meV/atom   F RMS %8.2f meV/A   (max %.1f meV/A)\n",
                    1e3 * fit.e_rms(), 1e3 * fit.f_rms(), 1e3 * fit.f_max);

    std::printf("\n%-8s %11s %11s %11s | %11s %11s %9s %9s | %10s\n", "variant",
                "E max", "E RMS", "E mean", "F max", "F RMS", "F/Frms", "F/fitF", "S max");
    std::printf("%-8s %11s %11s %11s | %11s %11s %9s %9s | %10s\n", "",
                "meV/atom", "meV/atom", "meV/atom", "meV/A", "meV/A", "", "", "MPa");
    for (int v = 0; v < kNumVariants; v++) {
        const ErrStats& s = err[v];
        std::printf("%-8s %11.3e %11.3e %11.3e | %11.3e %11.3e %9.2e %9.2e | %10.3e\n", kVariants[v],
                    1e3 * s.e_max, 1e3 * s.e_rms(), 1e3 * s.e_sum / std::max(s.n_cfg, 1L),
                    1e3 * s.f_max, 1e3 * s.f_rms(), s.f_rms() / f_ref_rms,
                    fit.n_f ? s.f_rms() / fit.f_rms() : 0.0, 1e3 * s.s_max);
    }
    return 0;
}
