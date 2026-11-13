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
 *   production path), P32, M1, M2, Tab32 (per-neighbor part only), Chain32 (moments and chain only),
 *   P32e (P32 with the site energy sum in FP64).
 *   Per variant: energy error per atom (max, RMS, mean), force component error (max, RMS, RMS relative
 *   to the RMS force), stress error (max, GPa). Per site, from the FP64 run: the cancellation factor
 *   kappa = sum_i |c_i B_i| / |sum_i c_i B_i| and the scale sum_i |c_i B_i|.
 */
#include "precision_mtpr.h"
#include "../configuration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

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
