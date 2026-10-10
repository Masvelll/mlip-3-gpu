/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   CPU parity test: compares the general MLMTPR site-energy loop (fast_site_energy
 *   = false) against the default fast path (flat evaluator, mtpr_flat_core.h) on a set
 *   of configurations, reporting max abs errors on energy, every force component, and
 *   every stress component.
 *
 *   Usage:  parity_test <potential.mtp> <configs.cfg> [tol] [scale]
 *   Exit 0 if all errors < tol (default 1e-9), else 1. scale (default 1) deforms every
 *   configuration isotropically, e.g. 0.7 to reach distances below min_dist.
 */
#include "../mtpr.h"
#include "../configuration.h"

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::printf("usage: %s <potential> <configs> [tol] [scale]\n", argv[0]);
        return 2;
    }
    const std::string pot_fnm = argv[1];
    const std::string cfg_fnm = argv[2];
    const double tol = (argc > 3) ? std::stod(argv[3]) : 1e-9;
    const double scale = (argc > 4) ? std::stod(argv[4]) : 1.0;

    MLMTPR ref(pot_fnm);
    ref.fast_site_energy = false;
    MLMTPR flat(pot_fnm);

    std::vector<Configuration> cfgs = LoadCfgs(cfg_fnm);
    std::printf("Loaded %zu configuration(s) from %s\n", cfgs.size(), cfg_fnm.c_str());

    double max_e = 0.0, max_f = 0.0, max_s = 0.0;
    double max_e_rel = 0.0;
    int worst_cfg = -1;

    for (size_t ic = 0; ic < cfgs.size(); ic++) {
        if (scale != 1.0)
            cfgs[ic].Deform(Matrix3(scale, 0, 0, 0, scale, 0, 0, 0, scale));
        Configuration a = cfgs[ic];
        Configuration b = cfgs[ic];

        ref.CalcEFS(a);
        flat.CalcEFS(b);

        double de = std::fabs(a.energy - b.energy);
        double de_rel = de / (std::fabs(a.energy) + 1e-300);
        if (de > max_e) { max_e = de; worst_cfg = (int)ic; }
        max_e_rel = std::max(max_e_rel, de_rel);

        for (int i = 0; i < a.size(); i++)
            for (int k = 0; k < 3; k++)
                max_f = std::max(max_f, std::fabs(a.force(i, k) - b.force(i, k)));

        for (int p = 0; p < 3; p++)
            for (int q = 0; q < 3; q++)
                max_s = std::max(max_s, std::fabs(a.stresses[p][q] - b.stresses[p][q]));
    }

    std::printf("max |dE|            = %.3e   (max rel = %.3e, worst cfg #%d)\n",
                max_e, max_e_rel, worst_cfg);
    std::printf("max |dF component|  = %.3e\n", max_f);
    std::printf("max |dStress comp.| = %.3e\n", max_s);

    double worst = std::max(max_e, std::max(max_f, max_s));
    if (worst < tol) {
        std::printf("PARITY PASS  (worst %.3e < tol %.1e)\n", worst, tol);
        return 0;
    }
    std::printf("PARITY FAIL  (worst %.3e >= tol %.1e)\n", worst, tol);
    return 1;
}
