/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   Gradient parity test: compares the gradient w.r.t. the coefficients of a random linear
 *   combination of energy, forces and stresses given by the general loop of
 *   MLMTPR::AccumulateCombinationGrad (fast_site_energy = false) and by the default
 *   regrouped path, on a set of configurations. The two differ by round-off only.
 *
 *   Usage:  grad_parity_test <potential.mtp> <configs.cfg> [tol]
 *   Reports the max abs difference relative to the largest gradient component of each
 *   configuration; exit 0 if it is < tol (default 1e-9), else 1.
 */
#include "../mtpr.h"
#include "../configuration.h"

#include <cstdio>
#include <cmath>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::printf("usage: %s <potential> <configs> [tol]\n", argv[0]);
        return 2;
    }
    const double tol = (argc > 3) ? std::stod(argv[3]) : 1e-9;

    MLMTPR ref(argv[1]);
    ref.fast_site_energy = false;
    MLMTPR fast(argv[1]);

    std::vector<Configuration> cfgs = LoadCfgs(argv[2]);
    std::printf("Loaded %zu configuration(s) from %s\n", cfgs.size(), argv[2]);

    std::mt19937 gen(12345);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    double worst = 0.0;
    for (int pass = 0; pass < 2; pass++)            // pass 0: energy, forces and stresses; pass 1: energy only
        for (size_t ic = 0; ic < cfgs.size(); ic++) {
            Configuration a = cfgs[ic];
            Configuration b = cfgs[ic];

            const double ew = uni(gen);
            std::vector<Vector3> fw(a.size());
            Matrix3 sw;
            for (int i = 0; i < a.size(); i++)
                for (int k = 0; k < 3; k++) fw[i][k] = (pass == 0) ? uni(gen) : 0.0;
            for (int p = 0; p < 3; p++)
                for (int q = 0; q < 3; q++) sw[p][q] = (pass == 0) ? uni(gen) : 0.0;

            std::vector<double> ga(ref.CoeffCount(), 0.0), gb(fast.CoeffCount(), 0.0);
            ref.AccumulateEFSCombinationGrad(a, ew, fw, sw, ga);
            fast.AccumulateEFSCombinationGrad(b, ew, fw, sw, gb);

            double scale = 0.0, diff = 0.0;
            for (size_t k = 0; k < ga.size(); k++) {
                scale = std::max(scale, std::fabs(ga[k]));
                diff = std::max(diff, std::fabs(ga[k] - gb[k]));
            }
            if (scale > 0.0) worst = std::max(worst, diff / scale);
        }

    std::printf("max relative gradient difference = %.3e\n", worst);
    if (worst < tol) {
        std::printf("GRADIENT PARITY PASS  (%.3e < tol %.1e)\n", worst, tol);
        return 0;
    }
    std::printf("GRADIENT PARITY FAIL  (%.3e >= tol %.1e)\n", worst, tol);
    return 1;
}
