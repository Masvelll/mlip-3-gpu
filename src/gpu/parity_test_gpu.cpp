/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   Phase 2 parity test: runs the CUDA site kernel over each configuration, scatters the
 *   per-site energies/derivatives on the host (exactly as basic_mlip.cpp:303-319), and
 *   compares energy/forces/stresses against the reference MLMTPR::CalcEFS. Also checks
 *   the production path MLMTPR_cuda::CalcEFS (forces/virial scattered on the device).
 *
 *   Usage:  parity_test_gpu <potential> <configs> [tol]
 */
#include "mtpr_flat.h"        // MLMTPR_flat -> flat_pot() tables + type mapping
#include "mtpr_cuda.h"
#include "mtpr_cuda_pot.h"   // production path: MLMTPR_cuda::CalcEFS (device scatter)
#include "../configuration.h"

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [tol]\n", argv[0]); return 2; }
    const std::string pot_fnm = argv[1], cfg_fnm = argv[2];
    const double tol = (argc > 3) ? std::stod(argv[3]) : 1e-9;

    MLMTPR      ref(pot_fnm);
    ref.fast_site_energy = false;              // general CPU loop as the ground truth
    MLMTPR_flat flat(pot_fnm);                 // only for flat tables + type_from_atomic_number
    MtprCudaPot* gpu = mtpr_cuda_upload(flat.flat_pot());
    MLMTPR_cuda  prod(pot_fnm);
    double pmax_e = 0, pmax_f = 0, pmax_s = 0;

    std::vector<Configuration> cfgs = LoadCfgs(cfg_fnm);
    std::printf("Loaded %zu configuration(s); running CUDA kernel...\n", cfgs.size());

    double max_e = 0, max_f = 0, max_s = 0, max_e_rel = 0;
    const double cutoff = flat.CutOff();

    for (size_t ic = 0; ic < cfgs.size(); ic++) {
        Configuration a = cfgs[ic];
        ref.CalcEFS(a);                        // ground truth

        Configuration b = cfgs[ic];
        b.InitNbhs(cutoff);
        const int nsites = (int)b.nbhs.size();

        // Build CSR SoA batch
        std::vector<int> count(nsites), tc(nsites), off(nsites + 1, 0);
        for (int s = 0; s < nsites; s++) { count[s] = b.nbhs[s].count; off[s+1] = off[s] + count[s]; }
        const int total = off[nsites];

        std::vector<double> vx(total), vy(total), vz(total), dists(total);
        std::vector<int>    ntype(total);
        for (int s = 0; s < nsites; s++) {
            const Neighborhood& nb = b.nbhs[s];
            tc[s] = flat.type_from_atomic_number(nb.my_type);
            int base = off[s];
            for (int j = 0; j < nb.count; j++) {
                vx[base+j] = nb.vecs[j][0]; vy[base+j] = nb.vecs[j][1]; vz[base+j] = nb.vecs[j][2];
                dists[base+j] = nb.dists[j];
                ntype[base+j] = flat.type_from_atomic_number(nb.types[j]);
            }
        }

        std::vector<double> se(nsites), dx(total), dy(total), dz(total);
        mtpr_cuda_eval(gpu, nsites, total, count.data(), tc.data(), off.data(),
                       vx.data(), vy.data(), vz.data(), dists.data(), ntype.data(),
                       se.data(), dx.data(), dy.data(), dz.data());

        // Host scatter (mirror basic_mlip.cpp:303-319), non-magnetic
        double energy = 0.0;
        std::vector<Vector3> frc(b.size(), Vector3(0,0,0));
        double str[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
        for (int s = 0; s < nsites; s++) {
            const Neighborhood& nb = b.nbhs[s];
            energy += se[s];
            int base = off[s];
            for (int j = 0; j < nb.count; j++) {
                Vector3 d(dx[base+j], dy[base+j], dz[base+j]);
                frc[nb.my_ind]   += d;
                frc[nb.inds[j]]  -= d;
                for (int p = 0; p < 3; p++)
                    for (int q = 0; q < 3; q++)
                        str[p][q] -= d[p] * nb.vecs[j][q];
            }
        }

        Configuration c = cfgs[ic];
        prod.CalcEFS(c);
        pmax_e = std::max(pmax_e, std::fabs(c.energy - a.energy));
        for (int i = 0; i < a.size(); i++)
            for (int k = 0; k < 3; k++)
                pmax_f = std::max(pmax_f, std::fabs(c.force(i, k) - a.force(i, k)));
        for (int p = 0; p < 3; p++)
            for (int q = 0; q < 3; q++)
                pmax_s = std::max(pmax_s, std::fabs(c.stresses[p][q] - a.stresses[p][q]));

        max_e = std::max(max_e, std::fabs(energy - a.energy));
        max_e_rel = std::max(max_e_rel, std::fabs(energy - a.energy)/(std::fabs(a.energy)+1e-300));
        for (int i = 0; i < a.size(); i++)
            for (int k = 0; k < 3; k++)
                max_f = std::max(max_f, std::fabs(frc[i][k] - a.force(i, k)));
        for (int p = 0; p < 3; p++)
            for (int q = 0; q < 3; q++)
                max_s = std::max(max_s, std::fabs(str[p][q] - a.stresses[p][q]));
    }

    mtpr_cuda_free(gpu);

    std::printf("max |dE|            = %.3e   (max rel = %.3e)\n", max_e, max_e_rel);
    std::printf("max |dF component|  = %.3e\n", max_f);
    std::printf("max |dStress comp.| = %.3e\n", max_s);
    std::printf("CalcEFS path: max |dE| = %.3e, max |dF| = %.3e, max |dS| = %.3e\n",
                pmax_e, pmax_f, pmax_s);
    double worst = std::max(std::max(max_e, std::max(max_f, max_s)),
                            std::max(pmax_e, std::max(pmax_f, pmax_s)));
    std::printf("%s  (worst %.3e, tol %.1e)\n", worst < tol ? "GPU PARITY PASS" : "GPU PARITY FAIL", worst, tol);
    return worst < tol ? 0 : 1;
}
