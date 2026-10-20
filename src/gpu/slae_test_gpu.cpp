/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   GPU least-squares system (mtpr_train_slae) against the CPU: with random positive row weights and
 *   the reference energies, forces and stresses as targets, compares sum_r w_r x_r x_r^T and
 *   sum_r w_r y_r x_r with the same sums formed from MLMTPR::CalcEFSComponents; then times the GPU
 *   step against MTPR_trainer::AddToSLAE over the set.
 *
 *   Usage:  slae_test_gpu <potential> <configs> [reps]
 *   MLIP_SLAE_TEST_NOCPU=1 skips the CPU reference and timing (GPU timing only).
 */
#include "mtpr_flat.h"
#include "mtpr_cuda_train.h"
#include "../mtpr_trainer.h"
#include "../configuration.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [reps]\n", argv[0]); return 2; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;

    MLMTPR_flat pot(argv[1]);
    std::vector<Configuration> cfgs = LoadCfgs(argv[2]);
    const int ncfg = (int)cfgs.size();
    const int C = pot.species_count, nsc = pot.alpha_scalar_moments, n = C + nsc;
    long natoms = 0;
    for (auto& c : cfgs) { c.InitNbhs(pot.CutOff()); natoms += c.size(); }

    // rows: per configuration energy, forces (atom-major), stresses; random weights, reference targets
    std::mt19937 gen(4242);
    std::uniform_real_distribution<double> uni(0.1, 1.0);
    std::vector<double> w, y;
    for (auto& c : cfgs) {
        w.push_back(uni(gen)); y.push_back(c.has_energy() ? c.energy : 0.0);
        for (int i = 0; i < c.size(); i++)
            for (int a = 0; a < 3; a++) { w.push_back(uni(gen)); y.push_back(c.has_forces() ? c.force(i, a) : 0.0); }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) { w.push_back(uni(gen)); y.push_back(c.has_stresses() ? c.stresses[a][b] : 0.0); }
    }

    const char* nocpu_env = std::getenv("MLIP_SLAE_TEST_NOCPU");
    const bool cpu = !(nocpu_env && std::atoi(nocpu_env) != 0);

    // CPU reference from the components
    std::vector<double> Mref((size_t)n * n, 0.0), vref(n, 0.0), x(n);
    double t = now();
    size_t r = 0;
    auto add_row = [&]() {
        for (int i = 0; i < n; i++) {
            const double wi = w[r] * x[i];
            vref[i] += w[r] * y[r] * x[i];
            for (int j = i; j < n; j++) Mref[(size_t)i * n + j] += wi * x[j];
        }
        r++;
    };
    for (auto& c : cfgs) {
        if (!cpu) break;
        pot.CalcEFSComponents(c);
        for (int k = 0; k < n; k++) x[k] = pot.energy_cmpnts[k];
        add_row();
        for (int i = 0; i < c.size(); i++)
            for (int a = 0; a < 3; a++) {
                for (int k = 0; k < n; k++) x[k] = pot.forces_cmpnts(i, k, a);
                add_row();
            }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                for (int k = 0; k < n; k++) x[k] = pot.stress_cmpnts(k, a, b);
                add_row();
            }
    }
    const double t_ref = now() - t;

    // CPU timing of the trainer's own assembly
    Settings s;
    s["log"] = "";
    MTPR_trainer tr(&pot, s);
    tr.ClearSLAE();
    t = now();
    for (auto& c : cfgs) if (cpu) tr.AddToSLAE(c);
    const double t_cpu = now() - t;

    // GPU
    std::vector<int> site_off(1, 0), site_center, site_type, site_cfg, nbr_type, nbr_atom, cfg_atom_off(1, 0);
    std::vector<double> vx, vy, vz, dist;
    for (int c = 0; c < ncfg; c++) {
        const int a0 = cfg_atom_off.back();
        for (const Neighborhood& nb : cfgs[c].nbhs) {
            site_center.push_back(a0 + nb.my_ind);
            site_type.push_back(pot.type_from_atomic_number(nb.my_type));
            site_cfg.push_back(c);
            for (int j = 0; j < nb.count; j++) {
                vx.push_back(nb.vecs[j][0]); vy.push_back(nb.vecs[j][1]); vz.push_back(nb.vecs[j][2]);
                dist.push_back(nb.dists[j]);
                nbr_type.push_back(pot.type_from_atomic_number(nb.types[j]));
                nbr_atom.push_back(a0 + nb.inds[j]);
            }
            site_off.push_back((int)vx.size());
        }
        cfg_atom_off.push_back(a0 + cfgs[c].size());
    }
    MtprTrainSet S;
    S.nsites = (int)site_center.size(); S.nnbrs = (int)vx.size(); S.natoms = (int)natoms; S.ncfgs = ncfg;
    S.site_off = site_off.data(); S.site_center = site_center.data(); S.site_type = site_type.data();
    S.site_cfg = site_cfg.data(); S.vx = vx.data(); S.vy = vy.data(); S.vz = vz.data(); S.dist = dist.data();
    S.nbr_type = nbr_type.data(); S.nbr_atom = nbr_atom.data(); S.cfg_atom_off = cfg_atom_off.data();

    char why[512];
    MtprCudaTrain* T = mtpr_train_create(pot.flat_pot(), why, sizeof(why));
    if (!T || !mtpr_train_upload_set(T, S, why, sizeof(why))) { std::printf("GPU path not applicable: %s\n", why); return 1; }
    if (!mtpr_train_slae_ok(T)) { std::printf("GPU least squares not applicable: %s\n", mtpr_train_info(T)); return 1; }
    std::printf("GPU: %s\n", mtpr_train_info(T));
    if (mtpr_train_slae_rows(T) != (int)w.size()) { std::printf("row count mismatch\n"); return 1; }

    std::vector<double> M((size_t)n * n), v(n);
    mtpr_train_set_coeffs(T, pot.flat_pot());
    mtpr_train_slae(T, w.data(), y.data(), M.data(), v.data());

    bool pass = true;
    std::printf("%d configurations, %ld atoms, %d rows, %d unknowns\n", ncfg, natoms, (int)w.size(), n);
    if (cpu) {
        double mmax = 0, dmax = 0, vmax = 0, dvmax = 0, worst = 0;
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) mmax = std::max(mmax, std::fabs(Mref[(size_t)i * n + j]));
            vmax = std::max(vmax, std::fabs(vref[i]));
    }
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            const double a = Mref[(size_t)i * n + j], d = std::fabs(M[(size_t)i * n + j] - a);
            dmax = std::max(dmax, d);
            if (std::fabs(a) > 1e-6 * mmax) worst = std::max(worst, d / std::fabs(a));
        }
        dvmax = std::max(dvmax, std::fabs(v[i] - vref[i]));
    }
    std::printf("matrix: max |gpu - cpu| / max |cpu| = %.3e, worst element (> 1e-6 of max) %.3e; "
                "vector: %.3e\n", dmax / mmax, worst, dvmax / vmax);
    pass = dmax / mmax < 1e-11 && dvmax / vmax < 1e-11;
    std::printf("%s (tolerance 1e-11 of the largest element)\n", pass ? "PASS" : "FAIL");
    }

    std::vector<double> M2((size_t)n * n), v2(n);
    double ph_f[16], ph_g[16], ph_j[16];
    mtpr_train_timing(ph_f, ph_g, 1, ph_j);
    t = now();
    for (int q = 0; q < reps; q++) mtpr_train_slae(T, w.data(), y.data(), M2.data(), v2.data());
    const double t_gpu = (now() - t) / reps;
    bool same = true;
    for (int i = 0; i < n && same; i++)
        for (int j = i; j < n; j++) same = same && M2[(size_t)i * n + j] == M[(size_t)i * n + j];
    std::printf("repeated assembly bit-identical: %s\n", same && v2 == v ? "yes" : "NO");
    if (const char* dump = std::getenv("MLIP_SLAE_TEST_DUMP")) {     // for comparing runs bit for bit
        FILE* f = std::fopen(dump, "wb");
        if (f) { std::fwrite(M.data(), sizeof(double), M.size(), f); std::fwrite(v.data(), sizeof(double), v.size(), f); std::fclose(f); }
    }
    if (cpu)
        std::printf("CPU (1 core): AddToSLAE %.2f s = %.0f us/atom (reference sums %.2f s); ", t_cpu,
                    1e6 * t_cpu / natoms, t_ref);
    std::printf("GPU %.3f s = %.2f us/atom (%d reps)", t_gpu, 1e6 * t_gpu / natoms, reps);
    if (cpu) std::printf("; speedup %.0fx", t_cpu / t_gpu);
    std::printf("\n");
    const int nph = mtpr_train_timing(ph_f, ph_g, 0, ph_j);
    if (nph > 0) {
        const char* names[] = {"moments", "neighbor values", "basic derivatives", "chain", "output"};
        double tot = 0.0;
        for (int q = 0; q < 5; q++) tot += ph_j[q];
        std::printf("derivative kernel phases (%% of block cycles):");
        for (int q = 0; q < 5; q++) std::printf(" %s %.1f,", names[q], 100.0 * ph_j[q] / tot);
        std::printf("\n");
    }
    mtpr_train_free(T);
    return pass ? 0 : 1;
}
