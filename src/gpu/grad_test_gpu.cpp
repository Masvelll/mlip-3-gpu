/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   GPU training gradient (mtpr_cuda_train) against the CPU: for random energy, force and
 *   stress weights per configuration, compares the gradient summed over the configurations
 *   with MLMTPR::CalcEFSForGrad + AccumulateEFSCombinationGrad, and the energies, forces and
 *   stresses of the forward pass with the CPU ones; then times the GPU evaluation.
 *
 *   Usage:  grad_test_gpu <potential> <configs> [reps] [seed] [fp32 [tol]]
 *   fp32: the GPU kernels run in FP32 within a site (still against the FP64 CPU code; tol, 1e-4 by
 *   default, is then the tolerance of the gradient instead of 1e-11).
 *   MLIP_GRAD_TEST_NOCPU=1 skips the CPU reference and the comparison (timing only).
 *   MLIP_GRAD_TEST_DUMP=<file> writes energies, forces, stresses and the gradient as FP64 arrays.
 */
#include "mtpr_flat.h"
#include "mtpr_cuda_train.h"
#include "../configuration.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [reps] [seed] [fp32 [tol]]\n", argv[0]); return 2; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    if (reps <= 0) { std::fprintf(stderr, "expected a positive repeat count\n"); return 2; }
    const unsigned seed = argc > 4 ? (unsigned)std::atoi(argv[4]) : 4242;
    const bool fp32 = argc > 5 && std::string(argv[5]) == "fp32";
    if (argc > 5 && !fp32) { std::printf("unknown precision \"%s\": fp32\n", argv[5]); return 2; }
    const double tol = fp32 ? (argc > 6 ? std::atof(argv[6]) : 1e-4) : 1e-11;

    cudaDeviceProp prop;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    std::printf("device: %s\n", prop.name);

    MLMTPR_flat pot(argv[1]);
    std::vector<Configuration> cfgs = LoadCfgs(argv[2]);
    const int ncfg = (int)cfgs.size();
    long natoms = 0, nnbrs = 0;
    for (auto& c : cfgs) {
        c.InitNbhs(pot.CutOff());
        natoms += c.size();
        for (auto& nb : c.nbhs) nnbrs += nb.count;
    }
    std::printf("%d configurations, %ld atoms, %.1f neighbors per atom, %d coefficients\n",
                ncfg, natoms, (double)nnbrs / std::max(natoms, 1L), pot.CoeffCount());

    // random weights (as bench/opt34/grad_dump.cpp)
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::vector<double> ew(ncfg);
    std::vector<std::vector<Vector3>> fw(ncfg);
    std::vector<Matrix3> sw(ncfg);
    for (int c = 0; c < ncfg; c++) {
        ew[c] = uni(gen);
        fw[c].resize(cfgs[c].size());
        for (auto& f : fw[c]) for (int k = 0; k < 3; k++) f[k] = uni(gen);
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) sw[c][p][q] = uni(gen);
    }

    // ---- CPU reference ----
    const char* nocpu_env = std::getenv("MLIP_GRAD_TEST_NOCPU");
    const bool cpu = !(nocpu_env && std::atoi(nocpu_env) != 0);
    const int ncoeff = pot.CoeffCount();
    std::vector<double> gcpu(ncoeff, 0.0);
    std::vector<double> e_cpu(ncfg), f_cpu(3 * natoms), s_cpu(9 * ncfg);
    double t = now();
    for (int c = 0, a0 = 0; cpu && c < ncfg; c++) {
        Configuration x = cfgs[c];
        pot.CalcEFSForGrad(x);
        e_cpu[c] = x.energy;
        for (int i = 0; i < x.size(); i++)
            for (int k = 0; k < 3; k++) f_cpu[3*(a0 + i) + k] = x.force(i, k);
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) s_cpu[9*c + 3*p + q] = x.stresses[p][q];
        pot.AccumulateEFSCombinationGrad(x, ew[c], fw[c], sw[c], gcpu);
        a0 += x.size();
    }
    const double t_cpu = now() - t;

    // ---- training set in the GPU layout ----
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

    std::vector<double> dLdE(ew), dLdF(3 * natoms), dLdS(9 * ncfg);
    for (int c = 0; c < ncfg; c++) {
        for (int i = 0; i < cfgs[c].size(); i++)
            for (int k = 0; k < 3; k++) dLdF[3*(cfg_atom_off[c] + i) + k] = fw[c][i][k];
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) dLdS[9*c + 3*p + q] = sw[c][p][q];
    }

    // ---- GPU ----
    char why[512];
    t = now();
    MtprCudaTrain* T = mtpr_train_create(pot.flat_pot(), why, sizeof(why), fp32);
    if (!T) { std::printf("GPU path not applicable: %s\n", why); return 1; }
    if (!mtpr_train_upload_set(T, S, why, sizeof(why))) { std::printf("GPU path not applicable: %s\n", why); return 1; }
    const double t_up = now() - t;
    std::printf("GPU: %s\n", mtpr_train_info(T));

    std::vector<double> e_gpu(ncfg), f_gpu(3 * natoms), s_gpu(9 * ncfg), ggpu(ncoeff);
    mtpr_train_set_coeffs(T, pot.flat_pot());
    mtpr_train_forward(T, e_gpu.data(), f_gpu.data(), s_gpu.data());
    mtpr_train_grad_begin(T);
    mtpr_train_grad(T, dLdE.data(), dLdF.data(), dLdS.data());
    mtpr_train_grad_end(T, ggpu.data());

    // ---- compare ----
    bool pass = true;
    if (cpu) {
        auto maxabs = [](const std::vector<double>& v, int b, int e) {
            double m = 0.0;
            for (int i = b; i < e; i++) m = std::max(m, std::fabs(v[i]));
            return m;
        };
        auto maxdiff = [](const std::vector<double>& a, const std::vector<double>& b, int i0, int i1) {
            double m = 0.0;
            for (int i = i0; i < i1; i++) m = std::max(m, std::fabs(a[i] - b[i]));
            return m;
        };
        const int rs = pot.Rsize();
        const double gscale = maxabs(gcpu, 0, ncoeff);
        const double d_all = maxdiff(ggpu, gcpu, 0, ncoeff) / gscale;
        const double d_rad = maxdiff(ggpu, gcpu, 0, rs) / maxabs(gcpu, 0, rs);
        const double d_lin = maxdiff(ggpu, gcpu, rs, ncoeff) / maxabs(gcpu, rs, ncoeff);
        double d_comp = 0.0;                    // worst component relative to itself, over components > 1e-6 of the largest
        for (int i = 0; i < ncoeff; i++)
            if (std::fabs(gcpu[i]) > 1e-6 * gscale)
                d_comp = std::max(d_comp, std::fabs(ggpu[i] - gcpu[i]) / std::fabs(gcpu[i]));
        std::printf("gradient: max |gpu - cpu| / max |cpu| = %.3e (radial block %.3e, linear block %.3e); "
                    "worst component (> 1e-6 of max) %.3e\n", d_all, d_rad, d_lin, d_comp);
        std::printf("forward: energy %.3e, forces %.3e, stresses %.3e (max abs difference / max abs value)\n",
                    maxdiff(e_gpu, e_cpu, 0, ncfg) / maxabs(e_cpu, 0, ncfg),
                    maxdiff(f_gpu, f_cpu, 0, 3 * (int)natoms) / maxabs(f_cpu, 0, 3 * (int)natoms),
                    maxdiff(s_gpu, s_cpu, 0, 9 * ncfg) / maxabs(s_cpu, 0, 9 * ncfg));
        pass = d_all < tol;
        std::printf("%s (tolerance %g of the largest gradient component)\n", pass ? "PASS" : "FAIL", tol);
    }

    // ---- timing ----
    double ph_f[16], ph_g[16];
    mtpr_train_timing(ph_f, ph_g, 1);
    double tf = 0.0, tg = 0.0;
    const std::vector<double> g0(ggpu), e0(e_gpu), f0(f_gpu), s0(s_gpu);
    auto identical = [](const std::vector<double>& a, const std::vector<double>& b) {
        return a.size() == b.size() &&
               (a.empty() || !std::memcmp(a.data(), b.data(), a.size()*sizeof(double)));
    };
    bool same = true;                       // repeated evaluations bit-identical
    for (int r = 0; r < reps; r++) {
        double t0 = now();
        mtpr_train_set_coeffs(T, pot.flat_pot());
        mtpr_train_forward(T, e_gpu.data(), f_gpu.data(), s_gpu.data());
        double t1 = now();
        mtpr_train_grad_begin(T);
        mtpr_train_grad(T, dLdE.data(), dLdF.data(), dLdS.data());
        mtpr_train_grad_end(T, ggpu.data());
        double t2 = now();
        tf += t1 - t0; tg += t2 - t1;
        same = same && identical(ggpu, g0) && identical(e_gpu, e0) &&
               identical(f_gpu, f0) && identical(s_gpu, s0);
    }
    std::printf("repeated evaluations bit-identical: %s\n", same ? "yes" : "NO");
    for (const auto* v : {&e0, &f0, &s0, &g0})
        for (double value : *v) if (!std::isfinite(value)) pass = false;
    if (const char* path = std::getenv("MLIP_GRAD_TEST_DUMP")) {
        FILE* file = std::fopen(path, "wb");
        if (!file) pass = false;
        else {
            for (const auto* v : {&e0, &f0, &s0, &g0})
                if (std::fwrite(v->data(), sizeof(double), v->size(), file) != v->size()) pass = false;
            if (std::fclose(file)) pass = false;
        }
    }
    tf /= reps; tg /= reps;
    if (cpu)
        std::printf("CPU (1 core, this node): %.3f s = %.1f us/atom (CalcEFSForGrad + AccumulateEFSCombinationGrad)\n",
                    t_cpu, 1e6 * t_cpu / natoms);
    std::printf("GPU: forward %.2f ms = %.2f us/atom, gradient %.2f ms = %.2f us/atom, total %.2f us/atom "
                "(%d reps; setup + upload %.2f s)\n",
                1e3 * tf, 1e6 * tf / natoms, 1e3 * tg, 1e6 * tg / natoms, 1e6 * (tf + tg) / natoms, reps, t_up);
    if (cpu) std::printf("speedup over this CPU core: %.1fx\n", t_cpu / (tf + tg));
    const int nph = mtpr_train_timing(ph_f, ph_g, 0);
    if (nph > 0) {
        const char* nf[] = {"tables", "moments", "zero", "chain fwd", "energy", "chain bwd", "cache",
                            "tables", "pass 2", "sums", "", ""};
        const char* ng[] = {"tables", "pass 1", "init", "chain fwd", "chain bwd", "linear", "tables",
                            "pass 2", "sums", "pass 3", "", ""};
        for (int k = 0; k < 2; k++) {
            const double* ph = k ? ph_g : ph_f;
            double tot = 0.0;
            for (int q = 0; q < nph; q++) tot += ph[q];
            std::printf("%s phases (%% of block cycles):", k ? "gradient" : "forward");
            for (int q = 0; q < nph; q++)
                if (ph[q] > 0) std::printf(" %s %.1f,", (k ? ng : nf)[q], 100.0 * ph[q] / tot);
            std::printf("\n");
        }
    }

    mtpr_train_free(T);
    return pass && same ? 0 : 1;
}
