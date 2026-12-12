/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   GPU least-squares system (mtpr_train_slae) against the CPU: with random positive row weights and
 *   the reference energies, forces and stresses as targets, compares sum_r w_r x_r x_r^T and
 *   sum_r w_r y_r x_r with the same sums formed from MLMTPR::CalcEFSComponents; then times the GPU
 *   step against MTPR_trainer::AddToSLAE over the set.
 *
 *   Usage:  slae_test_gpu <potential> <configs> [reps] [fp32 [tol]]
 *   fp32: the GPU works in precision fp32 (mtpr_train_create); with MLIP_GPU_TRAIN_SLAE_FP32=1 the
 *   derivative kernel of the least squares is then FP32 and tol (1e-4 by default) replaces 1e-11.
 *   Both systems are also solved (with the trainer's regularization, 1e-10 of the diagonal) and the
 *   regularized weighted sums of squared residuals of the two solutions, on the CPU system, are compared.
 *   MLIP_SLAE_TEST_NOCPU=1 skips the CPU reference and timing (GPU timing only).
 *   MLIP_SLAE_TEST_DUMP=<file> writes the matrix followed by the RHS in FP64.
 */
#include "mtpr_flat.h"
#include "mtpr_cuda_train.h"
#include "../mtpr_trainer.h"
#include "../configuration.h"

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

//! Solution of (M + diag(1e-10 max(1, M_ii))) c = v, the regularization of MTPR_trainer::SolveSLAE; M is
//! row-major with its elements j >= i set. Gaussian elimination with row pivoting.
static std::vector<double> solve_regularized(const std::vector<double>& M, const std::vector<double>& v, int n)
{
    std::vector<double> A((size_t)n * n), b(v);
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) A[(size_t)i * n + j] = A[(size_t)j * n + i] = M[(size_t)i * n + j];
    for (int i = 0; i < n; i++) A[(size_t)i * n + i] += 1e-10 * std::max(1.0, M[(size_t)i * n + i]);
    for (int i = 0; i < n; i++) {
        int p = i;
        for (int j = i + 1; j < n; j++)
            if (std::fabs(A[(size_t)j * n + i]) > std::fabs(A[(size_t)p * n + i])) p = j;
        if (p != i) {
            for (int k = i; k < n; k++) std::swap(A[(size_t)i * n + k], A[(size_t)p * n + k]);
            std::swap(b[i], b[p]);
        }
        for (int j = i + 1; j < n; j++) {
            const double r = A[(size_t)j * n + i] / A[(size_t)i * n + i];
            if (r == 0.0) continue;
            for (int k = i; k < n; k++) A[(size_t)j * n + k] -= r * A[(size_t)i * n + k];
            b[j] -= r * b[i];
        }
    }
    std::vector<double> c(n);
    for (int i = n - 1; i >= 0; i--) {
        double t = b[i];
        for (int j = i + 1; j < n; j++) t -= A[(size_t)i * n + j] * c[j];
        c[i] = t / A[(size_t)i * n + i];
    }
    return c;
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <configs> [reps] [fp32 [tol]]\n", argv[0]); return 2; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
    if (reps <= 0) { std::fprintf(stderr, "expected a positive repeat count\n"); return 2; }
    const bool fp32 = argc > 4 && std::string(argv[4]) == "fp32";
    if (argc > 4 && !fp32) { std::printf("unknown precision \"%s\": fp32\n", argv[4]); return 2; }
    const double tol = fp32 ? (argc > 5 ? std::atof(argv[5]) : 1e-4) : 1e-11;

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
    MtprCudaTrain* T = mtpr_train_create(pot.flat_pot(), why, sizeof(why), fp32);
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
    pass = dmax / mmax < tol && dvmax / vmax < tol;
    std::printf("%s (tolerance %g of the largest element)\n", pass ? "PASS" : "FAIL", tol);

    // what the difference means for the fit: solutions of both systems, residuals on the CPU system
    double swy2 = 0.0;
    for (size_t r = 0; r < w.size(); r++) swy2 += w[r] * y[r] * y[r];
    const std::vector<double> c_ref = solve_regularized(Mref, vref, n), c_gpu = solve_regularized(M, v, n);
    // sum_r w_r (x_r . c - y_r)^2 plus the regularization term, which the CPU system's solution minimizes
    auto residual = [&](const std::vector<double>& c) {
        double q = swy2;
        for (int i = 0; i < n; i++) {
            double mc = (Mref[(size_t)i * n + i] + 1e-10 * std::max(1.0, Mref[(size_t)i * n + i])) * c[i];
            for (int j = i + 1; j < n; j++) mc += 2.0 * Mref[(size_t)i * n + j] * c[j];
            q += c[i] * (mc - 2.0 * vref[i]);
        }
        return q;
    };
    double cmax = 0, cdmax = 0;
    for (int i = 0; i < n; i++) {
        cmax = std::max(cmax, std::fabs(c_ref[i]));
        cdmax = std::max(cdmax, std::fabs(c_gpu[i] - c_ref[i]));
    }
    const double r_ref = residual(c_ref), r_gpu = residual(c_gpu);
    std::printf("solutions: max |c_gpu - c_cpu| / max |c_cpu| = %.3e; regularized weighted residual: CPU system's "
                "solution %.10e, GPU system's %.10e, relative increase %.3e\n", cdmax / cmax, r_ref, r_gpu, (r_gpu - r_ref) / r_ref);
    }

    std::vector<double> M2((size_t)n * n), v2(n);
    double ph_f[16], ph_g[16], ph_j[16];
    mtpr_train_timing(ph_f, ph_g, 1, ph_j);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) pass = false;
        for (int j = i; j < n; ++j)
            if (!std::isfinite(M[size_t(i)*n+j])) pass = false;
    }
    double t_gpu = 0.0;
    bool same = true;
    for (int q = 0; q < reps; ++q) {
        t = now();
        mtpr_train_slae(T, w.data(), y.data(), M2.data(), v2.data());
        t_gpu += now() - t;
        // Only the upper triangle is part of the assembly interface.
        same = same && std::memcmp(v.data(), v2.data(), sizeof(double)*v.size()) == 0;
        for (int i = 0; i < n && same; ++i) {
            const size_t k = size_t(i)*n + i;
            same = std::memcmp(M.data()+k, M2.data()+k, sizeof(double)*(n-i)) == 0;
        }
    }
    t_gpu /= reps;
    std::printf("repeated assembly bit-identical: %s\n", same ? "yes" : "NO");
    if (const char* dump = std::getenv("MLIP_SLAE_TEST_DUMP")) {     // for comparing runs bit for bit
        FILE* f = std::fopen(dump, "wb");
        if (!f) pass = false;
        else {
            if (std::fwrite(M.data(), sizeof(double), M.size(), f) != M.size()) pass = false;
            if (std::fwrite(v.data(), sizeof(double), v.size(), f) != v.size()) pass = false;
            if (std::fclose(f)) pass = false;
        }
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
        // Only the original derivative kernel records these five counters.
        if (tot > 0) {
            std::printf("derivative kernel phases (%% of block cycles):");
            for (int q = 0; q < 5; q++) std::printf(" %s %.1f,", names[q], 100.0 * ph_j[q] / tot);
            std::printf("\n");
        }
    }
    mtpr_train_free(T);
    return pass && same ? 0 : 1;
}
