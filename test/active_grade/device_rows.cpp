/* MLIP is released under the BSD 2-Clause License, see the LICENSE file.
 * Compare the fused CUDA kernel with unprojected CPU derivatives. Run on
 * one GPU with one or more nonmagnetic Chebyshev MTP templates. */
#include "mtpr.h"
#include "gpu/mtpr_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static double check(double actual, double expected, const char* field, int i)
{
    double error = std::abs(actual-expected) / std::max(1., std::max(std::abs(actual), std::abs(expected)));
    if (!std::isfinite(error) || error > 2e-9) {
        std::fprintf(stderr, "%s[%d] got %.17g, expected %.17g\n", field, i, actual, expected);
        throw std::runtime_error("CUDA grade comparison failed");
    }
    return error;
}

static void test(const char* filename)
{
    MLMTPR model(filename);
    std::mt19937 rng(18539);
    for (double& c : model.regression_coeffs)
        c = std::uniform_real_distribution<double>(-0.09,0.09)(rng);
    model.scaling = 0.014;
    model.p_RadialBasis->scaling = 0.926;
    MtprFlatPot pot;
    std::vector<int> aib, ait, amm;
    if (!model.GetFlatPot(pot, aib, ait, amm))
        throw std::runtime_error("Expected a nonmagnetic Chebyshev template");
    std::unique_ptr<MtprCudaPot, decltype(&mtpr_cuda_free)> device(
        mtpr_cuda_upload(pot, false, true), mtpr_cuda_free);

    // Nonperiodic cell, uneven neighborhoods and one isolated center.
    const int n = 37, width = model.CoeffCount();
    Configuration cfg;
    cfg.resize(n);
    cfg.has_site_energies(true);
    for (int i = 0; i < n; ++i) {
        cfg.type(i) = model.atomic_numbers[rng()%model.species_count];
        cfg.pos(i) = Vector3(1.72*(i%4) + 0.01*(rng()%27),
                             1.91*(i/4%3) + 0.01*(rng()%39), 2.12*(i/12));
    }
    cfg.pos(n-1) = Vector3(40,0,0);
    cfg.InitNbhs(model.CutOff());
    std::shuffle(cfg.nbhs.begin(), cfg.nbhs.end(), rng);
    model.fast_site_energy = false;
    model.CalcEFS(cfg);

    // A nonsymmetric inverse with two entries per row exercises the
    // orientation of the projection. The reference is independent of BLAS.
    std::vector<double> inverse(size_t(width)*width, 0.), maxima(n), sum(width, 0.);
    for (int k = 0; k < width; ++k) {
        inverse[size_t(k)*width+k] = 0.1 + (k%17);
        inverse[size_t(k)*width+(k+1)%width] = -0.5;
    }
    double worst = 0;
    auto compare = [&](double actual, double expected, const char* field, int i) {
        worst = std::max(worst, check(actual, expected, field, i));
    };

    // An energy-only request for a single center returns its full row.
    // Finish with a mixed request over all centers and a partial last tile.
    Array1D row;
    for (int pass = 0; pass <= n; ++pass) {
        const bool batch = pass == n;
        const int first = batch ? 0 : pass;
        const int count = batch ? n : 1;
        int total = 0;
        for (int i = first; i < first+count; ++i) total += cfg.nbhs[i].count;
        std::vector<double> result((batch ? n : 0) + width);
        MtprCudaGrade grade{batch ? inverse.data() : nullptr, result.data(), true};
        const double lattice[9] = {};
        auto h = mtpr_cuda_host(device.get(), count, total, n, lattice, model.CutOff(),
                                false, 0., false, &grade);
        for (int i = 0; i < n; ++i) {
            h.atype[i] = model.type_from_atomic_number(cfg.type(i));
            for (int k = 0; k < 3; ++k) h.pos[3*i+k] = cfg.pos(i,k);
        }
        h.off[0] = 0;
        for (int i = 0; i < count; ++i) {
            const auto& nb = cfg.nbhs[first+i];
            h.center[i] = nb.my_ind;
            h.off[i+1] = h.off[i] + nb.count;
            std::copy(nb.inds.begin(), nb.inds.end(), h.nbr+h.off[i]);
        }
        if (batch) {
            mtpr_cuda_submit(device.get(), 0, 1);
            mtpr_cuda_submit(device.get(), 1, 4);
        }
        mtpr_cuda_finish(device.get());
        if (!batch) {
            model.CalcSiteEnergyGrad(cfg.nbhs[pass], row);
            for (int k = 0; k < width; ++k) {
                compare(result[k], row[k], "site gradient", k);
                sum[k] += row[k];
                const double val = row[k]*(0.1 + (k%17)) - 0.5*row[(k+1)%width];
                maxima[pass] = std::max(maxima[pass], std::abs(val));
            }
        } else {
            for (int i = 0; i < n; ++i) {
                compare(result[i], maxima[i], "site grade", i);
                compare(h.site_e[i], cfg.site_energy(cfg.nbhs[i].my_ind), "energy", i);
            }
            for (int k = 0; k < width; ++k) compare(result[n+k], sum[k], "frame gradient", k);
            for (int i = 0; i < 3*n; ++i) compare(h.force[i], cfg.force(i/3,i%3), "force", i);
            for (int i = 0; i < 9; ++i) compare(h.virial[i], cfg.stresses[i/3][i%3], "virial", i);
        }
    }
    std::printf("PASS %s, %d coefficients, max scaled difference %.3g\n", filename, width, worst);
}

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    for (int i = 1; i < argc; ++i) test(argv[i]);
    MPI_Finalize();
}
