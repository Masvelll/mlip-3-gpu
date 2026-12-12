/* Paired CPU training report and energy-only selection. Run on a nonmagnetic MTP. */
#include "common/comm.h"
#include "mtpr.h"
#include "cfg_selection.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

static void identical(double a, double b)
{
    assert(std::isfinite(a) && std::isfinite(b));
    assert(std::memcmp(&a, &b, sizeof(a)) == 0);
}

static void check(MLMTPR& model, Configuration& ref, bool select)
{
    Configuration single(ref), paired(ref);
    std::vector<double> g, h(1, 123.);
    model.CalcEFS(single);
    model.CalcEnergyGrad(single, g);
    model.CalcEFSAndEnergyGrad(paired, h);
    identical(single.energy, paired.energy);
    for (int i = 0; i < ref.size(); ++i)
        for (int k = 0; k < 3; ++k)
            identical(single.force(i,k), paired.force(i,k));
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            identical(single.stresses[i][k], paired.stresses[i][k]);
    assert(h.size() == g.size() && int(h.size()) == model.CoeffCount());
    for (size_t i = 0; i < g.size(); ++i) identical(g[i], h[i]);
    if (!select) return;

    CfgSelection ordinary(&model, Settings{}), precomputed(&model, Settings{});
    ordinary.MV_ene_cmpnts_weight = precomputed.MV_ene_cmpnts_weight = 2.5;
    for (int scale = 0; scale <= 2; ++scale) {
        ordinary.wgt_scale_power = precomputed.wgt_scale_power = scale;
        ordinary.AddForSelection(ref);
        precomputed.AddForSelection(ref, &h);
    }
    // A mismatched gradient must never be copied to the matrix.
    h.clear();
    ordinary.AddForSelection(ref);
    precomputed.AddForSelection(ref, &h);
    Array2D& x = ordinary.maxvol.B;
    Array2D& y = precomputed.maxvol.B;
    assert(x.size1 == y.size1 && x.size1 >= 4 && x.size2 == y.size2 && x.size2 == model.CoeffCount());
    for (int i = 0; i < x.size1; ++i)
        for (int j = 0; j < x.size2; ++j)
            identical(x(i,j), y(i,j));
}

int main(int argc, char** argv)
{
    if (argc != 3) return 2;
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    int count = 0;
    try {
        MLMTPR model(argv[1]);
        std::ifstream input(argv[2], std::ios::binary);
        Configuration ref;
        while (ref.Load(input)) {
            check(model, ref, count == 0);
            if (!count) {
                // A second pass on the same configuration must see coefficient edits.
                model.regression_coeffs[0] += 0.125;
                check(model, ref, false);
                model.fast_site_energy = false;
                check(model, ref, false);
                model.fast_site_energy = true;
            }
            ++count;
        }
    } catch (MlipException& error) {
        std::cerr << error.What() << std::endl;
        count = 0;
    }
    MPI_Finalize();
    if (!count) return 1;
    std::cout << "Paired CPU predictions, energy gradients and selection passed for " << count << " configurations\n";
}
