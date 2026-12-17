// Save full-precision CPU predictions for pairwise checks between fits.
#include "common/comm.h"
#include "mtpr.h"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

static int predict(const char* potential, const char* configs, const char* result)
{
    MLMTPR mtp(potential);
    std::ifstream in(configs, std::ios::binary);
    std::ofstream out(result);
    if (!in || !out) return 1;
    out << std::setprecision(17);
    Configuration cfg;
    int count = 0;
    while (cfg.Load(in)) {
        mtp.CalcEFS(cfg);
        const double volume = std::abs(cfg.lattice.det());
        if (!cfg.size() || volume == 0) return 1;
        out << "E " << cfg.energy / cfg.size() << "\n";
        for (int i = 0; i < cfg.size(); ++i)
            for (int a = 0; a < 3; ++a) out << "F " << cfg.force(i,a) << "\n";
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out << "S " << cfg.stresses[i][j] * (160.2176487 / volume) << "\n";
        ++count;
    }
    out.close();
    return count && out ? 0 : 1;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    int status = 1;
    if (mpi.size == 1 && argc == 4) {
        try {
            status = predict(argv[1], argv[2], argv[3]);
        } catch (MlipException& error) {
            std::cerr << error.What() << std::endl;
        }
    }
    MPI_Finalize();
    return status;
}
