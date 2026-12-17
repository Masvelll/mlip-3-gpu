/* MLIP is released under the BSD 2-Clause License, see the LICENSE file.
 * MPI-3 regression. Run with four or more ranks on a single shared-memory
 * node, in a scratch directory with MTP9fitted.mtp from test/self-test. */
#include "active_grade.h"
#include "mtpr.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#include <vector>

static void check(bool result, int line)
{
    if (!result) {
        std::fprintf(stderr, "rank %d failed at line %d\n", mpi.rank, line);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define REQUIRE(test) check((test), __LINE__)

static void test_group()
{
    REQUIRE(mpi.size > 1);
    MLMTPR model("MTP9fitted.mtp");
    Settings settings;
    settings["save_extrapolative_to"] = "";
    CfgSampling sampler(&model, "", settings);
    sampler.MV_ene_cmpnts_weight = 0;
    sampler.MV_nbh_cmpnts_weight = 1;
    sampler.Reset();
    MaxVol& mv = sampler.maxvol;
    const int n = model.CoeffCount();
    std::vector<double> row(n);
    row[0] = 1;
    auto project = [&]() { return mv.RowGrades(row.data(), 1); };

    // No rank may enter a node collective alone or use another rank's state.
    mv.Reset(n, 1);
    setenv("MLIP_SHARED_INVERSE", mpi.rank == 1 ? "0" : "1", 1);
    REQUIRE(!ActiveGrade(model, sampler).ShareInverse(true));
    setenv("MLIP_SHARED_INVERSE", "1", 1);
    if (mpi.rank == 1) mv.Reset(n, 2);
    REQUIRE(!ActiveGrade(model, sampler).ShareInverse(true));
    REQUIRE(project() == (mpi.rank == 1 ? 0.5 : 1));

    char filename[] = "inverse-XXXXXX";
    int fd = mkstemp(filename);
    REQUIRE(fd >= 0);
    close(fd);
    mv.Reset(n, 4);
    {
        std::ofstream out(filename, std::ios::binary);
        mv.WriteData(out);
        REQUIRE(out.good());
    }
    for (int repeat = 0; repeat < 16; ++repeat) {
        mv.Reset(n, 1);
        {
            ActiveGrade evaluator(model, sampler);
            REQUIRE(evaluator.ShareInverse(true));
            REQUIRE(project() == 1);
            // Empty ranks skip the projection in a real timestep.
            if (mpi.rank == 0) REQUIRE(mv.RowGrades(nullptr, 0) == 0);
            switch (repeat % 4) {
            case 0:
                mv.Reset(n, 2);
                REQUIRE(project() == 0.5);
                break;
            case 1: {
                std::ifstream in(filename, std::ios::binary);
                mv.ReadData(in);
                REQUIRE(project() == 0.25);
                break;
            }
            case 2:
                mv.B.resize(1, n);
                mv.B.set(0);
                mv.B(0, 0) = 2;
                REQUIRE(mv.MaximizeVol(1.5, 1) == 1);
                REQUIRE(project() == 0.5);
                break;
            }
        }
        // The borrow must expire even if the sampler outlives the evaluator.
        REQUIRE(project() == mv.InverseTranspose()[0]);
    }
    std::remove(filename);
    if (mpi.rank == 0) std::printf("PASS group %d, shared inverse lifetime and updates\n", mpi.size);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    const int rank = mpi.rank;
    for (int groups : {1, 2}) {
        MPI_Comm sub;
        MPI_Comm_split(MPI_COMM_WORLD, rank % groups, -rank, &sub);
        mpi.InitComm(sub);
        test_group();
        mpi.InitComm(MPI_COMM_WORLD);
        MPI_Comm_free(&sub);
    }
    MPI_Finalize();
}
