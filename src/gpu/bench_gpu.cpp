/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   Phase 4 benchmark: times MLMTPR_cuda::CalcEFS (flatten + kernel + host scatter) on a
 *   configuration, repeated `reps` times, and checks it against the CPU MLMTPR::CalcEFS.
 *
 *   Usage:  bench_gpu <potential> <cfg> [reps=20] [cpu_ref=1]
 */
#include "mtpr_cuda_pot.h"
#include "../configuration.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static double now()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <potential> <cfg> [reps] [cpu_ref]\n", argv[0]); return 2; }
    const int reps = argc > 3 ? std::atoi(argv[3]) : 20;
    const bool cpu_ref = argc > 4 ? std::atoi(argv[4]) != 0 : true;

    MLMTPR_cuda gpu(argv[1]);
    std::vector<Configuration> cfgs = LoadCfgs(argv[2]);
    Configuration cfg = cfgs.at(0);
    cfg.InitNbhs(gpu.CutOff());
    long nbrs = 0;
    for (const Neighborhood& nb : cfg.nbhs) nbrs += nb.count;
    std::printf("atoms %d, avg neighbors %.1f\n", cfg.size(), (double)nbrs / cfg.size());

    Configuration g = cfg;
    gpu.CalcEFS(g);                                   // warm-up (allocations, JIT)
    double t0 = now();
    for (int r = 0; r < reps; r++) gpu.CalcEFS(g);
    const double tg = (now() - t0) / reps;
    std::printf("GPU CalcEFS: %.3f ms/call  (%.2f us/atom)\n", tg * 1e3, tg * 1e6 / cfg.size());

    if (cpu_ref) {
        MLMTPR ref(argv[1]);
        Configuration c = cfg;
        t0 = now();
        ref.CalcEFS(c);
        const double tc = now() - t0;
        double de = std::fabs(c.energy - g.energy), df = 0, ds = 0;
        for (int i = 0; i < c.size(); i++)
            for (int k = 0; k < 3; k++) df = std::max(df, std::fabs(c.force(i, k) - g.force(i, k)));
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) ds = std::max(ds, std::fabs(c.stresses[a][b] - g.stresses[a][b]));
        std::printf("CPU CalcEFS: %.3f ms/call  -> speedup %.1fx\n", tc * 1e3, tc / tg);
        std::printf("max |dE| %.3e (E=%.6f)  max |dF| %.3e  max |dS| %.3e\n", de, c.energy, df, ds);
    }
    return 0;
}
