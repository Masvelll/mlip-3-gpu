/* GPU training fallback/cache/row regression tests. Runs serial or under MPI.
 * Link with CUDA-enabled MLIP objects (without mlp.cpp.o) and:
 *   -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemGetInfo
 * Usage: training_regression_test_gpu potential configs
 * For MPI, at least two visible GPUs and four ranks also exercise mixed-group fallback
 * and groups with only empty configurations. Faults affect rank 0's group only.
 */
#include "../common/stdafx.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#define private public
#define protected public
#include "../mtpr_trainer.h"
#include "mtpr_cuda_loss.h"
#undef protected
#undef private
#include "mtpr_cuda_train_limits.h"

static int fail_copy = 0;
static bool fail_alloc = false, small_budget = false;
extern "C" cudaError_t __real_cudaMalloc(void**, size_t);
extern "C" cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
extern "C" cudaError_t __real_cudaMemGetInfo(size_t*, size_t*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n)
{
    if (mpi.rank == 0 && fail_alloc) { fail_alloc = false; return cudaErrorMemoryAllocation; }
    return __real_cudaMalloc(p, n);
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k)
{
    if (mpi.rank == 0 && fail_copy > 0 && --fail_copy == 0) return cudaErrorMemoryAllocation;
    return __real_cudaMemcpy(d, s, n, k);
}
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* f, size_t* t)
{
    const cudaError_t e = __real_cudaMemGetInfo(f, t);
    if (mpi.rank == 0 && small_budget && e == cudaSuccess) *f = 1;
    return e;
}

static void check(bool condition, const char* message)
{
    int ok = condition ? 1 : 0, all = 0;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, mpi.comm);
    if (!all) {
        std::fprintf(stderr, "rank %d: FAIL %s\n", mpi.rank, message);
#ifdef MLIP_MPI
        MPI_Abort(mpi.comm, 1);
#else
        std::exit(1);
#endif
    }
}

static void compare(std::vector<double> a, std::vector<double> b, const char* what)
{
    std::vector<double> ga(a.size()), gb(b.size());
    MPI_Allreduce(a.data(), ga.data(), (int)a.size(), MPI_DOUBLE, MPI_SUM, mpi.comm);
    MPI_Allreduce(b.data(), gb.data(), (int)b.size(), MPI_DOUBLE, MPI_SUM, mpi.comm);
    double scale = 1, delta = 0;
    for (size_t k = 0; k < a.size(); k++) {
        scale = std::max(scale, std::fabs(gb[k]));
        delta = std::max(delta, std::fabs(ga[k] - gb[k]));
    }
    if (mpi.rank == 0) std::printf("%s: %.3e relative\n", what, delta / scale);
    check(delta / scale < 1e-11, what);
}

static void slae_case(MLMTPR& pot, std::vector<Configuration> set, int fault, const char* label)
{
    Settings settings; settings["log"] = "";
    MTPR_trainer cpu(&pot, settings), gpu(&pot, settings);
    cpu.norm_by_forces = gpu.norm_by_forces = 1;
    cpu.wgt_rel_forces = gpu.wgt_rel_forces = 0.3;
    cpu.ClearSLAE(); gpu.ClearSLAE();
    // Begin with a nonzero system, so both success and failure must preserve earlier additions.
    for (auto& cfg : set) { cpu.AddToSLAE(cfg); gpu.AddToSLAE(cfg); }
    for (auto& cfg : set) cpu.AddToSLAE(cfg);
    // Prime Setup without allocating the lazy SLAE buffers.
    gpu.gpu_loss_ = new MtprCudaLoss();
    check(gpu.gpu_loss_->Prepare(pot, set), "GPU preparation");
    check(gpu.gpu_loss_->SlaeAvailable(), "GPU SLAE availability");
    fail_alloc = fault == 1;
    small_budget = fault == 2;
    const bool done = gpu.AddToSLAEGpu(set);
    fail_alloc = small_budget = false;
    if (fault) check(mpi.rank != 0 || !done, "leader falls back");
    if (!done) for (auto& cfg : set) gpu.AddToSLAE(cfg);
    compare(gpu.lin_matrix, cpu.lin_matrix, label);
    compare(gpu.lin_vector, cpu.lin_vector, "SLAE RHS");
    compare({gpu.lin_scalar, (double)gpu.lin_eqn_count},
            {cpu.lin_scalar, (double)cpu.lin_eqn_count}, "SLAE scalar/count rollback");
    if (!fault) {
        const auto matrix = gpu.lin_matrix, vector = gpu.lin_vector;
        gpu.ClearSLAE();
        for (auto& cfg : set) gpu.AddToSLAE(cfg);
        check(gpu.AddToSLAEGpu(set), "repeated GPU SLAE");
        check(gpu.lin_matrix == matrix && gpu.lin_vector == vector, "SLAE bitwise repeatability");
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    if (argc < 3) { if (!mpi.rank) std::fprintf(stderr, "usage: %s potential configs\n", argv[0]); return 2; }
    check(mtpr_train_counts_fit(1, 1, INT_MAX / 4, 16, 32), "maximum neighbor packing count");
    check(!mtpr_train_counts_fit(1, 1, (size_t)INT_MAX / 4 + 1, 16, 32), "neighbor multiplication overflow rejected");
    check(!mtpr_train_counts_fit(1, 1, 0, (size_t)INT_MAX + 1, 0), "group displacement overflow rejected");
    check(!mtpr_train_counts_fit(1, 1, 0, 0, (size_t)INT_MAX + 1), "SLAE group displacement overflow rejected");
    {
        MLMTPR pot(argv[1]);
        auto set = LoadCfgs(argv[2], 1);
        check(!set.empty(), "nonempty fixture");
        auto& cfg = set[0]; cfg.InitNbhs(pot.CutOff());
        std::reverse(cfg.nbhs.begin(), cfg.nbhs.end());
        slae_case(pot, set, 0, "permuted force rows");
        for (int flags = 0; flags < 8; flags++) {
            auto subset = set;
            subset[0].has_energy(flags & 1); subset[0].has_forces(flags & 2); subset[0].has_stresses(flags & 4);
            slae_case(pot, subset, 0, "missing E/F/S rows");
        }
        auto multi = set;
        multi.push_back(set[0]);
        for (int i = 0; i < multi[1].size(); i++) multi[1].pos(i) *= 1.02;
        multi[1].InitNbhs(pot.CutOff());
        multi[1].energy += 0.13;
        slae_case(pot, multi, 0, "multiple configurations and prior matrix/vector accumulation");
        slae_case(pot, set, 1, "allocation failure fallback");
        slae_case(pot, set, 2, "oversized configuration fallback");
        auto empty = set;
        if (mpi.rank != 0 || mpi.size == 1) empty.assign(1, Configuration());
        slae_case(pot, empty, 0, "empty GPU group");
        slae_case(pot, {}, 0, "empty vector on every rank");

        // Geometry fields stay unchanged, but the explicitly edited neighbor is uploaded again.
        MtprCudaLoss loss;
        check(loss.Prepare(pot, set) && loss.Forward(), "initial forward");
        int edited = 0;
        for (auto& nb : set[0].nbhs) if (nb.count > 1) {
            nb.vecs[1] *= 1.01; nb.dists[1] *= 1.01; edited++;
        }
        check(edited > 0, "fixture has neighbors");
        check(loss.Prepare(pot, set) && loss.Forward(), "forward after neighbor edit");
        Configuration expected = set[0]; pot.CalcEFS(expected);
        compare({loss.Computed(0).energy}, {expected.energy}, "neighbor cache invalidation");
        pot.Coeff()[0] += 0.01;
        check(loss.Prepare(pot, set) && loss.Forward(), "forward after coefficient update");
        expected = set[0]; pot.CalcEFS(expected);
        compare({loss.Computed(0).energy}, {expected.energy}, "updated coefficients in resident training set");
        pot.Coeff()[0] -= 0.01;

        if (pot.alpha_scalar_moments > 1) {
            std::swap(pot.alpha_moment_mapping[0], pot.alpha_moment_mapping[1]);
            check(loss.Prepare(pot, set) && loss.Forward(), "forward after same-size potential table edit");
            expected = set[0]; pot.CalcEFS(expected);
            compare({loss.Computed(0).energy}, {expected.energy}, "potential table cache invalidation");
            std::swap(pot.alpha_moment_mapping[0], pot.alpha_moment_mapping[1]);
        }
        Settings settings; settings["log"] = "";
        for (int copy_number : {2, 5}) { // coefficient upload; forward's three copies; gradient copies
            NonLinearRegression cpu(&pot, settings), gpu(&pot, settings);
            gpu.use_gpu = true;
            cpu.CalcObjectiveFunctionGrad(set);
            gpu.CalcObjectiveFunctionGrad(set); // initial upload and successful cache fill
            fail_copy = copy_number;
            gpu.CalcObjectiveFunctionGrad(set);
            fail_copy = 0;
            compare({gpu.loss_}, {cpu.loss_}, "failed forward/gradient loss rollback");
            compare(gpu.loss_grad_, cpu.loss_grad_, "failed forward/gradient gradient rollback");
        }
    }
    if (!mpi.rank) std::puts("GPU training regression tests PASS");
    MPI_Finalize();
}
