/* Regression checks for production inference fallback. Link with -lcudart -ldl.
 * Usage: fallback_test_gpu potential [--cpu-only]
 * CUDA allocation/synchronization failures are injected by this test executable only.
 */
#include "mtpr_cuda_pot.h"
#include "../common/comm.h"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static bool fail_alloc = false, fail_sync = false;

extern "C" cudaError_t CUDARTAPI cudaMalloc(void** p, size_t bytes)
{
    if (fail_alloc) { fail_alloc = false; *p = nullptr; return cudaErrorMemoryAllocation; }
    typedef cudaError_t (*Fn)(void**, size_t);
    static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaMalloc"));
    return real ? real(p, bytes) : cudaErrorUnknown;
}

extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream)
{
    if (fail_sync) { fail_sync = false; return cudaErrorMemoryAllocation; }
    typedef cudaError_t (*Fn)(cudaStream_t);
    static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
    return real ? real(stream) : cudaErrorUnknown;
}

static bool same(const Configuration& a, const Configuration& b)
{
    if (a.energy != b.energy) return false;
    for (int i = 0; i < a.size(); i++)
        for (int q = 0; q < 3; q++) if (a.force(i, q) != b.force(i, q)) return false;
    for (int q = 0; q < 3; q++)
        for (int r = 0; r < 3; r++) if (a.stresses[q][r] != b.stresses[q][r]) return false;
    return true;
}

static bool direct(MLMTPR& ref, MLMTPR_cuda& gpu)
{
    double xyz[3][3] = {{0, 0, 0}, {2.4, 0.2, 0}, {0.2, 2.5, 0.1}};
    double* x[3] = {xyz[0], xyz[1], xyz[2]};
    int types[3] = {ref.atomic_numbers[0]+1, ref.atomic_numbers[0]+1, ref.atomic_numbers[0]+1};
    int ilist[2] = {1, 0}, count[3] = {2, 2, 0}, n0[2] = {1, 2}, n1[2] = {0, 2};
    int* nbr[3] = {n0, n1, nullptr};
    double fa[3][3], fb[3][3], ea = -99, eb = -99, sa[9], sb[9], sea[3], seb[3], lat[9] = {};
    double* ap[3] = {fa[0], fa[1], fa[2]};
    double* bp[3] = {fb[0], fb[1], fb[2]};
    for (int i = 0; i < 3; i++) {
        sea[i] = seb[i] = 17;
        for (int q = 0; q < 3; q++) fa[i][q] = fb[i][q] = 17;
    }
    if (!ref.CalcEFSLammps(2, 3, ilist, count, nbr, x, types, ap, ea, sa, sea))
        return !gpu.CalcLammps(2, 3, ilist, count, nbr, lat, x, types, bp, eb, sb, seb) &&
               !gpu.CalcEFSLammps(2, 3, ilist, count, nbr, x, types, bp, eb, sb, seb);
    if (!gpu.CalcLammps(2, 3, ilist, count, nbr, lat, x, types, bp, eb, sb, seb))
        if (!gpu.CalcEFSLammps(2, 3, ilist, count, nbr, x, types, bp, eb, sb, seb)) return false;
    return ea == eb && std::memcmp(fa, fb, sizeof(fa)) == 0 &&
           std::memcmp(sa, sb, sizeof(sa)) == 0 && std::memcmp(sea, seb, sizeof(sea)) == 0;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    if (argc < 2) { MPI_Finalize(); return 2; }
    const bool cpu_only = argc > 2 && std::strcmp(argv[2], "--cpu-only") == 0;
    bool ok = true;
    {
        MLMTPR ref(argv[1]);
        Configuration original;
        original.resize(3);
        for (int i = 0; i < 3; i++) {
            original.type(i) = ref.atomic_numbers[0];
            original.pos(i) = Vector3(2.4*i, 0.2*i, 0.0);
        }
        Configuration expected = original;
        ref.CalcEFS(expected);
        const int modes = cpu_only ? 1 : 3;
        for (int mode = 0; mode < modes; mode++) {
            // mode 0: setup failure; 1: batch allocation; 2: failure after kernels were submitted.
            fail_alloc = !cpu_only && mode == 0;
            MLMTPR_cuda gpu(argv[1]);
            if (cpu_only || mode == 0) ok = !gpu.GpuActive() && ok;
            else ok = gpu.GpuActive() && ok;
            fail_alloc = !cpu_only && mode == 1;
            fail_sync = !cpu_only && mode == 2;
            Configuration actual = original;
            gpu.CalcEFS(actual);
            ok = !gpu.GpuActive() && same(expected, actual) && ok;
            actual = original;
            gpu.CalcEFS(actual); // a second call must stay on the CPU
            ok = same(expected, actual) && ok;
            fail_alloc = fail_sync = false;
        }
        // Direct calls must not add partially computed GPU forces before the CPU retry.
        for (int mode = 0; mode < (cpu_only ? 1 : 2); mode++) {
            MLMTPR_cuda gpu(argv[1]);
            fail_alloc = !cpu_only && mode == 0;
            fail_sync = !cpu_only && mode == 1;
            ok = direct(ref, gpu) && !gpu.GpuActive() && ok;
            fail_alloc = fail_sync = false;
        }
    }
    int local = ok ? 1 : 0, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, mpi.comm);
    if (mpi.rank == 0) std::printf("CUDA inference fallback: %s\n", global ? "PASS" : "FAIL");
    MPI_Finalize();
    return global ? 0 : 1;
}
