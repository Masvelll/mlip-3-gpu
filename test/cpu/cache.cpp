/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "mtpr.h"
#include "cpu/registry.h"
#include "cpu/selection.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sched.h>
#include <thread>

namespace mlip_cpu {
namespace fixture {
#include "graph.h"
}
extern "C" Kernel cpp_frame;
static int calls;
static bool corrupt;
static bool slow;
enum Noise { none, transient, sustained, repeated, bad_recheck };
static Noise noise;

// Use one fixed batch throughout a setup. Replay it after the first real
// invocation so the test has a fast candidate even on a busy machine.
static void replay(const double* p, size_t np, const double* coeff, size_t nc,
                   const size_t* offsets, size_t no, const size_t* ids, size_t ni,
                   const double* pos, size_t nx, double* e, size_t ne,
                   double* out, size_t nr, size_t width)
{
    static std::vector<double> energies, gradients;
    if (!calls++) {
        cpp_frame(p, np, coeff, nc, offsets, no, ids, ni, pos, nx, e, ne, out, nr, width);
        energies.assign(e, e + ne);
        gradients.assign(out, out + nr);
    } else {
        std::copy(energies.begin(), energies.end(), e);
        std::copy(gradients.begin(), gradients.end(), out);
    }
    // One initial warmup and two calls per sample. Inject two losses
    // into the first window without changing any result.
    const bool second = calls > 1+2*samples;
    if (corrupt || (noise == bad_recheck && second))
        out[0] = std::numeric_limits<double>::quiet_NaN();
    const int window_call = second ? calls-2*samples : calls;
    const bool delay = noise != none && (!second || noise == repeated) &&
                       (window_call == 3 || window_call == 5);
    if (slow || delay || (noise == sustained && second))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

const Graph graphs[] = {
    {8,2,8,1,5,5,5, fixture::basic, fixture::terms, fixture::mapping,
     replay, "/nonexistent/fixture.so", "missing", false},
    // Identical computations with enough unused indices to trip the
    // automatic size guard. This registry supplies no grouped C++ plan.
    {8193,2,8,1,5,5,5, fixture::basic, fixture::terms, fixture::mapping,
     replay, "/nonexistent/fixture.so", "missing", false}
};
const size_t graph_count = 2;
}

int main(int argc, char** argv)
{
    assert(argc == 3);
    Configuration cube;
    cube.resize(8);
    for (int i = 0; i < 8; ++i) {
        cube.type(i) = 0;
        cube.pos(i) = Vector3(i%2, (i/2)%2, i/4);
    }
    auto check = [&](const char* status, int delta = 0, bool fault = false,
                     const char* mode = "auto", int model_index = 1) {
        const bool invalid = mlip_cpu::noise == mlip_cpu::bad_recheck;
        const bool fallback = fault || mlip_cpu::slow || mlip_cpu::noise == mlip_cpu::sustained ||
                              mlip_cpu::noise == mlip_cpu::repeated || invalid;
        if (status) std::fprintf(stderr, "EXPECT %s %s %d\n", status, fallback ? "native" : "cpp",
                                 invalid ? 1 : mlip_cpu::samples);
        mlip_cpu::calls = 0;
        mlip_cpu::corrupt = fault;
        setenv("MLIP_CPU_BACKEND", "native", 1);
        setenv("MLIP_CPU_TRACE", "0", 1);
        MLMTPR stock(argv[1]);
        stock.regression_coeffs.back() += delta;
        auto ref = cube;
        stock.CalcEFS(ref);
        setenv("MLIP_CPU_BACKEND", mode, 1);
        setenv("MLIP_CPU_TRACE", "1", 1);
        MLMTPR model(argv[model_index]);
        model.regression_coeffs.back() += delta;
        for (int step = 0; step < 2*mlip_cpu::samples+3; ++step) {
            auto result = cube;
            model.CalcEFS(result);
            assert(result.energy == ref.energy);
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 3; ++j) assert(result.force(i,j) == ref.force(i,j));
        }
        if (fault) assert(mlip_cpu::calls == 1);
        if (!status) assert(mlip_cpu::calls == 0);
        return mlip_cpu::calls;
    };
    unsetenv("MLIP_CPU_CACHE");
    check("miss");
    check("hit");
    check("rejected", 0, true); // A corrupt gradient must evict the hint.
    check("miss");
    check("hit");
    check("miss", 1);
    check("hit", 1);
    check("disabled", 0, false, "cpp");
    setenv("MLIP_CPU_CACHE", "0", 1);
    check("disabled");
    unsetenv("MLIP_CPU_CACHE");
    check("hit");
    cpu_set_t before = {};
    assert(sched_getaffinity(0, sizeof(before), &before) == 0);
    if (CPU_COUNT(&before) > 1) {
        cpu_set_t one = {};
        CPU_SET(sched_getcpu(), &one);
        assert(sched_setaffinity(0, sizeof(one), &one) == 0);
        check("miss");
        check("hit");
        assert(sched_setaffinity(0, sizeof(before), &before) == 0);
        check("hit");
        std::puts("affinity passed");
    }
    for (int i = 2; i < 11; ++i) check("miss", i);
    check("miss"); // Bounded eviction.
    unsetenv("MLIP_CPU_TUNE_LARGE");
    check(nullptr, 0, false, "auto", 2);
    check("disabled", 0, false, "cpp", 2);
    setenv("MLIP_CPU_TUNE_LARGE", "1", 1);
    check("miss", 0, false, "auto", 2);
    unsetenv("MLIP_CPU_TUNE_LARGE");
    check(nullptr, 0, false, "auto", 2); // Even a cached hint cannot bypass the guard.

    // Correct outputs alone cannot qualify a slower implementation. A
    // cached native choice should not invoke it again on a fresh setup.
    mlip_cpu::slow = true;
    const int measured = check("miss", 17);
    const int reused = check("hit", 17);
    assert(measured >= mlip_cpu::samples && reused == 0);
    mlip_cpu::slow = false;
    // Retry once, accepting only a repeatable, still-correct win.
    mlip_cpu::noise = mlip_cpu::transient;
    assert(check("miss", 18) == 1+4*mlip_cpu::samples+3);
    mlip_cpu::noise = mlip_cpu::none;
    assert(check("hit", 18) == 2*mlip_cpu::samples+3);
    mlip_cpu::noise = mlip_cpu::sustained;
    assert(check("miss", 19) == 1+4*mlip_cpu::samples);
    assert(check("hit", 19) == 0);
    mlip_cpu::noise = mlip_cpu::repeated;
    assert(check("miss", 21) == 1+4*mlip_cpu::samples);
    assert(check("hit", 21) == 0);
    mlip_cpu::noise = mlip_cpu::bad_recheck;
    assert(check("miss", 20) == 1+2*mlip_cpu::samples+2);
    mlip_cpu::noise = mlip_cpu::none;
    check("miss", 20); // Failed validation cannot export a native timing hint.
    setenv("MLIP_CPU_CACHE", "0", 1);
    check("disabled", 17);
}
