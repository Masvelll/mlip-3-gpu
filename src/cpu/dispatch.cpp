/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "../mtpr.h"
#include "../common/comm.h"
#include "registry.h"
#include "selection.h"
#include <mutex>
#ifdef __linux__
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef MLIP_CPU_RATTLE
#include <dlfcn.h>
#include <cpuid.h>
#endif

namespace {
using namespace mlip_cpu;
using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

const Graph* lookup(const MtprFlatPot& p)
{
    for (size_t i = 0; i < graph_count; ++i) {
        const auto& g = graphs[i];
        if (p.alpha_moments_count == g.moments && p.C == g.species &&
            p.R == g.basis && p.K == g.radial && p.aib_count == g.basic_count &&
            p.ait_count == g.term_count && p.alpha_scalar_moments == g.scalar_count &&
            std::equal(g.basic, g.basic + 4*g.basic_count, p.aib) &&
            std::equal(g.terms, g.terms + 4*g.term_count, p.ait) &&
            std::equal(g.mapping, g.mapping + g.scalar_count, p.amm))
            return &g;
    }
    return nullptr;
}

bool setting(const char* name, const char* value)
{
    const char* env = std::getenv(name);
    return env && std::strcmp(env, value) == 0;
}

#ifdef MLIP_CPU_RATTLE
// GCC 11 does not recognize "x86-64-v3" in __builtin_cpu_supports.
// The AVX2 check in initialize already covers OS support for YMM state.
bool supports_v3()
{
    unsigned a, b, c, d;
    const unsigned basic = bit_SSE3 | bit_SSSE3 | bit_SSE4_1 | bit_SSE4_2 | bit_CMPXCHG16B |
                           bit_POPCNT | bit_MOVBE | bit_F16C | bit_FMA;
    const unsigned ext = bit_LAHF_LM | bit_LZCNT;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & basic) == basic &&
           __get_cpuid(0x80000001, &a, &b, &c, &d) && (c & ext) == ext &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_BMI) && (b & bit_BMI2);
}
#endif

enum Backend { native, cpp, rattle };
const char* const names[] = {"native", "cpp", "rattle"};

// Cache only timing results. New model instances own all kernel handles and
// scratch and must validate a suggested generated kernel on their own data.
struct Timing {
    Backend selected = native;
    Choice cpp_cost, rattle_cost;
    double paired = -1.;
};

struct TimingCache {
    std::mutex guard;
    struct Entry { std::string key; Timing timing; };
    std::array<Entry, 8> entries;
    size_t next = 0;

    static TimingCache& instance() {
        static TimingCache cache;
        return cache;
    }

    bool find(const std::string& key, Timing& timing) {
        std::lock_guard<std::mutex> lock(guard);
        for (auto& entry : entries) {
            if (entry.key == key) {
                timing = entry.timing;
                return true;
            }
        }
        return false;
    }

    void update(const std::string& key, const Timing* timing) {
        std::lock_guard<std::mutex> lock(guard);
        for (auto& entry : entries) {
            if (entry.key == key) {
                if (timing) entry.timing = *timing;
                else entry.key.clear();
                return;
            }
        }
        if (timing) {
            auto& slot = entries[next];
            slot.key = key;
            slot.timing = *timing;
            next = (next + 1) % entries.size();
        }
    }
};

struct Decision : Timing {
    int rounds = 0;
    bool retried = false;
    double tune_us = 0;
    std::string pending;
};

template <typename T>
void append(std::string& key, T value)
{
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}
}

// Per model and MPI rank. All scratch arrays and kernel references live
// through the scatter. No pointers to input lists or coefficients are cached.
struct MLMTPR::CPUDispatch {
    static_assert(max_site_batch == 8, "CPU generated ABI uses two four-lane groups");
    const mlip_cpu::Graph* graph = nullptr;
    mlip_cpu::Kernel* kernels[3] = {};
    Decision decisions[3];
    bool trace = setting("MLIP_CPU_TRACE", "1");
    bool automatic = true;
    bool reuse = !setting("MLIP_CPU_CACHE", "0");
    std::vector<size_t> ids;
    std::vector<double> pos, result, derivatives;
#ifdef MLIP_CPU_RATTLE
    void* module = nullptr;
    std::string module_id;
    ~CPUDispatch() { if (module) dlclose(module); }

    void open_module(const Graph* entry)
    {
        // Rattle links with NODELETE. dlopen alone can return an earlier
        // image even after the backing file disappears or is replaced.
        struct stat info;
        if (!entry->rattle_path || stat(entry->rattle_path, &info) != 0 ||
            !S_ISREG(info.st_mode) || access(entry->rattle_path, R_OK) != 0) return;
        std::string id;
        append(id, info.st_dev);
        append(id, info.st_ino);
        append(id, info.st_size);
        append(id, info.st_mtim.tv_sec);
        append(id, info.st_mtim.tv_nsec);
        static std::mutex guard;
        static std::vector<std::string> loaded(graph_count);
        std::lock_guard<std::mutex> lock(guard);
        auto& existing = loaded[entry - graphs];
        if (!existing.empty() && id != existing) return;
        module = dlopen(entry->rattle_path, RTLD_LOCAL | RTLD_NOW);
        if (!module) return;
        existing = id;
        module_id = id;
        kernels[rattle] = reinterpret_cast<Kernel*>(dlsym(module, entry->rattle_symbol));
    }
#endif

    const char* initialize(const MtprFlatPot& p)
    {
        const char* mode = std::getenv("MLIP_CPU_BACKEND");
        automatic = !mode || !std::strcmp(mode, "auto");
        const bool want_cpp = automatic || !std::strcmp(mode, "cpp");
        const bool want_rt = automatic || !std::strcmp(mode, "rattle");
        if (!want_cpp && !want_rt) return "native";
        if (setting("MLIP_CPU_AVX", "0") || !__builtin_cpu_supports("avx2"))
            return "avx2-unavailable";
        const auto* entry = lookup(p);
        // Keep oversized graphs on native unless the build generated a
        // bounded grouped plan. The large straight-line Rattle image is
        // opt-in even when a grouped C++ plan exists.
        const bool guarded = automatic && (p.ait_count > 65536 || p.alpha_moments_count > 8192) &&
                             !setting("MLIP_CPU_TUNE_LARGE", "1");
        if (guarded && (!entry || !entry->grouped_cpp)) return "large-graph";
        if (!entry) return "unknown-graph";
        if (want_cpp) kernels[cpp] = entry->cpp;
#ifdef MLIP_CPU_RATTLE
        // Rattle targets x86-64-v3. Check before executing any ELF initializer.
        if (want_rt && !guarded && !supports_v3()) {
            if (trace) std::fprintf(stderr, "MLIP_CPU_RATTLE status=unsupported-isa\n");
        } else if (want_rt && !guarded) {
            dlerror();
            open_module(entry);
            if (!kernels[rattle] && trace) {
                const char* error = dlerror();
                std::fprintf(stderr, "MLIP_CPU_RATTLE status=unavailable error=%s\n",
                             error ? error : "module missing, unreadable or replaced");
            }
        }
#endif
        if (!kernels[cpp] && !kernels[rattle]) return "backend-unavailable";
        graph = entry;
        return "eligible";
    }

    void evaluate(MLMTPR& model, const MtprFlatPot& p, const Neighborhood* sites,
                  Backend backend, SiteResult* output)
    {
        size_t offsets[3] = {};
        size_t width = 0;
        for (int q = 0; q < 2; ++q) {
            size_t n = 0;
            for (int i = 4*q; i < 4*q+4; ++i)
                n = std::max(n, size_t(sites[i].count));
            offsets[q+1] = offsets[q] + n;
            width = std::max(width, n);
        }
        ids.resize(4*offsets[2]);
        pos.resize(16*offsets[2]);
        result.resize(12*offsets[2]);
        double energies[max_site_batch];
        for (int i = 0; i < max_site_batch; ++i) {
            const auto& site = sites[i];
            const int center = model.type_from_atomic_number(site.my_type);
            energies[i] = p.coeffs[p.Rsize + center];
            const size_t start = offsets[i/4];
            for (size_t j = start; j < offsets[i/4+1]; ++j) {
                const size_t lane = i%4;
                const size_t k = j-start;
                // At the cutoff both the envelope and its derivative vanish.
                const bool valid = k < size_t(site.count);
                const int other = valid ? model.type_from_atomic_number(site.types[k]) : 0;
                ids[4*j+lane] = (center*p.C+other)*p.K*p.R;
                for (int a = 0; a < 3; ++a)
                    pos[16*j+4*a+lane] = valid ? site.vecs[k][a] : 0.;
                pos[16*j+12+lane] = valid ? site.dists[k] : p.rb_max;
            }
        }
        const double params[] = {p.rb_min, p.rb_max, p.rb_scaling, p.scaling};
        kernels[backend](params, 4, p.coeffs, model.CoeffCount(), offsets, 3, ids.data(), ids.size(),
                         pos.data(), pos.size(), energies, max_site_batch, result.data(), result.size(), width);
        derivatives.resize(result.size());
        double* dst = derivatives.data();
        for (int i = 0; i < max_site_batch; ++i) {
            const size_t n = sites[i].count;
            output[i] = {energies[i], dst, dst+n, dst+2*n};
            for (size_t j = 0; j < n; ++j) {
                const double* r = &result[12*(offsets[i/4]+j)+i%4];
                dst[j] = r[0];
                dst[n+j] = r[4];
                dst[2*n+j] = r[8];
            }
            dst += 3*n;
        }
    }

    static bool matches(const Neighborhood* sites, const SiteResult* ref, const SiteResult* actual)
    {
        for (int i = 0; i < max_site_batch; ++i) {
            if (!std::isfinite(actual[i].energy) || actual[i].energy != ref[i].energy) return false;
            for (int j = 0; j < sites[i].count; ++j) {
                const auto a = actual[i].derivative(j), b = ref[i].derivative(j);
                for (int d = 0; d < 3; ++d)
                    if (!std::isfinite(a[d]) || a[d] != b[d]) return false;
            }
        }
        return true;
    }

    std::string timing_key(MLMTPR& model, const MtprFlatPot& p, int bucket)
    {
#ifdef __linux__
        cpu_set_t affinity = {};
        if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) return {};
        // Bound each snapshot. A large model can still tune per instance.
        if (model.CoeffCount() > 32768 || model.atomic_numbers.size() != size_t(p.C)) return {};
        std::string key;
        // The immutable registry entry uniquely identifies the complete
        // ordered graph and all dimensions, checked in lookup().
        append(key, graph);
        append(key, getpid());
        append(key, mpi.rank);
        append(key, mpi.size);
        append(key, affinity);
        append(key, bucket);
        append(key, kernels[cpp] != nullptr);
        append(key, kernels[rattle] != nullptr);
#ifdef MLIP_CPU_RATTLE
        if (kernels[rattle]) key.append(module_id);
#endif
        append(key, p.rb_min);
        append(key, p.rb_max);
        append(key, p.rb_scaling);
        append(key, p.scaling);
        key.append(reinterpret_cast<const char*>(model.atomic_numbers.data()), p.C*sizeof(int));
        key.append(reinterpret_cast<const char*>(p.coeffs), model.CoeffCount()*sizeof(double));
        return key;
#else
        return {}; // No reliable affinity key.
#endif
    }

    // Interleaving native with two short generated calls sometimes ranks
    // them differently from sustained inference. Run them back to back
    // on one real batch, reversing their order on every pair. Nothing
    // from a replay reaches the caller or changes the native threshold.
    void compare_generated(MLMTPR& model, const MtprFlatPot& p, const Neighborhood* sites,
                           const SiteResult* results, Decision& decision, int repeats)
    {
        SiteResult candidate[max_site_batch];
        Choice paired;
        constexpr int settle = 4;
        for (int i = -settle; i < mlip_cpu::samples; ++i) {
            double us[3] = {};
            for (int j = 0; j < 2; ++j) {
                const Backend k = (i+j)%2 == 0 ? cpp : rattle;
                evaluate(model, p, sites, k, candidate);
                const auto before = Clock::now();
                for (int n = 0; n < repeats; ++n)
                    evaluate(model, p, sites, k, candidate);
                us[k] = elapsed_us(before);
                if (!matches(sites, results, candidate)) {
                    (k == cpp ? decision.cpp_cost : decision.rattle_cost).valid = false;
                    return;
                }
                if (us[k] <= 0.) return;
            }
            if (i >= 0) paired.ratios[i] = us[rattle] / us[cpp];
        }
        decision.paired = paired.median();
    }

    void measure(MLMTPR& model, const MtprFlatPot& p, const Neighborhood* sites,
                 SiteResult* results, int bucket)
    {
        const auto start = Clock::now();
        auto& decision = decisions[bucket];
        const int round = decision.rounds;
        const bool first = !round && !decision.retried;
        const BatchOutput output{results, nullptr, nullptr, nullptr};
        auto stock = [&] { model.CalcFlatBatch<max_site_batch, true>(p, sites, max_site_batch, 0, output); };
        // Always return native during sampling. Each candidate has its own
        // outputs, so no additional energies or gradients reach the caller.
        stock();
        SiteResult candidate[max_site_batch];
        if (automatic && reuse) {
            auto key = timing_key(model, p, bucket);
            if (first) decision.pending = std::move(key);
            else if (decision.pending != key) decision.pending.clear();
        }
        const bool hit = first && !decision.pending.empty() &&
                         TimingCache::instance().find(decision.pending, decision);
        const char* status = decision.pending.empty() ? "disabled" : "miss";
        if (hit) {
            status = "hit";
            const Backend k = decision.selected;
            if (k != native) {
                evaluate(model, p, sites, k, candidate);
                if (!matches(sites, results, candidate)) {
                    // A timing hint never overrides fresh validation.
                    TimingCache::instance().update(decision.pending, nullptr);
                    decision.selected = native;
                    decision.paired = -1.;
                    decision.cpp_cost.valid = decision.rattle_cost.valid = false;
                    status = "rejected";
                }
            }
        } else if (first) {
            for (auto k : {cpp, rattle}) {
                auto& cost = k == cpp ? decision.cpp_cost : decision.rattle_cost;
                cost.valid = kernels[k] != nullptr;
                if (!cost.valid) continue;
                evaluate(model, p, sites, k, candidate); // warm caches and allocate
                cost.valid = matches(sites, results, candidate);
                if (cost.valid && !automatic) decision.selected = k;
            }
        }
        if (automatic && !hit && (decision.cpp_cost.valid || decision.rattle_cost.valid)) {
            double us[3] = {};
            for (int i = 0; i < 3; ++i) {
                const Backend k = Backend((round + (round < 3 ? i : 2-i)) % 3);
                auto& cost = k == cpp ? decision.cpp_cost : decision.rattle_cost;
                if (k != native && !cost.valid) continue;
                // Warm each path immediately before timing. A single
                // subsequent call per batch measures steady-state work
                // without paying for a third evaluation of large graphs.
                const auto run = [&] {
                    if (k == native) stock();
                    else evaluate(model, p, sites, k, candidate);
                };
                run();
                const auto before = Clock::now();
                run();
                us[k] = elapsed_us(before);
                if (k != native && !matches(sites, results, candidate)) cost.valid = false;
            }
            for (auto k : {cpp, rattle}) {
                auto& cost = k == cpp ? decision.cpp_cost : decision.rattle_cost;
                if (us[native] <= 0 || us[k] <= 0) cost.valid = false;
                if (cost.valid) cost.ratios[round] = us[k] / us[native];
            }
            ++decision.rounds;
            if (decision.rounds == mlip_cpu::samples) {
                const int repeats = recheck_repeats(decision.cpp_cost, decision.rattle_cost,
                                                    std::max(us[cpp], us[rattle]));
                if (repeats) compare_generated(model, p, sites, results, decision, repeats);
            }
        }
        decision.tune_us += elapsed_us(start);
        const auto& c = decision.cpp_cost;
        const auto& r = decision.rattle_cost;
        if (automatic && !hit) {
            if ((c.valid || r.valid) && decision.rounds < mlip_cpu::samples) return;
            if (c.wins()) decision.selected = cpp;
            if (prefer_rattle(c, r, decision.paired)) decision.selected = rattle;
            if (decision.rounds == mlip_cpu::samples &&
                (!kernels[cpp] || c.valid) && (!kernels[rattle] || r.valid)) {
                // A noisy native choice on just one MPI rank can hold up
                // every step. Retry once on six fresh real batches. Keep
                // the same thresholds and never retry a numerical failure.
                if (!decision.retried && decision.selected == native &&
                    (c.inconsistent() || r.inconsistent())) {
                    if (trace)
                        std::fprintf(stderr, "MLIP_CPU_RETRY moments=%d bucket=%d rank=%d first_cpp=%.4f "
                                     "first_rattle=%.4f\n", p.alpha_moments_count, bucket, mpi.rank,
                                     c.valid ? c.median() : -1., r.valid ? r.median() : -1.);
                    decision.retried = true;
                    decision.rounds = 0;
                    return;
                }
                if (!decision.pending.empty())
                    TimingCache::instance().update(decision.pending, &decision);
            }
        }
        std::string().swap(decision.pending); // Release the model snapshot.
        if (trace)
            std::fprintf(stderr, "MLIP_CPU_DISPATCH moments=%d bucket=%d samples=%d cpp_ratio=%.4f "
                         "rattle_ratio=%.4f selected=%s tune_us=%.2f paired_ratio=%.4f cache=%s\n",
                         p.alpha_moments_count, bucket,
                         decision.rounds, c.valid ? c.median() : -1., r.valid ? r.median() : -1.,
                         names[decision.selected], decision.tune_us, decision.paired, status);
        decision.rounds = mlip_cpu::samples;
    }
};

bool MLMTPR::TryGeneratedCPU(const MtprFlatPot& p, const Neighborhood* sites, SiteResult* results)
{
    auto& cache = cpu_cache_.state;
    if (!cache) {
        const auto start = Clock::now();
        cache = std::make_shared<CPUDispatch>();
        const char* reason = cache->initialize(p);
        if (cache->trace)
            std::fprintf(stderr, "MLIP_CPU_INIT moments=%d status=%s init_us=%.2f\n",
                         p.alpha_moments_count, reason, elapsed_us(start));
    }
    auto& dispatch = *cache;
    const auto* g = dispatch.graph;
    if (!g || p.C != g->species || p.R != g->basis || p.K != g->radial ||
        CoeffCount() != p.Rsize+p.C+g->scalar_count) return false;

    // Cache comparable workloads. Avoid pathological padding and tiny/empty
    // batches. Neighbor counts may change without a list rebuild in LAMMPS.
    int total = 0, widest = 0;
    for (int i = 0; i < max_site_batch; ++i) {
        if (sites[i].count <= 0 || sites[i].count > 4096) return false;
        widest = std::max(widest, sites[i].count);
        total += sites[i].count;
    }
    if (widest*max_site_batch > 2*total) return false;
    const int bucket = total <= 16*max_site_batch ? 0 : total <= 48*max_site_batch ? 1 : 2;
    const auto& decision = dispatch.decisions[bucket];
    if (decision.rounds < mlip_cpu::samples)
        dispatch.measure(*this, p, sites, results, bucket);
    else if (decision.selected != native)
        dispatch.evaluate(*this, p, sites, decision.selected, results);
    else return false;
    return true;
}
