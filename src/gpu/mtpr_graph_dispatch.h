/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 *
 *   Host-only policy for the optional second stage of the CUDA MD tuner.
 *   The first stage chooses a release block kernel. This stage may keep it.
 */
#ifndef MLIP_GPU_MTPR_GRAPH_DISPATCH_H
#define MLIP_GPU_MTPR_GRAPH_DISPATCH_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>

namespace mtpr_dispatch {

enum Path { Release, Graph, Basic12, Basic12Table, Basic12Table64, SharedTable, Shared8Table,
            Shared256, Shared512, Shared1024, Global512, Shared384, Global384 };

// H200 measurements on the existing fast tiled kernels. Only offer a
// second launch shape where the release sweep showed room to improve.
// For L20 FP32 and L28 FP64 only small calls showed a benefit. Block
// size sweeps favored 256 threads for L22 FP32 and 512 for L26. Large
// L22 FP64 calls, which keep untiled rows, ran slower with 256.
inline Path tiled_trial(int sm, bool fp32, int products, int moments, bool small)
{
    if (sm != 90) return Release;
    if (small && fp32 && products >= 4096 && products < 12288 && moments <= 2048)
        return Shared256;
    if (fp32 && products >= 12288 && products < 32768 && moments <= 4096) return Shared256;
    if (products >= 32768 && products <= 65536 && moments <= 8192) return Shared256;
    if (products > 65536 && products < 131072 && moments <= 12288) return Shared512;
    if (products >= 131072 && products <= 196608 && moments <= 18432)
        return fp32 ? Shared1024 : small ? Global512 : Release;
    return Release;
}

// Largest call to try a shape on. Wider L20 and L22 FP32 blocks won on
// cells of up to 1,944 atoms, whose automatic chunks hold at most 128
// sites. With 4,608 atoms a replay of one 288-site chunk still chose
// them, and the run lost 2% at L22 and 17% to warp sums at L20. Default
// FP32 at L26 won with 4,608 atoms but lost 3% with 9,000; on A100 it
// won with 1,944 atoms but ran 12% slower than the release with 4,608.
// RTX 4500 Ada needs no cap for plain FP32: with 4,608 and 9,000
// atoms wider blocks still beat the warp sums at L20 and L22, and at
// L26 the replay kept the release.
inline int tiled_max_sites(int sm, bool fp32, bool plain, int products)
{
    const int any = std::numeric_limits<int>::max();
    if (sm == 89 && plain) return any;
    if (fp32 && products >= 4096 && products < 32768) return 2048;
    if (plain && products > 65536 && products < 131072) return sm == 80 ? 2048 : 4608;
    return any;
}

// Largest call to try the plain FP32 warp sums on. At L24 on RTX 4500
// Ada they are the only candidate. They won 1% with 1,944 atoms, but a
// replay of one 243- to 288-site chunk also chose them for calls of
// 3,888 and 4,608 sites, which then ran 3% and 2% slower.
inline int warp_max_sites(int sm, int products)
{
    return sm == 89 && products >= 32768 && products <= 65536 ? 2048 : std::numeric_limits<int>::max();
}

// Largest call to try the specialized L12 FP32 kernels on. A replay of
// one 495-site chunk chose them for 7,920 carbon atoms, which then ran
// 14% slower on A100 and 8% slower on H200 NVL than the release kernel.
// A100 gained only up to 1,980 atoms and H200 NVL with 3,960. The cap
// gives up the 5% and 2% H200 NVL gained with 15,840 and 26,730 atoms.
// RTX 4500 Ada gained at every size up to 26,730 atoms.
inline int basic12_max_sites(int sm)
{
    return sm == 80 ? 2048 : sm == 90 ? 4608 : std::numeric_limits<int>::max();
}

// Plain FP32 trials use the kernels with power tables. With those,
// 256 threads also won at L20 on H200, for calls of up to 2,048 sites.
// Not measured beyond L26. The release keeps 128 threads for this
// arithmetic on A100 and RTX 4500 Ada too. Wider blocks won there at
// L22 to L26 on A100 and at L20, L22 and L26 on RTX, with global
// scratch at L26. They lost to the warp sums at L20 on A100, and to the
// release at L24 on RTX.
inline Path plain_trial(int sm, int products, int moments)
{
    if (products >= 131072) return Release;
    const bool l20 = products >= 4096 && products < 12288 && moments <= 2048;
    const bool l22 = products >= 12288 && products < 32768 && moments <= 4096;
    const bool l24 = products >= 32768 && products <= 65536 && moments <= 8192;
    const bool l26 = products > 65536 && moments <= 12288;
    if (sm == 80) return l22 ? Shared256 : l24 ? Shared512 : l26 ? Global384 : Release;
    if (sm == 89) return l20 ? Shared384 : l22 ? Shared512 : l26 ? Global384 : Release;
    if (sm == 90 && l20) return Shared256;
    return tiled_trial(sm, true, products, moments, false);
}

inline int tiled_threads(Path path)
{
    return path == Shared256 ? 256 : path == Shared384 || path == Global384 ? 384 :
           path == Shared512 || path == Global512 ? 512 : path == Shared1024 ? 1024 : 0;
}

// LAMMPS cells of n <= 2,048 sites run in ceil(n/128) chunks of more
// than 64 sites, fewer than 128 unless n is a multiple of 128. Wider
// H200 blocks also won with the 115- to 123-site chunks of 576 to
// 1,944 atoms.
inline int minimum_sample(int sms, Path tiled)
{
    return tiled_threads(tiled) ? std::min(sms, 64) : sms;
}

inline bool native_table(Path path)
{
    return path == SharedTable || path == Shared8Table;
}

inline const char* name(Path path)
{
    switch (path) {
    case Graph: return "graph";
    case Basic12: return "basic12f+graph";
    case Basic12Table: return "basic12tf+graph";
    case Basic12Table64: return "basic12tf-64+graph";
    case SharedTable: return "sharedtf";
    case Shared8Table: return "shared8tf";
    case Shared256: return "shared-256";
    case Shared384: return "shared-384";
    case Shared512: return "shared-512";
    case Shared1024: return "shared-1024";
    case Global384: return "global-384";
    case Global512: return "global-512";
    default: return "release";
    }
}

// Reuse choices across setup calls. Device ordinals are stable in one process.
// Never cache pointers into a potential, or reuse results with a different
// release winner, precision, list kind or substantially different work per call.
struct Key {
    unsigned long long model;
    int device, threads, kernel;
    int sites, chunk, neighbors;
    bool fp32, raw, device_list, forces_only, sorted;
    bool same_model(const Key& k) const
    {
        return model == k.model && device == k.device && fp32 == k.fp32;
    }
    bool operator==(const Key& k) const
    {
        return same_model(k) && threads == k.threads &&
               kernel == k.kernel && sites == k.sites && chunk == k.chunk &&
               neighbors == k.neighbors && raw == k.raw &&
               device_list == k.device_list && forces_only == k.forces_only &&
               sorted == k.sorted;
    }
};

// A small process-local FIFO. Only accessed at workload changes and at
// calibration, never on a steady-state hit in the potential's local slots.
class Cache {
    struct Entry {
        Key key;
        Path path;
        bool rejected;
        bool reported;  // A log line has named this decision.
        bool matches(const Key& k) const { return rejected ? key.same_model(k) : key == k; }
    };
    std::array<Entry, 64> entries;
    std::size_t count = 0, next = 0;
    std::mutex mutex;
    std::atomic<unsigned> rejections{0};
    void insert(Entry e)
    {
        entries[next] = e;
        next = (next + 1) % entries.size();
        if (count < entries.size()) ++count;
    }
public:
    // Other live instances can hold a local copy of a revoked decision.
    // They only need a fresh lookup after a numerical failure.
    unsigned revision() const { return rejections.load(std::memory_order_acquire); }
    // Sets *first on the first lookup of a decision that no log line named.
    bool find(const Key& key, Path& path, bool* first = nullptr)
    {
        std::lock_guard<std::mutex> guard(mutex);
        for (std::size_t i = 0; i < count; ++i) {
            if (!entries[i].matches(key)) continue;
            path = entries[i].path;
            if (first) {
                *first = !entries[i].reported;
                entries[i].reported = true;
            }
            return true;
        }
        return false;
    }
    void save(const Key& key, Path path)
    {
        std::lock_guard<std::mutex> guard(mutex);
        for (std::size_t i = 0; i < count; ++i) {
            if (!entries[i].matches(key)) continue;
            if (!entries[i].rejected) entries[i].path = path;
            return;
        }
        insert({key, path, false, true});  // The caller reports a new choice.
    }
    // A numerical failure invalidates earlier wins in other workload
    // buckets, including force-only calls on the same model and device.
    void reject(const Key& key)
    {
        std::lock_guard<std::mutex> guard(mutex);
        for (std::size_t i = 0; i < count; ++i)
            if (entries[i].key.same_model(key)) entries[i] = {key, Release, true, false};
        insert({key, Release, true, false});
        rejections.fetch_add(1, std::memory_order_release);
    }
};

using Times = std::array<float, 5>;

inline float median(Times times)
{
    std::sort(times.begin(), times.end());
    return times[times.size()/2];
}

// A win must be repeatable and clear a margin. One favorable outlier,
// a tie, or a failed measurement always favors the release implementation.
inline bool wins(const Times& ref, const Times& test)
{
    unsigned faster = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!(ref[i] > 0 && test[i] > 0) || !std::isfinite(ref[i]) || !std::isfinite(test[i]))
            return false;
        if (test[i] < ref[i]) ++faster;
    }
    return faster >= 4 && median(test) <= 0.95f * median(ref);
}

// Check site energies, scattered forces and per-site virials at the same
// coordinates. Allow FP32 reassociation and different atomic addition order.
inline bool agrees(const double* ref, const double* test, std::size_t count, bool fp32,
                   std::size_t* first_error = nullptr)
{
    const double eps = fp32 ? 5e-5 : 1e-9;
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(ref[i]) || !std::isfinite(test[i]) ||
            std::abs(ref[i]-test[i]) > eps * (1.0 + std::abs(ref[i]))) {
            if (first_error) *first_error = i;
            return false;
        }
    return true;
}

} // namespace mtpr_dispatch

#endif
