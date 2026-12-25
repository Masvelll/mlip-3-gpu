// Host-only unit tests. No CUDA toolkit or accelerator is required.
#include "../../../src/gpu/mtpr_graph_dispatch.h"
#include <cassert>
#include <limits>
#include <thread>
#include <vector>

int main()
{
    using namespace mtpr_dispatch;
    // Both ordinary table variants must keep the release chain even
    // when selected by the second stage. The L12 table uses split rows.
    assert(native_table(SharedTable) && native_table(Shared8Table));
    assert(!native_table(Graph) && !native_table(Basic12) && !native_table(Basic12Table));
    assert(!native_table(Basic12Table64) && !tiled_threads(Basic12Table64));
    for (bool fp32 : {true, false}) {
        for (bool small : {false, true}) {
            assert(tiled_trial(90, fp32, 6349, 1352, small) == (fp32 && small ? Shared256 : Release));
            assert(tiled_trial(90, fp32, 15431, 2621, small) == (fp32 ? Shared256 : Release));
            assert(tiled_trial(90, fp32, 15431, 4097, small) == Release);
            assert(tiled_trial(90, fp32, 36170, 4991, small) == Shared256);
            assert(tiled_trial(90, fp32, 36170, 8193, small) == Release);
            assert(tiled_trial(90, fp32, 65536, 8192, small) == Shared256);
            assert(tiled_trial(90, fp32, 82520, 9396, small) == Shared512);
            assert(tiled_trial(90, fp32, 82520, 12289, small) == Release);
            const Path large = fp32 ? Shared1024 : small ? Global512 : Release;
            assert(tiled_trial(90, fp32, 131072, 12288, small) == large);
            assert(tiled_trial(90, fp32, 180069, 17366, small) == large);
            assert(tiled_trial(90, fp32, 180069, 18433, small) == Release);
            for (int sm : {35, 80, 89, 100}) {
                assert(tiled_trial(sm, fp32, 15431, 2621, small) == Release);
                assert(tiled_trial(sm, fp32, 36170, 4991, small) == Release);
                assert(tiled_trial(sm, fp32, 82520, 9396, small) == Release);
                assert(tiled_trial(sm, fp32, 180069, 17366, small) == Release);
            }
        }
    }
    assert(plain_trial(90, 6349, 1352) == Shared256 && plain_trial(90, 6349, 2049) == Release);
    assert(plain_trial(90, 969, 350) == Release && plain_trial(90, 2634, 718) == Release);
    assert(plain_trial(90, 15431, 2621) == Shared256 && plain_trial(90, 36170, 4991) == Shared256);
    assert(plain_trial(90, 82520, 9396) == Shared512 && plain_trial(90, 180069, 17366) == Release);
    assert(plain_trial(80, 6349, 1352) == Release && plain_trial(80, 15431, 2621) == Shared256);
    assert(plain_trial(80, 36170, 4991) == Shared512 && plain_trial(80, 82520, 9396) == Global384);
    assert(plain_trial(80, 82520, 12289) == Release && plain_trial(80, 180069, 17366) == Release);
    assert(plain_trial(89, 6349, 1352) == Shared384 && plain_trial(89, 15431, 2621) == Shared512);
    assert(plain_trial(89, 15431, 4097) == Release && plain_trial(89, 36170, 4991) == Release);
    assert(plain_trial(89, 82520, 9396) == Global384 && plain_trial(89, 82520, 12289) == Release);
    assert(plain_trial(89, 180069, 17366) == Release && plain_trial(89, 2634, 718) == Release);
    for (int sm : {35, 75, 86, 100})
        for (int products : {6349, 15431, 36170, 82520})
            assert(plain_trial(sm, products, 1352) == Release);
    const int any = std::numeric_limits<int>::max();
    for (int sm : {80, 89, 90}) {
        for (bool fp32 : {true, false}) {
            for (bool plain : {true, false}) {
                for (int products : {6349, 15431})
                    assert(tiled_max_sites(sm, fp32, plain, products) == (fp32 && !(sm == 89 && plain) ? 2048 : any));
                assert(tiled_max_sites(sm, fp32, plain, 82520) == (plain ? (sm == 80 ? 2048 : sm == 89 ? any : 4608) : any));
                for (int products : {2634, 36170, 180069})
                    assert(tiled_max_sites(sm, fp32, plain, products) == any);
            }
        }
    }
    for (int sm : {80, 89, 90})
        for (int products : {2634, 6349, 15431, 36170, 82520, 180069})
            assert(warp_max_sites(sm, products) == (sm == 89 && products == 36170 ? 2048 : any));
    // The cap skips the whole trial, so no larger block may compete there.
    assert(warp_max_sites(89, 32767) == any && warp_max_sites(89, 65537) == any);
    assert(warp_max_sites(89, 32768) == 2048 && warp_max_sites(89, 65536) == 2048);
    assert(plain_trial(89, 32768, 4991) == Release && plain_trial(89, 65536, 8192) == Release);
    assert(basic12_max_sites(80) == 2048 && basic12_max_sites(90) == 4608);
    assert(basic12_max_sites(89) == any && basic12_max_sites(86) == any && basic12_max_sites(75) == any);
    assert(tiled_threads(Shared256) == 256 && tiled_threads(Shared512) == 512);
    assert(tiled_threads(Shared1024) == 1024 && tiled_threads(Global512) == 512);
    assert(tiled_threads(Shared384) == 384 && tiled_threads(Global384) == 384);
    for (Path trial : {Shared256, Shared384, Shared512, Shared1024, Global384, Global512}) {
        // The first automatic chunk of any cell above 128 sites.
        assert(minimum_sample(132, trial) == 129/2);
        assert(minimum_sample(108, trial) == 64 && minimum_sample(48, trial) == 48);
    }
    assert(minimum_sample(132, Release) == 132);
    assert(minimum_sample(108, Release) == 108);
    assert(!tiled_threads(Shared8Table) && !tiled_threads(Release) && !tiled_threads(Graph));
    const Times base{{100, 100, 100, 100, 100}};
    assert(!wins(base, base));
    assert(!wins(base, Times{{90, 90, 90, 101, 101}}));
    assert(!wins(base, Times{{90, 90, 96, 96, 96}}));
    assert(wins(base, Times{{90, 90, 95, 96, 101}}));
    assert(!wins(base, Times{{0, 90, 90, 90, 90}}));
    assert(!wins(base, Times{{NAN, 90, 90, 90, 90}}));
    assert(!wins(Times{{INFINITY, 100, 100, 100, 100}}, Times{{10, 10, 10, 10, 10}}));
    const double r[] = {0, 2, -500};
    double t[] = {1e-10, 2, -500};
    assert(agrees(r, t, 3, false));
    t[2] += 0.001;
    std::size_t bad = 0;
    assert(!agrees(r, t, 3, false, &bad) && bad == 2);
    assert(agrees(r, t, 3, true));
    t[0] = 0.001;
    assert(!agrees(r, t, 3, true));
    t[0] = std::numeric_limits<double>::quiet_NaN();
    assert(!agrees(t, t, 3, true));
    assert(!agrees(t, r, 3, true));
    assert(!agrees(r, t, 3, true));
    Cache cache;
    Key k{42, 0, 128, 1, 4, 8, 3, true, true, false, false, false};
    const auto revision = cache.revision();
    Path value = Release;
    assert(!cache.find(k, value));
    cache.save(k, Basic12);
    assert(cache.find(k, value) && value == Basic12);
    for (Path path : {SharedTable, Shared8Table, Shared256, Shared512, Shared1024, Global512,
                      Basic12Table64}) {
        cache.save(k, path);
        assert(cache.find(k, value) && value == path);
    }
    cache.save(k, Release);
    assert(cache.find(k, value) && value == Release);
    // The tuner names a new choice when it makes it.
    bool first = true;
    assert(cache.find(k, value, &first) && !first);
    for (int bit = 0; bit < 12; ++bit) {
        Key q = k;
        switch (bit) {
        case 0: ++q.model; break;
        case 1: ++q.device; break;
        case 2: ++q.threads; break;
        case 3: ++q.kernel; break;
        case 4: ++q.sites; break;
        case 5: ++q.chunk; break;
        case 6: ++q.neighbors; break;
        case 7: q.fp32 = !q.fp32; break;
        case 8: q.raw = !q.raw; break;
        case 9: q.device_list = !q.device_list; break;
        case 10: q.forces_only = !q.forces_only; break;
        case 11: q.sorted = !q.sorted; break;
        }
        assert(!cache.find(q, value));
    }
    Key q = k;
    for (int i = 0; i < 64; ++i) {
        q.model++;
        cache.save(q, Graph);
    }
    assert(!cache.find(k, value));
    assert(cache.find(q, value) && value == Graph);
    Key full = q;
    full.forces_only = true;
    cache.save(full, Basic12Table);
    assert(cache.revision() == revision);
    cache.reject(q);
    assert(cache.revision() != revision);
    assert(cache.find(q, value) && value == Release);
    // Name a revoked decision once, whichever bucket finds it first.
    assert(cache.find(full, value, &first) && value == Release && first);
    assert(cache.find(q, value, &first) && !first);
    assert(cache.find(full, value) && value == Release);
    full.sites++;
    cache.save(full, Graph);
    assert(cache.find(full, value) && value == Release);
    full.fp32 = !full.fp32;
    assert(!cache.find(full, value));
    full = q;
    full.device++;
    assert(!cache.find(full, value));
    full = q;
    full.model--;
    assert(cache.find(full, value) && value == Graph);
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < 8; ++i)
        threads.emplace_back([&, i]() {
            Key key = k;
            key.device = i;
            Path result;
            for (int j = 0; j < 256; ++j) {
                cache.save(key, Basic12Table);
                assert(cache.find(key, result) && result == Basic12Table);
            }
        });
    for (auto& t : threads) t.join();
}
