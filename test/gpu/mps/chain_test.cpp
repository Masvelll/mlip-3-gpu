// Check the actual host schedule against an independent per-moment expansion.
// Build with g++ -std=c++11 -O2 -I. test/gpu/mps/chain_test.cpp -o chain_test
#include "src/gpu/mtpr_chain.h"

#include <array>
#include <cassert>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

#ifdef NDEBUG
#error Run the chain test with assertions enabled
#endif

using Triple = std::array<int, 3>;
using Rows = std::vector<std::vector<Triple>>;

static MtprFlatPot make_pot(int amc, const std::vector<int>& terms, const std::vector<int>& mapping)
{
    MtprFlatPot p = MtprFlatPot();
    p.alpha_moments_count = amc;
    p.ait_count = int(terms.size() / 4);
    p.ait = terms.data();
    p.alpha_scalar_moments = int(mapping.size());
    p.amm = mapping.data();
    return p;
}

static size_t check(const MtprFlatPot& p, bool sorted, bool tile, bool unique = true, bool fast = false)
{
    const int n = p.alpha_moments_count;
    Rows forward(n), reverse(n);
    std::vector<int> depth(n);
    const int* a = p.ait;
    for (int i = 0; i < p.ait_count; ++i, a += 4) {
        forward[a[3]].push_back({{a[0], a[1], a[2]}});
        depth[a[3]] = std::max(depth[a[3]], 1 + std::max(depth[a[0]], depth[a[1]]));
    }
    for (int i = p.ait_count; i; --i) {
        a -= 4;
        reverse[a[1]].push_back({{a[0], a[3], a[2]}});
        reverse[a[0]].push_back({{a[1], a[3], a[2]}});
    }
    int offsets[8];
    ChainSched s;
    std::vector<int> buf;
    const bool built = build_chain_sched(p, sorted, tile, buf, offsets, s, fast);
    if (tile) {
        // Independently count the padded columns in both directions. Small
        // models can exceed the budget even when all their rows are valid.
        size_t padded = 0;
        const int levels = 1 + *std::max_element(depth.begin(), depth.end());
        for (const Rows* rows : {&forward, &reverse})
            for (int l = 0; l < levels; ++l) {
                std::vector<size_t> lengths;
                for (int i = 0; i < n; ++i)
                    if (depth[i] == l && !(*rows)[i].empty()) lengths.push_back((*rows)[i].size());
                std::sort(lengths.begin(), lengths.end(), std::greater<size_t>());
                for (size_t t = 0; t < lengths.size(); ) {
                    if (fast) {
                        size_t group = 1;
                        while (group < 32 && 20*group < lengths[t]) group *= 2;
                        padded += 32 * ((lengths[t]+group-1)/group);
                        t += 32/group;
                    } else {
                        padded += 16 * lengths[t];
                        t += 16;
                    }
                }
            }
        if (padded > 6 * size_t(p.ait_count)) {
            assert(!built);
            return 0;
        }
    }
    assert(built);
    assert(s.stride == (tile ? 16 : 1));
    assert(s.parallel_seeds == (p.alpha_scalar_moments >= 16 && unique));
    assert(s.nlev_f == s.nlev_b && s.nlev_f == *std::max_element(depth.begin(), depth.end()));
    assert(offsets[0] == 0 && std::is_sorted(offsets, offsets + 8));
    for (int dir = 0; dir < 2; ++dir) {
        const Rows& rows = dir ? reverse : forward;
        const int base = offsets[dir];
        const int slots = (offsets[dir+1] - base) / 2;
        assert(base % (2*s.stride) == 0 && slots % s.stride == 0);
        const int* levels = buf.data() + offsets[2 + 3*dir];
        const int* targets = buf.data() + offsets[3 + 3*dir];
        const int* spans = buf.data() + offsets[4 + 3*dir];
        std::vector<int> seen(n), read(slots);
        assert(levels[0] == 0);
        if (fast && tile) {
            // Reconstruct each logical row from the cooperative lane groups.
            int live = 0;
            for (int l = 0; l < s.nlev_b; ++l) {
                for (int w = levels[l]; w < levels[l+1]; ++w) {
                    const int start = spans[2*w], desc = spans[2*w+1];
                    const int height = desc & 65535;
                    assert(height > 0 && unsigned(desc) >> 16 <= 5);
                    const int width = 1 << (unsigned(desc) >> 16);
                    const int leader = targets[32*w];
                    assert(leader >= 0 && leader < n);
                    const auto& pad = rows[leader].front();
                    for (int lane = 0; lane < 32; ++lane) {
                        const int m = targets[32*w + lane - lane%width];
                        if (lane%width) assert(targets[32*w + lane] == -1);
                        if (m >= 0 && lane%width == 0) {
                            assert(m < n && !seen[m] && !rows[m].empty());
                            assert(depth[m] == (dir ? s.nlev_b - 1 - l : l+1));
                            assert(int(rows[m].size()) <= width*height);
                            seen[m] = 1;
                        }
                        for (int i = 0; i < height; ++i) {
                            const int e = start + i*32 + lane;
                            assert(e >= 0 && e < slots && !read[e]);
                            read[e] = 1;
                            unsigned long long packed;
                            std::memcpy(&packed, &buf.at(base + 2*e), sizeof(packed));
                            const int k = i*width + lane%width;
                            if (m >= 0 && k < int(rows[m].size())) {
                                const Triple op = {{chain_x(packed), chain_y(packed), chain_c(packed)}};
                                assert(rows[m][k] == op);
                                ++live;
                            } else {
                                assert(chain_x(packed) == pad[0] && chain_y(packed) == pad[1]);
                                assert(chain_c(packed) == 0);
                            }
                        }
                    }
                }
            }
            assert(live == (dir+1)*p.ait_count);
            assert(std::accumulate(read.begin(), read.end(), 0) == slots);
            for (int m = 0; m < n; ++m) assert(bool(seen[m]) == !rows[m].empty());
            continue;
        }
        for (int l = 0; l < s.nlev_f; ++l) {
            for (int t = levels[l]; t < levels[l+1]; ++t) {
                const int m = targets[t];
                assert(m >= 0 && m < n && !seen[m] && !rows[m].empty());
                seen[m] = 1;
                assert(depth[m] == (dir ? s.nlev_f - 1 - l : l + 1));
                if (t != levels[l]) {
                    const int prev = targets[t-1];
                    if ((sorted || tile) && rows[prev].size() != rows[m].size())
                        assert(rows[prev].size() > rows[m].size());
                    else
                        assert(prev < m);
                }
                const int offset = tile ? 2*t : t;
                assert(spans[offset] % s.stride == (t - levels[l]) % s.stride);
                size_t k = 0;
                for (int e = spans[offset]; e < spans[offset+1]; e += s.stride) {
                    assert(e >= 0 && e < slots && !read[e] && k < rows[m].size());
                    read[e] = 1;
                    unsigned long long packed;
                    std::memcpy(&packed, &buf.at(base + 2*e), sizeof(packed));
                    Triple term = {{chain_x(packed), chain_y(packed), chain_c(packed)}};
                    assert(rows[m][k] == term);
                    ++k;
                }
                assert(k == rows[m].size());
            }
        }
        for (int m = 0; m < n; ++m) assert(bool(seen[m]) == !rows[m].empty());
        assert(std::accumulate(read.begin(), read.end(), 0) == p.ait_count * (dir + 1));
    }
    return buf.size() * sizeof(int);
}

// Read the integer schedule fields from a text .mtp for an optional real-model check.
static std::vector<int> field(const std::string& model, const std::string& name, int count = 1)
{
    const size_t key = model.find(name + " =");
    assert(key != std::string::npos);
    std::istringstream in(model.substr(model.find('=', key) + 1));
    std::vector<int> values(count);
    for (int& v : values) {
        in >> v;
        assert(in);
    }
    return values;
}

static void real_model(const char* path)
{
    std::ifstream in(path);
    assert(in);
    std::string model((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (char& c : model) if (c == '{' || c == '}' || c == ',') c = ' ';
    const int count = field(model, "alpha_index_times_count")[0];
    const int amc = field(model, "alpha_moments_count")[0];
    const auto terms = field(model, "alpha_index_times", 4*count);
    const auto mapping = field(model, "alpha_moment_mapping", field(model, "alpha_scalar_moments")[0]);
    const MtprFlatPot p = make_pot(amc, terms, mapping);
    auto sorted = mapping;
    std::sort(sorted.begin(), sorted.end());
    const bool unique = std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
    const size_t ordinary = check(p, false, false, unique);
    assert(check(p, true, false, unique) == ordinary);
    assert(check(p, true, false, unique, true) == ordinary);
    const size_t tiled = check(p, true, true, unique);
    check(p, true, true, unique, true);
    std::cout << path << " terms " << count << " bytes per schedule " << ordinary
              << " ordinary, ";
    if (tiled) std::cout << tiled << " tiled\n";
    else std::cout << "padding guard selected ordinary\n";
}

int main(int argc, char** argv)
{
    std::mt19937 rng(87239);
    for (int k = 0; k < 32; ++k) {
        std::vector<int> terms, mapping(257 + k);
        std::iota(mapping.begin(), mapping.end(), 0);
        int start = 0, end = 127 + k;
        for (int level = 0; level < 3; ++level) {
            int stop = end + 128 + k + level;
            for (int w = end; w < stop; ++w)
                for (int i = 0; i < 7 + w % 5; ++i) {
                    int x = start + rng() % (end-start);
                    int y = i ? int(rng() % end) : x;
                    int c = i == 0 ? -32768 : i == 1 ? 32767 : int(rng() % 17) - 8;
                    terms.insert(terms.end(), {x, y, c, w});
                }
            start = end;
            end = stop;
        }
        auto p = make_pot(end, terms, mapping);
        check(p, false, false);
        check(p, true, false);
        check(p, true, false, true, true);
        check(p, true, true);
        assert(check(p, true, true, true, true));
        mapping.back() = mapping.front();
        check(p, false, false, false);
        check(p, true, true, false);
        check(p, true, false, false, true);
        check(p, true, true, false, true);
        for (int count : {16, 15}) {
            mapping.resize(count);
            p = make_pot(end, terms, mapping);
            check(p, true, false);
            mapping.back() = mapping.front();
            check(p, true, false, false);
        }
    }
    auto accepts = [](const std::vector<int>& a, bool tile) {
        ChainSched s;
        std::vector<int> buf;
        int off[8];
        return build_chain_sched(make_pot(4, a, {}), tile, tile, buf, off, s);
    };
    assert(!accepts({}, false));
    assert(!accepts({0, 0, 1, 0}, false));
    assert(!accepts({0, 1, -32769, 2}, false));
    assert(!accepts({0, 1, 32768, 2}, false));
    assert(!accepts({0, 1, 2, 4}, false));
    assert(!accepts({-1, 1, 2, 2}, false));
    assert(!accepts({0, 1, 1, 2, 2, 0, 1, 3, 0, 1, 1, 2}, false));
    assert(!accepts({0, 1, 1, 2}, true));  // padding guard
    assert(accepts({0, 1, 1, 2}, false));
    for (int i = 1; i < argc; ++i) real_model(argv[i]);
    std::cout << "Chain tests passed\n";
}
