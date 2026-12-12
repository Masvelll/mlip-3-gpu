// g++ -std=c++11 -O2 -I. test/gpu/tensor/plan_test.cpp -o plan_test
// Compare an independent dense forward derivative with the actual sparse
// reverse schedule, including its 8-column permutation and inner padding.
#include "src/gpu/mtpr_jac_plan.h"
#include "src/gpu/mtpr_horner.h"
#include "src/gpu/mtpr_warp.h"

#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

#ifdef NDEBUG
#error Run the Jacobian test with assertions enabled
#endif

using std::vector;

static MtprFlatPot make_pot(int M, int B, const vector<int>& terms, const vector<int>& mapping)
{
    MtprFlatPot p = {};
    p.alpha_moments_count = M;
    p.aib_count = B;
    p.ait = terms.data();
    p.ait_count = int(terms.size() / 4);
    p.amm = mapping.data();
    p.alpha_scalar_moments = int(mapping.size());
    return p;
}

static void check_layout(const MtprFlatPot& p, bool scalar, bool allow_fallback)
{
    const int M = p.alpha_moments_count, B = p.aib_count, S = p.alpha_scalar_moments;
    MtprJacPlan plan;
    if (!plan.build(p, scalar)) {
        assert(allow_fallback);
        std::cout << "regular derivative fallback\n";
        return;
    }
    assert(plan.offsets.front() == 0 && plan.offsets.back() == int(plan.basis.size()));
    const int width = scalar ? 1 : 8;
    assert(plan.width == width && plan.order.size()%8 == 0);
    assert(plan.order.size() == (plan.offsets.size()-1)*width);
    assert(plan.levels.front() == 0 && plan.levels.back() == int(plan.spans.size()));
    vector<double> m(M);
    for (int i = 0; i < B; ++i) m[i] = (i%13-6) / 32.;
    for (int i = 0; i < p.ait_count; ++i) {
        const int* a = p.ait + i*4;
        m[a[3]] += a[2] * m[a[0]] * m[a[1]];
    }

    vector<double> scratch(plan.scratch, NAN), tile(plan.basis.size()*width);
    scratch[0] = 1.;
    vector<int> written(scratch.size()), outputs(tile.size());
    written[0] = 1;
    for (int level = 1; level < int(plan.levels.size()); ++level) {
        const bool last = level+1 == int(plan.levels.size());
        for (int i = plan.levels[level-1]; i < plan.levels[level]; ++i) {
            const auto& row = plan.spans.at(i);
            double sum = row.first == row.last ? 1. : 0.;
            for (int j = row.first; j < row.last; ++j) {
                const auto& term = plan.entries.at(j);
                const unsigned parent = term.operands >> 16;
                assert(written.at(parent) && written[parent] <= level);
                sum += term.coefficient * scratch.at(parent) * m.at(term.operands & 65535);
            }
            assert(std::isfinite(sum));
            if (last) {
                assert(!outputs.at(row.dst));
                outputs.at(row.dst) = 1;
                tile.at(row.dst) = sum;
            } else {
                assert(!written.at(row.dst));
                written.at(row.dst) = level + 1;
                scratch.at(row.dst) = sum;
            }
        }
    }

    vector<double> actual(size_t(S)*B);
    vector<int> seen(S);
    for (int g = 0; g+1 < int(plan.offsets.size()); ++g) {
        assert(scalar || plan.offsets[g+1] % 4 == 0);
        for (int k = 0; k < width; ++k) {
            const int r = plan.order.at(width*g+k);
            if (g*width+k >= S) {
                assert(r == -1);
                assert(!scalar || plan.offsets[g] == plan.offsets[g+1]);
                continue;
            }
            assert(!seen.at(r));
            seen[r] = 1;
            for (int j = plan.offsets[g]; j < plan.offsets[g+1]; ++j) {
                const int b = plan.basis.at(j);
                assert(b >= 0 && b < B);
                if (scalar) assert(outputs.at(j) == 1);
                actual.at(r*B+b) += tile.at(width*j+k);
            }
        }
    }
    // Differentiate the original polynomial one basic moment at a time.
    vector<double> grad(M);
    for (int b = 0; b < B; ++b) {
        std::fill(grad.begin(), grad.end(), 0.);
        grad[b] = 1.;
        for (int i = 0; i < p.ait_count; ++i) {
            const int* a = p.ait + i*4;
            grad[a[3]] += a[2] * (grad[a[0]]*m[a[1]] + grad[a[1]]*m[a[0]]);
        }
        for (int r = 0; r < S; ++r) {
            const double expected = grad[p.amm[r]];
            assert(std::abs(actual[r*B+b]-expected) <= 1e-11 * (1. + std::abs(expected)));
        }
    }
    std::cout << S << " x " << B << ", " << plan.scratch << " scratch, "
              << plan.entries.size() << " terms, " << tile.size() << " tile elements\n";
}

static void check(const MtprFlatPot& p, bool allow_fallback = false)
{
    check_layout(p, false, allow_fallback);
    check_layout(p, true, allow_fallback);
}

static MtprFlatPot basis(const vector<int>& tuples, int channels)
{
    MtprFlatPot p = {};
    p.K = channels;
    p.aib_count = int(tuples.size()/4);
    p.aib = tuples.data();
    return p;
}

static void check_horner(const MtprFlatPot& p)
{
    MtprHornerPlan plan;
    assert(plan.build(p));
    // Test a misaligned prefix as in the actual combined device uploads.
    MtprTrace trace;
    vector<int> packed(3, -1);
    const size_t base = plan.append_traces(p, packed, trace);
    if (trace.levels) {
        assert(base%4 == 0 && trace.op_start()%4 == 0 && packed[2] == -1);
        trace.ids = packed.data()+base;
        const int* offsets = trace.ids + trace.direct;
        const int* ops = trace.ids + trace.op_start();
        assert(offsets[0] == 0 && offsets[trace.levels] == p.aib_count-trace.direct);
        assert(base+trace.op_start()+4*offsets[trace.levels] == packed.size());
        vector<int> level(p.aib_count, -1);
        for (int i = 0; i < trace.direct; ++i) {
            const int j = trace.ids[i];
            assert(j >= 0 && j < p.aib_count && level[j] == -1);
            level[j] = 0;
        }
        for (int l = 0; l < trace.levels; ++l) {
            for (int i = offsets[l]; i < offsets[l+1]; ++i) {
                const int* row = ops + 4*i;
                const int dst = row[0];
                assert(dst >= 0 && dst < p.aib_count && level[dst] == -1);
                for (int axis = 1; axis <= 3; ++axis) {
                    const int j = row[axis];
                    assert(j >= 0 && j < p.aib_count && level[j] == l);
                    for (int k = 0; k <= 3; ++k)
                        assert(p.aib[4*j+k] == p.aib[4*dst+k]+2*(k == axis));
                }
                level[dst] = l+1;
            }
        }
        for (int l : level) assert(l >= 0);
    } else assert(packed.size() == 3 && !trace.ids);
    // Reconstruct each lane's two destinations. Every original tuple
    // must be written once, including rows in a partial second x tile.
    const size_t first = plan.append_tiles(packed);
    const int tiles = packed[first];
    assert(first+1+tiles*MtprHornerPlan::tile_words == packed.size());
    vector<int> written(p.aib_count, 0);
    for (int t = 0; t < tiles; ++t) {
        const int* ptr = packed.data()+first+1+t*MtprHornerPlan::tile_words;
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) {
                const int lane = r*4+c/2;
                const int index = ptr[8+2*lane+(c%2)];
                if (index == -1) continue;
                assert(index >= 0 && index < p.aib_count && written[index]++ == 0);
                const int* a = p.aib+4*index;
                assert(a[0] == (ptr[c] & 255) && a[1] == (ptr[r]>>24)+r);
                assert(a[2] == ((ptr[c]>>8) & 255) && a[3] == ((ptr[c]>>16) & 255));
            }
    }
    for (int i : written) assert(i == 1);
    vector<double> s(p.aib_count), m(p.aib_count);
    auto coefficient = [](int i) { return (i%37 - 18)/16.; };
    for (int i = 0; i < p.aib_count; ++i) {
        s[i] = coefficient(plan.order[i]);
        m[i] = coefficient(3*plan.order[i]+1);
    }
    // Include axial directions. The derivative must never divide by a coordinate.
    const double points[][3] = {{1.,0.,0.}, {0.,-1.,0.}, {0.,0.,1.}, {.1,-.7,.3}, {-.5,.2,-.8}};
    for (const auto& u : points) {
        vector<double> actual(5*p.K, 0.), expected(5*p.K, 0.);
        for (int j = 0; j < int(plan.channel.size()); ++j) {
            const unsigned d = plan.descriptor(j);
            const int pos = d & 65535, mu = (d >> 16) & 255, h = (d >> 24) & 15, t = d >> 28;
            assert(mu == plan.channel[j] && pos == plan.start[j]);
            assert(h == j-plan.offsets[mu] && t == plan.offsets[mu+1]-j-1);
            assert(plan.start[j+1]-pos == (h+1)*(t+1));
            double a[5], b[5];
            mtpr_horner<true>(s.data()+pos, m.data()+pos, h, t, u[0], u[1], u[2],
                              a[0], a[1], a[2], a[3], a[4]);
            mtpr_horner<false>(s.data()+pos, s.data()+pos, h, t, u[0], u[1], u[2],
                               b[0], b[1], b[2], b[3], b[4]);
            assert(std::equal(a, a+4, b));
            for (int i = 0; i < 5; ++i) actual[5*mu+i] += a[i];
        }
        for (int i = 0; i < p.aib_count; ++i) {
            const int* a = p.aib + 4*i;
            for (int j = 0; j < 5; ++j) {
                double v = coefficient(j == 4 ? 3*i+1 : i);
                for (int k = 1; k <= 3; ++k) {
                    if (k == j) v *= a[k];
                    for (int b = int(k == j); b < a[k]; ++b) v *= u[k-1];
                }
                expected[5*a[0]+j] += v;
            }
        }
        for (size_t j = 0; j < expected.size(); ++j)
            assert(std::abs(expected[j]-actual[j]) < 1e-11*(1+std::abs(expected[j])));
    }
}

static void model(const char* path)
{
    std::ifstream file(path);
    assert(file);
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == '{' || c == '}' || c == ',') c = ' ';
    auto field = [&](const std::string& key, int n) {
        const size_t k = text.find(key+" =");
        assert(k != std::string::npos);
        std::istringstream input(text.substr(text.find('=', k)+1));
        vector<int> result(n);
        for (int& v : result) { input >> v; assert(input); }
        return result;
    };
    const int M = field("alpha_moments_count", 1)[0], B = field("alpha_index_basic_count", 1)[0];
    const auto terms = field("alpha_index_times", 4*field("alpha_index_times_count", 1)[0]);
    const auto mapping = field("alpha_moment_mapping", field("alpha_scalar_moments", 1)[0]);
    const auto basic = field("alpha_index_basic", 4*B);
    check_horner(basis(basic, field("radial_funcs_count", 1)[0]));
    std::cout << path << " ";
    check(make_pot(M, B, terms, mapping), M > 5000);
}

// For ordered training a lane must accumulate exactly the terms at
// its original stride. A smaller group is equivalent only when every
// lane it drops had no terms and all retained lanes have one at most.
static void check_ordered_rows(int original)
{
    vector<int> lengths;
    for (int n : {1397, 96, 65, 33, 32, 31, 16, 15, 9, 8, 7, 4, 3, 2, 1})
        lengths.insert(lengths.end(), 35, n);
    auto target = [](int t) { return t; };
    auto length = [&](int t) { return lengths.at(t); };
    auto term = [](int t, int i) { return std::make_pair(t, i+1); };
    vector<int> entries, desc, dst, seen(lengths.size());
    size_t remaining = 1u << 22;
    bool ok = mtpr_warp_rows(0, int(lengths.size()), target, length, term, 0,
                             remaining, entries, desc, dst, original);
    if (original < 1 || original > 32 || (original & (original-1))) {
        assert(!ok);
        return;
    }
    assert(ok && desc.size()*16 == dst.size());
    for (size_t w = 0; w < desc.size()/2; ++w) {
        const int base = desc[2*w], rows = desc[2*w+1] & 65535;
        const int width = 1 << (desc[2*w+1] >> 16);
        assert(width > 0 && width <= original && rows > 0);
        for (int i = 0; i < 32; ++i) {
            const int lane = i % width, t = dst[32*w+i-lane];
            if (lane) assert(dst[32*w+i] == -1);
            else if (t >= 0) ++seen.at(t);
            if (t >= 0) assert(rows*width >= length(t) && (width == original || width >= length(t)));
            for (int k = 0; k < rows; ++k) {
                const int idx = 2*(base + k*32 + i), j = lane + k*original;
                if (t >= 0 && j < length(t)) {
                    assert(entries.at(idx) == t && entries.at(idx+1) == j+1);
                } else {
                    assert(entries.at(idx+1) == 0);
                }
            }
        }
    }
    for (int count : seen) assert(count == 1);
}

int main(int argc, char** argv)
{
    for (int width : {1, 2, 4, 8, 16, 32, -1, 3, 64}) check_ordered_rows(width);
    check_horner(basis({0,0,0,0}, 1));
    vector<int> shuffled;
    for (int x = 0; x <= 15; ++x)
        for (int y = 0; y <= 15-x; ++y)
            for (int z = 0; z <= 15-x-y; ++z)
                shuffled.insert(shuffled.end(), {255,x,y,z});
    shuffled.insert(shuffled.end(), {0,0,0,0});
    check_horner(basis(shuffled, 256));
    MtprHornerPlan poly;
    assert(!poly.build(basis({0,0,0,0, 0,1,0,0}, 1)));  // missing y and z
    assert(!poly.build(basis({0,0,0,0, 0,0,0,0}, 1)));
    assert(!poly.build(basis({1,0,0,0}, 1)));
    assert(!poly.build(basis({0,-1,0,0}, 1)));
    assert(!poly.build(basis({0,8,7,1}, 1)));
    assert(!poly.build(basis({0,0,0,0}, 257)));
    assert(!poly.build(basis({}, 1)));
    check(make_pot(2, 2, {}, {1,0}));
    // Multiple contributions to one target, a square, a shared ancestor and
    // a scalar with dependencies at different depths.
    check(make_pot(6, 2, {0,0,3,2, 0,1,-1,2, 2,1,1,3, 3,2,4,4, 4,3,-2,5, 4,1,3,5}, {5,3,4,1,2,0}));
    std::mt19937 rng(4242);
    for (int B = 2; B < 34; ++B) {
        vector<int> terms, scalars;
        for (int m = B; m < 3*B; ++m) {
            for (int j = 0; j < 1 + m%7; ++j)
                terms.insert(terms.end(), {int(rng()%B), int(rng()%m), int(rng()%7)-3, m});
            if ((rng()&1) || m == B) scalars.push_back(m);
        }
        check(make_pot(3*B, B, terms, scalars));
    }
    MtprJacPlan bad;
    assert(!bad.build(make_pot(2, 1, {0,1,1,1}, {1})));
    assert(!bad.build(make_pot(2, 1, {0,0,1,0}, {1})));
    assert(!bad.build(make_pot(2, 1, {}, {1})));
    assert(!bad.build(make_pot(2, 2, {}, {-1})));
    assert(!bad.build(make_pot(2, 1, {0,0,1,2}, {1})));
    assert(!bad.build(make_pot(3, 1, {1,0,1,2, 0,0,1,1}, {2})));
    assert(!bad.build(make_pot(65537, 1, {}, {0})));
    for (int i = 1; i < argc; ++i) model(argv[i]);
    std::cout << "Jacobian plan PASS\n";
}
