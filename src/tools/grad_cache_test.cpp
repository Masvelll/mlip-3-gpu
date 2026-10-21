/* Regression test for the forward-moment cache. Usage:
 * grad_cache_test <non-magnetic Chebyshev potential> <configs>
 * Link against the same CPU objects/libraries as grad_parity_test.
 */
#include "../mtpr.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>

class CacheTestMTP : public MLMTPR {
public:
    using MLMTPR::MLMTPR;
    int cached_calls = 0;
    void AccumulateCombinationGrad(const Neighborhood& nbh, std::vector<double>& grad,
                                   double weight, const Vector3* ders) override {
        if (grad_cache_use_) ++cached_calls;
        MLMTPR::AccumulateCombinationGrad(nbh, grad, weight, ders);
    }
    bool cache_pending() const { return grad_cache_cfg_ != nullptr; }
    void scale_radial() { p_RadialBasis->scaling *= 1.01; }
    void change_minimum() { p_RadialBasis->min_val *= 1.01; }
    void unordered_chain() { chain_ordered_ = false; }
};

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <potential> <configs>\n", argv[0]);
        return 2;
    }
    auto configs = LoadCfgs(argv[2], 1);
    if (configs.empty() || configs[0].size() == 0) return 2;
    typedef std::function<void(CacheTestMTP&, Configuration&)> Edit;
    const std::vector<std::pair<const char*, Edit>> cases = {
        {"unchanged", [](CacheTestMTP&, Configuration&) {}},
        {"coefficient edit", [](CacheTestMTP& p, Configuration&) {
            for (double& c : p.regression_coeffs) c *= 1.1;
        }},
        {"non-first neighbor edit", [](CacheTestMTP&, Configuration& c) {
            bool edited = false;
            for (auto& n : c.nbhs) if (n.count > 1) {
                n.vecs[1] *= 1.01; n.dists[1] *= 1.01; edited = true;
            }
            if (!edited) throw std::runtime_error("test needs a site with two neighbors");
        }},
        {"site traversal order", [](CacheTestMTP&, Configuration& c) {
            std::reverse(c.nbhs.begin(), c.nbhs.end());
        }},
        {"neighbor traversal order", [](CacheTestMTP&, Configuration& c) {
            for (auto& n : c.nbhs) {
                std::reverse(n.inds.begin(), n.inds.end());
                std::reverse(n.types.begin(), n.types.end());
                std::reverse(n.vecs.begin(), n.vecs.end());
                std::reverse(n.dists.begin(), n.dists.end());
            }
        }},
        {"moment scaling", [](CacheTestMTP& p, Configuration&) { p.scaling *= 1.01; }},
        {"radial scaling", [](CacheTestMTP& p, Configuration&) { p.scale_radial(); }},
        {"radial minimum", [](CacheTestMTP& p, Configuration&) { p.change_minimum(); }},
        {"unordered chain guard", [](CacheTestMTP& p, Configuration&) { p.unordered_chain(); }},
        {"potential reload", [&](CacheTestMTP& p, Configuration&) { p.Load(argv[1]); }},
        {"zero neighbors", [](CacheTestMTP&, Configuration& c) {
            for (auto& n : c.nbhs) {
                n.count = 0; n.inds.clear(); n.types.clear(); n.vecs.clear(); n.dists.clear();
            }
        }},
        {"configuration replacement", [](CacheTestMTP&, Configuration& c) {
            Configuration other;
            other.resize(1);
            other.pos(0) = Vector3(0, 0, 0);
            other.type(0) = c.type(0);
            c = other;
        }},
        {"empty forward configuration", [](CacheTestMTP& p, Configuration& c) {
            c = Configuration();
            p.CalcEFSForGrad(c);
        }},
        {"another forward call", [](CacheTestMTP& p, Configuration& c) {
            Configuration other = c;
            p.CalcEFSForGrad(other);
        }},
    };
    bool passed = true;
    for (const auto& test : cases) {
        CacheTestMTP p(argv[1]);
        Configuration cfg = configs[0];
        p.CalcEFSForGrad(cfg);
        test.second(p, cfg);
        std::vector<Vector3> fw(cfg.size());
        for (int i = 0; i < cfg.size(); ++i)
            fw[i] = Vector3(0.013 * (i + 1), -0.027 * (i + 2), 0.019 * (i + 3));
        Matrix3 sw;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            sw[i][j] = 0.009 * (i + 1) * (j + 2);
        std::vector<double> a(p.CoeffCount(), 0), b = a, original = a;
        p.AccumulateEFSCombinationGrad(cfg, 0.7, fw, sw, a);
        const int cached_calls = p.cached_calls;
        if (p.cache_pending()) passed = false;
        p.AccumulateEFSCombinationGrad(cfg, 0.7, fw, sw, b);
        if (p.cached_calls != cached_calls) passed = false;
        if (std::string(test.first) == "unchanged" && cached_calls == 0) passed = false;
        p.fast_site_energy = false;
        p.AccumulateEFSCombinationGrad(cfg, 0.7, fw, sw, original);
        double diff = 0, general_diff = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            diff = std::max(diff, std::fabs(a[i] - b[i]));
            general_diff = std::max(general_diff, std::fabs(a[i] - original[i]));
            scale = std::max(scale, std::fabs(original[i]));
            if (!std::isfinite(a[i])) passed = false;
        }
        const double rel = diff / std::max(scale, 1e-100);
        const double general_rel = general_diff / std::max(scale, 1e-100);
        std::printf("%s: cached/uncached %.3e, original-loop %.3e\n", test.first, rel, general_rel);
        if (rel > 1e-14 || general_rel > 1e-14) passed = false;
    }
    std::puts(passed ? "GRADIENT CACHE PASS" : "GRADIENT CACHE FAIL");
    return passed ? 0 : 1;
}
