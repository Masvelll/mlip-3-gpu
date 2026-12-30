/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "mtpr.h"
#include "cpu/selection.h"
#include <cassert>
#include <cstdlib>
#include <cstdio>

namespace {
Configuration cube(int n, bool isolated = false)
{
    Configuration cfg;
    cfg.resize(n);
    cfg.has_site_energies(true);
    for (int i = 0; i < n; ++i) {
        cfg.type(i) = 0;
        cfg.pos(i) = isolated ? Vector3(12.*i, 0., 0.) :
            Vector3(0.9*(i%4), 0.9*((i/4)%4), 0.9*(i/16));
    }
    return cfg;
}

void check(MLMTPR& model, MLMTPR& stock, int n, bool isolated = false)
{
    auto a = cube(n, isolated), b = a;
    stock.CalcEFS(a);
    model.CalcEFS(b);
    assert(a.energy == b.energy);
    for (int i = 0; i < n; ++i) {
        assert(a.site_energy(i) == b.site_energy(i));
        for (int j = 0; j < 3; ++j) assert(a.force(i,j) == b.force(i,j));
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            assert(a.stresses[i][j] == b.stresses[i][j]);
}

struct CacheProbe : MLMTPR {
    static void check_copy() {
        // An aliasing pointer supplies a real owner without constructing
        // the private dispatch implementation or copying a model's basis.
        CPUDispatchCache a;
        a.state = std::shared_ptr<CPUDispatch>(std::make_shared<int>(1), nullptr);
        CPUDispatchCache b(a);
        assert(a.state.use_count() == 1 && b.state.use_count() == 0);
        b.state = std::shared_ptr<CPUDispatch>(std::make_shared<int>(2), nullptr);
        b = a;
        assert(a.state.use_count() == 1 && b.state.use_count() == 0);
        a = a;
        assert(a.state.use_count() == 1);
    }
};

void policy()
{
    mlip_cpu::Choice x;
    x.ratios.fill(1.02);
    assert(!x.wins() && !x.inconsistent());
    x.ratios[0] = 0.55;
    assert(!x.inconsistent());
    x.ratios[1] = 0.92;
    assert(!x.wins() && x.inconsistent());
    x.ratios.fill(0.96);
    assert(!x.wins());
    x.ratios.fill(0.92);
    assert(x.wins());
    x.ratios.fill(0.92001);
    assert(!x.wins());
    x.ratios.fill(0.85);
    assert(x.wins());
    x.ratios[1] = 1.1;
    assert(x.wins());
    x.ratios[4] = 1.2;
    assert(!x.wins() && x.inconsistent());
    x.valid = false;
    assert(!x.inconsistent());
    x.ratios.fill(0.5);
    assert(!x.wins());

    mlip_cpu::Choice c, r;
    c.ratios.fill(0.5);
    r.ratios.fill(0.49);
    assert(!recheck_repeats(c, r, 0.));
    assert(recheck_repeats(c, r, 4.) == 8);
    assert(recheck_repeats(c, r, 24.) == 5);
    assert(recheck_repeats(c, r, 128.) == 1);
    assert(!recheck_repeats(c, r, 128.01));
    assert(prefer_rattle(c, r, -1.));
    assert(!prefer_rattle(c, r, 1.06));
    assert(!prefer_rattle(c, r, 1.));
    r.ratios.fill(0.52);
    assert(recheck_repeats(c, r, 10.));
    assert(prefer_rattle(c, r, 0.98));
    r.ratios.fill(0.53);
    assert(!recheck_repeats(c, r, 10.));
    r.ratios.fill(0.5);
    r.valid = false;
    assert(!recheck_repeats(c, r, 10.) && !prefer_rattle(c, r, 0.90));
    c.valid = false;
    assert(!prefer_rattle(c, r, 0.90));
    r.valid = true;
    assert(!recheck_repeats(c, r, 10.) && prefer_rattle(c, r, 1.05));
    c.valid = true;
    c.ratios.fill(0.93);
    r.ratios.fill(0.94);
    assert(!recheck_repeats(c, r, 10.) && !prefer_rattle(c, r, 0.90));
}
}

int main(int argc, char** argv)
{
    assert(argc == 5);
    policy();
    CacheProbe::check_copy();
    setenv("MLIP_CPU_BACKEND", "native", 1);
    setenv("MLIP_CPU_TRACE", "0", 1);
    MLMTPR stock(argv[1]);
    auto reference = cube(8);
    stock.CalcEFS(reference);
    setenv("MLIP_CPU_BACKEND", argv[4], 1);
    setenv("MLIP_CPU_TRACE", "1", 1);
    MLMTPR model(argv[1]);

    // None of these paths should touch the generated registry.
    for (int i = 1; i < 8; ++i) check(model, stock, i);
    for (auto precision : {"32", "p32e", "m2", "64"}) {
        model.SetInferencePrecision(precision);
        stock.SetInferencePrecision(precision);
        if (model.MixedPrecisionInference()) check(model, stock, 16);
    }
    auto cfg = cube(16);
    cfg.InitNbhs(model.CutOff());
    std::vector<double> a(model.CoeffCount()), b(model.CoeffCount());
    assert(stock.CalcGradeRows(cfg.nbhs, a.data(), nullptr));
    assert(model.CalcGradeRows(cfg.nbhs, b.data(), nullptr));
    assert(a == b);
    model.CalcEFSForGrad(cfg);
    MLMTPR repulsive(argv[3]);
    repulsive.CalcEFS(cfg);
    struct Derived : public MLMTPR { using MLMTPR::MLMTPR; };
    Derived custom(argv[1]);
    custom.CalcEFS(cfg);
    std::fprintf(stderr, "ELIGIBLE_START\n");

    for (int i = 0; i < 13; ++i) check(model, stock, 8);
    for (int i = 0; i < 12; ++i) check(model, stock, 32);
    // Precision changes must bypass cached FP64 choices and allow their
    // reuse on return to FP64, without a second calibration.
    for (auto precision : {"32", "p32e", "m2", "64"}) {
        model.SetInferencePrecision(precision);
        stock.SetInferencePrecision(precision);
        check(model, stock, 32);
    }
    check(model, stock, 8, true);
    for (int i = 8; i <= 17; ++i) check(model, stock, i);
    // The structural cache must never retain coefficient pointers.
    model.regression_coeffs.reserve(3000);
    model.regression_coeffs.back() += 0.125;
    stock.regression_coeffs.back() += 0.125;
    check(model, stock, 16);

    // Same dimensions, different product multiplicity. Check invalidation
    // both ways when a potential is loaded into an existing object.
    std::fprintf(stderr, "RELOAD_START\n");
    model.Load(argv[2]);
    for (int i = 0; i < 8; ++i) model.CalcEFS(cfg);
    model.Load(argv[1]);
    for (int i = 0; i < 8; ++i) model.CalcEFS(cfg);
    std::puts("DISPATCH_PASS");
}
