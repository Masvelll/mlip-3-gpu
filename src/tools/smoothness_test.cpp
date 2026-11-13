/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   See the LICENSE file for details.
 *
 *   Precision study (fp32_inference_plan.md, stage 2): smoothness of the energy surface and
 *   consistency of the forces in the precision variants of mtpr_flat_core_prec.h.
 *
 *   Usage:  smoothness_test <potential.mtp> <configs.cfg> <cfg_index> <atom|all> [variants] [n] [h]
 *
 *   The configuration is moved along a unit direction D from its FP64 forces F: atom mode moves the
 *   atom with the largest |F| along its force, all mode moves every atom along F / |F| (the first
 *   direction of a steepest-descent line search). At s = k h, k = -n..n (defaults n = 50, h = 1e-4 A):
 *   - energy noise: E_v(s) - E_P64(s) minus a degree-4 fit of it over the scan, RMS and max (eV, the
 *     total energy); the same for the FP64 energy itself as the floor of the method;
 *   - derivative noise: g_v(s) = -F_v(s).D vs g_P64(s), RMS (eV/A);
 *   then central finite differences (E_v(h') - E_v(-h')) / 2h' at s = 0 for h' = 1e-1 .. 1e-6 A, against
 *   the variant's own g_v(0) and against g_P64(0). The smallest h' at which they still agree is the noise
 *   floor a minimizer meets. variants: comma separated names (default P64,P32e,M1,M2).
 */
#include "precision_mtpr.h"
#include "../configuration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

// residual of a least-squares polynomial fit of degree deg to y(t), t in [-1, 1]
static std::vector<double> poly_residual(const std::vector<double>& t, const std::vector<double>& y, int deg)
{
    const int m = deg + 1;
    std::vector<long double> A(m * m, 0.0L), b(m, 0.0L);
    for (size_t k = 0; k < t.size(); k++) {
        std::vector<long double> p(m);
        p[0] = 1;
        for (int i = 1; i < m; i++) p[i] = p[i - 1] * t[k];
        for (int i = 0; i < m; i++) {
            b[i] += p[i] * y[k];
            for (int j = 0; j < m; j++) A[i*m + j] += p[i] * p[j];
        }
    }
    for (int c = 0; c < m; c++)                   // Gauss-Jordan, the system is small and well scaled
        for (int r = 0; r < m; r++) {
            if (r == c) continue;
            const long double f = A[r*m + c] / A[c*m + c];
            for (int j = 0; j < m; j++) A[r*m + j] -= f * A[c*m + j];
            b[r] -= f * b[c];
        }
    std::vector<double> res(t.size());
    for (size_t k = 0; k < t.size(); k++) {
        long double v = 0, p = 1;
        for (int i = 0; i < m; i++) { v += b[i] / A[i*m + i] * p; p *= t[k]; }
        res[k] = (double)(y[k] - v);
    }
    return res;
}

static void rms_max(const std::vector<double>& r, double& rms, double& mx)
{
    double sq = 0; mx = 0;
    for (double x : r) { sq += x * x; mx = std::max(mx, std::fabs(x)); }
    rms = std::sqrt(sq / std::max<size_t>(r.size(), 1));
}

struct Eval { double e, g; };

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::printf("usage: %s <potential> <configs> <cfg_index> <atom|all> [variants] [n] [h]\n", argv[0]);
        return 2;
    }
    const std::string pot_fnm = argv[1], cfg_fnm = argv[2], mode = argv[4];
    const size_t idx = std::stoul(argv[3]);
    std::string vlist = (argc > 5) ? argv[5] : "P64,P32e,M1,M2";
    const int n = (argc > 6) ? std::stoi(argv[6]) : 50;
    const double h = (argc > 7) ? std::stod(argv[7]) : 1e-4;

    std::vector<int> vars;
    std::stringstream ss(vlist);
    for (std::string tok; std::getline(ss, tok, ',');) {
        const int v = prec_variant_index(tok);
        if (v < 0) { std::printf("unknown variant %s\n", tok.c_str()); return 2; }
        vars.push_back(v);
    }
    if (vars.empty() || vars[0] != 0) vars.insert(vars.begin(), 0);   // P64 is the reference

    MLMTPR_prec pot(pot_fnm);
    std::vector<Configuration> cfgs = LoadCfgs(cfg_fnm);
    if (idx >= cfgs.size()) { std::printf("cfg index %zu out of range (%zu)\n", idx, cfgs.size()); return 2; }
    const Configuration orig = cfgs[idx];
    const int N = orig.size();

    // direction from the FP64 forces
    Configuration c0 = orig;
    pot.variant = -1;
    pot.CalcEFS(c0);
    std::vector<Vector3> D(N, Vector3(0, 0, 0));
    int moved = -1;
    if (mode == "atom") {
        double fmax = -1;
        for (int i = 0; i < N; i++)
            if (c0.force(i).Norm() > fmax) { fmax = c0.force(i).Norm(); moved = i; }
        D[moved] = c0.force(moved) / fmax;
    }
    else {
        double fn = 0;
        for (int i = 0; i < N; i++) fn += c0.force(i).NormSq();
        fn = std::sqrt(fn);
        for (int i = 0; i < N; i++) D[i] = c0.force(i) / fn;
    }

    auto eval = [&](int v, double s) {
        Configuration c = orig;
        for (int i = 0; i < N; i++) c.pos(i) += s * D[i];
        c.nbh_cutoff = 0.0;                     // positions changed: rebuild the neighborhoods
        pot.variant = v;
        pot.CalcEFS(c);
        double g = 0;
        for (int i = 0; i < N; i++) g -= c.force(i) * D[i];
        return Eval{ c.energy, g };
    };

    double fmax_all = 0;
    for (int i = 0; i < N; i++) fmax_all = std::max(fmax_all, c0.force(i).Norm());
    std::printf("potential %s\ncfg %s #%zu: %d atoms, E %.6f eV, max |F| %.4f eV/A\n",
                pot_fnm.c_str(), cfg_fnm.c_str(), idx, N, c0.energy, fmax_all);
    if (moved >= 0) std::printf("mode atom: atom %d along its force\n", moved);
    else std::printf("mode all: every atom along F/|F|\n");

    // ---- scan ----
    std::vector<double> t;
    for (int k = -n; k <= n; k++) t.push_back((double)k / n);
    std::vector<std::vector<Eval>> scan(vars.size());
    for (size_t iv = 0; iv < vars.size(); iv++)
        for (int k = -n; k <= n; k++) scan[iv].push_back(eval(vars[iv], k * h));
    const double g0 = scan[0][n].g;
    std::printf("dE/ds at s = 0 (FP64): %.6e eV/A;  scan s = -%g .. %g A, step %g A\n\n", g0, n * h, n * h, h);

    std::printf("%-8s %12s %12s %12s | %12s %12s | %10s\n", "variant", "E noise RMS", "E noise max",
                "E bias", "g RMS err", "g noise RMS", "s_min");
    std::printf("%-8s %12s %12s %12s | %12s %12s | %10s\n", "", "eV", "eV", "eV", "eV/A", "eV/A", "A");
    for (size_t iv = 0; iv < vars.size(); iv++) {
        std::vector<double> de(t.size()), dg(t.size());
        for (size_t k = 0; k < t.size(); k++) {
            de[k] = (iv == 0) ? scan[0][k].e : scan[iv][k].e - scan[0][k].e;
            dg[k] = (iv == 0) ? scan[0][k].g : scan[iv][k].g - scan[0][k].g;
        }
        double bias = 0;
        for (double x : de) bias += x;
        bias = (iv == 0) ? 0.0 : bias / de.size();
        double e_rms, e_max, g_rms_raw = 0, g_max, g_rms;
        rms_max(poly_residual(t, de, 4), e_rms, e_max);
        if (iv != 0) rms_max(dg, g_rms_raw, g_max);
        rms_max(poly_residual(t, dg, 4), g_rms, g_max);
        // smallest step whose energy change |g0| s stands out of the noise by a factor 10
        const double s_min = 10.0 * e_rms / std::max(std::fabs(g0), 1e-300);
        std::printf("%-8s %12.3e %12.3e %12.3e | %12.3e %12.3e | %10.2e\n", kVariants[vars[iv]],
                    e_rms, e_max, bias, g_rms_raw, g_rms, s_min);
    }

    // ---- finite differences at s = 0 ----
    const double hs[] = { 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6 };
    std::printf("\ncentral differences at s = 0: |FD - g_v(0)| (own forces) / |FD - g_P64(0)|, eV/A\n%-8s", "h, A");
    for (double hh : hs) std::printf(" %9.0e", hh);
    std::printf("\n");
    for (size_t iv = 0; iv < vars.size(); iv++) {
        const double gv = scan[iv][n].g;
        std::vector<double> fd;
        for (double hh : hs) fd.push_back((eval(vars[iv], hh).e - eval(vars[iv], -hh).e) / (2 * hh));
        std::printf("%-8s", kVariants[vars[iv]]);
        for (double x : fd) std::printf(" %9.2e", std::fabs(x - gv));
        std::printf("\n%-8s", "  vs P64");
        for (double x : fd) std::printf(" %9.2e", std::fabs(x - g0));
        std::printf("\n");
    }
    return 0;
}
