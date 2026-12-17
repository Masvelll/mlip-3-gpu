/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#include "src/gpu/mtpr_bins.h"
#include <cassert>
#include <cstdio>
#include <limits>
#include <random>

static void check(MtprBins& bins, const std::vector<double>& x, int nlocal, double radius)
{
    const int n = (int)x.size()/3;
    assert(bins.build(x.data(), n, radius*radius));
    const int* key = bins.data.data();
    const int* off = key + n;
    const int* index = off + bins.cells + 1;
    assert(off[0] == 0 && off[bins.cells] == n);
    for (int k = 0; k < bins.cells; ++k) {
        assert(off[k] <= off[k+1]);
        for (int p = off[k]; p < off[k+1]; ++p) {
            assert(index[p] >= 0 && index[p] < n && key[index[p]] == k);
            assert(p == off[k] || index[p-1] < index[p]);
        }
    }
    for (int i = 0; i < nlocal; ++i) {
        std::vector<int> seen(n);
        for (int c = -1; c <= 1; ++c)
            for (int b = -1; b <= 1; ++b) {
                int k = key[i] + b*bins.nx + c*bins.plane;
                assert(k > 0 && k+2 <= bins.cells);
                for (int p = off[k-1]; p < off[k+2]; ++p)
                    assert(++seen[index[p]] == 1);
            }
        for (int j = 0; j < n; ++j) {
            double d2 = 0;
            for (int a = 0; a < 3; ++a) {
                double d = x[3*i+a]-x[3*j+a];
                d2 += d*d;
            }
            if (d2 <= radius*radius) assert(seen[j]);
        }
    }
}

int main()
{
    MtprBins bins;
    check(bins, {0,0,0}, 1, 1);
    check(bins, {0,0,0, 0,0,0, -1,0,0, 1,0,0, 0,1,0, 0,0,1}, 6, 1);
    std::mt19937 rng(64798);
    for (int n : {1, 2, 31, 32, 33, 127, 128, 129, 997})
        for (double r : {0.01, 1.0, 5.3, 10.501}) {
            std::vector<double> x(3*n);
            std::uniform_real_distribution<double> sample(-6*r, 6*r);
            for (double& v : x) v = sample(rng);
            check(bins, x, n, r);
            for (double& v : x) v += 1.e8;
            check(bins, x, (n+1)/2, r);
        }
    double v[6] = {0,0,0, 1.e10, 0, 0};
    assert(!bins.build(v, 2, 1.0));
    v[3] = std::numeric_limits<double>::quiet_NaN();
    assert(!bins.build(v, 2, 1.0));
    assert(!bins.build(v, 1, 0));
    assert(!bins.build(v, 0, 1));
    assert(!bins.build(v, INT_MAX, 1));
    assert(!bins.build(v, 1, std::numeric_limits<double>::infinity()));
    std::puts("Binning checks passed");
}
