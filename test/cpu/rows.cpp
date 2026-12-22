/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
// Include the generated translation unit here to test its private Row helper.
#include "batch.cpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace fixture {
#include "graph.h"
}

int main()
{
    using namespace fixture;
    const double params[] = {1., 5., 0.8, 0.3};
    std::vector<double> coeff(C*C*K*R);
    for (size_t i = 0; i < coeff.size(); ++i) coeff[i] = 0.125 * (1 + i%13);
    const size_t last = (C*C-1)*K*R;
    const size_t ids[] = {0, last, last, 0};
    // The last lane represents padding at the cutoff.
    double positions[] = {1.5, 2., -2., 0.,  2., -1., 2., 0.,
                          0., 2., 1., 0.,    2.5, 3., 3., 5.};
    Row reused;
    for (auto& slot : reused.elements) slot = splat(std::numeric_limits<double>::quiet_NaN());
    for (int pass = 0; pass < 2; ++pass) {
        Row zero{};
        prepare(zero, coeff.data(), ids, params, positions);
        prepare(reused, coeff.data(), ids, params, positions);
        for (const auto& slot : reused.elements)
            for (int lane = 0; lane < 4; ++lane) assert(std::isfinite(slot[lane]));
        assert(std::memcmp(zero.elements, reused.elements, sizeof(zero.elements)) == 0);
        // Reuse the same row for the second group with different inputs.
        for (int axis = 0; axis < 3; ++axis)
            for (int lane = 0; lane < 4; ++lane) positions[4*axis+lane] *= -1.;
        for (auto& x : coeff) x *= 1.25;
    }
}
