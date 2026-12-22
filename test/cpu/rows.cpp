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
    const size_t C = 3;  // Generated kernels accept any species count.
    std::vector<double> coeff(C*C*K*R);
    for (size_t i = 0; i < coeff.size(); ++i) coeff[i] = 0.125 * (1 + i%13);
    const size_t last = (C*C-1)*K*R;
    const size_t ids[] = {0, last, last, 0}, first[4] = {};
    // The last lane represents padding at the cutoff.
    double positions[] = {1.5, 2., -2., 0.,  2., -1., 2., 0.,
                          0., 2., 1., 0.,    2.5, 3., 3., 5.};
    Row reused;
    for (auto& slot : reused.elements) slot = splat(std::numeric_limits<double>::quiet_NaN());
    for (int pass = 0; pass < 2; ++pass) {
        Row zero{};
        prepare<false>(zero, coeff.data(), ids, params, positions);
        prepare<false>(reused, coeff.data(), ids, params, positions);
        for (const auto& slot : reused.elements)
            for (int lane = 0; lane < 4; ++lane) assert(std::isfinite(slot[lane]));
        assert(std::memcmp(zero.elements, reused.elements, sizeof(zero.elements)) == 0);
        // Each lane reads the coefficients of its own species pair: compare
        // with the single-species path applied to that pair alone.
        for (int lane = 0; lane < 4; ++lane) {
            Row own{};
            prepare<true>(own, coeff.data() + ids[lane], first, params, positions);
            for (size_t i = 0; i < sizeof(own.elements)/sizeof(own.elements[0]); ++i) {
                const double a = own.elements[i][lane], b = zero.elements[i][lane];
                assert(std::memcmp(&a, &b, sizeof(a)) == 0);
            }
        }
        // With one species every lane reads the first pair, and the broadcast
        // must reproduce the per-lane loads exactly.
        Row lanes{}, shared{};
        prepare<false>(lanes, coeff.data(), first, params, positions);
        prepare<true>(shared, coeff.data(), first, params, positions);
        assert(std::memcmp(lanes.elements, shared.elements, sizeof(lanes.elements)) == 0);
        // Reuse the same row for the second group with different inputs.
        for (int axis = 0; axis < 3; ++axis)
            for (int lane = 0; lane < 4; ++lane) positions[4*axis+lane] *= -1.;
        for (auto& x : coeff) x *= 1.25;
    }
}
