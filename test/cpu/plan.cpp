/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "cpu/registry.h"
#include <algorithm>
#include <cassert>
#include <cmath>

extern "C" mlip_cpu::Kernel cpp_frame_grouped, cpp_frame_straight;

int main()
{
    const double params[] = {1., 5., 0.8, 0.03};
    double coeff[8*3*2*2 + 2 + 11], pos[16*8];
    size_t offsets[] = {0, 5, 8}, ids[4*8];
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 4; ++i) {
            ids[4*j+i] = 24*((j+i)%4);
            bool pad = (j == 4 || j == 7) && i == 2;
            pos[16*j+i] = pad ? 0. : 1.5;
            pos[16*j+i+4] = pad ? 0. : (i % 2 ? 2. : -2.);
            pos[16*j+i+8] = 0.;
            pos[16*j+i+12] = pad ? 5. : 2.5;
        }
    }
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < 109; ++i) coeff[i] = 0.125*((i*7+pass)%13 - 5);
        double energy[2][8] = {}, derivative[2][12*8] = {};
        for (int i = 0; i < 2; ++i) {
            auto* run = i ? cpp_frame_straight : cpp_frame_grouped;
            run(params, 4, coeff, 109, offsets, 3, ids, 4*8, pos, 16*8,
                energy[i], 8, derivative[i], 12*8, 5);
        }
        assert(std::any_of(derivative[0], derivative[0]+12*8, [](double x) { return x != 0.; }));
        for (int i = 0; i < 8; ++i)
            assert(std::isfinite(energy[0][i]) && energy[0][i] == energy[1][i]);
        for (int i = 0; i < 12*8; ++i)
            assert(std::isfinite(derivative[0][i]) && derivative[0][i] == derivative[1][i]);
    }
}
