/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "cpu/registry.h"
#include <algorithm>
#include <cassert>
#include <cmath>

extern "C" mlip_cpu::Kernel cpp_frame_grouped, cpp_frame_straight;

int main()
{
    const double params[] = {1., 5., 0.8, 0.03};
    // Three radial functions of eight basis functions, 11 energy weights.
    constexpr size_t KR = 24, count = 4*KR + 2 + 11, single = KR + 1 + 11;
    double coeff[count], equal[count], one[single], pos[16*8];
    size_t offsets[] = {0, 5, 8}, ids[4*8], first[4*8] = {};
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 4; ++i) {
            ids[4*j+i] = KR*((j+i)%4);
            bool pad = (j == 4 || j == 7) && i == 2;
            pos[16*j+i] = pad ? 0. : 1.5;
            pos[16*j+i+4] = pad ? 0. : (i % 2 ? 2. : -2.);
            pos[16*j+i+8] = 0.;
            pos[16*j+i+12] = pad ? 5. : 2.5;
        }
    }
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < count; ++i) coeff[i] = 0.125*((i*7+pass)%13 - 5);
        // Two species with equal pair coefficients, and the same as one species.
        for (size_t q = 0; q < 4; ++q) std::copy(coeff, coeff+KR, equal+q*KR);
        std::copy(coeff+4*KR, coeff+count, equal+4*KR);
        std::copy(coeff, coeff+KR, one);
        one[KR] = coeff[4*KR];
        std::copy(coeff+count-11, coeff+count, one+KR+1);
        double energy[6][8] = {}, derivative[6][12*8] = {};
        for (int i = 0; i < 6; ++i) {
            auto* run = i%2 ? cpp_frame_straight : cpp_frame_grouped;
            const double* c = i < 2 ? coeff : i < 4 ? equal : one;
            run(params, 4, c, i < 4 ? count : single, offsets, 3, i < 4 ? ids : first, 4*8,
                pos, 16*8, energy[i], 8, derivative[i], 12*8, 5);
        }
        assert(std::any_of(derivative[0], derivative[0]+12*8, [](double x) { return x != 0.; }));
        // Runs 0 and 1 use distinct pair coefficients. Runs 2 to 5 must agree.
        for (int k : {1, 3, 4, 5}) {
            const int ref = k == 1 ? 0 : 2;
            for (int i = 0; i < 8; ++i)
                assert(std::isfinite(energy[ref][i]) && energy[ref][i] == energy[k][i]);
            for (int i = 0; i < 12*8; ++i)
                assert(std::isfinite(derivative[ref][i]) && derivative[ref][i] == derivative[k][i]);
        }
    }
}
