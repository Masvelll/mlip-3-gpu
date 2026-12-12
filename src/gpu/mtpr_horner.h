/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#ifndef MLIP_GPU_MTPR_HORNER_H
#define MLIP_GPU_MTPR_HORNER_H

#include "../mtpr_flat_core.h"
#include <algorithm>
#include <vector>

// The usual MTP basis contains every monomial of degree 0..D for a
// radial channel. Group them by h = b+c. For a fixed h we have h+1
// polynomials in x of degree t = D-h, multiplied by y^(h-c) z^c.
// Check the actual tuples, including multiplicity, before using that
// identity. A sparse or custom basis takes the ordinary derivative loop.
struct MtprHornerPlan
{
    std::vector<int> order, start, channel, offsets;

    bool build(const MtprFlatPot& p)
    {
        const int n = p.aib_count;
        // An inference descriptor stores the first index, channel, h and
        // t in 16, 8, 4 and 4 bits. Training uses the same permutation.
        if (!p.aib || n <= 0 || n > 65536 || p.K <= 0 || p.K > 256) return false;
        std::vector<unsigned> keys(n);
        std::vector<int> degree(p.K, -1);
        order.resize(n);
        for (int i = 0; i < n; ++i) {
            const int* a = p.aib + 4*i;
            const int mu = a[0], x = a[1], y = a[2], z = a[3];
            if (unsigned(mu) >= unsigned(p.K) || unsigned(x) > 15 ||
                unsigned(y) > 15 || unsigned(z) > 15 || x+y+z > 15) return false;
            degree[mu] = std::max(degree[mu], x+y+z);
            keys[i] = (mu << 12) | ((y+z) << 8) | (z << 4) | (15-x);
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
        start.clear();
        channel.clear();
        offsets.clear();
        int i = 0;
        for (int mu = 0; mu < p.K; ++mu) {
            offsets.push_back(int(channel.size()));
            for (int h = 0; h <= degree[mu]; ++h) {
                start.push_back(i);
                channel.push_back(mu);
                for (int z = 0; z <= h; ++z)
                    for (int x = degree[mu]-h; x >= 0; --x) {
                        if (i == n) return false;
                        const int* b = p.aib + 4*order[i++];
                        if (b[0] != mu || b[1] != x || b[2] != h-z || b[3] != z) return false;
                    }
            }
        }
        start.push_back(i);
        offsets.push_back(int(channel.size()));
        return i == n;
    }

    unsigned descriptor(int piece) const
    {
        const int mu = channel[piece];
        const unsigned h = piece - offsets[mu], t = offsets[mu+1] - piece - 1;
        return (t << 28) | (h << 24) | (unsigned(mu) << 16) | unsigned(start[piece]);
    }
};

// Evaluate one group and its Cartesian partials on the unit bond vector.
// Horner's rule for the x polynomials gives their derivatives with just
// one extra multiply-add per coefficient. Fold those polynomials into y
// while building z^c and its derivative. No divisions by x, y or z.
// Training also needs the value for a second set of coefficients.
template <bool SECOND, class V>
MLIP_HD inline void mtpr_horner(const V* coeff, const V* other, int h, int t,
                                V x, V y, V z, V& value, V& dx, V& dy, V& dz, V& second)
{
    value = dx = dy = dz = second = V(0);
    V pz = V(1), dpz = V(0);
    int i = 0;
    for (int c = 0; c <= h; ++c) {
        V a = coeff[i], b = V(0), q = SECOND ? other[i] : V(0);
        ++i;
#ifdef __CUDACC__
        #pragma unroll 5
#endif
        for (int k = 0; k < t; ++k, ++i) {
            b = b*x + a;
            a = a*x + coeff[i];
            if (SECOND) q = q*x + other[i];
        }
        dy = dy*y + value;
        value = value*y + a*pz;
        dx = dx*y + b*pz;
        dz = dz*y + a*dpz;
        if (SECOND) second = second*y + q*pz;
        dpz = dpz*z + pz;
        pz *= z;
    }
}

#endif
