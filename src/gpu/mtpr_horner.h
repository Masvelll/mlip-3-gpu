/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#ifndef MLIP_GPU_MTPR_HORNER_H
#define MLIP_GPU_MTPR_HORNER_H

#include "../mtpr_flat_core.h"
#include <algorithm>
#include <vector>

// On the unit sphere x^2+y^2+z^2=1. Summing three higher moments with
// the same radial channel therefore gives the moment two degrees below
// them. The identity also holds for the directional derivative of a
// moment, since the derivative of the squared unit norm vanishes.
//
// The block evaluates the two highest degrees of each channel over
// neighbors, then takes traces down to degree zero. Each level reads
// completed higher degrees only. No subtraction of nearly equal terms.
struct MtprTrace
{
    int direct = 0, levels = 0;
    const int* ids = nullptr;  // [direct indices][level starts][padding][dst, x, y, z]...

    MLIP_HD int op_start() const { return (direct + levels + 1 + 3) & ~3; }
};

#ifdef __CUDACC__
// All threads call after completing the direct sums and synchronizing.
template <class V>
__device__ inline void mtpr_take_traces(const MtprTrace& plan, V* sums)
{
    if (!plan.levels) return;
    const int* starts = plan.ids + plan.direct;
    const int4* ops = reinterpret_cast<const int4*>(plan.ids + plan.op_start());
    for (int l = 0; l < plan.levels; ++l) {
        const int end = __ldg(starts + l + 1);
        for (int k = __ldg(starts+l) + threadIdx.x; k < end; k += blockDim.x) {
            const int4 op = __ldg(ops+k);
            sums[op.x] = sums[op.y] + sums[op.z] + sums[op.w];
        }
        __syncthreads();
    }
}
#endif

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

    // Multiply eight x powers by eight (mu,y,z) columns over neighbors.
    // A tile stores the eight column descriptors, then its destinations
    // in the fragment order of mma.m8n8k4. Padding never writes a result.
    static constexpr int tile_words = 8 + 64;

    size_t append_tiles(std::vector<int>& buf) const
    {
        const size_t base = buf.size();
        buf.push_back(0);
        for (int x0 = 0; x0 < 16; x0 += 8) {
            std::vector<int> keys, dest;
            for (int p = 0; p < int(channel.size()); ++p) {
                const int mu = channel[p], h = p-offsets[mu], t = offsets[mu+1]-p-1;
                if (x0 > t) continue;
                for (int z = 0; z <= h; ++z) {
                    keys.push_back(mu | ((h-z)<<8) | (z<<16) | (x0<<24));
                    for (int x = x0; x < x0+8; ++x)
                        dest.push_back(x <= t ? order[start[p]+z*(t+1)+t-x] : -1);
                }
            }
            const int columns = int(keys.size());
            for (int i = 0; i < columns; i += 8) {
                for (int j = 0; j < 8; ++j) buf.push_back(keys[i+j < columns ? i+j : i]);
                for (int lane = 0; lane < 32; ++lane)
                    for (int part = 0; part < 2; ++part) {
                        const int col = i + 2*(lane%4) + part;
                        buf.push_back(col < columns ? dest[8*col+lane/4] : -1);
                    }
                ++buf[base];
            }
        }
        return base;
    }

    // Called only for a complete basis accepted by build. Return an
    // aligned offset for the device pointer in the caller's upload.
    size_t append_traces(const MtprFlatPot& p, std::vector<int>& buf, MtprTrace& trace) const
    {
        auto index = [&](int mu, int x, int y, int z) {
            const int piece = offsets[mu] + y + z;
            const int nx = offsets[mu+1] - piece;
            return order[start[piece] + (z+1)*nx - 1 - x];
        };
        std::vector<int> high;
        std::vector<std::vector<int>> ops;
        for (int i = 0; i < p.aib_count; ++i) {
            const int* a = p.aib + 4*i;
            const int mu = a[0], x = a[1], y = a[2], z = a[3];
            const int degree = offsets[mu+1] - offsets[mu] - 1;
            const int steps = (degree-x-y-z)/2;
            if (!steps) high.push_back(i);
            else {
                if (int(ops.size()) < steps) ops.resize(steps);
                auto& row = ops[steps-1];
                row.insert(row.end(), {i, index(mu,x+2,y,z), index(mu,x,y+2,z), index(mu,x,y,z+2)});
            }
        }
        trace = MtprTrace();
        if (ops.empty()) return 0;
        trace.direct = int(high.size());
        trace.levels = int(ops.size());
        while (buf.size() % 4) buf.push_back(0);
        const size_t offset = buf.size();
        buf.insert(buf.end(), high.begin(), high.end());
        int end = 0;
        buf.push_back(end);
        for (const auto& row : ops) {
            end += int(row.size()/4);
            buf.push_back(end);
        }
        buf.resize(offset + trace.op_start());
        for (const auto& row : ops) buf.insert(buf.end(), row.begin(), row.end());
        return offset;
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
