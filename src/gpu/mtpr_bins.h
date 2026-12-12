/*   MLIP is a software for Machine Learning Interatomic Potentials.
 *   Released under the BSD 2-Clause License, see the LICENSE file.
 */
#ifndef MLIP_GPU_MTPR_BINS_H
#define MLIP_GPU_MTPR_BINS_H

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

//! Build a stable counting sort of local and ghost atom indices. LAMMPS
//! supplies shifted ghost coordinates including periodic images. A halo
//! of empty bins lets the device walk nine spans of three bins each.
struct MtprBins
{
    int nx = 0, plane = 0, cells = 0;
    std::vector<int> data;  // [n keys][cells+1 offsets][n atom indices]

    bool build(const double* x, int n, double radius_sq)
    {
        if (n <= 0 || n > INT_MAX / 3 || !(radius_sq > 0) || !std::isfinite(radius_sq)) return false;
        double lo[3] = {x[0],x[1],x[2]}, hi[3] = {x[0],x[1],x[2]};
        for (int i = 0; i < 3*n; i += 3)
            for (int d = 0; d < 3; ++d) {
                const double v = x[i+d];
                if (!std::isfinite(v)) return false;
                lo[d] = std::min(lo[d], v);
                hi[d] = std::max(hi[d], v);
            }
        // Pad by more than the rounding error in the largest allowed bin index.
        const double inv = 1.0 / (std::sqrt(radius_sq) * (1.0 + 1.e-6));
        const int limit = (int)std::min<long long>(INT_MAX - 2*n - 1, 16LL*n + 4096);
        int dims[3];
        cells = 1;
        for (int d = 0; d < 3; ++d) {
            double extent = (hi[d] - lo[d]) * inv;
            if (!(extent <= limit - 3)) return false;
            dims[d] = 3 + (int)extent;
            if (cells > limit / dims[d]) return false; // sparse or overflowing
            cells *= dims[d];
        }
        nx = dims[0];
        plane = nx * dims[1];
        data.resize(2*n + cells + 1);
        int* key = data.data();
        int* off = key + n;
        int* index = off + cells + 1;
        std::fill(off, off + cells, 0);
        for (int i = 0; i < n; ++i) {
            const int a = 1 + (int)((x[3*i]   - lo[0]) * inv);
            const int b = 1 + (int)((x[3*i+1] - lo[1]) * inv);
            const int c = 1 + (int)((x[3*i+2] - lo[2]) * inv);
            key[i] = a + b*nx + c*plane;
            ++off[key[i]];
        }
        for (int j = 1; j < cells; ++j) off[j] += off[j-1];
        off[cells] = n;
        for (int i = n-1; i >= 0; --i) index[--off[key[i]]] = i;
        return true;
    }
};
#endif
