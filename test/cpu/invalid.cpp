/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
// Link this test registry ahead of the archive to exercise numeric rejection.
#include "cpu/registry.h"
#include <limits>

namespace mlip_cpu {
static void wrong(const double*, size_t, const double*, size_t, const size_t*, size_t,
                  const size_t*, size_t, const double*, size_t, double* energies, size_t,
                  double*, size_t, size_t)
{
    energies[0] = std::numeric_limits<double>::quiet_NaN();
}

const int basic[] = {0,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1, 1,0,0,0};
const int terms[] = {0,0,1,5, 1,1,1,6, 2,2,1,6, 3,3,1,6, 0,5,1,7};
const int mapping[] = {0,4,5,6,7};
const Graph graphs[] = {
    {8,2,8,1,5,5,5, basic, terms, mapping, wrong, "/nonexistent/fixture.so", "missing", false}
};
const size_t graph_count = 1;
}
