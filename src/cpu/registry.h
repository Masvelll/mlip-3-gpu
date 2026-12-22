/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#pragma once
#include <cstddef>

namespace mlip_cpu {
using std::size_t;
using Kernel = void(const double*, size_t, const double*, size_t, const size_t*, size_t,
                    const size_t*, size_t, const double*, size_t, double*, size_t,
                    double*, size_t, size_t);

struct Graph {
    int moments, radial, basis, species, basic_count, term_count, scalar_count;
    const int *basic, *terms, *mapping;
    Kernel* cpp;
    const char *rattle_path, *rattle_symbol;
    bool grouped_cpp;
};
extern const Graph graphs[];
extern const size_t graph_count;
}
