/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
@ROWS@

// Each graph-wide operation covers the same two four-site groups used by
// the radial code. A pair fits in one cache line on the target CPUs.
struct alignas(64) Pair { V lo, hi; };
struct Term { unsigned short a, b; float c; };
struct Group { unsigned short width, count, dst[4]; };

@DESCRIPTORS@
static const int mapping[] = {@MAPPING@};
@RADIAL@

template<int W>
static inline void sum_group(Pair* dst, const Pair* m, const Group& group, const Term* terms) {
    Pair acc[W];
    for (int i = 0; i < W; ++i) acc[i] = dst[group.dst[i]];
    for (int j = 0; j < group.count; ++j, terms += W) {
        for (int i = 0; i < W; ++i) {
            const Term& t = terms[i];
            const V c = splat(t.c);
            acc[i].lo += (dst[t.a].lo * c) * m[t.b].lo;
            acc[i].hi += (dst[t.a].hi * c) * m[t.b].hi;
        }
    }
    for (int i = 0; i < W; ++i) dst[group.dst[i]] = acc[i];
}

template<size_t Count>
static void evaluate(Pair* dst, const Pair* m, const Group (&plan)[Count], const Term* terms) {
    for (const Group& group : plan) {
        switch (group.width) {
            case 4: sum_group<4>(dst, m, group, terms); break;
            case 3: sum_group<3>(dst, m, group, terms); break;
            case 2: sum_group<2>(dst, m, group, terms); break;
            default: sum_group<1>(dst, m, group, terms); break;
        }
        terms += group.width * group.count;
    }
}
} // anonymous namespace

using std::size_t;
extern "C" void cpp_frame(
    const double* p, size_t, const double* c, size_t nc, const size_t* offsets, size_t count,
    const size_t* ids, size_t, const double* pos, size_t, double* energies, size_t,
    double* result, size_t, size_t) {
    // The host offers only complete batches of eight eligible sites.
    if (count != 3) return;
    Row* const rows = workspace<Row>(offsets[2]);
    Pair* m = workspace<Pair>(2*@TOTAL@);
    Pair* g = m + @TOTAL@;
    const bool single = nc == @SINGLE@;  // Coefficients of one species.
    // Unused indices in sparse graphs and all unseeded adjoints start at zero.
    std::memset(m+@MOMENTS@, 0, (@TOTAL@-@MOMENTS@)*sizeof(Pair));
    for (size_t group = 0; group < 2; ++group) {
        const size_t start = offsets[group], size = offsets[group+1]-start;
        Moments basic = {};
        for (size_t j = start; j < start+size; ++j) {
            if (single) prepare<true>(rows[j], c, ids+4*j, p, pos+16*j);
            else prepare<false>(rows[j], c, ids+4*j, p, pos+16*j);
        }
        @ACCUMULATE@
        for (int i = 0; i < @MOMENTS@; ++i) (group ? m[i].hi : m[i].lo) = basic[i];
    }
    evaluate(m, m, forwardGroups, forwardTerms);
    std::memset(g, 0, @TOTAL@*sizeof(Pair));
    V lo = load(energies), hi = load(energies+4);
    for (size_t i = 0; i < sizeof(mapping)/sizeof(int); ++i) {
        const int idx = mapping[i];
        const V weight = splat(c[nc-sizeof(mapping)/sizeof(int)+i]);
        g[idx] = {weight, weight};
        lo += weight * m[idx].lo;
        hi += weight * m[idx].hi;
    }
    std::memcpy(energies, &lo, sizeof(lo));
    std::memcpy(energies+4, &hi, sizeof(hi));
    evaluate(g, m, backwardGroups, backwardTerms);
    for (size_t group = 0; group < 2; ++group) {
        const size_t start = offsets[group], size = offsets[group+1]-start;
        Moments grad;
        for (int i = 0; i < @MOMENTS@; ++i) grad[i] = group ? g[i].hi : g[i].lo;
        @DERIVE@
    }
}
