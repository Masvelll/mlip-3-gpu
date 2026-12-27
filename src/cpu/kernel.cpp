/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
@ROWS@

#if @BLOCKED@
@RADIAL@
#else
static void accumulate(const Row& t, Moments& m) {
    @FORWARD@
}

static void derivatives(const Row& t, const Moments& g, double* result) {
    V out[3] = {};
    @BACKWARD@
    std::memcpy(result, out, sizeof(out));
}
#endif

@HELPERS@

} // anonymous namespace

using std::size_t;
extern "C" void cpp_frame(
    const double* p, size_t, const double* c, size_t nc, const size_t* offsets, size_t count,
    const size_t* ids, size_t, const double* pos, size_t, double* energies, size_t,
    double* result, size_t, size_t max_neighbors) {
    // prepare() assigns every slot before use, so the reused rows need
    // no clearing.
    Row* const rows = workspace<Row>(max_neighbors);
    const bool single = nc == @SINGLE@;  // Coefficients of one species.
    for (size_t group = 0; group+1 < count; ++group) {
        const size_t start = offsets[group], n = offsets[group+1] - start;
        Moments m = {};
        for (size_t j = 0; j < n; ++j) {
            const size_t at = start+j;
            if (single) prepare<true>(rows[j], c, ids + 4*at, p, pos + 16*at);
            else prepare<false>(rows[j], c, ids + 4*at, p, pos + 16*at);
#if !@BLOCKED@
            accumulate(rows[j], m);
#endif
        }
        @ACCUMULATE@
        @FW@
        V e = load(energies + 4*group);
        Moments g = {};
        @ENERGY@
        std::memcpy(energies + 4*group, &e, sizeof(e));
        @BW@
#if @BLOCKED@
        @DERIVE@
#else
        for (size_t j = 0; j < n; ++j)
            derivatives(rows[j], g, result + 12*(start+j));
#endif
    }
}
