/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "mtpr.h"
#include "active_grade.h"
#include "common/double_vector.h"
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <typeinfo>

namespace {
// Rows are aligned and contiguous over B independent atoms. The CPU can
// share each product instruction's indices and coefficient between atoms,
// even if their neighborhoods differ in size, types or order.
template<int B> struct SiteBlock
{
    using Word = typename std::conditional<B == 2, MlipDoublePair, MlipDoubleVector>::type;
    static const int width = B;
    static Word load(const double* src)
    {
        Word v;
        std::memcpy(&v, mtpr_flat_aligned<true, sizeof(Word)>(src), sizeof(v));
        return v;
    }
    static void store(double* dst, Word v)
    {
        std::memcpy(mtpr_flat_aligned<true, sizeof(Word)>(dst), &v, sizeof(v));
    }
};
}

// A batch shares just the product chain. Each site keeps its own radial
// tables until the derivative pass. The single-site moment buffers are
// reused when packing basic moments and unpacking their energy derivatives.
template<int B, bool Forces>
void MLMTPR::CalcFlatBatch(const MtprFlatPot& P, const Neighborhood* sites, int count,
                            int first, const BatchOutput& out)
{
    ActiveGrade* const grade = out.grade;
    const MtprFlatChain chain = FlatChain();
    struct Prepared {
        MtprFlatSite site;
        MtprFlatScratch scratch;
        double energy;
    } batch[B];
    const MtprFlatPlan plan = FlatPlan();
    const size_t size = size_t(B) * P.alpha_moments_count;
    if (flat_batch_chain_.size() < 2*size + 8) flat_batch_chain_.resize(2*size + 8);
    double* const ptr = flat_batch_chain_.data();
    double* const m = ptr + (8 - (uintptr_t(ptr) / sizeof(double)) % 8) % 8;
    double* const d = m + size;
    // A partial block has zero basic moments in its unused lanes. Do not
    // read a missing atom, pad a neighbor list or emit a grade for it.
    std::fill(m + (count == B ? B*P.aib_count : 0), d + size, 0.0);
    for (int s = 0; s < count; ++s) {
        auto& w = batch[s];
        const bool gradients = !Forces || grade;
        w.site = BindFlatSite(sites[s], P, plan, gradients, flat_batch_[s], w.scratch);
        w.energy = gradients ? mtpr_flat_prepare<true, true, Forces>(P, w.scratch, w.site, &plan)
                             : mtpr_flat_prepare<false, true>(P, w.scratch, w.site, &plan);
        for (int i = 0; i < P.aib_count; ++i) m[B*i+s] = w.scratch.moment_vals[i];
    }

    mtpr_flat_gather<SiteBlock<B>>(chain.fw, m, m, m);
    const int linear = P.Rsize + P.C;
    for (int i = 0; i < P.alpha_scalar_moments; ++i)
        for (int s = 0; s < B; ++s)
            d[B*P.amm[i]+s] = P.coeffs[linear+i];
    mtpr_flat_gather<SiteBlock<B>>(chain.bw, d, d, m);

    // Keep ownership, compensation and any grade row flushes in ilist order.
    for (int s = 0; s < count; ++s) {
        auto& w = batch[s];
        const int center = w.site.center;
        for (int i = 0; i < P.aib_count; ++i) w.scratch.se_ders[i] = d[B*i+s];
        if (!Forces) {
            // Preserve the general evaluator's order even for frame-only
            // grading: accumulate individual neighbors into the total.
            const int width = linear + P.alpha_scalar_moments;
            double* row = out.site_rows ? out.site_rows + size_t(first+s)*width : out.energy_row;
            double* frame = out.site_rows ? out.energy_row : nullptr;
            for (int i = 0; i < P.alpha_scalar_moments; ++i) {
                const double moment = m[B*P.amm[i]+s];
                row[linear+i] += moment;
                if (frame) frame[linear+i] += moment;
            }
            mtpr_flat_finish<true, true, false>(P, w.scratch, w.site, &plan, row, frame);
            continue;
        }

        double* gradient = grade ? grade->SiteRow(center) : nullptr;
        w.energy += P.coeffs[P.Rsize + center];
        for (int i = 0; i < P.alpha_scalar_moments; ++i) {
            const double moment = m[B*P.amm[i]+s];
            w.energy += P.coeffs[linear+i] * moment;
            if (grade) gradient[linear+i] = moment;
        }
        if (grade) {
            mtpr_flat_finish<true, true>(P, w.scratch, w.site, &plan, gradient);
            grade->FinishSite(center, first+s);
        } else {
            mtpr_flat_finish<false, true>(P, w.scratch, w.site, &plan, nullptr);
        }
        out.results[s] = {w.energy, w.site.gx, w.site.gy, w.site.gz};
    }
}

bool MLMTPR::CanBatch(MtprFlatPot& P)
{
    // Derived potentials can override the single-site calculation. Never
    // bypass its precision, diagnostics or custom physics. The training
    // cache also needs the full single-site moment and adjoint arrays.
    return fast_site_energy && !MixedPrecisionInference() && !grad_cache_fill_ && !p_MagneticBasis &&
           !flat_chain_ints_.empty() && cfg_magnetic_basis_val.size2 <= 1 &&
           typeid(*this) == typeid(MLMTPR) && FlatView(P);
}

bool MLMTPR::CalcSiteBatch(const Neighborhood* sites, int count, int first, ActiveGrade* grade,
                            SiteResult* results)
{
    MtprFlatPot P;
    if (count < 2 || !CanBatch(P)) return false;
    if (flat_batch_.size() < size_t(count)) flat_batch_.resize(count);
    const BatchOutput out{results, grade, nullptr, nullptr};
    // Two remaining sites fit in a pair, including on wider SIMD targets.
    // A single site uses the ordinary scalar chain.
    if (count == 2) CalcFlatBatch<2, true>(P, sites, count, first, out);
    else if (count <= 4) CalcFlatBatch<4, true>(P, sites, count, first, out);
    else CalcFlatBatch<max_site_batch, true>(P, sites, count, first, out);
    // Leave the public per-site buffers consistent with the final site.
    buff_se_ders_wrt_magmom_neigh_.assign(sites[count-1].count, 0.0);
    buff_se_ders_wrt_magmom_central_ = 0.0;
    return true;
}

bool MLMTPR::CalcGradeRows(const std::vector<Neighborhood>& sites, double* energy_row, double* site_rows)
{
    MtprFlatPot P;
    if ((!energy_row && !site_rows) || !CanBatch(P)) return false;
    if (energy_row) std::fill_n(energy_row, CoeffCount(), 0.0);
    if (site_rows) std::fill_n(site_rows, sites.size()*CoeffCount(), 0.0);
    const BatchOutput out{nullptr, nullptr, energy_row, site_rows};
    const size_t capacity = std::min<size_t>(max_site_batch, sites.size());
    if (flat_batch_.size() < capacity) flat_batch_.resize(capacity);
    for (size_t first = 0; first < sites.size(); ) {
        const int count = int(std::min<size_t>(max_site_batch, sites.size()-first));
        if (count <= 2) CalcFlatBatch<2, false>(P, &sites[first], count, int(first), out);
        else if (count <= 4) CalcFlatBatch<4, false>(P, &sites[first], count, int(first), out);
        else CalcFlatBatch<max_site_batch, false>(P, &sites[first], count, int(first), out);
        first += count;
    }
    return true;
}
