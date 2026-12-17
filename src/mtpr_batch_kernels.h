/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#ifndef MLIP_MTPR_BATCH_KERNELS_H
#define MLIP_MTPR_BATCH_KERNELS_H

#include "common/double_vector.h"
#include "mtpr_flat_core.h"
#include <cstring>
#include <type_traits>

// The two targets share all storage and exchange ordinary pointers only.
struct MtprBatchKernels {
    using Prepare = double (*)(const MtprFlatPot&, const MtprFlatScratch&, const MtprFlatSite&, const MtprFlatPlan*);
    using Finish = void (*)(const MtprFlatPot&, const MtprFlatScratch&, const MtprFlatSite&, const MtprFlatPlan*, double*, double*);
    using Gather = void (*)(const MtprFlatGather&, double*, const double*, const double*);
    Prepare energy, graded, rows;
    Finish forces, forces_graded, gradients;
    Gather pair, four, eight;
};

#ifdef MLIP_DISPATCH_AVX
extern const MtprBatchKernels mtpr_avx_kernels;
#endif

#ifdef MLIP_BUILD_AVX_KERNELS
// Only the numeric loops use this target. Give the AVX instantiations
// their own namespace so a linker cannot fold them into the baseline.
#pragma GCC push_options
#pragma GCC target("avx")
namespace mlip_avx {
using BatchVector = double __attribute__((vector_size(32)));
#else
namespace {
using BatchVector = MlipDoubleVector;
#endif

// Rows are aligned and contiguous over B independent atoms. The CPU can
// share each product instruction's indices and coefficient between atoms,
// even if their neighborhoods differ in size, types or order.
template<int B> struct SiteBlock
{
    using Word = typename std::conditional<B == 2, MlipDoublePair, BatchVector>::type;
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

constexpr MtprBatchKernels batch_kernels{
    mtpr_flat_prepare<false, true>, mtpr_flat_prepare<true, true>, mtpr_flat_prepare<true, true, false>,
    mtpr_flat_finish<false, true>, mtpr_flat_finish<true, true>, mtpr_flat_finish<true, true, false>,
    mtpr_flat_gather<SiteBlock<2>>, mtpr_flat_gather<SiteBlock<4>>, mtpr_flat_gather<SiteBlock<8>>
};
}
#ifdef MLIP_BUILD_AVX_KERNELS
#pragma GCC pop_options
#endif

#endif
