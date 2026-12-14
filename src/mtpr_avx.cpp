/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
#include "common/double_vector.h"
#ifdef MLIP_DISPATCH_AVX
#define MLIP_BUILD_AVX_KERNELS
#include "mtpr_batch_kernels.h"

const MtprBatchKernels mtpr_avx_kernels = mlip_avx::batch_kernels;

#if defined(MLIP_EMBEDDED_BLAS) || defined(MLIP_NOBLAS)
#include "maxvol_projection.h"

__attribute__((target("avx")))
int grade_projection::PackedAvx(const double* rows, const double* inverse, Array2D& out, Array2D& scratch,
                                 int stride, int length, bool add)
{
    return Packed<mlip_avx::BatchVector, 2>(rows, inverse, out, scratch, stride, length, add, 0);
}
#endif
#endif
