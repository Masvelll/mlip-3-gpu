#ifndef MLIP_GPU_MTPR_CUDA_TRAIN_LIMITS_H
#define MLIP_GPU_MTPR_CUDA_TRAIN_LIMITS_H

#include <climits>
#include <cstddef>

// MPI Gatherv/Scatterv and the device CSR/row indices use signed int. Check in
// size_t before narrowing, including the four doubles packed per neighbor and
// the nine stress components per configuration.
inline bool mtpr_train_counts_fit(size_t cfgs, size_t sites, size_t neighbors,
                                  size_t exchange, size_t slae)
{
    return cfgs <= INT_MAX / 9 && sites < INT_MAX && neighbors <= INT_MAX / 4 &&
           exchange <= INT_MAX && slae <= INT_MAX;
}

#endif
