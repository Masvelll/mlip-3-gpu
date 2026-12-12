// Compile this TU instead of the usual mtpr_cuda_train.cu for stage timings.
// Default execution still calls the original, uninstrumented public entry point.
#define mtpr_train_slae original_slae
#include "gpu/mtpr_cuda_train.cu"
#undef mtpr_train_slae
#include "syrk.cuh"

void mtpr_train_slae(MtprCudaTrain* T, const double* w, const double* y, double* M, double* v)
{
    const bool profiling = std::getenv("MLIP_PROFILE_FIT") != nullptr;
    const bool tensor = std::getenv("MLIP_TENSOR_GRAM") != nullptr;
    if (tensor && T->cc_major < 8) throw std::runtime_error("Need an sm_80+ GPU");
    if ((!profiling && !tensor) || !T->ncfgs)
        return original_slae(T, w, y, M, v);
    const int n = T->Pd.C + T->Pd.alpha_scalar_moments;
    if (T->batch.empty()) plan_slae(T);
    TRAIN_CHECK(cudaMemcpy(T->d_w, w, sizeof(double)*T->nrows, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemcpy(T->d_y, y, sizeof(double)*T->nrows, cudaMemcpyHostToDevice));
    TRAIN_CHECK(cudaMemset(T->d_M, 0, sizeof(double)*n*n));
    TRAIN_CHECK(cudaMemset(T->d_v, 0, sizeof(double)*n));
    const int nt = (n+63)/64;
    cudaEvent_t ev[5] = {};
    float ms[4] = {};
    if (profiling) for (auto& event : ev) TRAIN_CHECK(cudaEventCreate(&event));
    for (size_t i = 0; i+1 < T->batch.size(); ++i) {
        const int c = T->batch[i], end = T->batch[i+1];
        const int off = T->h_row_off[c], nr = T->h_row_off[end] - off;
        if (profiling) TRAIN_CHECK(cudaEventRecord(ev[0]));
        if (T->slae_f32) launch_slae_rows<float>(T, c, end);
        else launch_slae_rows<double>(T, c, end);
        if (profiling) TRAIN_CHECK(cudaEventRecord(ev[1]));
        const int chunk = (nr+T->nchunks-1)/T->nchunks;
        const dim3 grid(nt*(nt+1)/2, T->nchunks);
        if (tensor) tensor_syrk<<<grid,256>>>(T->d_X,T->d_w+off,nr,n,chunk,T->d_spart);
        else slae_syrk<<<grid,256>>>(T->d_X,T->d_w+off,nr,n,chunk,T->d_spart);
        if (profiling) TRAIN_CHECK(cudaEventRecord(ev[2]));
        slae_reduce<<<((long)n*n+255)/256,256>>>(T->d_spart,T->nchunks,n,T->d_M);
        if (profiling) TRAIN_CHECK(cudaEventRecord(ev[3]));
        slae_gemv<<<(n+127)/128,128>>>(T->d_X,T->d_w+off,T->d_y+off,nr,n,T->d_v);
        TRAIN_CHECK(cudaGetLastError());
        if (profiling) {
            TRAIN_CHECK(cudaEventRecord(ev[4]));
            TRAIN_CHECK(cudaEventSynchronize(ev[4]));
            for (int j = 0; j < 4; j++) {
                float t;
                TRAIN_CHECK(cudaEventElapsedTime(&t, ev[j], ev[j+1]));
                ms[j] += t;
            }
        }
    }
    if (profiling) {
        std::printf("STAGES ms rows %.6f gram %.6f reduce %.6f rhs %.6f batches %d\n",
                    ms[0],ms[1],ms[2],ms[3],int(T->batch.size()-1));
        for (auto& event : ev) TRAIN_CHECK(cudaEventDestroy(event));
    }
    TRAIN_CHECK(cudaMemcpy(M, T->d_M, sizeof(double)*n*n, cudaMemcpyDeviceToHost));
    TRAIN_CHECK(cudaMemcpy(v, T->d_v, sizeof(double)*n, cudaMemcpyDeviceToHost));
}
