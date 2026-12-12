// FP64 Tensor Core comparison for the normal equations. Keep the 64 x 64
// upper-triangular tiles, row weights and split-K boundaries of slae_syrk.
__device__ __forceinline__ void mma_f64(double a, double b, double &d0, double &d1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+d"(d0), "+d"(d1) : "d"(a), "d"(b));
#else
    asm("trap;");
#endif
}

__global__ void __launch_bounds__(256) tensor_syrk(const double* X, const double* w,
                                                  int rows, int n, int chunk_rows, double* part)
{
    static_assert(SLAE_TILE == 64 && SLAE_KC == 16, "Expected 64 x 64 tiles");
    __shared__ double A[16][68], B[16][68];
    const int nt = (n + 63) / 64;
    int p = blockIdx.x, i = 0;
    while (p >= nt-i) { p -= nt-i; ++i; }
    const int ib = 64*i, jb = 64*(i+p);
    const int start = blockIdx.y*chunk_rows, stop = min(rows, start+chunk_rows);
    const int tid = threadIdx.x, warp = tid/32;
    const int m = (warp/4)*32, l = (warp%4)*16;
    const int r = (tid%32)/4, lane = tid%4;
    double d[4][2][2] = {};
    for (int base = start; base < stop; base += 16) {
        #pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const int k = j + tid/64, c = tid%64;
            const int row = base + k;
            const size_t addr = (size_t)row*n + c;
            A[k][c] = row < stop && ib+c < n ? w[row]*X[addr+ib] : 0.;
            B[k][c] = row < stop && jb+c < n ? X[addr+jb] : 0.;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; k += 4) {
            double a[4], b[2];
            #pragma unroll
            for (int x = 0; x < 4; ++x) a[x] = A[k+lane][m+x*8+r];
            #pragma unroll
            for (int y = 0; y < 2; ++y) b[y] = B[k+lane][l+y*8+r];
            #pragma unroll
            for (int x = 0; x < 4; ++x)
                #pragma unroll
                for (int y = 0; y < 2; ++y)
                    mma_f64(a[x], b[y], d[x][y][0], d[x][y][1]);
        }
        __syncthreads();
    }
    double* out = part + (size_t)blockIdx.y*n*n;
    for (int x = 0; x < 4; ++x)
        for (int y = 0; y < 2; ++y)
            for (int v = 0; v < 2; ++v) {
                const int a = ib+m+x*8+r, b = jb+l+y*8+2*lane+v;
                if (a<n && b<n) out[(size_t)a*n+b] = d[x][y][v];
            }
}
