/* MLIP is released under the BSD 2-Clause License, see the LICENSE file. */
// Canonical level-12 and level-16 basic moments. The fitted coefficients, scalar mapping
// and contraction graph stay in the model. Only the basic layout is fixed.
template<int K>
static bool matches_basic(const MtprFlatPot& p)
{
    static_assert(K == 3 || K == 4, "Only level 12 and 16 basic layouts are supported");
    if (p.repuls || p.K != K || p.R != 8 || p.aib_count != (K == 4 ? 130 : 46) || p.max_aib_pow != 2*K-1)
        return false;
    const int* b = p.aib;
    for (int mu = 0; mu < K; ++mu)
        for (int k = 0; k <= 2*(K-1-mu); ++k)
            for (int x = k; x >= 0; --x)
                for (int y = k-x; y >= 0; --y, b += 4)
                    if (b[0] != mu || b[1] != x || b[2] != y || b[3] != k-x-y)
                        return false;
    return true;
}

// Exponents are in [0,6]. Keep a fixed instruction sequence within a warp.
template<class T>
__device__ __forceinline__ T basic_power(T v, int n)
{
    const T v2 = v*v;
    return (n & 1 ? v : T(1)) * (n & 2 ? v2 : T(1)) * (n & 4 ? v2*v2 : T(1));
}

// At level 16 the last two components are (mu=2,z^2) and (mu=3,1). Fold them
// into the first pass to avoid a second trip over neighbors for two lanes.
template<int K, class T>
__device__ __forceinline__ void basic_moments(const MtprFlatPot& p, int tid, int nt,
    int cnt, int cap, const T* inv, const T* sx, const T* sy, const T* sz,
    const T* rv, T* mom)
{
    for (int i = tid; i < (K == 4 ? 128 : 46); i += nt) {
        const int4 b = __ldg(reinterpret_cast<const int4*>(p.aib) + i);
        const T* r = rv + b.x*cap;
        T m = 0, m128 = 0, m129 = 0;
        #pragma unroll 4
        for (int j = 0; j < cnt; ++j) {
            const T z = sz[j]*inv[j];
            const T px = basic_power(sx[j]*inv[j], b.y);
            const T py = basic_power(sy[j]*inv[j], b.z);
            const T pz = basic_power(z, b.w);
            m += r[j] * (px*py*pz);
            if (K == 4 && i == 0) {
                m128 += rv[2*cap+j] * (z*z);
                m129 += rv[3*cap+j];
            }
        }
        mom[i] = m;
        if (K == 4 && i == 0) {
            mom[128] = m128;
            mom[129] = m129;
        }
    }
}

// For each radial channel, evaluate the polynomial A(u) with coefficients
// dE/d(moment) at the unit displacement u. Nested Horner evaluation carries
// its three partial derivatives along with the value. After unrolling, each
// offset into the canonical basic table is a compile-time constant.
template<int K, class T>
__device__ __forceinline__ void basic_grad(const T* sed, const T* rv, const T* rd,
    int cap, int j, T inv, T x, T y, T z, T& gx, T& gy, T& gz)
{
    x *= inv;
    y *= inv;
    z *= inv;
    int start = 0;
    #pragma unroll
    for (int mu = 0; mu < K; ++mu) {
        const int degree = 2*(K-1-mu);
        T value = 0, dx = 0, dy = 0, dz = 0;
        #pragma unroll
        for (int a = degree; a >= 0; --a) {
            T plane = 0, plane_y = 0, plane_z = 0;
            #pragma unroll
            for (int b = degree-a; b >= 0; --b) {
                T row = 0, row_z = 0;
                #pragma unroll
                for (int c = degree-a-b; c >= 0; --c) {
                    const int k = a+b+c;
                    const int i = start + k*(k+1)*(k+2)/6 + (b+c)*(b+c+1)/2 + c;
                    row_z = row_z*z + row;
                    row = row*z + sed[i];
                }
                plane_y = plane_y*y + plane;
                plane_z = plane_z*y + row_z;
                plane = plane*y + row;
            }
            dx = dx*x + value;
            dy = dy*x + plane_y;
            dz = dz*x + plane_z;
            value = value*x + plane;
        }
        start += (degree+1)*(degree+2)*(degree+3)/6;
        // grad[R(r) A(u)] = R' A u + R/r (I - uu^T) grad_u A.
        const T scale = rv[mu*cap+j] * inv;
        const T radial = rd[mu*cap+j]*value - scale*(x*dx + y*dy + z*dz);
        gx += radial*x + scale*dx;
        gy += radial*y + scale*dy;
        gz += radial*z + scale*dz;
    }
}
