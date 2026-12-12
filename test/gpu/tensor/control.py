#!/usr/bin/env python3
"""Generate a test-only CUDA control with the same sparse tiles and ordinary FMAs."""
import argparse
from pathlib import Path


CONTRACT = """
    const int group = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = lane % 8, row = group*8 + col;
    const int s = first + blockIdx.y, o = A.off[s], N = 3*(A.off[s+1]-o);
    const int S = A.P.alpha_scalar_moments;
    if (row >= S) return;
    const V* weight = static_cast<const V*>(G.weight) + size_t(blockIdx.y)*G.nval;
    const V* der = static_cast<const V*>(G.der) + size_t(blockIdx.y)*A.P.aib_count*G.leading;
    V* out = A.jn + size_t(o-A.e_begin)*3*S;
    const int start = __ldg(G.offsets+group), stop = __ldg(G.offsets+group+1);
    for (int base = warp*32; base < N; base += jac_warps*32) {
        V acc[8] = {};
        #pragma unroll 4
        for (int j = start; j < stop; ++j) {
            const V b = __ldg(weight+8*j+col);
            const V* g = der + size_t(__ldg(G.basis+j))*G.leading;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int x = base + 4*u + lane/8;
                if (x < N) acc[u] += b*__ldg(g+x);
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int x = base + 4*u + lane/8;
            if (x < N) out[size_t(x)*S+row] = acc[u];
        }
    }
"""


def generate(src, dest, independent=False):
    code = (src/"mtpr_cuda_train.cu").read_text()
    jac = (src/"mtpr_cuda_jac.cuh").read_text()
    if jac.count("__global__ void jac_contract(") != 1 or code.count("Tensor Core derivatives (") != 1:
        raise ValueError("Check the training kernel and dispatch before updating the control")
    if independent:
        # Retain all architecture and precision guards, changing only
        # whether a CUDA or MMA linear solver implies angular MMA.
        flag = '(!tensor || std::strcmp(tensor, "1") == 0)'
        override = 'std::getenv("MLIP_BENCH_ANGULAR_MMA")'
        if code.count(flag) != 1:
            raise ValueError("Check the angular dispatch before making this control")
        code = code.replace(flag, f'({override} ? std::atoi({override}) != 0 : {flag})')
    else:
        a = jac.index("{", jac.index("__global__ void jac_contract(")) + 1
        b = jac.index("\n}", a)
        code = code.replace("Tensor Core derivatives (", "ordinary CUDA derivatives (")
        code = code.replace('"compensated TF32" : "FP64"', '"FP32" : "FP64"')
        jac = jac[:a]+CONTRACT+jac[b:]
    dest.mkdir(parents=True, exist_ok=True)
    for name, body in (("profile.cu", code), ("mtpr_cuda_jac.cuh", jac)):
        with (dest/name).open("x") as f:
            f.write(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu_source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--independent", action="store_true", help="Toggle angular MMA separately in the test binary")
    args = p.parse_args()
    generate(args.gpu_source, args.out, args.independent)
