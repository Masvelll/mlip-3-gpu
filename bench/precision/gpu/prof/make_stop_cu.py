#!/usr/bin/env python3
"""Stage profiling build of the block kernel: copies src/gpu/mtpr_cuda.cu with a run-time stop
(MLIP_GPU_STOP=<code>) that leaves mtpr_block_site early, so that the time of a stage is the difference
of two runs. Codes: 1 at entry (host work and launch only), 10 after stage 0 (geometry, radial
functions), 11 after stage 1 (basic moments), 12 after the forward chain, 125 after the site energy, 13
after the backward chain, 0 complete. A run-time test, so no later stage can be removed by the compiler.
The outputs of a stopped run are meaningless.   Usage: make_stop_cu.py <mtpr_cuda.cu> <out.cu>
"""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70])
    s = s.replace(a, b)
rep("    const float* coeffs_f = nullptr;        //!< FP32 kernels: the coefficients (MtprFlatPot::coeffs) as floats\n",
    "    const float* coeffs_f = nullptr;        //!< FP32 kernels: the coefficients (MtprFlatPot::coeffs) as floats\n"
    "    int stop = 0;                           //!< profiling: leave the site after this stage (MLIP_GPU_STOP)\n")
rep("    bool f32 = false;         // FP32 within the site: FP32 block variants and thread-per-site kernel\n",
    "    bool f32 = false;         // FP32 within the site: FP32 block variants and thread-per-site kernel\n"
    "    int  stop = 0;            // profiling (MLIP_GPU_STOP)\n")
rep("    const char* k = std::getenv(\"MLIP_GPU_KERNEL\");\n",
    "    if (const char* st = std::getenv(\"MLIP_GPU_STOP\")) P->stop = std::atoi(st);\n"
    "    const char* k = std::getenv(\"MLIP_GPU_KERNEL\");\n")
n = s.count("    B.coeffs_f = P->d_coeffs_f;\n")
assert n == 2, n
s = s.replace("    B.coeffs_f = P->d_coeffs_f;\n", "    B.coeffs_f = P->d_coeffs_f; B.stop = P->stop;\n")
rep("    const int tid = threadIdx.x;\n    const int nt  = blockDim.x;\n    const int off = B.off[s];\n",
    "    if (B.stop == 1) return;\n    const int tid = threadIdx.x;\n    const int nt  = blockDim.x;\n    const int off = B.off[s];\n")
rep("    if (tid < 12) red[tid] = 0.0;\n    __syncthreads();\n",
    "    if (tid < 12) red[tid] = 0.0;\n    __syncthreads();\n    if (B.stop == 10) return;\n")
rep("        mom[i] = m;\n    }\n    __syncthreads();\n",
    "        mom[i] = m;\n    }\n    __syncthreads();\n    if (B.stop == 11) return;\n")
rep("    if (tid == 0) {\n        double site_energy = 0.0;\n",
    "    if (B.stop == 12) return;\n    if (tid == 0) {\n        double site_energy = 0.0;\n")
rep("    if (CS.valid) {\n        for (int L = 0; L < CS.nlev_b; L++) {\n",
    "    if (B.stop == 125) return;\n    if (CS.valid) {\n        for (int L = 0; L < CS.nlev_b; L++) {\n")
rep("    // ---- stage 3: per-neighbor derivatives (jacobian recomputed, contracted with sed) ----\n",
    "    if (B.stop == 13) return;\n    // ---- stage 3: per-neighbor derivatives (jacobian recomputed, contracted with sed) ----\n")
open(sys.argv[2], 'w').write(s)
