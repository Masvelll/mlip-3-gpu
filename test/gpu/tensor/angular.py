#!/usr/bin/env python3
"""Generate the test-only angular contraction variants for sm_80 and sm_89."""

import argparse
from pathlib import Path


# Each A fragment holds the high and residual parts of the same eight
# rows. The pair of instructions accumulates all four products, adding
# the first and second sets of eight outputs at the end of the sum.
TF32 = r'''
__device__ __forceinline__ unsigned round_tf(float x)
{
    unsigned v=0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(v) : "f"(x));
#endif
    return v;
}
__device__ __forceinline__ void tf_prod(unsigned x, unsigned y, unsigned a, float* d)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(x), "r"(y), "r"(a));
#endif
}
__device__ __forceinline__ void angular_mma(float a, float b, float* d)
{
    unsigned ah=round_tf(a), bh=round_tf(b);
    unsigned al=round_tf(a-__uint_as_float(ah)), bl=round_tf(b-__uint_as_float(bh));
    tf_prod(ah,al,bh,d);
    tf_prod(al,ah,bl,d);
}
'''


INFERENCE = r'''template<class T>
__device__ __forceinline__ void mom_mma(int cnt, int MP, int cap, int stride, const int* tiles, const T* rv, const T* cxw, const T* cyw, const T* czw, T* mom){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane=threadIdx.x%32, nw=blockDim.x/32;
    const int count=__ldg(tiles);
    for(int q=threadIdx.x/32;q<count;q+=nw) {
        const int* tile=tiles+1+q*72;
        const unsigned op=__ldg(tile+lane/4);
        const int mu=op&255, y=(op>>8)&255, z=(op>>16)&255;
        const int x=min(MP-1,int(op>>24)+lane/4);
        const int t0=__ldg(tile+8+lane*2),t1=__ldg(tile+9+lane*2);
        const T* X=cxw+x*stride;
        const T* Y=cyw+y*stride;
        const T* Z=czw+z*stride;
        const T* F=rv+mu*cap;
        double d[2]={};
        #pragma unroll 4
        for (int k=0;k<cnt;k+=4) {
            const int j=min(cnt-1,k+lane%4);
            const double a=X[j];
            const double b=k+lane%4<cnt?F[j]*(Y[j]*Z[j]):0.;
            asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                "{%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
        }
        if(t0>=0)mom[t0]=d[0];
        if(t1>=0)mom[t1]=d[1];
    }
#endif
}

'''


LANE = r'''            #pragma unroll
            for(int i=0;i<4;i++){
                double ax=__shfl_sync(0xffffffff,a,i,4);
                d[0]+=ax*__shfl_sync(0xffffffff,b,(lane%4)*8+i);
                d[1]+=ax*__shfl_sync(0xffffffff,b,(lane%4)*8+i+4);
            }
'''

MODES = ("train-tf32", "infer-fp64", "infer-lane", "infer-tf32")


def training(source):
    start = source.index("template <bool DER, class V>\n__device__ inline void angular_tiles")
    end = source.index("//! Basic moments of a site", start)
    body = source[start:end].replace("double d[2]", "V d[4]")
    body = body.replace("const double", "const V").replace(" : 0.;", " : V(0);")
    body = body.replace("sums[i] = d[0];", "sums[i] = d[0]+d[2];")
    body = body.replace("sums[j] = d[1];", "sums[j] = d[1]+d[3];")
    code = source[:start] + TF32 + body + source[end:]
    flag = "bool mma = T->horner && !fp32 && T->cc_major == 8 && minor == 0 &&"
    if code.count(flag) != 1 or code.count("FAST && sizeof(V) == 8 && A.tiles") != 2:
        raise ValueError("Check the training dispatch before updating this prototype")
    code = code.replace(flag, "bool mma = T->horner && T->cc_major == 8 &&")
    code = code.replace("FAST && sizeof(V) == 8 && A.tiles", "FAST && A.tiles")
    return code.replace("FP64 MMA moments", "compensated MMA moments")


def inference(source, chain, mode):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Check the inference source before updating this prototype")
        source = source.replace(old, new)

    if mode not in MODES[1:] or chain.count("    MtprTrace trace;") != 1:
        raise ValueError(mode)
    chain = chain.replace("    MtprTrace trace;", "    MtprTrace trace;\n    const int* tiles=nullptr;")
    if "struct ChainUpload" in source:
        # A sorted schedule can be bound after setup. Carry the offset
        # along with the host data until the device pointer is available.
        replace('    size_t poly_offset = 0, trace_offset = 0;',
                '    size_t poly_offset = 0, trace_offset = 0, tile_offset = 0;')
        replace('            if (trace) upload.trace_offset',
                '            if (horner) upload.tile_offset = plan.append_tiles(cbuf);\n'
                '            if (trace) upload.trace_offset')
        replace('    if (c.trace.levels) c.trace.ids',
                '    if (tile_offset) c.tiles = device + tile_offset;\n'
                '    if (c.trace.levels) c.trace.ids')
    else:
        replace('            int*& d = extra ?', '''            const size_t ang = horner ? plan.append_tiles(cbuf) : 0;
            int*& d = extra ?''')
        replace('            if (c.trace.levels) c.trace.ids', '''            if (horner) c.tiles = d+ang;
            if (c.trace.levels) c.trace.ids''')

    code = INFERENCE
    if mode != "infer-fp64":
        a = code.index("            asm(")
        b = code.index("        }\n        if(t0>=0)")
        if mode == "infer-lane":
            code = code[:a] + LANE + code[b:]
        else:
            code = code[:a] + "            angular_mma(a,b,d);\n" + code[b:]
            code = code.replace("double d[2]", "float d[4]").replace("const double ", "const float ")
            code = code.replace("]):0.;", "]):0.f;").replace("mom[t0]=d[0]", "mom[t0]=d[0]+d[2]")
            code = TF32 + code.replace("mom[t1]=d[1]", "mom[t1]=d[1]+d[3]")

    marker = "// A warp reads one column of 32 products"
    replace(marker, code + marker)
    # Insert ahead of the complete direct-moment dispatch. The branch
    # also supports sources with a canonical one-pass path before the loop.
    direct = '    if (BasicK && !ids && !tab) {'
    if direct not in source:
        direct = '    for (int u = tid; u < direct; u += nt) {'
    replace(direct, '''    const bool mma = FAST && sizeof(T)==8 && CS.tiles && tab;
    if(mma) mom_mma(cnt,MP,cap,tcap,CS.tiles,rv,cxw,cyw,czw,mom);
    else ''' + direct.lstrip())
    if mode == "infer-tf32":
        replace('sizeof(T)==8 && CS.tiles', 'sizeof(T)==4 && CS.tiles')
    replace('    if (FAST) mtpr_take_traces(CS.trace, mom);',
            '    if (FAST && !mma) mtpr_take_traces(CS.trace, mom);')
    return source, chain


def generate(src, mode, dest):
    if mode == "train-tf32":
        files = {"profile.cu": training((src/"mtpr_cuda_train.cu").read_text()),
                 "mtpr_cuda_jac.cuh": (src/"mtpr_cuda_jac.cuh").read_text()}
    else:
        code, chain = inference((src/"mtpr_cuda.cu").read_text(), (src/"mtpr_chain.h").read_text(), mode)
        files = {"mtpr_cuda.cu": code, "mtpr_chain.h": chain}
    dest.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        with (dest/name).open("x") as f:
            f.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_source", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate(args.gpu_source, args.mode, args.out)
