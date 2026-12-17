#!/usr/bin/env python3
"""Generate a test-only CUDA source file for the small radial contraction."""
from pathlib import Path
import argparse


def make(source, mode):
    begin=source.index("    for (int j = tid;",source.index("// ---- stage 0b:"))
    end=source.index("    for (int m = aib_count",begin)
    original=source[begin:end]
    if mode=='radmma':
        variant=r'''
#if __CUDA_ARCH__ >= 800
    if (sizeof(T)==sizeof(double) && C==1 && R==8 && K<=8) {
        const int row = (tid & 31) >> 2, t = tid & 3;
        const double b0 = row<K ? __ldg(coef + row*8 + t) : 0.;
        const double b1 = row<K ? __ldg(coef + row*8 + t+4) : 0.;
        MtprFlatPot q = P;
        q.R=8;
        for (int base=(tid>>5)*8; base<cnt; base+=nt/4) {
            const int j=base+row;
            double v[8], d[8];
            mtpr_flat_radial(q, j<cnt ? double(sd[j]) : P.rb_min, v, d);
            double a0=0., a1=0., d0=0., d1=0.;
            #pragma unroll
            for(int i=0;i<4;i++) {
                if(t==i) { a0=v[i]; a1=v[i+4]; d0=d[i]; d1=d[i+4]; }
            }
            double x=0., y=0., dx=0., dy=0.;
            #define RAD_MMA(a,b,s0,s1) asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+d"(s0), "+d"(s1) : "d"((a)*P.scaling), "d"(b))
            RAD_MMA(a0,b0,x,y);
            RAD_MMA(a1,b1,x,y);
            RAD_MMA(d0,b0,dx,dy);
            RAD_MMA(d1,b1,dx,dy);
            #undef RAD_MMA
            if (j<cnt && 2*t<K) { rv[2*t*cap+j]=x; rd[2*t*cap+j]=dx; }
            if (j<cnt && 2*t+1<K) { rv[(2*t+1)*cap+j]=y; rd[(2*t+1)*cap+j]=dy; }
        }
    } else
#endif
'''
    elif mode=='radloop':
        variant=r'''
    if (!TAB && C==1 && R==8 && K<=8) {
        MtprFlatPot q=P;
        q.R=8;
        for (int j=tid; j<cnt; j+=nt) {
            T v[8], d[8];
            bk_radial(q,sd[j],v,d);
            #pragma unroll
            for(int i=0;i<8;i++){v[i]*=(T)P.scaling;d[i]*=(T)P.scaling;}
            for (int mu=0;mu<K;mu++) {
                T x=T(0), dx=T(0);
                #pragma unroll
                for (int i=0;i<8;i++) {
                    const T c=__ldg(coef+mu*8+i);
                    x+=c*v[i]; dx+=c*d[i];
                }
                rv[mu*cap+j]=x; rd[mu*cap+j]=dx;
            }
        }
    } else
'''
    else:
        raise ValueError(mode)
    # In newer kernels the same loop also fills the angular tables.
    # Run that part for both variants using the original thread mapping.
    start = "        if (FAST) ipw[j]"
    if start in original:
        split = original.index(start)
        if "block_radial<8>" not in original[:split]:
            raise ValueError("Unrecognized angular table setup")
        original = (original[:split] + "    }\n"
                    "    for (int j = tid; j < cnt; j += nt) {\n" + original[split:])
    return source[:begin]+variant+original+source[end:]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Unmodified mtpr_cuda.cu (tested on d85341b)")
    p.add_argument("mode", choices=("radmma", "radloop"))
    p.add_argument("out", type=Path, help="New source file in a separate build tree")
    args = p.parse_args()
    generated = make(args.source.read_text(), args.mode)
    with args.out.open("x") as f:
        f.write(generated)
