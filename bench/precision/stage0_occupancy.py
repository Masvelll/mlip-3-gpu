#!/usr/bin/env python3
"""Stage 0 of fp32_inference_plan.md: resident blocks per SM of the GPU block kernel with 8-byte and
4-byte values, from block_shmem_bytes (src/gpu/mtpr_cuda.cu) and the register counts of the current
build. No runs. Usage: stage0_occupancy.py [--md]

Shared variants keep the moments and the per-neighbor tables in shared memory; global variants keep
only the per-neighbor tables there. Blocks per SM = min(shared memory, registers, thread and block
limits of the SM); the kernel runs 128 threads per block (160 on sm_35, unbounded variants only).
Assumptions: the register counts of the FP64 build (logged by the paper campaign) also for FP32;
static shared memory of the kernel ignored; the neighbor counts below.
"""
import re, sys
from pathlib import Path
H = Path('/beegfs/home/pmaslov')
# name: (shared memory per SM, max per block, threads per SM, max blocks per SM), bytes
GPUS = {'H200 (sm_90)': (233472, 232448, 2048, 32), 'A100 (sm_80)': (167936, 166912, 2048, 32),
        'RTX 4500 Ada (sm_89)': (102400, 101376, 1536, 24), 'V100 (sm_70)': (98304, 98304, 2048, 32),
        'K40 (sm_35)': (49152, 49152, 2048, 16)}
# variant: (moments in shared memory, registers per thread); from the campaign logs of paper-2026-11
VARIANTS = {'shared': (True, 102), 'shared6': (True, 80), 'shared8': (True, 64),
            'global': (False, 96), 'global6': (False, 80), 'global8': (False, 64)}
T = H/'mlip2paper_bench/tavcrw/run'; R = H/'mlip2paper_bench/run'
# (label, potential, assumed largest neighborhood in the campaign cells)
CASES = [('Al L16', R/'al.mtp', 50), ('Mo L16', R/'mo.mtp', 40)] + \
        [(f'Ta-V-Cr-W L{l}', T/f'tav{l:02d}.mtp', 40) for l in (4, 8, 12, 16, 20, 24, 28)] + \
        [(f'Si-O L{l}', R/f'sio{l}.mtp', 50) for l in (18, 20, 22, 24, 26)] + \
        [('C/N L24', H/'diamond/mtp24CN/init_mymlp/fitted4_24_short.mtp', 100)]

def field(text, name):
    return int(re.search(name + r'\s*=\s*(\d+)', text).group(1))

def shmem(K, amc, cnt, value, moments):
    return value * ((4 + 2 * K) * cnt + (2 * amc if moments else 0) + 12) + 4 * 2 * cnt

def blocks(gpu, K, amc, cnt, value):
    """Best variant of each family: (blocks per SM, variant) for shared and for global."""
    sm, per_block, threads, maxb = GPUS[gpu]
    tpb = 160 if 'sm_35' in gpu else 128
    out = []
    for fam in ('shared', 'global'):
        best = (0, '-')
        for v, (moments, regs) in VARIANTS.items():
            if not v.startswith(fam) or (tpb != 128 and v != fam): continue
            b = shmem(K, amc, cnt, value, moments)
            if b > per_block: continue
            n = min(sm // b, 65536 // (regs * tpb), threads // tpb, maxb)
            if n > best[0]: best = (n, v)
        out.append(best)
    return out

rows = []
for label, pot, cnt in CASES:
    text = pot.read_text(errors='replace')[:20000]
    K, amc = field(text, 'radial_funcs_count'), field(text, 'alpha_moments_count')
    r = [label, cnt, amc, shmem(K, amc, cnt, 8, True) / 1024, shmem(K, amc, cnt, 4, True) / 1024]
    for gpu in GPUS:
        (s8, _), (g8, _) = blocks(gpu, K, amc, cnt, 8)
        (s4, _), (g4, _) = blocks(gpu, K, amc, cnt, 4)
        r.append(f'{s8}->{s4} / {g8}->{g4}')
    rows.append(r)
head = ['case', 'nbrs', 'moments', 'FP64 KB', 'FP32 KB'] + [g + ' sh / gl' for g in GPUS]
sep = ' | ' if '--md' in sys.argv else '  '
fmt = lambda r: sep.join(f'{x:.0f}' if isinstance(x, float) else str(x) for x in r)
print(fmt(head))
if '--md' in sys.argv: print(sep.join('---' for _ in head))
for r in rows: print(fmt(r))
