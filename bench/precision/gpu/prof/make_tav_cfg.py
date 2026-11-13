#!/usr/bin/env python3
"""Ta-V-Cr-W bcc cell (a = 3.097 A, random species 0-3, displacements up to 0.05 A) as an MLIP cfg
for bench_gpu.   Usage: make_tav_cfg.py <n> <out.cfg>   (2 n^3 atoms)"""
import random, sys
n = int(sys.argv[1]); a = 3.097; rng = random.Random(20261113)
atoms = [((i+b)*a, (j+b)*a, (k+b)*a) for i in range(n) for j in range(n) for k in range(n) for b in (0.0, 0.5)]
L = n*a
out = ['BEGIN_CFG', ' Size', f'    {len(atoms)}', ' Supercell', f'    {L:.6f} 0 0', f'    0 {L:.6f} 0', f'    0 0 {L:.6f}',
       ' AtomData:  id type       cartes_x      cartes_y      cartes_z']
for i, p in enumerate(atoms):
    out.append(f'    {i+1} {rng.randrange(4)} ' + ' '.join(f'{x + rng.uniform(-0.05, 0.05):.8f}' for x in p))
out += ['END_CFG', '']
open(sys.argv[2], 'w').write('\n'.join(out))
