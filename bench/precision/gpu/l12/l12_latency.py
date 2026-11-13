#!/usr/bin/env python3
"""Carbon L12, 999 / 990 atoms, precision=fp32 on one GPU: where the kernel's time goes when the cell
does not fill the GPU, and which existing switches change it.
  profile: static atoms (no integrator, so every step is a force call on the same list, reused on the
           device), kernel with the run-time stop (MLIP_GPU_STOP, lmp_serial_gpu_fp32stop); the time of
           a stage is the difference of two runs. Stopped runs return meaningless energies and forces.
  sweep:   the MD benchmark of diamond_l12_rtx_20261113 (1000 warm-up + 3 x 5000 timed steps) with the
           frozen executable, one switch changed at a time.
  tab:     the same MD benchmark for the stage-1 power-table variants: --exe (new) against --oldexe.
  check:   forces and energy of the static snapshot: FP64, FP32 without and with tables, and with
           tables too small for the neighborhoods (MLIP_GPU_TAB_CAP), against FP64.
Usage: l12_latency.py --base <diamond_l12_rtx_20261113> --snap <dir with cpu_<atoms>.data> --stopexe <lmp>
       --exe <lmp> --out <dir> [--part profile|sweep|both]
"""
import argparse, json, os, re, subprocess, statistics
from pathlib import Path

def run(exe, folder, text, env):
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'input.in').write_text(text)
    e = {k: v for k, v in os.environ.items() if not k.startswith('MLIP_')}
    e.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MLIP_GPU_LIST_REUSE='1'); e.update(env)
    with (folder/'screen').open('w') as out:
        subprocess.run([str(exe), '-in', 'input.in', '-log', 'log.lammps'], cwd=str(folder), env=e,
                       stdout=out, stderr=subprocess.STDOUT, check=True, timeout=300)
    s = (folder/'screen').read_text()
    if 'using the CPU' in s or ':GPU0/' not in s: raise RuntimeError('no GPU: '+str(folder))
    loops = re.findall(r'Loop time of ([\d.eE+-]+) on .*? for (\d+) steps with (\d+) atoms', s)
    kern = re.findall(r'mtpr_cuda: block kernel (\w+) (?:chosen|for calls too small)', s)
    line = re.search(r'mtpr_cuda: block kernel [^\n]*', s)
    return loops, kern, (line.group(0) if line else ''), s

STATIC = '''units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on
read_data {data}
mass 1 12.011
pair_style mlip load_from={model} gpu=true precision=fp32
pair_coeff * *
neighbor 2 bin
neigh_modify every 1 delay 0 check yes one 20000 page 200000
thermo_style custom step atoms
thermo 100000
run 500
run 3000
'''

def profile(a):
    stops = [(1, 'entry'), (10, 'stage0'), (11, 'stage1'), (12, 'chain_fw'), (125, 'energy'), (13, 'chain_bw'), (0, 'full')]
    print('##### profile: us per force call (static atoms), stopped after the stage', flush=True)
    print('%-5s %-10s %-6s ' % ('atoms', 'variant', 'chunks') + ' '.join('%9s' % n for _, n in stops) + ' | kernel line', flush=True)
    rec = []
    for atoms in (999, 990):
        text = STATIC.format(data=a.snap/('cpu_%d.data' % atoms), model=a.base/'recommended/model.mtp')
        for variant in a.variants.split(','):
            for chunks in (1, 8):
                row = []; line = ''
                for stop, name in stops:
                    f = a.out/('profile/%d_%s_c%d_s%d' % (atoms, variant, chunks, stop))
                    loops, _, line, _ = run(a.stopexe, f, text, dict(MLIP_GPU_VARIANT=variant, MLIP_GPU_CHUNKS=str(chunks), MLIP_GPU_STOP=str(stop)))
                    assert [int(x[1]) for x in loops] == [500, 3000], loops
                    row.append(1e6*float(loops[1][0])/3000)
                rec.append(dict(atoms=atoms, variant=variant, chunks=chunks, us=dict(zip([n for _, n in stops], row))))
                print('%-5d %-10s %-6d ' % (atoms, variant, chunks) + ' '.join('%9.1f' % x for x in row) + ' | ' +
                      re.sub(r'.*block kernel forced: \w+ ', '', line).split(';')[0], flush=True)
    (a.out/'profile.json').write_text(json.dumps(rec, indent=1)+'\n')

def sweep(a):
    C1 = dict(MLIP_GPU_CHUNKS='1')
    cfgs = [('default', {}), ('chunks1', C1)]
    cfgs += [('c1_'+v, dict(C1, MLIP_GPU_VARIANT=v)) for v in ('sharedf', 'shared8f', 'shared12f', 'shared16f', 'globalf', 'global12f')]
    cfgs += [('c1_tpb%d' % t, dict(C1, MLIP_GPU_TPB=str(t))) for t in (32, 64, 96, 160, 192)]
    cfgs += [('c8_tpb64', dict(MLIP_GPU_TPB='64')), ('c1_split3off', dict(C1, MLIP_GPU_SPLIT3='0')), ('c1_sort1', dict(C1, MLIP_GPU_CHAIN_SORT='1'))]
    res = {}
    print('##### sweep: MD, ms per step', flush=True)
    for rep in (1, 2):
        for label, env in (cfgs if rep == 1 else cfgs[::-1]):
            for atoms in (999, 990):
                text = (a.base/('recommended/%d/input.in' % atoms)).read_text()
                text = text.replace('read_data structure.data', 'read_data '+str(a.base/('recommended/%d/structure.data' % atoms)))
                text = text.replace('load_from=../model.mtp', 'load_from='+str(a.base/'recommended/model.mtp'))
                assert text.count('gpu=true') == 1
                text = text.replace('gpu=true', 'gpu=true precision=fp32')
                try:
                    loops, kern, _, s = run(a.exe, a.out/('sweep/%d_%s_r%d' % (atoms, label, rep)), text, env)
                    assert [int(x[1]) for x in loops] == [1000, 5000, 5000, 5000] and 'BOUNDED_MD_COMPLETE' in s, loops
                    ms = 1000*sum(float(x[0]) for x in loops[1:])/15000
                except Exception as e:
                    print('FAILED', atoms, label, rep, str(e)[:150], flush=True); continue
                res.setdefault((atoms, label), []).append(ms)
                print('RESULT atoms=%d cfg=%s rep=%d ms_step=%.5f kernel=%s' % (atoms, label, rep, ms, ','.join(sorted(set(kern))) or 'forced'), flush=True)
    print('##### summary: mean ms per step (range), ns/day at 1 fs, gain over default', flush=True)
    for atoms in (999, 990):
        base = statistics.mean(res[(atoms, 'default')])
        for label, _ in cfgs:
            v = res.get((atoms, label))
            if not v: continue
            m = statistics.mean(v)
            print('SUMMARY atoms=%d %-14s %.4f (%.4f-%.4f) ms  %7.1f ns/day  %+.1f %%' % (atoms, label, m, min(v), max(v), 86.4/m, 100*(base/m-1)), flush=True)
    (a.out/'sweep.json').write_text(json.dumps({'%d %s' % k: v for k, v in res.items()}, indent=1)+'\n')

def md_runs(a, cfgs, tag):
    res = {}
    for rep in (1, 2):
        for label, exe, env in (cfgs if rep == 1 else cfgs[::-1]):
            for atoms in (999, 990):
                text = (a.base/('recommended/%d/input.in' % atoms)).read_text()
                text = text.replace('read_data structure.data', 'read_data '+str(a.base/('recommended/%d/structure.data' % atoms)))
                text = text.replace('load_from=../model.mtp', 'load_from='+str(a.base/'recommended/model.mtp'))
                assert text.count('gpu=true') == 1
                text = text.replace('gpu=true', 'gpu=true precision=fp32')
                try:
                    loops, kern, _, s = run(exe, a.out/('%s/%d_%s_r%d' % (tag, atoms, label, rep)), text, env)
                    assert [int(x[1]) for x in loops] == [1000, 5000, 5000, 5000] and 'BOUNDED_MD_COMPLETE' in s, loops
                    ms = 1000*sum(float(x[0]) for x in loops[1:])/15000
                except Exception as e:
                    print('FAILED', atoms, label, rep, str(e)[:150], flush=True); continue
                res.setdefault((atoms, label), []).append(ms)
                print('RESULT atoms=%d cfg=%s rep=%d ms_step=%.5f kernel=%s' % (atoms, label, rep, ms, ','.join(sorted(set(kern))) or 'forced'), flush=True)
    print('##### summary: mean ms per step (range), ns/day at 1 fs, gain over %s' % cfgs[0][0], flush=True)
    for atoms in (999, 990):
        base = statistics.mean(res[(atoms, cfgs[0][0])])
        for label, _, _ in cfgs:
            v = res.get((atoms, label))
            if not v: continue
            m = statistics.mean(v)
            print('SUMMARY atoms=%d %-16s %.4f (%.4f-%.4f) ms  %7.1f ns/day  %+.1f %%' % (atoms, label, m, min(v), max(v), 86.4/m, 100*(base/m-1)), flush=True)
    (a.out/(tag+'.json')).write_text(json.dumps({'%d %s' % k: v for k, v in res.items()}, indent=1)+'\n')

def tab(a):
    C1 = dict(MLIP_GPU_CHUNKS='1')
    cfgs = [('old_default', a.oldexe, {}), ('old_chunks1', a.oldexe, C1), ('new_default', a.exe, {}), ('new_chunks1', a.exe, C1)]
    cfgs += [('new_c1_'+v, a.exe, dict(C1, MLIP_GPU_VARIANT=v)) for v in ('shared8f', 'sharedtf', 'shared8tf', 'shared12tf', 'shared16tf')]
    cfgs += [('new_c8_shared8tf', a.exe, dict(MLIP_GPU_VARIANT='shared8tf'))]
    print('##### tab: MD, ms per step', flush=True)
    md_runs(a, cfgs, 'tab')

def check(a):
    print('##### check: static snapshot, differences from FP64 (GPU)', flush=True)
    for atoms in (999, 990):
        out = {}
        for label, prec, env in (('fp64', 'fp64', {}), ('shared8f', 'fp32', dict(MLIP_GPU_VARIANT='shared8f')),
                                 ('shared8tf', 'fp32', dict(MLIP_GPU_VARIANT='shared8tf')),
                                 ('shared8tf_cap60', 'fp32', dict(MLIP_GPU_VARIANT='shared8tf', MLIP_GPU_TAB_CAP='60')),
                                 ('auto', 'fp32', {})):
            f = a.out/('check/%d_%s' % (atoms, label))
            text = STATIC.format(data=a.snap/('cpu_%d.data' % atoms), model=a.base/'recommended/model.mtp')
            text = text.replace('precision=fp32', 'precision='+prec).replace('thermo_style custom step atoms', 'thermo_style custom step atoms pe press')
            text = text.replace('thermo 100000\nrun 500\nrun 3000\n', 'thermo_modify format float %.17g\nrun 3\n'
                                'write_dump all custom f.dump id fx fy fz modify sort id format float %.17g\nprint "PE $(pe:%.17g) $(press:%.17g)"\n')
            _, _, _, s = run(a.exe, f, text, env)
            pe, pr = map(float, re.search(r'^PE (\S+) (\S+)', s, re.M).groups())
            rows = [list(map(float, l.split()[1:])) for l in (f/'f.dump').read_text().splitlines()[9:]]
            out[label] = (pe, pr, rows)
        pe0, pr0, f0 = out['fp64']
        for label, (pe, pr, rows) in out.items():
            if label == 'fp64': continue
            df = max(abs(x-y) for r, r0 in zip(rows, f0) for x, y in zip(r, r0))
            print('CHECK atoms=%d %-16s dE %.3e meV/atom  max dF %.3e eV/A  dP %.3f bar' % (atoms, label, 1000*abs(pe-pe0)/atoms, df, abs(pr-pr0)), flush=True)

p = argparse.ArgumentParser(description=__doc__)
for n in ('base', 'snap', 'stopexe', 'exe', 'out'): p.add_argument('--'+n, type=Path, required=True)
p.add_argument('--oldexe', type=Path)
p.add_argument('--part', default='both'); p.add_argument('--variants', default='shared8f,sharedf,shared12f')
a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
if a.part in ('profile', 'both'): profile(a)
if a.part in ('sweep', 'both'): sweep(a)
for part in a.part.split(','):
    if part == 'check': check(a)
    if part == 'tab': tab(a)
    if part == 'profile' and a.part != 'profile': profile(a)
print('L12_LATENCY_DONE', flush=True)
