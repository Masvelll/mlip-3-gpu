#!/usr/bin/env python3
"""Results of stage3_gpu.py runs (the functions of analyze_stage3.py, modes 64 / 32 / 64p).
Usage: analyze_stage3_gpu.py <tag directory>      Writes <tag directory>/analysis.json and prints a summary.
MD: drift = least-squares slope of the total energy, meV/atom/ns, with the potential energy
re-evaluated in FP64 on the saved frames; block slopes show its variability. Relaxations: the largest
per-atom force norm of each endpoint re-evaluated in FP64.
"""
import json, math, re, statistics, sys
from pathlib import Path
import analyze_stage3 as A

def md(d):
    out = {}
    for mode in ['64', '32', '64p']:
        orig = A.thermo(d/(mode+'.log')); ref = A.thermo(d/(mode+'-fp64.log'))
        bystep = {r['Step']: r for r in orig}; delta = []; press = []
        for r in ref:
            a = bystep[r['Step']]
            if abs(a['KinEng']-r['KinEng']) > 1e-8*max(1, abs(a['KinEng'])): raise ValueError('Rerun kinetic energy mismatch')
            delta.append((a['PotEng']-r['PotEng'])/r['Atoms']*1000); press.append(a['Press']-r['Press'])
        v = dict(reported=A.energy_stats(orig), fp64_on_same_trajectory=A.energy_stats(ref),
                 energy_error_max_meV_atom=max(map(abs, delta)),
                 energy_error_rms_meV_atom=math.sqrt(statistics.mean(x*x for x in delta)),
                 pressure_error_rms_bar=math.sqrt(statistics.mean(x*x for x in press)))
        v.update(A.force_errors(d/(mode+'-fp64.dump'), d/(mode+'.dump')))
        if d.name.endswith('-nve'):
            sep = A.divergence(d/'64.dump', d/(mode+'.dump'))
            v['first_rms_separation_above_0.1_A_ps'] = next((s*.001 for s, r in sep if r > .1), None)
        m = re.search(r'Loop time of (\S+) on', (d/(mode+'.log')).read_text()); v['loop_s'] = float(m.group(1))
        out[mode] = v
    return out

def relax(d):
    out = {}
    for mode in ['64', '32']:
        for method in ['fire', 'quadratic', 'backtrack']:
            text = (d/(mode+'-'+method+'.log')).read_text()
            stops = re.findall(r'Stopping criterion = (.*)', text)
            iters = re.findall(r'Iterations, force evaluations = (\d+) (\d+)', text)
            for j, tol in enumerate(['0.001', '0.0001']):
                r = A.thermo(d/f'{mode}-{method}-{tol}-fp64.log')[-1]
                b = A.thermo(d/f'64-{method}-{tol}-fp64.log')[-1]
                out[f'{mode}-{method}-{tol}'] = dict(stopping_reason=stops[j], iterations=int(iters[j][0]),
                    evaluations=int(iters[j][1]), fp64_fmax_eV_A=r['c_fm'], reaches_requested_fmax=r['c_fm'] <= float(tol),
                    fp64_delta_energy_meV_atom=(r['PotEng']-b['PotEng'])/r['Atoms']*1000)
    return out

def main():
    root = Path(sys.argv[1]); out = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d/'manifest.json').exists(): continue
        if not (d/'COMPLETE').exists(): out[d.name] = {'status': 'incomplete'}; continue
        out[d.name] = {'status': 'complete', 'results': relax(d) if d.name.endswith('-relax') else md(d)}
    (root/'analysis.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    for case, res in out.items():
        print(case, res['status'])
        for mode, r in res.get('results', {}).items():
            if 'reported' in r:
                f = r['fp64_on_same_trajectory']; rep = r['reported']
                print(f"  {mode:4s} drift {f['drift_meV_atom_ns']:+.3f} meV/atom/ns blocks {[round(x, 2) for x in f['block_drifts_meV_atom_ns']]}"
                      f" | reported drift {rep['drift_meV_atom_ns']:+.3f} std {rep['detrended_std_meV_atom']:.4f} meV/atom T {rep['mean_temp_K']:.0f} K"
                      f" | E err max {r['energy_error_max_meV_atom']:.1e} meV/atom, F err rms {r['force_rms_eV_A']:.1e} max {r['force_max_eV_A']:.1e} eV/A,"
                      f" P err rms {r['pressure_error_rms_bar']:.2g} bar | >0.1 A at {r.get('first_rms_separation_above_0.1_A_ps')} ps | {r['loop_s']:.0f} s")
            else:
                print(f"  {mode:22s} fmax {r['fp64_fmax_eV_A']:.3e} eV/A  iterations {r['iterations']:4d}  evaluations {r['evaluations']:4d}"
                      f"  dE {r['fp64_delta_energy_meV_atom']:+.2e} meV/atom  {r['stopping_reason']}")

if __name__ == '__main__': main()
