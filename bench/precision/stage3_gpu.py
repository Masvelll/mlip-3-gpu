#!/usr/bin/env python3
"""Stage 3 on the GPU (fp32_inference_plan.md): NVE / NPT runs and relaxations of stage3.py with
pair_style mlip gpu=true, FP64 against precision=fp32, serial LAMMPS on one GPU.
Each case starts from the files of the CPU study (--start: its case directory with model.mtp and
equilibrated.data or initial.data), so the trajectories begin at the same FP64-equilibrated state.
Example: stage3_gpu.py --case cn --ensemble nve --start start/cn-nve --binary bin/lmp_serial_gpu_fp32b
Modes: 64 (FP64), 32 (precision=fp32), 64p (FP64 with a last-digit velocity perturbation; MD only).
Saved frames are re-evaluated with the FP64 GPU path, as stage3.py does with the FP64 CPU path.
"""
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path
import stage3
PAIR = {'64': 'gpu=true', '32': 'gpu=true precision=fp32', '64p': 'gpu=true'}
TEMP = {'al': 600, 'si': 1500, 'tav28': 2000, 'cn': 2800}

def common(read, mode):
    text = stage3.common(read)
    assert text.count('load_from=model.mtp') == 1
    return text.replace('load_from=model.mtp', 'load_from=model.mtp ' + PAIR[mode])

def run(d, name, body, args):
    (d/(name+'.in')).write_text(body)
    print('RUN', d.name, name, flush=True)
    with (d/(name+'.out')).open('w') as f:
        subprocess.run([str(args.binary), '-in', name+'.in', '-log', name+'.log'], cwd=d, stdout=f,
                       stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
    log = (d/(name+'.log')).read_text()
    if 'ERROR' in log or 'nan' in log.lower(): raise RuntimeError('Invalid output: '+name)

def md(d, case, args):
    T = TEMP[case]
    for mode in ['64', '32', '64p']:
        text = common('read_data equilibrated.data', mode)+'reset_timestep 0\n'
        if mode == '64p': text += 'group pert id 1\nvelocity pert set 1e-10 0 0 sum yes units box\n'
        text += stage3.dump(mode+'.dump', args.dump_every)
        if args.ensemble == 'npt': text += f'fix int all npt temp {T} {T} 0.1 iso 0 0 1.0\n'
        else: text += 'fix int all nve\n'
        text += f'run {args.steps}\n'
        run(d, mode, text, args)
        text = common('read_data equilibrated.data', '64')+stage3.dump(mode+'-fp64.dump', args.dump_every) + \
               f'thermo {args.dump_every}\nrerun {mode}.dump dump x y z vx vy vz box yes\n'
        run(d, mode+'-fp64', text, args)

def relax(d, args):
    for mode in ['64', '32']:
        for method in ['fire', 'quadratic', 'backtrack']:
            text = common('read_data initial.data', mode)+f'min_style {"fire" if method=="fire" else "cg"}\nmin_modify norm max\n'
            if method != 'fire': text += f'min_modify line {method}\n'
            for tol in ['0.001', '0.0001']:
                tag = f'{mode}-{method}-{tol}'
                text += f'minimize 0 {tol} {args.miniter} {args.miniter*5}\nwrite_data {tag}.data nocoeff\n'
            run(d, mode+'-'+method, text, args)
            for tol in ['0.001', '0.0001']:
                tag = f'{mode}-{method}-{tol}'
                run(d, tag+'-fp64', common(f'read_data {tag}.data', '64')+'run 0\n', args)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=list(stage3.MODELS), required=True)
    p.add_argument('--ensemble', choices=['nve', 'npt', 'relax'], default='nve')
    p.add_argument('--start', type=Path, required=True); p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('.')); p.add_argument('--tag', default='gpu')
    p.add_argument('--steps', type=int, default=50000); p.add_argument('--dump-every', type=int, default=1000)
    p.add_argument('--miniter', type=int, default=20000); p.add_argument('--timeout', type=float, default=7200)
    args = p.parse_args(); args.binary = args.binary.resolve()
    d = args.out/args.tag/(args.case+'-'+args.ensemble)
    d.mkdir(parents=True, exist_ok=False)
    start = 'initial.data' if args.ensemble == 'relax' else 'equilibrated.data'
    for f in ['model.mtp', start]: shutil.copyfile(args.start/f, d/f)
    manifest = {k: str(v) for k, v in vars(args).items()}
    manifest.update(model_sha256=hashlib.sha256((d/'model.mtp').read_bytes()).hexdigest(),
                    start_sha256=hashlib.sha256((d/start).read_bytes()).hexdigest(),
                    executable_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                    slurm_job=os.environ.get('SLURM_JOB_ID'))
    (d/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if args.ensemble == 'relax': relax(d, args)
    else: md(d, args.case, args)
    (d/'COMPLETE').write_text('All LAMMPS commands succeeded; use analyze_stage3_gpu.py for the results.\n')

if __name__ == '__main__': main()
