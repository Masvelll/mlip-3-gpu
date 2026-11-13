#!/usr/bin/env python3
"""Reproducible local CPU precision study; launch under a single-node Slurm allocation.
Example: stage3.py --case cn --ranks 32 --steps 50000 --equil 5000
No performance conclusions about GPU kernels should be drawn from these CPU timings.
"""
import argparse, hashlib, json, math, os, random, shutil, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HOME=Path('/beegfs/home/pmaslov')
MODELS={'al':HOME/'mlip2paper_bench/run/al.mtp', 'si':HOME/'mlip2paper_bench/run/sio26.mtp',
        'tav28':HOME/'mlip2paper_bench/tavcrw/run/tav28.mtp', 'tav24':HOME/'mlip2paper_bench/tavcrw/run/tav24.mtp',
        'cn':HOME/'diamond/mtp24CN/init_mymlp/fitted4_24_short.mtp'}
FCC=[(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0)]
DIAMOND=FCC+[tuple(x+.25 for x in p) for p in FCC]

def data(path, case, defect=False):
    rng=random.Random(471183)
    if case=='al': n,a,basis,masses=5,4.05,FCC,[26.9815385]
    elif case=='si': n,a,basis,masses=4,5.43,DIAMOND,[28.085,15.999]
    elif case=='cn': n,a,basis,masses=5,3.567,DIAMOND,[12.011,14.007]
    else: n,a,basis,masses=(4 if defect else 10),3.10,[(0,0,0),(.5,.5,.5)],[180.94788,50.9415,51.9961,183.84]
    atoms=[(1,tuple((q+d)*a for q,d in zip((i,j,k),b))) for i in range(n) for j in range(n) for k in range(n) for b in basis]
    if case.startswith('tav'):
        types=[i%4+1 for i in range(len(atoms))];rng.shuffle(types)
        atoms=[(t,p) for t,(_,p) in zip(types,atoms)]
        if defect: atoms.pop(len(atoms)//2)
    if case=='cn': atoms.append((2,((n//2+.5)*a,)*3))
    # Break exact symmetry identically for all precision modes in relaxation tests.
    if defect: atoms=[(t,tuple((x+rng.uniform(-.01,.01))%(n*a) for x in p)) for t,p in atoms]
    s=['Stage 3 deterministic '+case,'',f'{len(atoms)} atoms',f'{len(masses)} atom types','']
    s += [f'0 {n*a:.17g} {ax}lo {ax}hi' for ax in 'xyz']
    s += ['', 'Masses','']+[f'{i+1} {m}' for i,m in enumerate(masses)]+['','Atoms # atomic','']
    s += [f'{i+1} {t} '+ ' '.join(f'{x:.17g}' for x in p) for i,(t,p) in enumerate(atoms)]
    path.write_text('\n'.join(s)+'\n');return len(atoms)

def common(read):
    return f'''units metal
atom_style atomic
boundary p p p
{read}
pair_style mlip load_from=model.mtp
pair_coeff * *
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
atom_modify sort 0 0.0
timestep 0.001
variable fm atom sqrt(fx*fx+fy*fy+fz*fz)
compute fm all reduce max v_fm
thermo 100
thermo_style custom step time atoms temp pe ke etotal press vol c_fm
thermo_modify format float %.17g flush yes lost error
'''

def dump(name, every=1000):
    return f'''dump tr all custom {every} {name} id type x y z vx vy vz fx fy fz
dump_modify tr sort id format float %.17g
'''

def run(d, name, body, mode, args):
    (d/(name+'.in')).write_text(body)
    env=os.environ.copy();env['MLIP_FLAT_PREC']=mode;env['I_MPI_FABRICS']='shm';env['OMP_NUM_THREADS']='1'
    cmd=['mpirun','-bootstrap','fork','-n',str(args.ranks),str(args.binary),'-in',name+'.in','-log',name+'.log']
    print('RUN',d.name,name,mode,flush=True)
    with (d/(name+'.out')).open('w') as f:subprocess.run(cmd,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    log=(d/(name+'.log')).read_text()
    if 'ERROR' in log or 'nan' in log.lower(): raise RuntimeError('Invalid output: '+name)

def md(d,case,args):
    T={'al':600,'si':1500,'tav28':2000,'cn':2800}[case]
    # Same FP64 relaxed, equilibrated coordinates AND velocities for every precision.
    prep=common('read_data initial.data')+f'''min_style fire
min_modify norm max
minimize 0 0.001 5000 10000
reset_timestep 0
velocity all create {T} 931775 mom yes rot no dist gaussian
fix eq all nvt temp {T} {T} 0.1
run {args.equil}
unfix eq
write_data equilibrated.data nocoeff
'''
    run(d,'equilibrate',prep,'64',args)
    modes=['64','32','p32e','m2','64p']
    for mode in modes:
        text=common('read_data equilibrated.data')+'reset_timestep 0\n'
        if mode=='64p':text+='group pert id 1\nvelocity pert set 1e-10 0 0 sum yes units box\n'
        text+=dump(mode+'.dump',args.dump_every)
        if args.ensemble=='npt':text+=f'fix int all npt temp {T} {T} 0.1 iso 0 0 1.0\n'
        else:text+='fix int all nve\n'
        text+=f'run {args.steps}\n'
        run(d,mode,text,'64' if mode=='64p' else mode,args)
        # Rerun with original velocities: kinetic energy is evaluated on the same state.
        text=common('read_data equilibrated.data')+dump(mode+'-fp64.dump',args.dump_every)+f'thermo {args.dump_every}\nrerun {mode}.dump dump x y z vx vy vz box yes\n'
        run(d,mode+'-fp64',text,'64',args)

def relax(d,args):
    for mode in ['64','32','p32e','m2']:
        for method in ['fire','quadratic','backtrack']:
            text=common('read_data initial.data')+f'min_style {"fire" if method=="fire" else "cg"}\nmin_modify norm max\n'
            if method!='fire':text+=f'min_modify line {method}\n'
            for tol in ['0.001','0.0001']:
                tag=f'{mode}-{method}-{tol}'
                # Continue each method from its own looser-tolerance result.
                text+=f'minimize 0 {tol} {args.miniter} {args.miniter*5}\nwrite_data {tag}.data nocoeff\n'
            run(d,mode+'-'+method,text,mode,args)
            for tol in ['0.001','0.0001']:
                tag=f'{mode}-{method}-{tol}'
                run(d,tag+'-fp64',common(f'read_data {tag}.data')+'run 0\n','64',args)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=list(MODELS),required=True);p.add_argument('--ensemble',choices=['nve','npt','relax'],default='nve')
    p.add_argument('--ranks',type=int,default=32);p.add_argument('--steps',type=int,default=50000);p.add_argument('--equil',type=int,default=5000)
    p.add_argument('--miniter',type=int,default=20000);p.add_argument('--dump-every',type=int,default=1000)
    p.add_argument('--model',type=Path,help='Override the model; its path and SHA256 are recorded')
    p.add_argument('--tag',default='full');p.add_argument('--binary',type=Path,default=ROOT/'stage3/build/bin/lmp_stage3')
    args=p.parse_args();args.binary=args.binary.resolve()
    model=(args.model or MODELS[args.case]).resolve()
    d=ROOT/'stage3'/args.tag/(args.case+'-'+args.ensemble)
    d.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(model,d/'model.mtp')
    natoms=data(d/'initial.data',args.case,args.ensemble=='relax')
    manifest=vars(args).copy();manifest.update(binary=str(args.binary),atoms=natoms,model=str(model),model_sha256=hashlib.sha256((d/'model.mtp').read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),slurm_job=os.environ.get('SLURM_JOB_ID'))
    (d/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.ensemble=='relax':relax(d,args)
    else:md(d,args.case,args)
    (d/'COMPLETE').write_text('All LAMMPS commands succeeded; use analysis for physical conclusions.\n')
if __name__=='__main__':main()
