#!/usr/bin/env python3
"""Analyze complete Stage 3 runs. Writes numerical results, never an automatic pass/fail gate.
Usage: analyze_stage3.py stage3/full
Drift is a least-squares slope in meV/atom/ns; block slopes describe variability,
not a confidence interval. Trajectory separation is minimum-image RMS displacement.
"""
import json,math,re,statistics,sys
from itertools import zip_longest
from pathlib import Path

def thermo(p):
    rows=[];keys=None
    for line in p.read_text().splitlines():
        t=line.split()
        if len(t)>2 and t[0]=='Step' and t[1]=='Time':keys=t;continue
        if keys and len(t)==len(keys):
            try: v=list(map(float,t))
            except ValueError:continue
            if not all(map(math.isfinite,v)):raise ValueError('Nonfinite thermo in '+str(p))
            rows.append(dict(zip(keys,v)))
    if not rows:raise ValueError('No thermo in '+str(p))
    return rows

def slope(x,y):
    mx=statistics.mean(x);my=statistics.mean(y)
    den=sum((v-mx)**2 for v in x)
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/den if den else 0.

def energy_stats(rows):
    n=rows[0]['Atoms'];t=[r['Time'] for r in rows];e=[r['TotEng']/n*1000 for r in rows]
    b=slope(t,e);a=statistics.mean(e)-b*statistics.mean(t)
    blocks=[]
    for i in range(5):
        rs=rows[len(rows)*i//5:len(rows)*(i+1)//5]
        if len(rs)>2:blocks.append(slope([r['Time'] for r in rs],[r['TotEng']/n*1000 for r in rs])*1000)
    return dict(samples=len(rows),duration_ps=t[-1]-t[0],drift_meV_atom_ns=b*1000,block_drifts_meV_atom_ns=blocks,
        energy_std_meV_atom=statistics.pstdev(e),detrended_std_meV_atom=statistics.pstdev([v-a-b*x for v,x in zip(e,t)]),
        mean_temp_K=statistics.mean(r['Temp'] for r in rows),mean_pressure_bar=statistics.mean(r['Press'] for r in rows),
        pressure_std_bar=statistics.pstdev(r['Press'] for r in rows),mean_volume_A3=statistics.mean(r['Volume'] for r in rows))

def frames(p):
    with p.open() as f:
        while True:
            line=f.readline()
            if not line:break
            if line.strip()!='ITEM: TIMESTEP':raise ValueError('Unsupported dump '+str(p))
            step=int(f.readline());assert f.readline().startswith('ITEM: NUMBER OF ATOMS')
            n=int(f.readline());assert f.readline().startswith('ITEM: BOX BOUNDS')
            box=[list(map(float,f.readline().split())) for _ in range(3)]
            if any(len(b)!=2 for b in box):raise ValueError('Triclinic analysis not implemented')
            keys=f.readline().split()[2:];atoms={}
            for i in range(n):
                row=dict(zip(keys,map(float,f.readline().split())))
                if not all(map(math.isfinite,row.values())):raise ValueError('Nonfinite dump')
                atoms[int(row['id'])]=row
            yield step,[b[1]-b[0] for b in box],atoms

def divergence(ref,test):
    rows=[]
    for (s,box,a),(t,_,b) in zip_longest(frames(ref),frames(test)):
        if s!=t or a.keys()!=b.keys():raise ValueError('Mismatched trajectory frames')
        sq=0.
        for i in a:
            for k,L in zip('xyz',box):
                d=b[i][k]-a[i][k];d-=L*round(d/L);sq+=d*d
        rows.append([s,math.sqrt(sq/len(a))])
    return rows

def force_errors(ref,test):
    sq=0.;count=0;mx=0.
    for (s,_,a),(t,_,b) in zip_longest(frames(ref),frames(test)):
        if s!=t or a.keys()!=b.keys():raise ValueError('Mismatched re-evaluation frames')
        for i in a:
            for k in ['fx','fy','fz']:
                d=b[i][k]-a[i][k];sq+=d*d;count+=1;mx=max(mx,abs(d))
    if not count:raise ValueError('No force comparisons')
    return dict(force_rms_eV_A=math.sqrt(sq/count),force_max_eV_A=mx)

def md(d):
    out={}
    for mode in ['64','32','p32e','m2','64p']:
        orig=thermo(d/(mode+'.log'));ref=thermo(d/(mode+'-fp64.log'))
        bystep={r['Step']:r for r in orig};delta=[];press=[]
        for r in ref:
            a=bystep[r['Step']]
            # Rerun must recover the original kinetic energy on the recorded velocities.
            if abs(a['KinEng']-r['KinEng'])>1e-8*max(1,abs(a['KinEng'])):raise ValueError('Rerun kinetic energy mismatch')
            delta.append((a['PotEng']-r['PotEng'])/r['Atoms']*1000)
            press.append(a['Press']-r['Press'])
        v=dict(reported=energy_stats(orig),reported_on_saved_frames=energy_stats([bystep[r['Step']] for r in ref]),fp64_on_same_trajectory=energy_stats(ref),
               energy_error_max_meV_atom=max(map(abs,delta)),energy_error_rms_meV_atom=math.sqrt(statistics.mean(x*x for x in delta)),
               pressure_error_rms_bar=math.sqrt(statistics.mean(x*x for x in press)))
        if (d/(mode+'-fp64.dump')).exists():v.update(force_errors(d/(mode+'-fp64.dump'),d/(mode+'.dump')))
        if d.name.endswith('-nve'):
            v['separation_from_fp64_A']=divergence(d/'64.dump',d/(mode+'.dump'))
            v['first_rms_separation_above_0.1_A_ps']=next((s*.001 for s,r in v['separation_from_fp64_A'] if r>.1),None)
        out[mode]=v
    return out

def relax(d):
    out={}
    for mode in ['64','32','p32e','m2']:
        for method in ['fire','quadratic','backtrack']:
            text=(d/(mode+'-'+method+'.log')).read_text()
            stops=re.findall(r'Stopping criterion = (.*)',text)
            iters=re.findall(r'Iterations, force evaluations = (\d+) (\d+)',text)
            for j,tol in enumerate(['0.001','0.0001']):
                r=thermo(d/f'{mode}-{method}-{tol}-fp64.log')[-1]
                b=thermo(d/f'64-{method}-{tol}-fp64.log')[-1]
                out[f'{mode}-{method}-{tol}']=dict(stopping_reason=stops[j],iterations=int(iters[j][0]),evaluations=int(iters[j][1]),
                    fp64_fmax_eV_A=r['c_fm'],reaches_requested_fmax=r['c_fm']<=float(tol),fp64_energy_eV=r['PotEng'],
                    fp64_delta_energy_meV_atom=(r['PotEng']-b['PotEng'])/r['Atoms']*1000)
    return out

def main():
    root=Path(sys.argv[1]);out={}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not (d/'manifest.json').exists():continue
        if not (d/'COMPLETE').exists():out[d.name]={'status':'incomplete'};continue
        out[d.name]={'status':'complete','results':relax(d) if d.name.endswith('-relax') else md(d)}
    (root/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for case,result in out.items():
        print(case,result['status'])
        for mode,r in result.get('results',{}).items():
            if 'reported' in r:print(' ',mode,'drift on matched snapshots, reported / FP64 re-evaluated:',round(r['reported_on_saved_frames']['drift_meV_atom_ns'],4),round(r['fp64_on_same_trajectory']['drift_meV_atom_ns'],4),'meV/atom/ns; Eerr max',round(r['energy_error_max_meV_atom'],6))
            else:print(' ',mode,'fmax',format(r['fp64_fmax_eV_A'],'.4g'),'iterations',r['iterations'],r['stopping_reason'])
if __name__=='__main__':main()
