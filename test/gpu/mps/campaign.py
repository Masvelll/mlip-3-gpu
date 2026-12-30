#!/usr/bin/env python3
"""One-GPU MLIP experiment runner for Slurm, Intel MPI and native CUDA MPS."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import time

from replicas import gpu_cpus, near_first

# (number of repeats along each axis, baseline timed MD steps).
# The step count is scaled only by --scale. Each replica gets that many steps.
# cu500 is a smoke test with the bundled example's 200 steps (80 warmup + 120).
CASES = dict(c990=(1, 12000), c7920=(2, 1800), c26730=(3, 520),
             cu500=(5, 120), al500=(5, 12000), al16=(16, 1100),
             al64=(25, 300), si18=(6, 420), si20=(6, 300), si22=(6, 200),
             si24=(6, 125), si26=(6, 60), tav28=(5, 30),
             quartz18=(6, 420), quartz20=(6, 300), quartz22=(6, 200),
             quartz24=(6, 125), quartz26=(6, 60))
CARBON_CASES = {"c990", "c7920", "c26730"}
PAPER = Path(os.environ.get("MLIP_MPS_INPUTS", Path.cwd() / "bench/inputs")).resolve()
CARBON = Path(os.environ.get("MLIP_MPS_CARBON", Path.cwd() / "bench/carbon")).resolve()
COPPER = Path(os.environ.get("MLIP_MPS_CU", "interface-lammps/example/pot.almtp")).resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(case, small):
    n = CASES[case][0]
    if case in CARBON_CASES:
        data = CARBON / "990/structure.data"
        n = 1 if small else n
        setup = f"read_data {data}\nmass 1 12.011"
        if n > 1:
            setup += f"\nreplicate {n} {n} {n}"
        return CARBON / "model.mtp", data, 990*n**3, setup
    if case.startswith(("al", "cu")):
        n = 3 if small else n
        model, a, mass = ((COPPER, 3.65, 63.546) if case.startswith("cu")
                          else (PAPER / "run/al.mtp", 4.05, 26.9815))
        setup = (f"lattice fcc {a}\nregion box block 0 {n} 0 {n} 0 {n}\n"
                 f"create_box 1 box\ncreate_atoms 1 box\nmass 1 {mass}")
        return model, None, 4*n**3, setup
    if case.startswith(("si", "quartz")):
        model = PAPER / f"run/sio{case[-2:]}.mtp"
        crystal = case[:-2]
        data = PAPER / f"run/{crystal}_relaxed_2x.data"
        base = 64 if crystal == "si" else 72
    elif case == "tav28":
        model = PAPER / "tav/tav28.mtp"
        data = PAPER / "tav/tavcrw_a3097.data"
        base = 128
    else:
        raise ValueError(f"Unknown case {case}")
    n = 2 if small else n
    return model, data, base*n**3, f"read_data {data}\nreplicate {n} {n} {n}"


def lammps(case, prec, steps, replica, cpu=False, verify=False, skin=None, timestep_fs=1.):
    if not math.isfinite(timestep_fs) or timestep_fs <= 0:
        raise ValueError("Expected a finite positive timestep in fs")
    check = steps == 0
    model, _, atoms, setup = inputs(case, check)
    carbon = case in CARBON_CASES
    # create_atoms assigns different IDs for different MPI decompositions.
    # Generate the FCC lattice with one rank before any parallel checks or MD.
    generate = case.startswith(("al", "cu"))
    if generate and not cpu:
        setup = f"read_data ../../{case}-cpu/0/{'small' if check else 'full'}.data"
    seed = (20261112 if carbon or case.startswith("cu") else 4928459) + replica
    neighbor = ("neighbor 2 bin\nneigh_modify every 1 delay 0 check yes one 20000 page 200000"
                if carbon else "neighbor 1 bin\nneigh_modify delay 0 every 1 check yes")
    if skin is not None:
        neighbor = f"neighbor {skin} bin\n" + neighbor.split("\n", 1)[1]
    common = f"""units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on
{setup}
pair_style mlip load_from={model} gpu={'false' if cpu else 'true'} precision={prec}
pair_coeff * *
{neighbor}
timestep {timestep_fs / 1000}
compute pc all pressure NULL virial
thermo_style custom step atoms temp pe etotal c_pc[1] c_pc[2] c_pc[3] c_pc[4] c_pc[5] c_pc[6]
thermo_modify format float %.17g lost error
thermo 1000000
"""
    if check:
        body = f"""displace_atoms all random 0.025 0.025 0.025 312791 units box
velocity all set 0 0 0
fix frozen all nve/noforce
run {0 if cpu else 35}
write_dump all custom forces.dump id x y z fx fy fz modify sort id format float %.17g
print "CHECK $(pe:%.17g) $(c_pc[1]:%.17g) $(c_pc[2]:%.17g) $(c_pc[3]:%.17g) $(c_pc[4]:%.17g) $(c_pc[5]:%.17g) $(c_pc[6]:%.17g)"
"""
    else:
        init = (f"velocity all create 3000 {seed} mom yes rot no dist gaussian\n"
                "fix thermostat all nvt temp 3000 3000 0.1" if carbon else
                f"velocity all create 600 {seed} mom yes rot yes dist gaussian\nfix integrate all nve")
        if case.startswith("cu"):
            init = (f"velocity all create 300 {seed} mom yes rot yes dist gaussian\n"
                    "fix thermostat all nvt temp 300 300 0.1")
        warm = 1000 if case == "c990" else 150 if carbon else (80 if generate else 35)
        body = f"""{init}
run {warm}
shell sh ../gate.sh
run {steps} pre no
shell sh ../done.sh
"""
        if verify:
            body += """write_dump all custom forces.dump id x y z fx fy fz type modify sort id format float %.17g
print "CHECK $(pe:%.17g) $(c_pc[1]:%.17g) $(c_pc[2]:%.17g) $(c_pc[3]:%.17g) $(c_pc[4]:%.17g) $(c_pc[5]:%.17g) $(c_pc[6]:%.17g)"
"""
    if cpu and generate:
        common += "write_data small.data nocoeff\n"
        body += ("clear\nunits metal\natom_style atomic\n" + inputs(case,False)[3]
                 + "\nwrite_data full.data nocoeff\n")
    return common + body + 'print "MD_COMPLETE"\n', atoms


def command(cmd, **kw):
    return sp.check_output(cmd, text=True, timeout=15, **kw).strip()


def control(cmd):
    return command(["nvidia-cuda-mps-control"], input=cmd+"\n")


def switch_mps(enabled):
    global active
    if enabled == active:
        return
    if enabled:
        sp.run(["nvidia-cuda-mps-control", "-d"], check=True, timeout=15)
    else:
        control("quit")
    active = enabled


def clients():
    result = []
    servers = control("get_server_list")
    for server in re.findall(r"^\s*(\d+)\s*$", servers, re.M):
        result.extend(map(int, re.findall(r"^\s*(\d+)\s*$", control("get_client_list "+server), re.M)))
    return sorted(result)


def snapshot(folder, text, atoms, with_types=False):
    lines = (folder/"forces.dump").read_text().splitlines()[9:]
    values = list(map(float, re.search(r"^CHECK (.+)$", text, re.M)[1].split()))
    coords = []
    forces = []
    if len(lines) != atoms or len(values) != 7:
        raise ValueError("Invalid snapshot size")
    for i, line in enumerate(lines, 1):
        atom, *row = line.split()
        if int(atom) != i or len(row) != 6 + with_types:
            raise ValueError("Unsorted dump or missing atoms")
        coords.extend(map(float, row[:3]))
        forces.extend(map(float, row[3:6]))
    if not all(map(math.isfinite, coords + forces + values)):
        raise ValueError("Nonfinite snapshot")
    return coords, forces, values


def compare(case, prec, snap, ref):
    coords, forces, values = snap
    xyz, rf, rv = ref
    n = len(xyz)//3
    if len(coords) != len(xyz) or max(abs(a-b) for a,b in zip(coords,xyz)) > 1e-10:
        raise ValueError("CPU and GPU coordinates differ")
    errors = [abs(values[0]-rv[0])/n, max(abs(a-b) for a,b in zip(forces,rf)),
              max(abs(a-b) for a,b in zip(values[1:],rv[1:]))]
    if prec == "fp64":
        limits = [1e-9+1e-10*abs(rv[0]/n), 1e-7+1e-10*max(map(abs,rf)),
                  1e-4+1e-10*max(map(abs,rv[1:]))]
    elif case in CARBON_CASES:
        limits = [1e-6, 1e-4, 1.]
    else:
        limits = [1e-5+1e-6*abs(rv[0]/n), 1e-3+2e-5*max(map(abs,rf)),
                  5+1e-5*max(map(abs,rv[1:]))]
    if any(x > lim for x,lim in zip(errors,limits)):
        raise ValueError(f"{case} {prec} CPU discrepancy {errors} exceeds {limits}")
    return dict(atoms=n, max_errors=errors, limits=limits)


def validate(folder, ranks, cpu, atoms, steps):
    text = (folder/"screen").read_text()
    if "MD_COMPLETE" not in text or re.search(r"^ERROR\b|\bnan\b|\binf\b|fallback|using the CPU|using auto",text,re.I|re.M):
        raise ValueError(f"Bad screen in {folder}")
    if not cpu:
        mapping = set(re.findall(r"rank (\d+) -> [^\s:]+:GPU(\d+)/(\d+)", text))
        if mapping != {(str(i),"0","1") for i in range(ranks)}:
            raise ValueError(f"Unexpected CUDA mapping: {mapping}")
    if not steps:
        return snapshot(folder,text,atoms)
    loops = re.findall(r"Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms",text)
    if len(loops) != 2 or list(map(int,loops[-1][1:])) != [ranks,steps,atoms]:
        raise ValueError(f"Wrong loop lengths {loops}")
    elapsed = float(loops[-1][0])
    if not math.isfinite(elapsed) or elapsed <= 0 or any(map(int,re.findall(r"Dangerous builds = (\d+)",text))):
        raise ValueError("Unsafe build or timing")
    begin = int((folder/"begin").read_text())
    end = int((folder/"end").read_text())
    if end-begin < (elapsed-0.002)*1e9:
        raise ValueError("Invalid interval")
    return dict(seconds=elapsed, start_ns=begin, end_ns=end,
                kernels=re.findall(r"block kernel (\w+) (?:chosen|for calls too small)",text),
                neighbor_builds=int(re.findall(r"Neighbor list builds = (\d+)",text)[-1]),
                phases={k:float(v) for k,v in re.findall(r"^(Pair|Comm|Neigh|Modify|Other)\s+\|.*\|\s*([\d.]+)\s*$",text,re.M)})


def check_end(folder, case, prec, env, binary=None):
    """Rebuild the final periodic cell and neighbor list on CPU outside timing."""
    _, _, n, _ = inputs(case, False)
    lines = (folder/"forces.dump").read_text().splitlines()
    if lines[4] != "ITEM: BOX BOUNDS pp pp pp":
        raise ValueError("Expected orthogonal cell")
    box = [tuple(map(float, s.split())) for s in lines[5:8]]
    if lines[8] != "ITEM: ATOMS id x y z fx fy fz type":
        raise ValueError("Missing types in final frame")
    gpu = snapshot(folder, (folder/"screen").read_text(), n, with_types=True)
    xyz = gpu[0]
    types = [int(line.split()[-1]) for line in lines[9:]]
    ntypes = 4 if case == "tav28" else 2 if case.startswith(("si", "quartz")) else 1
    data = ["Final frame", "", f"{n} atoms", f"{ntypes} atom types", ""]
    for (lo, hi), axis in zip(box, "xyz"):
        data.append(f"{lo:.17g} {hi:.17g} {axis}lo {axis}hi")
    # Only the potential energy, forces and virial pressure are compared at run 0.
    data += ["", "Masses", ""] + [f"{i+1} 1" for i in range(ntypes)]
    data += ["", "Atoms # atomic", ""]
    for i in range(n):
        for j,(lo,hi) in enumerate(box):
            xyz[3*i+j] = lo + (xyz[3*i+j]-lo) % (hi-lo)
        data.append(f"{i+1} {types[i]} " + " ".join("%.17g" % v for v in xyz[3*i:3*i+3]))
    d = folder/"cpu"
    d.mkdir()
    (d/"frame.data").write_text("\n".join(data)+"\n")
    script, _ = lammps(case,"fp64",0,0,cpu=True)
    # Reuse the CPU check's pressure and force outputs on these exact coordinates.
    script = ("units metal\natom_style atomic\nboundary p p p\nread_data frame.data\n"
              + script[script.index("pair_style"):])
    start = script.index("thermo 1000000")
    script = script[:start] + script[script.index("run 0\n"):].split("clear\n")[0]
    if "MD_COMPLETE" not in script:
        script += 'print "MD_COMPLETE"\n'
    (d/"in").write_text(script)
    with (d/"screen").open("w") as out:
        sp.run([str(binary or args.binary),"-in","in","-log","none"],cwd=d,env=env,
               stdout=out,stderr=sp.STDOUT,check=True,timeout=90)
    cpu = validate(d, 1, True, n, 0)
    return compare(case,prec,gpu,cpu)


def run(label, exe, case, prec, steps, ranks, replicas, env, cpu=False, first=0):
    folder = args.work / label
    folder.mkdir()
    # Gate one rank per simulation after warmup. No CUDA instrumentation in timed loops.
    (folder/"gate.sh").write_text("set -e\ntouch ready\nwhile [ ! -f ../go ]; do sleep 0.003; done\ndate +%s%N >begin\n")
    (folder/"done.sh").write_text("date +%s%N >end\n")
    (folder/"pin.sh").write_text("""set -e
rank=${PMI_RANK:-0}
cpu=$(echo "$CORES" | cut -d, -f$((rank+1)))
echo "$$ $cpu" > "pid.$rank"
exec taskset -c "$cpu" "$@"
""")
    procs, dirs = [], []
    try:
        for i in range(replicas):
            d = folder / str(i)
            dirs.append(d)
            d.mkdir()
            script, atoms = lammps(case,prec,steps,first+i,cpu,args.verify_end,
                                   env.get("MLIP_MPS_SKIN"),args.timestep_fs)
            (d/"in").write_text(script)
            cores = cpus[i*ranks:(i+1)*ranks]
            if len(cores) != ranks:
                raise ValueError("Insufficient CPUs")
            cmd = ["sh","../pin.sh",str(exe),"-in","in","-log","none"]
            if ranks > 1:
                cmd = ["mpiexec","-bootstrap","fork","-n",str(ranks)]+cmd
            with (d/"screen").open("w") as out:
                procs.append(sp.Popen(cmd,cwd=d,env=dict(env,CORES=",".join(map(str,cores))),
                                      stdout=out,stderr=sp.STDOUT,start_new_session=True))
        deadline = time.monotonic()+240
        if steps:
            while not all((d/"ready").exists() for d in dirs):
                if time.monotonic()>deadline or any(p.poll() is not None for p in procs):
                    raise RuntimeError(f"Warmup failed: {folder}")
                time.sleep(.01)
            pids = sorted(int(p.read_text().split()[0]) for d in dirs for p in d.glob("pid.*"))
            if len(pids) != ranks*replicas:
                raise ValueError(f"Missing PIDs {pids}")
            if active:
                attached = clients()
                if attached != pids:
                    raise RuntimeError(f"MPS clients {attached} != LAMMPS {pids}")
            memory = command(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"])
            (folder/"go").touch()
        for p in procs:
            if p.wait(timeout=max(1,deadline-time.monotonic())):
                raise RuntimeError(f"Process failed: {folder}")
        rows = [validate(d,ranks,cpu,atoms,steps) for d in dirs]
        if not cpu and env.get("MLIP_GPU_DEVICE_LIST") == "1":
            for d in dirs:
                if (d/"screen").read_text().count("mtpr_cuda: device neighbor list enabled") < ranks:
                    raise ValueError(f"Device list unavailable in {d}")
        if not steps:
            return rows[0]
        starts = [r["start_ns"] for r in rows]
        wall = (max(r["end_ns"] for r in rows)-min(starts))/1e9
        if args.verify_end:
            for d, row in zip(dirs, rows):
                row["end_check"] = check_end(d,case,prec,env)
        return dict(atoms=atoms, steps=steps, ranks=ranks, replicas=replicas, mps=active,
                    pids=pids, clients=attached if active else [], memory_mib=memory, runs=rows,
                    skew_ms=(max(starts)-min(starts))/1e6, wall_s=wall,
                    aggregate_sps=steps*replicas/wall,
                    loop_sps=steps/max(r["seconds"] for r in rows))
    except BaseException:
        for d in dirs:
            if (d/"screen").exists():
                print((d/"screen").read_text()[-1400:])
        raise
    finally:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()


def options(mode):
    # eN runs N replicas, pN domain-decomposes one simulation, n disables MPS.
    # .c1, .t192, .s1 and .vNAME set chunks, block size, sorting and variant.
    # .k15 requests a LAMMPS neighbor skin of 1.5 Angstroms.
    label, *knobs = mode.split(".")
    match = re.fullmatch(r"(n?)([ep])([1248]|16)",label)
    if not match:
        raise ValueError(mode)
    ordinary, kind, n = match.groups()
    n = int(n)
    exe = args.binary
    settings = {}
    seen = set()
    for knob in knobs:
        if not re.fullmatch(r"alt|[acgkt][1-9][0-9]*|v[a-zA-Z0-9_]+|[sibfd][01]", knob):
            raise ValueError(f"Unknown option in {mode}")
        key = "alt" if knob == "alt" else knob[0]
        if key in seen:
            raise ValueError(f"Repeated option in {mode}")
        seen.add(key)
        if knob == "alt":
            exe = args.candidate
        elif knob[0] == "a":
            if ordinary or int(knob[1:]) > 100:
                raise ValueError("Set active threads to 1-100 percent on MPS clients")
            settings["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = knob[1:]
        elif re.fullmatch(r"k[1-9][0-9]*", knob):
            settings["MLIP_MPS_SKIN"] = str(int(knob[1:]) / 10)
        else:
            name = {"c":"CHUNKS","t":"TPB","v":"VARIANT","s":"CHAIN_SORT",
                    "i":"CHAIN_TILE","b":"SERIAL_CHAIN","g":"BLOCKS_PER_SM",
                    "f":"INFER_FAST","d":"DEVICE_LIST"}[knob[0]]
            settings["MLIP_GPU_"+name] = knob[1:]
    # FP64 runs use the fast arithmetic unless told otherwise. A mode
    # without an f knob is the original kernels.
    settings.setdefault("MLIP_GPU_INFER_FAST", "0")
    return exe, not ordinary, n if kind=="p" else 1, n if kind=="e" else 1, settings


def record(name, row):
    with (args.out/(name+".jsonl")).open("a") as out:
        print(json.dumps(row), file=out)


def main():
    cases = args.cases.split(",")
    modes = args.modes.split(",")
    precs = args.precisions.split(",")
    if not set(cases) <= CASES.keys() or not set(precs) <= {"fp32", "fp64"}:
        raise ValueError("Check case names and precisions")
    if args.cells is not None:
        if args.cells < 1 or any(not c.startswith(("si", "quartz", "tav")) for c in cases):
            raise ValueError("--cells requires positive replication and Si, quartz or TaVCrW inputs")
        for case in cases:
            CASES[case] = (args.cells, CASES[case][1])
    if any(len(set(xs)) != len(xs) for xs in (cases, precs, modes)):
        raise ValueError("Use --repeats instead of duplicate modes, cases or precisions")
    for mode in modes:
        _, _, nr, ns, settings = options(mode)
        if nr * ns > len(cpus):
            raise ValueError(f"{mode} requires at least {nr*ns} available CPUs")
        if args.seeds and args.seeds % ns:
            raise ValueError("Concurrency must divide the number of seeds")
        if "MLIP_GPU_TPB" in settings:
            threads = int(settings["MLIP_GPU_TPB"])
            if threads > 1024 or threads % 32:
                raise ValueError(f"Invalid thread block size in {mode}")
    binaries = {options(m)[0] for m in modes}
    files = set(binaries) | {args.binary}
    for c in cases:
        model, data, _, _ = inputs(c,False)
        files.add(model)
        if data:
            files.add(data)
    meta = dict(job=os.environ.get("SLURM_JOB_ID"), host=socket.gethostname(),
                gpu=(args.out/"gpu.csv").read_text(), cpu=cpus, gpu_cpus=local, cmd=sys.argv,
                sha256={str(k):digest(k) for k in sorted(files)})
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    env = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
    env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    env["MLIP_GPU_LIST_REUSE"]="1"
    refs = {}
    passed = set()
    for case in cases:
        refs[case] = run(case+"-cpu",args.binary,case,"fp64",0,1,1,env,cpu=True)
    for rep in range(1,args.repeats+1):
        for case in cases:
            for prec in precs:
                steps = max(10,round(CASES[case][1]*args.scale))
                for mode in (modes if rep%2 else modes[::-1]):
                    exe,mps,ranks,replicas,settings = options(mode)
                    switch_mps(mps)
                    label = f"{case}-{prec}-{mode}-{rep}"
                    checkkey = (case,prec,exe,ranks,mps,tuple(settings.items()))
                    info = dict(case=case,precision=prec,mode=mode,rep=rep)
                    runenv = dict(env,**settings)
                    if checkkey not in passed:
                        snap = run(label+"-check",exe,case,prec,0,ranks,1,runenv)
                        check = compare(case,prec,snap,refs[case])
                        record("checks", dict(info,**check))
                        print("CHECK",label,check["max_errors"])
                        passed.add(checkkey)
                    size = args.seeds or replicas
                    for first in range(0,size,replicas):
                        wave = f"{label}-seed{first}" if args.seeds else label
                        row = run(wave,exe,case,prec,steps,ranks,replicas,runenv,first=first)
                        record("timings",dict(info,first=first,**row))
                        print("TIMED",wave,"steps/s loop %.2f aggregate %.2f, skew %.3f ms" %
                              (row["loop_sps"],row["aggregate_sps"],row["skew_ms"]))
    print("CAMPAIGN_COMPLETE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--binary",type=Path,default=Path("baseline/build/lmp"))
    p.add_argument("--candidate",type=Path,default=Path("candidate/build/lmp"))
    p.add_argument("--cases",default="c990,al16")
    p.add_argument("--precisions",default="fp32")
    p.add_argument("--modes",default="ne1,ne2,np2,e1,e2,e4,e8,p2,p4,p8")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--scale",type=float,default=1.)
    p.add_argument("--timestep-fs", type=float, default=1., help="MD timestep in fs, unchanged step counts")
    p.add_argument("--cells",type=int,help="Replicate Si, quartz or TaVCrW this many times per axis")
    p.add_argument("--seeds",type=int,default=0,help="Use the same fixed set of seeds in every mode")
    p.add_argument("--verify-end",action="store_true",help="Re-evaluate every final frame on CPU FP64")
    args = p.parse_args()
    if args.repeats < 1 or args.seeds < 0 or not math.isfinite(args.scale) or args.scale <= 0:
        p.error("Need positive repeats and scale and a nonnegative seed count")
    args.binary, args.candidate = args.binary.resolve(), args.candidate.resolve()
    cpus = sorted(os.sched_getaffinity(0))
    if "SLURM_CPUS_PER_TASK" in os.environ:
        cpus = cpus[:int(os.environ["SLURM_CPUS_PER_TASK"])]
    # The first ranks and replicas get the cores on the GPU's NUMA node.
    near = gpu_cpus(os.environ)
    cpus = near_first(cpus, near)
    local = None if near is None else [c for c in cpus if c in near]
    print("CPUs", cpus, "on the GPU's NUMA node", "unknown" if local is None else local, flush=True)
    active = False
    try:
        main()
    finally:
        switch_mps(False)
